//! Attention over grouped heads that any model runs: its heads made ready, the blocks of rows each
//! token picks, and the attention of the queries over their keys and values.

pub mod bytes;
pub mod fours;
pub mod kept;
#[cfg(test)]
mod tests;

use crate::backend::{AttendHeld, Attention, AttentionShared};
use crate::gpu::{
    Arg, Buffer, DeviceRepr, Forms, Function, Gpu, GpuError, Launch, LaunchConfig, Slice, View,
};
use crate::products::{Written, WrittenAt};
use crate::rows::{blocks, int};
use half::f16;
use std::ffi::CStr;

/// The head width `attend_groups` takes.
pub(crate) const GROUP_DIM: usize = 256;

/// The widest head `prepare_heads` takes.
pub(crate) const MOST_HEAD: usize = 256;

/// The heads of a token that a block of `prepare_heads` takes, a warp each.
const PREPARED: usize = 4;

/// The warps of a block of `attend_groups`, and the queries and keys it takes at a time.
const GROUP_WARPS: usize = 4;
const GROUP_QUERIES: usize = 16 * GROUP_WARPS;
pub(crate) const GROUP_KEYS: usize = 32;

/// Rows a bit of a [`Mask`] stands for, as a byte covers a tile of [`GROUP_KEYS`] rows, and the
/// tokens whose bytes `attend_groups` reads at once.
pub(crate) const MASK_BLOCK: usize = GROUP_KEYS / 8;
const MASK_TOKENS: usize = 8;

/// The queries a block of `attend_lists` takes, all of one token.
const LIST_QUERIES: usize = 16;

/// The most parts of a head's rows that `merge_groups` takes.
const MOST_PARTS: usize = 512;

/// The rows each token attends over, a bit for [`MASK_BLOCK`] of them: a byte a tile of
/// [`GROUP_KEYS`] rows and token, `stride` tokens a tile.
#[derive(Debug)]
pub struct Mask {
    pub(crate) bytes: Buffer<u8>,
    /// The tokens, rounded up to a multiple of [`MASK_TOKENS`].
    pub(crate) stride: usize,
    /// The most blocks of [`MASK_BLOCK`] rows that a token attends over.
    pub(crate) most: usize,
}

/// The blocks of [`MASK_BLOCK`] rows that units of neighbouring tokens attend over together, as
/// `share_blocks` lists them.
#[derive(Debug)]
struct SharedBlocks {
    lists: Buffer<u32>,
    counts: Buffer<i32>,
    /// The entries a unit's list has room for.
    most: usize,
    /// The tokens of a unit.
    per: usize,
}

/// The parts that a token's rows are split in at most to fill the multiprocessors: where the units
/// of `attend_shared` need no more, their fewer rows beat the splits of `attend_groups`.
const SPLITS: usize = 3;

/// The most tokens of a unit, a bit each in an entry of its list.
const SHARED_TOKENS: usize = 8;

/// The blocks a list's room is a multiple of: those of the longest tile an architecture reads.
const LISTED: usize = GROUP_KEYS / MASK_BLOCK;

/// The most blocks of [`MASK_BLOCK`] rows a token attends over that picks `picks` blocks of `ratio`
/// rows, its unfinished block's among them.
const fn most_blocks(picks: usize, ratio: usize) -> usize {
    (picks + 1) * (ratio / MASK_BLOCK)
}

/// GPU memory that a token's share of its unit's list takes where it picks `picks` blocks of `ratio`
/// rows.
#[must_use]
pub const fn listed_bytes(picks: usize, ratio: usize) -> usize {
    (most_blocks(picks, ratio) + LISTED) * size_of::<u32>()
}

/// The blocks of rows the tokens of a pass attend over where they see more blocks than they pick,
/// beside their unfinished ones.
#[derive(Debug)]
pub enum Picks<'a> {
    /// Each token's blocks, as bits.
    Mask(&'a Mask),
    /// Each token's blocks of `ratio` rows in key order, gathered: as many slots of `list` for each,
    /// of which it fills what `counts` says, or all.
    Blocks {
        list: View<'a, u32>,
        counts: Option<&'a Slice<i32>>,
        ratio: usize,
    },
}

impl<'a> Picks<'a> {
    /// What the kernels take to find the rows of the picks of `tokens` tokens with `group` queries each
    /// to a key head, which reach up to `rows`.
    ///
    /// # Panics
    ///
    /// When the picks are of other tokens or the mask of fewer rows.
    fn found(picked: Option<&'a Self>, tokens: usize, group: usize, rows: usize) -> Found<'a> {
        match picked {
            // Every warp of a block of `attend_lists` works for a token alone, one of `attend_groups` does.
            None if tokens == 1 && group <= LIST_QUERIES => Found::Lists {
                list: None,
                counts: None,
                slots: 0,
                block_rows: i32::MAX,
            },
            None => Found::Mask {
                bytes: None,
                stride: 0,
            },
            Some(Self::Mask(mask)) => {
                let bytes = rows.div_ceil(GROUP_KEYS) * mask.stride;
                assert!(
                    mask.stride >= tokens && mask.bytes.len() >= bytes,
                    "a byte a tile and token"
                );
                Found::Mask {
                    bytes: Some(&mask.bytes),
                    stride: int(mask.stride),
                }
            }
            Some(Self::Blocks {
                list,
                counts,
                ratio,
            }) => {
                assert!(list.len().is_multiple_of(tokens), "as many slots a token");
                assert!(
                    counts.is_none_or(|counts| counts.len() >= tokens),
                    "a count a token"
                );
                Found::Lists {
                    list: Some(list),
                    counts: *counts,
                    slots: int(list.len() / tokens),
                    block_rows: int(*ratio),
                }
            }
        }
    }
}

/// [`Picks`] as the kernels take them.
#[derive(Clone, Copy)]
enum Found<'a> {
    /// A mask of bytes for `attend_groups`, `stride` tokens a tile, or every row without.
    Mask {
        bytes: Option<&'a Buffer<u8>>,
        stride: i32,
    },
    /// Lists for `attend_lists` of blocks of `block_rows` rows, `slots` a token: every row without,
    /// as rows of a block that the token does not see whole.
    Lists {
        list: Option<&'a View<'a, u32>>,
        counts: Option<&'a Slice<i32>>,
        slots: i32,
        block_rows: i32,
    },
}

impl<'a> Found<'a> {
    /// The kernel that attends over the rows.
    fn kernel(&self) -> &'static CStr {
        match self {
            Self::Mask { .. } => c"attend_groups",
            Self::Lists { .. } => c"attend_lists",
        }
    }

    /// Adds what the kernel finds the rows by to the arguments of `launch`.
    fn add_to(&'a self, launch: &mut Launch<'a>) {
        match self {
            // A null mask attends over every row.
            Self::Mask { bytes, stride } => {
                or_null(launch, *bytes);
                launch.arg(stride);
            }
            // Null counts fill every slot.
            Self::Lists {
                list,
                counts,
                slots,
                block_rows,
            } => {
                or_null(launch, *list);
                or_null(launch, *counts);
                launch.arg(slots).arg(block_rows);
            }
        }
    }
}

/// Gives `launch` the argument, or a null pointer where there is none.
fn or_null<'a>(launch: &mut Launch<'a>, arg: Option<impl Arg<'a>>) {
    const NULL: &u64 = &0;
    match arg {
        Some(arg) => launch.arg(arg),
        None => launch.arg(NULL),
    };
}

/// The heads of an attention, `dim` wide: `queries` a token, of which as many share each of its
/// `keys` key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heads {
    pub queries: usize,
    pub keys: usize,
    pub dim: usize,
}

impl Heads {
    /// The blocks that the queries of `tokens` tokens take for a key head: some for each token where
    /// it attends over rows of its own, else as many as all queries fill.
    fn blocks(self, tokens: usize, picked: Option<&Picks>) -> usize {
        let group = self.queries / self.keys;
        match picked {
            Some(Picks::Blocks { .. }) => tokens * group.div_ceil(LIST_QUERIES),
            _ => (tokens * group).div_ceil(GROUP_QUERIES),
        }
    }
}

/// What gates each output of a pass by its sigmoid, and where each head's lies.
#[derive(Clone, Copy, Debug)]
pub struct Gates<'a> {
    pub rows: &'a View<'a, f32>,
    pub layout: HeadsIn,
}

/// Where a pass's heads lie in a buffer: a head every `stride` floats from `offset` on, `heads` of
/// those strides a token.
#[derive(Clone, Copy, Debug)]
pub struct HeadsIn {
    pub stride: usize,
    pub offset: usize,
    pub heads: usize,
}

impl HeadsIn {
    /// Heads back to back, `heads` of `dim` a token.
    #[must_use]
    pub fn packed(heads: usize, dim: usize) -> Self {
        Self {
            stride: dim,
            offset: 0,
            heads,
        }
    }
}

/// The keys and values attention reads, a head after the other, a token's key heads a row.
#[derive(Clone, Copy, Debug)]
pub enum Stored<'a> {
    Halves([&'a Slice<f16>; 2]),
    /// As [`bytes`] lays heads out.
    Bytes([&'a Slice<u8>; 2]),
}

impl<'a> Stored<'a> {
    /// How many whole heads of `dim` values both hold.
    fn heads(self, dim: usize) -> usize {
        match self {
            Self::Halves(both) => both.map(Slice::len).into_iter().min().map(|len| len / dim),
            Self::Bytes(both) => {
                (both.map(Slice::len).into_iter().min()).map(|len| len / bytes::head_bytes(dim))
            }
        }
        .expect("keys and values")
    }

    /// Adds the keys, then the values, to the arguments of `launch`.
    fn add_to<'l>(self, launch: &'l mut Launch<'a>) -> &'l mut Launch<'a> {
        match self {
            Self::Halves([keys, values]) => launch.arg(keys).arg(values),
            Self::Bytes([keys, values]) => launch.arg(keys).arg(values),
        }
    }
}

/// How heads are prepared for attention: normed by a weight, and their leading dimensions turned
/// by position.
#[derive(Clone, Copy, Debug)]
pub struct Prepare<'w> {
    pub norm: Option<&'w Slice<f32>>,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
}

/// The attention's kernels, loaded onto one GPU.
#[derive(Debug)]
pub struct AttentionKernels<'g> {
    pub(crate) gpu: &'g Gpu,
    functions: Attention<Function>,
    /// What a block of those that attend takes.
    shared: AttentionShared,
    /// The attention of eight query heads to a key head over rows in f16 and in 8 bits, where it has
    /// kernels of its own.
    attend_eight: Option<[Function; 2]>,
    attend_held: Option<AttendHeld<Function>>,
}

impl<'g> AttentionKernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub(crate) fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let (entries, shared) = (gpu.backend().attention(), gpu.backend().attention_shared());
        let mut functions = entries.load(|entry| gpu.function(entry))?;
        let sharing = |entry, bytes| gpu.function_sharing(entry, bytes);
        functions.attend_groups = sharing(entries.attend_groups, shared.groups)?;
        functions.attend_groups_bytes = sharing(entries.attend_groups_bytes, shared.groups)?;
        functions.attend_lists = sharing(entries.attend_lists, shared.lists)?;
        functions.attend_lists_bytes = sharing(entries.attend_lists_bytes, shared.lists)?;
        functions.attend_shared = sharing(entries.attend_shared, shared.shared)?;
        functions.attend_shared_bytes = sharing(entries.attend_shared_bytes, shared.shared)?;
        let attend_eight = match gpu.backend().attend_eight() {
            Some(both) => {
                let [halves, bytes] = both.map(|entry| sharing(entry, shared.groups));
                Some([halves?, bytes?])
            }
            None => None,
        };
        let attend_held = match gpu.backend().attend_held() {
            Some(held) => {
                let [halves, bytes] = held.kernels.map(|entry| sharing(entry, held.shared));
                Some(AttendHeld {
                    kernels: [halves?, bytes?],
                    shared: held.shared,
                    past: held.past,
                })
            }
            None => None,
        };
        Ok(Self {
            gpu,
            functions,
            shared,
            attend_eight,
            attend_held,
        })
    }

    /// Copies `tokens` tokens' heads, `head_dim` wide and as `from` lays them out, as f16 into `to`
    /// from row `first_row` on, `heads` a row, prepared as `prepare` says for positions from `start`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most 256 values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<f16>,
        head_dim: usize,
        first_row: usize,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads;
        let rows = [head_dim, first_row, start, tokens];
        self.prepare_into(function, from, layout, prepare, (to, head_dim), rows)
    }

    /// [`Self::prepare_heads`] in 8 bits, as [`bytes`] lays heads out.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most 256 values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads_bytes(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<u8>,
        head_dim: usize,
        first_row: usize,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads_bytes;
        let rows = [head_dim, first_row, start, tokens];
        let to = (to, bytes::head_bytes(head_dim));
        self.prepare_into(function, from, layout, prepare, to, rows)
    }

    /// [`Self::prepare_heads`] into f32.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most 256 values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads_f32(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<f32>,
        head_dim: usize,
        first_row: usize,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads_f32;
        let rows = [head_dim, first_row, start, tokens];
        self.prepare_into(function, from, layout, prepare, (to, head_dim), rows)
    }

    /// Launches `function`, a kernel of `prepare_heads_into`, with `[head_dim, first_row, start,
    /// tokens]`, into a buffer in which a head takes `width` elements.
    fn prepare_into<T: DeviceRepr>(
        &self,
        function: &Function,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        (to, width): (&mut Slice<T>, usize),
        [head_dim, first_row, start, tokens]: [usize; 4],
    ) -> Result<(), GpuError> {
        assert!(
            head_dim.is_multiple_of(32) && head_dim <= MOST_HEAD,
            "whole warps"
        );
        let heads = layout.heads;
        assert!(
            to.len() >= (first_row + tokens) * heads * width,
            "rows for the tokens"
        );
        let [
            stride,
            offset,
            from_heads,
            heads,
            head_dim,
            rope_dim,
            first_row,
            start,
        ] = [
            layout.stride,
            layout.offset,
            layout.heads,
            heads,
            head_dim,
            prepare.rope_dim,
            first_row,
            start,
        ]
        .map(int);
        let mut launch = self.gpu.launcher(function);
        launch.arg(from).arg(&stride).arg(&offset).arg(&from_heads);
        // A null weight leaves the heads unnormed.
        or_null(&mut launch, prepare.norm);
        launch
            .arg(to)
            .arg(&heads)
            .arg(&head_dim)
            .arg(&rope_dim)
            .arg(&prepare.rope_base)
            .arg(&first_row)
            .arg(&start)
            .arg(&prepare.eps);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (dim(tokens), dim(layout.heads.div_ceil(PREPARED)), 1),
            block_dim: (dim(32 * PREPARED), 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"prepare_heads", 0, || {
            // SAFETY: a warp reads one head of a token and writes its row of `to`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The pooled index keys of the `count` blocks from `first` into their rows of `blocks`: each
    /// the mean of its `ratio` rows of `raw`, which starts with theirs, `head_dim` f16 a row,
    /// prepared as `prepare` says for the block's first position.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `raw` or `blocks` hold too few rows, or heads are not whole warps.
    #[allow(clippy::too_many_arguments)]
    pub fn pool_blocks(
        &self,
        raw: &View<f16>,
        prepare: Prepare,
        blocks: &mut Slice<f32>,
        head_dim: usize,
        ratio: usize,
        first: usize,
        count: usize,
    ) -> Result<(), GpuError> {
        assert!(head_dim.is_multiple_of(32), "whole warps");
        let end = first + count;
        assert!(raw.len() >= count * ratio * head_dim, "the blocks' rows");
        assert!(blocks.len() >= end * head_dim, "room for the blocks");
        if count == 0 {
            return Ok(());
        }
        let [head_dim, ratio, first, rope_dim] =
            [head_dim, ratio, first, prepare.rope_dim].map(int);
        let mut launch = self.gpu.launcher(&self.functions.pool_blocks);
        launch.arg(raw);
        // A null weight leaves the keys unnormed.
        or_null(&mut launch, prepare.norm);
        launch.arg(blocks).arg(&head_dim).arg(&ratio).arg(&first);
        launch
            .arg(&rope_dim)
            .arg(&prepare.rope_base)
            .arg(&prepare.eps);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(count).expect("blocks fit in u32"), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"pool_blocks", 0, || {
            // SAFETY: a warp reads its block's rows of `raw` and writes its row of `blocks`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Whether a [`Mask`] tells blocks of `ratio` rows apart.
    #[must_use]
    pub const fn masks(ratio: usize) -> bool {
        ratio.is_multiple_of(MASK_BLOCK)
    }

    /// The mask of `tokens` tokens from `start` over `rows` rows: each token's bits set for the
    /// blocks of `ratio` rows it picks, its `counts` picks in key order in its `k` slots of
    /// `picks`, and for those it does not see whole yet.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When [`AttentionKernels::masks`] refuses the ratio, or the picks do not hold `k` for each token.
    #[allow(clippy::too_many_arguments)]
    pub fn pick_mask(
        &self,
        picks: &Slice<u32>,
        counts: &Slice<i32>,
        k: usize,
        tokens: usize,
        rows: usize,
        start: usize,
        ratio: usize,
    ) -> Result<Mask, GpuError> {
        assert!(Self::masks(ratio), "whole bits a block");
        assert!(
            picks.len() >= tokens * k && counts.len() >= tokens,
            "k picks a token"
        );
        let stride = tokens.next_multiple_of(MASK_TOKENS);
        let tiles = rows.div_ceil(GROUP_KEYS);
        let most = most_blocks(k, ratio);
        // SAFETY: a block writes its slot of every tile.
        let mut bytes = unsafe { self.gpu.unwritten::<u8>(tiles * stride) }?;
        let [k, stride_arg, tiles_arg, tokens, start, bits] =
            [k, stride, tiles, tokens, start, ratio / MASK_BLOCK].map(int);
        let mut launch = self.gpu.launcher(&self.functions.pick_mask);
        launch.arg(picks).arg(counts).arg(&k).arg(&mut bytes);
        launch
            .arg(&stride_arg)
            .arg(&tiles_arg)
            .arg(&tokens)
            .arg(&start)
            .arg(&bits);
        self.gpu.timed(c"pick_mask", 0, || {
            // SAFETY: a block reads its token's picks and writes its slot of each tile.
            unsafe { launch.launch(blocks((stride, 1))) }?;
            Ok(())
        })?;
        Ok(Mask {
            bytes,
            stride,
            most,
        })
    }

    /// Each token's `queries`, as `heads` says, attending over the rows of `stored` up to its own,
    /// `start + token`, those of the blocks it picks where `picked` is given; its output gated where
    /// `gates` are given, and in the form that `reads` names, or in f32.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When heads are not 256 wide or the key heads do not divide them, the rows end before the last
    /// token's, or the picks or gates are of other tokens or the mask of fewer rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend(
        &self,
        queries: &View<f16>,
        stored: Stored,
        heads: Heads,
        start: usize,
        gates: Option<Gates>,
        picked: Option<&Picks>,
        reads: Forms,
    ) -> Result<Written, GpuError> {
        let tokens = queries.len() / (heads.queries * heads.dim);
        // Splits of the rows fill the multiprocessors where the tokens' blocks alone leave some idle.
        let blocks = heads.blocks(tokens, picked) * heads.keys;
        let processors = self.gpu.multiprocessors() as usize;
        if let Some(Picks::Mask(mask)) = picked
            && let Some(per) = Self::unit(heads.queries / heads.keys)
            && tokens.div_ceil(per) * heads.keys * SPLITS >= processors
        {
            let shared = self.share_blocks(mask, tokens, start, per)?;
            let halves = reads == Forms::HALVES;
            return self.attend_shared((queries, stored), heads, start, gates, &shared, halves);
        }
        let part = (blocks < processors).then(|| {
            let splits = processors.div_ceil(blocks);
            Self::attended(tokens, start, picked)
                .div_ceil(splits)
                .next_multiple_of(GROUP_KEYS)
        });
        self.attend_split((queries, stored), heads, start, gates, part, picked, reads)
    }

    /// [`Self::attend`] for a few tokens, each in launches of its own, so that its outputs have the bits
    /// they have in a pass of that token alone, the tokens beside each other as [`Gpu::each_beside`] runs them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Self::attend`], and when the picks are a mask.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_each(
        &self,
        queries: &Slice<f16>,
        stored: Stored,
        heads: Heads,
        start: usize,
        gates: Option<Gates>,
        picked: Option<&Picks>,
    ) -> Result<Buffer<f32>, GpuError> {
        let width = heads.queries * heads.dim;
        let tokens = queries.len() / width;
        // SAFETY: each token's outputs are copied into its rows.
        let mut attended = unsafe { self.gpu.unwritten::<f32>(tokens * width) }?;
        self.gpu.each_beside(tokens, |token| {
            let own = |each: usize| token * each..(token + 1) * each;
            let at = start + token;
            let rows = gates.map(|Gates { rows, layout }| {
                let rows = rows.slice(own(layout.stride * layout.heads));
                (rows, layout)
            });
            let gates = rows.as_ref().map(|(rows, layout)| Gates {
                rows,
                layout: *layout,
            });
            let picked = match picked {
                None => None,
                Some(Picks::Blocks { list, ratio, .. }) => {
                    let slots = list.len() / tokens;
                    // A token that sees no more blocks than its slots hold attends over every row.
                    ((at + 1) / ratio > slots).then(|| Picks::Blocks {
                        list: list.slice(own(slots)),
                        counts: None,
                        ratio: *ratio,
                    })
                }
                Some(Picks::Mask(_)) => panic!("a list for each token"),
            };
            let (mine, picked) = (queries.slice(own(width)), picked.as_ref());
            let one = self.attend(&mine, stored, heads, at, gates, picked, Forms::FLOATS)?;
            let mut rows = attended.slice_mut(own(width));
            self.gpu.copy_into(&one.into_floats().slice(..), &mut rows)
        })?;
        Ok(attended)
    }

    /// The tokens whose queries, `group` to a key head, make a block of `attend_shared`, where they
    /// are no more than an entry has bits for.
    fn unit(group: usize) -> Option<usize> {
        let per = GROUP_QUERIES / group;
        (1..=SHARED_TOKENS).contains(&per).then_some(per)
    }

    /// The blocks that each `per` of `tokens` tokens from row `start` on attend over together, of
    /// those of `mask`.
    fn share_blocks(
        &self,
        mask: &Mask,
        tokens: usize,
        start: usize,
        per: usize,
    ) -> Result<SharedBlocks, GpuError> {
        let (units, tiles) = (tokens.div_ceil(per), (start + tokens).div_ceil(GROUP_KEYS));
        assert!(
            mask.stride >= tokens && mask.bytes.len() >= tiles * mask.stride,
            "a byte a tile and token"
        );
        let most = (per * mask.most)
            .min(tiles * GROUP_KEYS / MASK_BLOCK)
            .next_multiple_of(LISTED);
        // SAFETY: a block writes its unit's count and as many entries, all the attention reads.
        let (mut lists, mut counts) = unsafe {
            (
                self.gpu.unwritten::<u32>(units * most)?,
                self.gpu.unwritten::<i32>(units)?,
            )
        };
        let args = [mask.stride, tiles, tokens, start, per].map(int);
        let mut launch = self.gpu.launcher(&self.functions.share_blocks);
        launch.arg(&mask.bytes);
        for arg in &args {
            launch.arg(arg);
        }
        let most_arg = int(most);
        launch.arg(&mut lists).arg(&mut counts).arg(&most_arg);
        self.gpu.timed(c"share_blocks", 0, || {
            // SAFETY: a block reads its tokens' bytes and writes its unit's list and count.
            unsafe { launch.launch(blocks((units, 1))) }?;
            Ok(())
        })?;
        Ok(SharedBlocks {
            lists,
            counts,
            most,
            per,
        })
    }

    /// [`Self::attend`] over the `shared` blocks of each unit of tokens.
    #[allow(clippy::too_many_arguments)]
    fn attend_shared(
        &self,
        (queries, stored): (&View<f16>, Stored),
        grouped: Heads,
        start: usize,
        gates: Option<Gates>,
        shared: &SharedBlocks,
        halves: bool,
    ) -> Result<Written, GpuError> {
        let (heads, kv_heads) = (grouped.queries, grouped.keys);
        assert_eq!(grouped.dim, GROUP_DIM, "heads of 256");
        assert!(
            heads.is_multiple_of(kv_heads),
            "as many heads to each key head"
        );
        let tokens = queries.len() / (heads * GROUP_DIM);
        assert!(
            stored.heads(GROUP_DIM) >= (start + tokens) * kv_heads,
            "rows up to the last token's"
        );
        // SAFETY: a block writes each head of its tokens.
        let mut out = unsafe { Written::unwritten(self.gpu, tokens * heads * GROUP_DIM, halves) }?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (GROUP_DIM as f32).sqrt();
        let layout = gates.map_or(HeadsIn::packed(heads, GROUP_DIM), |gates| gates.layout);
        assert_eq!(layout.heads, heads, "a gate a head");
        let [stride, offset] = [layout.stride, layout.offset].map(int);
        let sizes = [heads, kv_heads, tokens, start].map(int);
        let [most, per] = [shared.most, shared.per].map(int);
        let queue = out.queue();
        let (out_at, written) = out.argument(&queue);
        let mut launch = self.gpu.launcher(match stored {
            Stored::Halves(_) => &self.functions.attend_shared,
            Stored::Bytes(_) => &self.functions.attend_shared_bytes,
        });
        launch.arg(queries);
        stored.add_to(&mut launch);
        // Null gates leave the outputs as they are.
        or_null(&mut launch, gates.map(|gates| gates.rows));
        launch.arg(&stride).arg(&offset).arg(&out_at);
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&scale).arg(&shared.lists).arg(&shared.counts);
        launch.arg(&most).arg(&per);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (dim(tokens.div_ceil(shared.per)), dim(kv_heads), 1),
            block_dim: (dim(32 * GROUP_WARPS), 1, 1),
            shared_mem_bytes: self.shared.shared,
        };
        self.gpu.timed(c"attend_shared", 0, || {
            // SAFETY: a block reads its queries and the rows of its unit's blocks, and writes their heads.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(written);
        Ok(out)
    }

    /// The most rows one of `tokens` tokens from row `start` attends over, its own included.
    fn attended(tokens: usize, start: usize, picked: Option<&Picks>) -> usize {
        match picked {
            Some(Picks::Blocks { list, ratio, .. }) => {
                let unfinished = |token: usize| (start + token + 1) % ratio;
                let most = (0..tokens.min(*ratio)).map(unfinished).max();
                list.len() / tokens * ratio + most.unwrap_or(0)
            }
            _ => start + tokens,
        }
    }

    /// The kernel for `heads` over the rows `found` in `stored`, in `splits` parts of `blocks` blocks a
    /// key head, and the shared memory a block of it takes.
    fn attention(
        &self,
        stored: Stored,
        heads: Heads,
        found: &Found,
        [blocks, splits]: [usize; 2],
    ) -> (&Function, u32) {
        let any = &self.functions;
        let processors = self.gpu.multiprocessors() as usize;
        let kind = match stored {
            Stored::Halves(_) => 0,
            Stored::Bytes(_) => 1,
        };
        let held = (self.attend_held.as_ref()).filter(|held| {
            splits == 1 && held.outrun(blocks * heads.keys, heads.keys, processors)[kind]
        });
        let eight = (self.attend_eight.as_ref()).filter(|_| heads.queries == 8 * heads.keys);
        let (kernels, shared) = match (found, held) {
            (Found::Lists { .. }, _) => (
                [&any.attend_lists, &any.attend_lists_bytes],
                self.shared.lists,
            ),
            (Found::Mask { .. }, Some(held)) => (held.kernels.each_ref(), held.shared),
            (Found::Mask { .. }, None) => (
                eight.map_or([&any.attend_groups, &any.attend_groups_bytes], |both| {
                    both.each_ref()
                }),
                self.shared.groups,
            ),
        };
        (kernels[kind], shared)
    }

    /// [`Self::attend`] with the rows split in parts of `part`, merged after, or whole.
    #[allow(clippy::too_many_arguments)]
    fn attend_split(
        &self,
        (queries, stored): (&View<f16>, Stored),
        grouped: Heads,
        start: usize,
        gates: Option<Gates>,
        part: Option<usize>,
        picked: Option<&Picks>,
        reads: Forms,
    ) -> Result<Written, GpuError> {
        let Heads {
            queries: heads,
            keys: kv_heads,
            dim: head_dim,
        } = grouped;
        assert!(
            head_dim == GROUP_DIM && heads.is_multiple_of(kv_heads),
            "heads of 256, as many to each key head"
        );
        let tokens = queries.len() / (heads * head_dim);
        assert!(
            stored.heads(head_dim) >= (start + tokens) * kv_heads,
            "rows up to the last token's"
        );
        let rows = Self::attended(tokens, start, picked);
        let found = Picks::found(picked, tokens, heads / kv_heads, rows);
        let part = part.filter(|&part| part < rows);
        let splits = part.map_or(1, |part| rows.div_ceil(part));
        assert!(splits <= MOST_PARTS, "parts that the merge takes");
        let halves = reads == Forms::HALVES;
        // SAFETY: a block writes each head of its tokens, or the merge does from the parts.
        let mut out = unsafe { Written::unwritten(self.gpu, tokens * heads * head_dim, halves) }?;
        let slots = tokens * heads * splits * (GROUP_DIM + 2);
        // SAFETY: the blocks write every slot the merge reads: those of the parts up to a token's row.
        let mut parts = (part.is_some())
            .then(|| unsafe { self.gpu.unwritten::<f32>(slots) })
            .transpose()?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (head_dim as f32).sqrt();
        let layout = gates.map_or(HeadsIn::packed(heads, head_dim), |gates| gates.layout);
        assert_eq!(layout.heads, heads, "a gate a head");
        let [
            stride,
            offset,
            heads_arg,
            kv,
            count,
            start,
            part,
            splits_arg,
        ] = [
            layout.stride,
            layout.offset,
            heads,
            kv_heads,
            tokens,
            start,
            part.unwrap_or(rows),
            splits,
        ]
        .map(int);
        let queue = out.queue();
        let (out_at, written) = out.argument(&queue);
        let blocks = grouped.blocks(tokens, picked);
        let (function, shared_mem_bytes) =
            self.attention(stored, grouped, &found, [blocks, splits]);
        let mut launch = self.gpu.launcher(function);
        launch.arg(queries);
        stored.add_to(&mut launch);
        // Null gates leave the outputs as they are, and null parts write them whole.
        let gates = gates.map(|gates| gates.rows);
        or_null(&mut launch, gates);
        launch.arg(&stride).arg(&offset).arg(&out_at);
        launch.arg(&heads_arg).arg(&kv);
        if let Found::Mask { .. } = found {
            launch.arg(&count);
        }
        launch.arg(&start).arg(&scale);
        or_null(&mut launch, parts.as_mut());
        launch.arg(&part);
        found.add_to(&mut launch);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (dim(blocks), dim(kv_heads), dim(splits)),
            block_dim: (dim(32 * GROUP_WARPS), 1, 1),
            shared_mem_bytes,
        };
        self.gpu.timed(found.kernel(), 0, || {
            // SAFETY: a block reads its queries and the rows their tokens see, and writes their heads.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        if let Some(parts) = parts {
            let sizes = [stride, offset, heads_arg, splits_arg, part, start];
            self.merge_groups(&parts, gates, out_at, sizes, &found, tokens)?;
        }
        drop(written);
        Ok(out)
    }

    /// Merges the `splits` parts of `part` rows the attention left in `parts` to `out`, gated by
    /// `gates`; `sizes` are the gates' stride and offset, the heads, the splits, the part and
    /// the start, and `found` are the picks of the parts.
    fn merge_groups(
        &self,
        parts: &Slice<f32>,
        gates: Option<&View<f32>>,
        out: WrittenAt,
        sizes: [i32; 6],
        found: &Found,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let [stride, offset, heads, splits, part, start] = sizes;
        let (counts, slots, block_rows) = match found {
            Found::Mask { .. } => (None, 0, 1),
            Found::Lists {
                counts,
                slots,
                block_rows,
                ..
            } => (*counts, *slots, *block_rows),
        };
        let mut launch = self.gpu.launcher(&self.functions.merge_groups);
        launch.arg(parts);
        or_null(&mut launch, gates);
        launch.arg(&stride).arg(&offset).arg(&out);
        launch.arg(&heads).arg(&splits).arg(&part).arg(&start);
        or_null(&mut launch, counts);
        launch.arg(&slots).arg(&block_rows);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (dim(tokens), heads.unsigned_abs(), 1),
            block_dim: (dim(GROUP_DIM), 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"merge_groups", 0, || {
            // SAFETY: a block reads its head's parts and gate, and writes its head.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}
