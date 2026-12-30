//! Attention over grouped heads that any model runs: its heads made ready, the blocks of rows each
//! token picks, and the attention of the queries over their keys and values.

pub mod at;
pub mod bytes;
pub mod fours;
pub mod kept;
pub mod latent;
pub mod per_head;
#[cfg(test)]
mod tests;

use crate::backend::{AttendHeld, Attention, AttentionShared};
use crate::gpu::{
    Arg, Buffer, CLUSTER, Choice, DeviceRepr, Forms, Function, Gpu, GpuError, Launch, LaunchConfig,
    Slice, View, Way, int8_row_bytes,
};
use crate::products::{Written, WrittenAt};
use crate::rows::{blocks, int};
use at::At;
use half::f16;
use std::ffi::CStr;

/// The head width `attend_groups` takes.
pub(crate) const GROUP_DIM: usize = 256;

/// The widest head `prepare_heads` takes.
pub(crate) const MOST_HEAD: usize = 512;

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

/// What scales the scores of heads [`GROUP_DIM`] wide: one over the root of that.
const SCALE: f32 = 1.0 / 16.0;

/// The most parts of a head's rows that `merge_groups` takes.
const MOST_PARTS: usize = 512;

/// The most parts that a block of `attend_lists_in_cluster` takes, and the shared memory that the outputs of each take:
/// a maximum, a sum and a head for each of [`LIST_QUERIES`] queries.
const MOST_KEPT: usize = 4;
const KEPT_BYTES: u32 = 16 * (2 + 256) * 4;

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
    fn found(picked: Option<&'a Self>, tokens: usize, rows: usize) -> Found<'a> {
        match picked {
            // Every warp of a block of `attend_lists` works for a token alone, one of `attend_groups` does.
            None if tokens == 1 => Found::EVERY_ROW,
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
    /// Every row up to a token's own, as `attend_lists` finds them.
    const EVERY_ROW: Self = Self::Lists {
        list: None,
        counts: None,
        slots: 0,
        block_rows: i32::MAX,
    };

    /// The blocks that the kernel takes for the `heads` of `tokens` tokens with these picks.
    fn blocks(&self, heads: Heads, tokens: usize, picked: Option<&Picks>) -> usize {
        match self {
            Self::Mask { .. } => heads.blocks(tokens, picked),
            Self::Lists { .. } => heads.list_blocks(tokens),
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
            // Null counts give a token the blocks it sees whole, up to its slots.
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
pub(crate) fn or_null<'a>(launch: &mut Launch<'a>, arg: Option<impl Arg<'a>>) {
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
            Some(Picks::Blocks { .. }) => self.list_blocks(tokens),
            None if tokens == 1 => self.list_blocks(tokens),
            _ => (tokens * group).div_ceil(GROUP_QUERIES),
        }
    }

    /// The blocks of `attend_lists` that the queries of `tokens` tokens take for a key head.
    fn list_blocks(self, tokens: usize) -> usize {
        tokens * (self.queries / self.keys).div_ceil(LIST_QUERIES)
    }

    /// How a pass splits the rows of each of `tokens` tokens as if it were alone on `processors` multiprocessors: a
    /// block takes as few parts as let all blocks run at once, of which the GPU holds `at_once`.
    fn split_alone(self, tokens: usize, processors: usize, at_once: usize) -> Split {
        let alone = self.list_blocks(1) * self.keys;
        let splits = if alone < processors {
            processors.div_ceil(alone)
        } else {
            1
        };
        let fits = |run: &usize| tokens * alone * splits.div_ceil(*run) <= at_once;
        let run = (1..splits).find(fits).unwrap_or(splits);
        Split::Alone { splits, run }
    }
}

/// How blocks share the rows that a token attends over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Split {
    /// A block takes them all.
    Whole,
    /// A block takes as many, and a merge makes the outputs of the parts.
    Parts(usize),
    /// Each token's rows are split in at most `splits` parts as in a pass of that token alone, and a block takes `run`
    /// of them.
    Alone { splits: usize, run: usize },
}

impl Split {
    /// The rows of a part, the most parts of a token and the parts of a block, for tokens that attend over at most
    /// `rows`: 0 rows for a part where each token has its own.
    fn sizes(self, rows: usize) -> (usize, usize, usize) {
        match self {
            Self::Parts(part) if part < rows => (part, rows.div_ceil(part), 1),
            Self::Alone { splits, run } if splits > 1 => (0, splits, run),
            _ => (rows, 1, 1),
        }
    }
}

/// A pass's attention over rows split in parts, as the kernels take it.
#[derive(Clone, Copy)]
struct Pass<'a> {
    queries: &'a View<'a, f16>,
    stored: Stored<'a>,
    grouped: Heads,
    start: usize,
    gates: Option<&'a View<'a, f32>>,
    /// Where the gates lie.
    layout: HeadsIn,
    found: Found<'a>,
    /// The rows of a part, the most parts of a token and the parts of a block, as [`Split::sizes`] gives them.
    part: usize,
    splits: usize,
    run: usize,
    /// The most rows a token attends over.
    rows: usize,
    /// The blocks a key head's queries take.
    blocks: usize,
    tokens: usize,
    reads: Forms,
}

impl<'a> Pass<'a> {
    /// The pass of `queries` as [`AttentionKernels::attend`] says, its rows split as `split` does.
    fn new(
        (queries, stored): (&'a View<'a, f16>, Stored<'a>),
        grouped: Heads,
        start: usize,
        gates: Option<Gates<'a>>,
        split: Split,
        picked: Option<&'a Picks<'a>>,
        reads: Forms,
    ) -> Self {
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
        let rows = AttentionKernels::attended(tokens, start, picked);
        let found = match (split, picked) {
            (Split::Alone { .. }, None) => Found::EVERY_ROW,
            _ => Picks::found(picked, tokens, rows),
        };
        let (part, splits, run) = split.sizes(rows);
        assert!(splits <= MOST_PARTS, "parts that the merge takes");
        let layout = gates.map_or(HeadsIn::packed(heads, head_dim), |gates| gates.layout);
        assert_eq!(layout.heads, heads, "a gate a head");
        Self {
            queries,
            stored,
            grouped,
            start,
            gates: gates.map(|gates| gates.rows),
            layout,
            found,
            part,
            splits,
            run,
            rows,
            blocks: found.blocks(grouped, tokens, picked),
            tokens,
            reads,
        }
    }
}

/// `out` with the int8 `rows` of its floats, where there are some.
fn rounded_beside(out: Written, rows: Option<Buffer<u8>>) -> Written {
    match (out, rows) {
        (Written::Floats(floats), Some(rows)) => Written::Rounded(floats, rows),
        (out, _) => out,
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

/// Which of a head's turned values turn together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairs {
    /// One of the first half with that of the second.
    Halves,
    /// Neighbours.
    Adjacent,
    /// Neighbours, of the last dimensions in place of the leading ones.
    LastAdjacent,
}

impl Pairs {
    /// As the kernels take them.
    const fn kernel(self) -> usize {
        match self {
            Self::Halves => 0,
            Self::Adjacent => 1,
            Self::LastAdjacent => 2,
        }
    }
}

/// Where prepared heads of `dim` values go: each `stride` values after the last, from `offset` on.
#[derive(Clone, Copy, Debug)]
pub struct HeadsOut {
    pub dim: usize,
    pub stride: usize,
    pub offset: usize,
}

impl HeadsOut {
    /// Heads back to back.
    #[must_use]
    pub const fn packed(dim: usize) -> Self {
        Self {
            dim,
            stride: dim,
            offset: 0,
        }
    }
}

/// How heads are prepared for attention: normed by a weight, and `rope_dim` of their dimensions, the leading ones unless
/// `pairs` says otherwise, turned by position.
#[derive(Clone, Copy, Debug)]
pub struct Prepare<'w> {
    pub norm: Option<&'w Slice<f32>>,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub pairs: Pairs,
    /// Where the tokens stand.
    pub at: At<'w>,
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
    /// `attend_lists` with the merge of its parts by clusters of blocks, over rows in f16 and in 8 bits.
    lists_in_cluster: Option<[Function; 2]>,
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
        functions.attend_lists_few = sharing(entries.attend_lists_few, shared.lists)?;
        functions.attend_lists_few_bytes = sharing(entries.attend_lists_few_bytes, shared.lists)?;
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
        let lists_in_cluster = match gpu.backend().clustered() {
            Some(clustered) => {
                let most = shared.lists + u32::try_from(MOST_KEPT).expect("a few") * KEPT_BYTES;
                let [halves, bytes] = clustered.attend_lists.map(|entry| sharing(entry, most));
                Some([halves?, bytes?])
            }
            None => None,
        };
        Ok(Self {
            gpu,
            functions,
            shared,
            attend_eight,
            attend_held,
            lists_in_cluster,
        })
    }

    /// Copies `tokens` tokens' heads, as `layout` finds them in `from`, as f16 into `to` as `out` lays them out, from
    /// row `first_row` on, as many a row as a token has, prepared as `prepare` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most [`MOST_HEAD`] values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<f16>,
        out: HeadsOut,
        first_row: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads;
        self.prepare_into(
            function,
            from,
            layout,
            prepare,
            (to, out),
            [first_row, tokens],
        )
    }

    /// [`Self::prepare_heads`] in 8 bits, as [`bytes`] lays heads out.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most [`MOST_HEAD`] values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads_bytes(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<u8>,
        head_dim: usize,
        first_row: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads_bytes;
        let out = HeadsOut {
            dim: head_dim,
            stride: bytes::head_bytes(head_dim),
            offset: 0,
        };
        self.prepare_into(
            function,
            from,
            layout,
            prepare,
            (to, out),
            [first_row, tokens],
        )
    }

    /// [`Self::prepare_heads`] into f32.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` holds too few rows, or heads are not whole warps of at most [`MOST_HEAD`] values.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_heads_f32(
        &self,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut Slice<f32>,
        out: HeadsOut,
        first_row: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let function = &self.functions.prepare_heads_f32;
        self.prepare_into(
            function,
            from,
            layout,
            prepare,
            (to, out),
            [first_row, tokens],
        )
    }

    /// Launches `function`, a kernel of `prepare_heads_into`, for `tokens` tokens into `to` from row `first_row` on.
    fn prepare_into<T: DeviceRepr>(
        &self,
        function: &Function,
        from: &Slice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        (to, out): (&mut Slice<T>, HeadsOut),
        [first_row, tokens]: [usize; 2],
    ) -> Result<(), GpuError> {
        assert!(
            out.dim.is_multiple_of(32) && out.dim <= MOST_HEAD,
            "whole warps"
        );
        let heads = layout.heads;
        let mut to = to.slice_mut(out.offset..);
        assert!(
            to.len() + out.stride >= (first_row + tokens) * heads * out.stride + out.dim,
            "rows for the tokens"
        );
        let [
            stride,
            offset,
            from_heads,
            to_stride,
            heads,
            head_dim,
            rope_dim,
            pairs,
            first_row,
        ] = [
            layout.stride,
            layout.offset,
            layout.heads,
            out.stride,
            heads,
            out.dim,
            prepare.rope_dim,
            prepare.pairs.kernel(),
            first_row,
        ]
        .map(int);
        let (start, step, places, in_turn) = prepare.at.arguments(tokens);
        let mut launch = self.gpu.launcher(function);
        launch.arg(from).arg(&stride).arg(&offset).arg(&from_heads);
        // A null weight leaves the heads unnormed.
        or_null(&mut launch, prepare.norm);
        launch
            .arg(&mut to)
            .arg(&to_stride)
            .arg(&heads)
            .arg(&head_dim)
            .arg(&rope_dim)
            .arg(&pairs)
            .arg(&prepare.rope_base)
            .arg(&first_row)
            .arg(&start)
            .arg(&step);
        or_null(&mut launch, places);
        launch.arg(&in_turn).arg(&prepare.eps);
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
    /// prepared as `prepare` says for where the block's first token stands.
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
        let pairs = int(prepare.pairs.kernel());
        let (start, _, places, in_turn) = prepare.at.arguments(count);
        let mut launch = self.gpu.launcher(&self.functions.pool_blocks);
        launch.arg(raw);
        // A null weight leaves the keys unnormed.
        or_null(&mut launch, prepare.norm);
        launch.arg(blocks).arg(&head_dim).arg(&ratio).arg(&first);
        launch.arg(&rope_dim).arg(&pairs).arg(&prepare.rope_base);
        launch.arg(&start);
        or_null(&mut launch, places);
        launch.arg(&in_turn).arg(&prepare.eps);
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
            && tokens.div_ceil(per) * heads.keys * self.gpu.counts().splits >= processors
        {
            let shared = self.share_blocks(mask, tokens, start, per)?;
            let halves = reads == Forms::HALVES;
            return self.attend_shared((queries, stored), heads, start, gates, &shared, halves);
        }
        let split = if blocks < processors {
            let splits = processors.div_ceil(blocks);
            let part = Self::attended(tokens, start, picked).div_ceil(splits);
            Split::Parts(part.next_multiple_of(GROUP_KEYS))
        } else {
            Split::Whole
        };
        self.attend_split((queries, stored), heads, start, gates, split, picked, reads)
    }

    /// [`Self::attend`] for a few tokens in one launch and one merge, each token with the bits it has in a pass of
    /// that token alone.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Self::attend`], and when the picks are a mask.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_each(
        &self,
        queries: &View<f16>,
        stored: Stored,
        heads: Heads,
        start: usize,
        gates: Option<Gates>,
        picked: Option<&Picks>,
        reads: Forms,
    ) -> Result<Written, GpuError> {
        assert!(
            !matches!(picked, Some(Picks::Mask(_))),
            "a list for each token"
        );
        let tokens = queries.len() / (heads.queries * heads.dim);
        let at_once = self.gpu.blocks_sharing(self.shared.lists);
        let split = heads.split_alone(tokens, self.gpu.multiprocessors() as usize, at_once);
        self.attend_split((queries, stored), heads, start, gates, split, picked, reads)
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
        launch.arg(&SCALE).arg(&shared.lists).arg(&shared.counts);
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
    /// key head, or in each token's own parts where `few`; its name, and the shared memory a block of it takes.
    fn attention(
        &self,
        stored: Stored,
        heads: Heads,
        found: &Found,
        few: bool,
        [blocks, splits]: [usize; 2],
    ) -> (&'static CStr, &Function, u32) {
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
        let (name, kernels, shared) = match (found, held) {
            (Found::Lists { .. }, _) if few => (
                c"attend_lists_few",
                [&any.attend_lists_few, &any.attend_lists_few_bytes],
                self.shared.lists,
            ),
            (Found::Lists { .. }, _) => (
                c"attend_lists",
                [&any.attend_lists, &any.attend_lists_bytes],
                self.shared.lists,
            ),
            (Found::Mask { .. }, Some(held)) => {
                (c"attend_groups_held", held.kernels.each_ref(), held.shared)
            }
            (Found::Mask { .. }, None) => {
                let (name, kernels) = eight.map_or(
                    (
                        c"attend_groups",
                        [&any.attend_groups, &any.attend_groups_bytes],
                    ),
                    |both| (c"attend_groups_8", both.each_ref()),
                );
                (name, kernels, self.shared.groups)
            }
        };
        (name, kernels[kind], shared)
    }

    /// [`Self::attend`] with the rows split as `split` says.
    #[allow(clippy::too_many_arguments)]
    fn attend_split(
        &self,
        both: (&View<f16>, Stored),
        grouped: Heads,
        start: usize,
        gates: Option<Gates>,
        split: Split,
        picked: Option<&Picks>,
        reads: Forms,
    ) -> Result<Written, GpuError> {
        let pass = Pass::new(both, grouped, start, gates, split, picked, reads);
        let together = self.together(&pass);
        let count = |n: usize| u32::try_from(n).expect("rows and heads fit in u32");
        let choice = Choice::MergedSlices {
            heads: count(grouped.queries),
            key_heads: count(grouped.keys),
            rows: count(pass.rows.next_power_of_two()),
        };
        // A cluster runs the parts beside each other as blocks apart do where each of its blocks has one.
        let clusters = pass.blocks * grouped.keys;
        let one_each = together.is_some_and(|(_, run)| run == 1);
        let begun = if one_each && self.gpu.runs_clusters(clusters) {
            Way::InCluster
        } else {
            Way::Apart
        };
        let runs = |way| way == Way::Apart || (way == Way::InCluster && together.is_some());
        (self.gpu).choose(choice, pass.tokens, begun, runs, |way| match together {
            Some(by) if way == Way::InCluster => self.attend_together(&pass, by),
            _ => self.attend_apart(&pass),
        })
    }

    /// The kernel by which clusters of blocks take the parts of `pass` and merge them, with the parts of a block, where
    /// they can hold them.
    fn together(&self, pass: &Pass) -> Option<(&Function, usize)> {
        let [halves, bytes] = self.lists_in_cluster.as_ref()?;
        let lists = matches!(pass.found, Found::Lists { .. });
        // A token of fewer rows than the most may have more parts, of whole tiles all the same.
        let used = pass.splits.min(pass.rows.div_ceil(GROUP_KEYS));
        let run = used.div_ceil(self.gpu.cluster(CLUSTER) as usize);
        let function = match pass.stored {
            Stored::Halves(_) => halves,
            Stored::Bytes(_) => bytes,
        };
        (lists && pass.splits > 1 && run <= MOST_KEPT).then_some((function, run))
    }

    /// The outputs of `pass` and, where they go beside them, their int8 rows, all unwritten.
    ///
    /// # Safety
    ///
    /// As [`Gpu::unwritten`].
    unsafe fn outputs(&self, pass: &Pass) -> Result<(Written, Option<Buffer<u8>>), GpuError> {
        let width = pass.grouped.queries * GROUP_DIM;
        let halves = pass.reads == Forms::HALVES;
        // SAFETY: the caller's.
        let out = unsafe { Written::unwritten(self.gpu, pass.tokens * width, halves) }?;
        // The merge writes the int8 rows that a product reads beside the floats.
        let rounded = pass.splits > 1 && !halves && pass.reads.plain();
        let bytes = pass.tokens * int8_row_bytes(width);
        // SAFETY: the caller's.
        let rows = rounded.then(|| unsafe { self.gpu.unwritten(bytes) });
        Ok((out, rows.transpose()?))
    }

    /// `pass` in one launch of clusters of blocks by `function`, a block taking `run` parts.
    fn attend_together(
        &self,
        pass: &Pass,
        (function, run): (&Function, usize),
    ) -> Result<Written, GpuError> {
        // SAFETY: a cluster writes each head of its queries and that part of its token's int8 row.
        let (mut out, mut rows) = unsafe { self.outputs(pass) }?;
        let [heads, kv_heads, start, part, splits, run_arg] = [
            pass.grouped.queries,
            pass.grouped.keys,
            pass.start,
            pass.part,
            pass.splits,
            run,
        ]
        .map(int);
        let [stride, offset] = [pass.layout.stride, pass.layout.offset].map(int);
        let queue = out.queue();
        let (out_at, written) = out.argument(&queue);
        let cluster = self.gpu.cluster(CLUSTER);
        let mut launch = self.gpu.clustered_launcher(function, cluster);
        launch.arg(pass.queries);
        pass.stored.add_to(&mut launch);
        or_null(&mut launch, pass.gates);
        launch.arg(&stride).arg(&offset).arg(&out_at);
        or_null(&mut launch, rows.as_mut());
        launch.arg(&heads).arg(&kv_heads).arg(&start);
        launch.arg(&SCALE).arg(&part).arg(&splits).arg(&run_arg);
        pass.found.add_to(&mut launch);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (cluster, dim(pass.grouped.keys), dim(pass.blocks)),
            block_dim: (dim(32 * GROUP_WARPS), 1, 1),
            shared_mem_bytes: self.shared.lists + dim(run) * KEPT_BYTES,
        };
        self.gpu.timed(c"attend_lists_in_cluster", 0, || {
            // SAFETY: a cluster reads its queries, their gates and the rows their token sees, and writes their
            // heads and that part of the token's int8 row.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(written);
        Ok(rounded_beside(out, rows))
    }

    /// `pass` with a block to each run of parts, then a launch that merges the parts where there are some.
    fn attend_apart(&self, pass: &Pass) -> Result<Written, GpuError> {
        let &Pass {
            grouped,
            gates,
            layout,
            ref found,
            part,
            splits,
            run,
            blocks,
            tokens,
            ..
        } = pass;
        let (heads, kv_heads) = (grouped.queries, grouped.keys);
        // SAFETY: a block writes each head of its tokens, or the merge does from the parts, and every token's int8 row.
        let (mut out, mut rows) = unsafe { self.outputs(pass) }?;
        let slots = tokens * heads * splits * (GROUP_DIM + 2);
        // SAFETY: the blocks write every slot the merge reads: those of the parts up to a token's row.
        let mut parts = (splits > 1)
            .then(|| unsafe { self.gpu.unwritten::<f32>(slots) })
            .transpose()?;
        let [
            stride,
            offset,
            heads_arg,
            kv,
            count,
            start,
            part,
            splits_arg,
            run_arg,
        ] = [
            layout.stride,
            layout.offset,
            heads,
            kv_heads,
            tokens,
            pass.start,
            part,
            splits,
            run,
        ]
        .map(int);
        let queue = out.queue();
        let (out_at, written) = out.argument(&queue);
        let (name, function, shared_mem_bytes) =
            self.attention(pass.stored, grouped, found, part == 0, [blocks, splits]);
        let mut launch = self.gpu.launcher(function);
        launch.arg(pass.queries);
        pass.stored.add_to(&mut launch);
        // Null gates leave the outputs as they are, and null parts write them whole.
        or_null(&mut launch, gates);
        launch.arg(&stride).arg(&offset).arg(&out_at);
        launch.arg(&heads_arg).arg(&kv);
        if let Found::Mask { .. } = found {
            launch.arg(&count);
        }
        launch.arg(&start).arg(&SCALE);
        or_null(&mut launch, parts.as_mut());
        launch.arg(if part == 0 { &run_arg } else { &part });
        if part == 0 {
            launch.arg(&splits_arg);
        }
        found.add_to(&mut launch);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (dim(blocks), dim(kv_heads), dim(splits.div_ceil(run))),
            block_dim: (dim(32 * GROUP_WARPS), 1, 1),
            shared_mem_bytes,
        };
        self.gpu.timed(name, 0, || {
            // SAFETY: a block reads its queries and the rows their tokens see, and writes their heads.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        if let Some(parts) = parts {
            let sizes = [stride, offset, heads_arg, splits_arg, part, start];
            let to = (out_at, rows.as_mut());
            self.merge_groups(&parts, gates, to, sizes, found, tokens)?;
        }
        drop(written);
        Ok(rounded_beside(out, rows))
    }

    /// Merges the `splits` parts of `part` rows the attention left in `parts` to `out` and, where given, its int8
    /// rows, gated by `gates`; `sizes` are the gates' stride and offset, the heads, the splits, the part and
    /// the start, and `found` are the picks of the parts.
    fn merge_groups(
        &self,
        parts: &Slice<f32>,
        gates: Option<&View<f32>>,
        (out, rows): (WrittenAt, Option<&mut Buffer<u8>>),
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
        or_null(&mut launch, rows);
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
            // SAFETY: a block reads its head's parts and gate, and writes its head and that part of its token's row.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}
