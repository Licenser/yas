//! DeepSeek-V4.1's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;

use crate::attention::fours;
use crate::backend::{AttendWide, DeepSeek};
use crate::deepseek41::config::Config;
use crate::gpu::{
    self, Access, Buffer, Choice, DeviceRepr, Function, Gpu, GpuError, GpuMatrix, LaunchConfig,
    Queue, Slice, View, ViewMut, Way, int8_row_bytes,
};
use crate::index::{IndexKernels, Seen, pick_keys};
use crate::kernels::Entry;
use crate::products::Written;
use crate::quant::WeightType;
use crate::rows::{Norm, RowKernels, THREADS, int, spread};
use crate::sequence::window_slots;
use crate::tokens::{Position, TokenCount};
use crate::weights::Weights;
use std::ops::Range;

/// The copies of a token's residual stream the kernels are written for.
pub const COPIES: usize = 4;

/// The coefficients of a token's hyper-connection: pre, post, then comb by source and target.
pub const COEFFICIENTS: usize = (2 + COPIES) * COPIES;

/// The widest head [`Kernels::attend`] takes.
pub const MOST_DIMS: usize = 512;

/// Key rows a block of [`Kernels::attend`] takes of a token's when it splits them: in f32 a
/// token's result depends on these alone, never on how many tokens a chunk holds.
pub(crate) const PART_KEYS: usize = 64;

/// Most bytes of the parts one launch of [`Kernels::attend`] leaves before merging them.
pub(crate) const PARTS_BYTES: usize = 64 << 20;

/// The widest key `finish_keys` takes.
const MOST_KEY: usize = 512;

/// The widest key `index_keys_in_cluster` takes, and the warps of its blocks, a row of the matrix each.
const MOST_INDEX_KEY: usize = 256;
const KEY_WARPS: u32 = 16;

/// The head width `attend_tiles` takes.
const TILE_DIMS: usize = 512;

/// The longest lists of keys that `attend_scores` and `attend_sums` take, the keys a block of the
/// one scores and the dims of 16 heads a block of the other sums.
// TODO: take longer lists, which attend in one launch now; those of DeepSeek 1214 have 640 keys.
const APART_KEYS: usize = 640;
const SCORED_KEYS: usize = 128;
const SUMMED_DIMS: usize = 128;

/// Bytes of shared memory a block of `attend_sums` takes, the kernels' `TileSums::BYTES`.
const SUMS_SHARED: u32 = 45_824;

/// The most dims of a head that `attend_tiles` turns.
const TILE_ROPE: usize = 64;

/// Heads a block of `attend_tiles` takes.
const TILE_HEADS: usize = 32;

/// Heads a block of `attend_tiles_few` takes.
const FEW_TILE_HEADS: usize = 16;

/// Most groups of heads `attend_tiles` writes apart.
const MOST_GROUPS: usize = 8;

/// Where `attend_tiles` writes the heads: the addresses of the rows of each group of `heads`
/// heads, of f16 where `half`, laid out as the kernel's `HeadGroups`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HeadGroups {
    at: [u64; MOST_GROUPS],
    heads: i32,
    half: i32,
}

// SAFETY: addresses, a count and a flag, which the kernel takes by value.
unsafe impl DeviceRepr for HeadGroups {}

impl HeadGroups {
    /// The rows of `groups` of `heads` from token `first` on, with the guards that record the work
    /// on `queue` that writes them once dropped.
    fn of<'a>(
        groups: &'a mut [Written],
        heads: Heads,
        first: usize,
        queue: &'a Queue,
    ) -> (Self, Vec<Access<'a>>) {
        let per_group = heads.count / groups.len();
        let half = matches!(groups[0], Written::Halves(_));
        let value = if half {
            size_of::<u16>()
        } else {
            size_of::<f32>()
        };
        let before = (first * per_group * heads.dim * value) as u64;
        let (at, written): (Vec<u64>, Vec<_>) = groups.iter_mut().map(|g| g.written(queue)).unzip();
        let at = at.into_iter().map(|address| address + before);
        (Self::at(at, per_group, half), written)
    }

    /// The rows at `addresses`, a group's each, `heads` heads of a token a row, of f16 where
    /// `half`.
    fn at(addresses: impl IntoIterator<Item = u64>, heads: usize, half: bool) -> Self {
        let mut out = Self {
            at: [0; MOST_GROUPS],
            heads: int(heads),
            half: i32::from(half),
        };
        for (at, address) in out.at.iter_mut().zip(addresses) {
            *at = address;
        }
        out
    }
}

/// How attention writes its heads.
#[derive(Clone, Copy, Debug)]
pub(crate) enum HeadsTo {
    /// In `count` groups of neighbouring heads, a buffer each, a row of a token's heads of the
    /// group, in f16 where `halves` and the tensor cores take the heads.
    Groups { count: usize, halves: bool },
    /// As plain int8 rows of `width` values of neighbouring heads, a token's after another's.
    Int8 { width: usize },
}

/// The heads that attention wrote, as [`HeadsTo`] names them.
pub(crate) enum HeadRows {
    Groups(Vec<Written>),
    Int8 { rows: Buffer<u8>, width: usize },
}

/// [`HeadRows`] as a kernel that writes them takes them: the groups' rows, or `rows` of int8 of
/// `width` values.
struct HeadsAt<'a> {
    groups: HeadGroups,
    /// The guards that record the work that writes the groups once dropped.
    written: Vec<Access<'a>>,
    rows: Option<ViewMut<'a, u8>>,
    width: i32,
}

impl HeadRows {
    /// The one group of heads, in f32.
    ///
    /// # Panics
    ///
    /// When the heads are written otherwise.
    fn into_whole(self) -> Buffer<f32> {
        let Self::Groups(mut groups) = self else {
            panic!("heads in f32");
        };
        assert_eq!(groups.len(), 1, "the heads in one group");
        groups.remove(0).into_floats()
    }

    /// The rows of the `tokens` tokens' `heads` as a kernel that writes them takes them, its work on
    /// `queue`.
    fn at<'a>(&'a mut self, heads: Heads, tokens: Range<usize>, queue: &'a Queue) -> HeadsAt<'a> {
        match self {
            Self::Groups(groups) => {
                let (groups, written) = HeadGroups::of(groups, heads, tokens.start, queue);
                HeadsAt {
                    groups,
                    written,
                    rows: None,
                    width: 0,
                }
            }
            Self::Int8 { rows, width } => {
                let token = heads.count * heads.dim / *width * int8_row_bytes(*width);
                HeadsAt {
                    groups: HeadGroups::at([], heads.count, false),
                    written: Vec::new(),
                    rows: Some(rows.slice_mut(tokens.start * token..tokens.end * token)),
                    width: int(*width),
                }
            }
        }
    }

    /// The stream that orders the work on the heads.
    fn queue(&self) -> Queue {
        match self {
            Self::Groups(groups) => groups[0].queue(),
            Self::Int8 { rows, .. } => rows.queue(),
        }
    }
}

/// How [`Kernels::attend_split`] splits its work: each token's keys into parts of `keys` rows,
/// and the tokens into launches of at most `tokens`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Split {
    pub keys: usize,
    pub tokens: usize,
}

impl Split {
    /// Parts of [`PART_KEYS`] keys, and as many tokens a launch as leave [`PARTS_BYTES`] of parts,
    /// for lists of `stride` rows and `heads` heads `dim` wide.
    pub(crate) fn of(stride: usize, heads: usize, dim: usize) -> Self {
        let most_parts = stride.div_ceil(PART_KEYS).max(1);
        let per_token = heads * most_parts * (dim + 2) * size_of::<f32>();
        Self {
            keys: PART_KEYS,
            tokens: (PARTS_BYTES / per_token).max(1),
        }
    }
}

/// DeepSeek-V4.1's kernels on `gpu`.
#[derive(Debug)]
pub struct Kernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) functions: DeepSeek<Function>,
    /// The kernels over rows that any model runs.
    pub(crate) rows: RowKernels<'g>,
    /// The indexer's kernels that any model runs.
    pub(crate) index: IndexKernels<'g>,
    /// How it attends with heads [`TILE_DIMS`] wide.
    attend_wide: AttendWide<Function>,
    /// By how many scores a thread loads at once: 8 or 16.
    candidate_pick_in_cluster: Option<[Function; 2]>,
    candidate_blocks_in_cluster: Option<[Function; 2]>,
    index_keys_in_cluster: Option<Function>,
}

/// The blocks of index keys each token may pick from, `keep` slots a token, of `block` keys each.
#[derive(Clone, Copy, Debug)]
pub struct Blocks<'b> {
    pub list: &'b View<'b, u32>,
    pub counts: &'b View<'b, i32>,
    pub keep: usize,
    pub block: usize,
}

/// Each token's picked compressed rows, `per_token` slots a token, and how many it holds.
#[derive(Clone, Copy, Debug)]
pub struct Picked<'p> {
    pub rows: &'p Slice<u32>,
    pub counts: &'p Slice<i32>,
    pub per_token: usize,
}

/// Which way [`Kernels::rope_rows`] turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    Forward,
    Back,
}

/// Where a run of columns starts in rows of floats.
#[derive(Clone, Copy, Debug)]
pub struct Columns {
    /// Floats a row.
    pub width: usize,
    pub offset: usize,
}

/// A token's query heads, and the scale of their scores.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub count: usize,
    pub dim: usize,
    /// The trailing values of a head that are rotated by position.
    pub rope: usize,
    pub scale: f32,
}

/// A ring of the latest tokens' keys: its slots, and the positions of it a token reaches back, its
/// own among them.
#[derive(Clone, Copy, Debug)]
pub struct Ring {
    pub slots: TokenCount,
    pub reach: TokenCount,
}

impl Ring {
    /// The ring of a sequence's window that reaches `reach` positions back.
    pub(crate) fn reaching(reach: TokenCount) -> Self {
        Self {
            slots: TokenCount::of(window_slots(reach.0 as usize)),
            reach,
        }
    }
}

/// The key rows a chunk's tokens attend to, numbered across the ring, then the chunk's own rows,
/// then the compressed rows; and the list of them each token reads.
#[derive(Clone, Copy, Debug)]
pub struct KeyRows<'k> {
    /// `slots` slots of the keys of earlier tokens.
    pub ring: &'k Slice<f32>,
    pub slots: usize,
    /// The keys of the chunk's own tokens.
    pub chunk: &'k Slice<f32>,
    /// Both in f16, the chunk's after the ring's, where attention reads them so.
    pub halves: Option<&'k Slice<u16>>,
    /// In 4 bits, as [`fours`] lays them out.
    pub compressed: Option<&'k Slice<u8>>,
    /// Per token, `stride` row numbers, of which it reads the first `counts[token]`.
    pub lists: &'k Slice<u32>,
    pub counts: &'k Slice<i32>,
    pub stride: usize,
}

/// A block of [`THREADS`] threads a token.
fn per_token(tokens: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(tokens).expect("tokens fit in u32"), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Whether `count` heads `dim` wide, of which `rope` values turn, are whole blocks of
/// `attend_tiles`, which turns values in fours.
fn tiled(count: usize, dim: usize, rope: usize) -> bool {
    let turned = rope <= TILE_ROPE && rope.is_multiple_of(4);
    dim == TILE_DIMS && turned && count.is_multiple_of(TILE_HEADS)
}

/// How the tensor cores attend over tokens' lists of keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Launches {
    /// A block all keys of a token.
    One,
    /// A block a part of [`PART_KEYS`] keys, and the parts' merge.
    Parts,
    /// The scores, then the sums, by [`Kernels::attend_apart`].
    Two,
}

/// Blocks that a GPU runs at once: a multiprocessor each of `attend_tiles` and `attend_scores`, and
/// of `attend_sums` as many as its shared memory holds.
#[derive(Clone, Copy, Debug)]
struct AtOnce {
    tiles: usize,
    sums: usize,
}

impl Launches {
    /// The soonest for `heads` of `tokens` tokens over lists of `keys` keys: more blocks than one a
    /// token's 32 heads while all of them run at once.
    // TODO: time them on Ada and Blackwell, whose blocks are counted as Ampere's.
    fn of(tokens: TokenCount, heads: Heads, keys: usize, at_once: AtOnce) -> Self {
        let heads_in_all = tokens.0 as usize * heads.count;
        let blocks = heads_in_all / TILE_HEADS;
        let parts = keys.div_ceil(PART_KEYS);
        if parts > 1 && blocks * parts <= at_once.tiles {
            return Self::Parts;
        }
        let scores = blocks * keys.div_ceil(SCORED_KEYS);
        let sums = heads_in_all / FEW_TILE_HEADS * (heads.dim / SUMMED_DIMS);
        let long = (PART_KEYS + 1..=APART_KEYS).contains(&keys);
        if long && scores <= at_once.tiles && sums <= at_once.sums {
            Self::Two
        } else {
            Self::One
        }
    }
}

impl<'g> Kernels<'g> {
    /// The kernels for the sizes of `config`, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] naming sizes no kernel takes, [`GpuError::Driver`] when CUDA cannot load
    /// them.
    pub fn for_model(gpu: &'g Gpu, config: &Config) -> Result<Self, GpuError> {
        let (heads, keys) = (&config.attention, config.indexer.head_dim);
        GpuError::unless(
            config.hyper.copies == COPIES,
            format_args!("{} copies of the residual stream", config.hyper.copies),
        )?;
        GpuError::unless(
            heads.head_dim.is_multiple_of(32) && heads.head_dim <= MOST_DIMS.min(MOST_KEY),
            format_args!("attention of {heads:?}"),
        )?;
        GpuError::unless(
            keys.is_multiple_of(32),
            format_args!("index keys {keys} wide"),
        )?;
        RowKernels::routes(config.moe.experts, config.moe.used)?;
        let kernels = Self::new(gpu)?;
        gpu::tell_general(kernels.general(config));
        Ok(kernels)
    }

    /// Names the attention and the index of `config` where the GPU's tiles take other sizes.
    pub(crate) fn general(&self, config: &Config) -> Vec<String> {
        let (heads, groups) = (&config.attention, config.attention.out_groups);
        let attend = matches!(self.attend_wide, AttendWide::Tiles { .. })
            && !(tiled(heads.heads, heads.head_dim, heads.rope_dim) && groups <= MOST_GROUPS);
        let attend = attend.then(|| {
            let (count, dim) = (heads.heads, heads.head_dim);
            format!("attention of {count} heads {dim} wide in {groups} groups")
        });
        let index = self.index.general(config.indexer.head_dim);
        attend.into_iter().chain(index).collect()
    }

    /// The kernels, loaded onto `gpu`; each launch checks the sizes it is given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub(crate) fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let backend = gpu.backend();
        let attend_wide = match backend.attend_wide() {
            AttendWide::Tiles {
                all,
                few,
                shared,
                scores,
                sums,
            } => AttendWide::Tiles {
                all: gpu.function_sharing(all, shared)?,
                few: gpu.function_sharing(few, shared)?,
                shared,
                scores: gpu.function_sharing(scores, shared)?,
                sums: gpu.function_sharing(sums, SUMS_SHARED)?,
            },
            AttendWide::Parts => AttendWide::Parts,
        };
        let clustered = backend.clustered();
        let by_loads = |[eight, sixteen]: [Entry; 2]| {
            Ok::<_, GpuError>([gpu.function(eight)?, gpu.function(sixteen)?])
        };
        let candidate_pick_in_cluster = clustered
            .map(|kernels| by_loads(kernels.candidate_pick))
            .transpose()?;
        let candidate_blocks_in_cluster = clustered
            .map(|kernels| by_loads(kernels.candidate_blocks))
            .transpose()?;
        let index_keys_in_cluster = clustered
            .map(|kernels| gpu.function(kernels.index_keys))
            .transpose()?;
        Ok(Self {
            gpu,
            candidate_pick_in_cluster,
            candidate_blocks_in_cluster,
            index_keys_in_cluster,
            functions: backend.deepseek().load(|entry| gpu.function(entry))?,
            rows: RowKernels::new(gpu)?,
            index: IndexKernels::new(gpu)?,
            attend_wide,
        })
    }

    /// Turns the last `rope` values of each head of each row of `x`, heads `head_dim` wide, by the
    /// row's rotation in `rotations`, as [`crate::deepseek41::rope::Rope::table`] lays them out.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole heads of a rotation's rows.
    pub fn rope_rows(
        &self,
        x: &mut Slice<f32>,
        rotations: &Slice<f32>,
        head_dim: usize,
        rope: usize,
        turn: Turn,
    ) -> Result<(), GpuError> {
        let rows = rotations.len() / rope;
        let heads = x.len() / (rows * head_dim);
        assert_eq!(x.len(), rows * heads * head_dim, "whole heads a row");
        assert!(
            rope <= head_dim && rope.is_multiple_of(2),
            "pairs within a head"
        );
        let direction: f32 = match turn {
            Turn::Forward => 1.0,
            Turn::Back => -1.0,
        };
        let config = spread(rows * heads * rope / 2);
        let sizes = [rows, heads, head_dim, rope].map(int);
        let mut launch = self.gpu.launcher(&self.functions.rope_rows);
        launch.arg(x).arg(rotations);
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&direction);
        self.gpu.timed(c"rope_rows", 0, || {
            // SAFETY: a thread turns one pair within a head of `x` by one pair of `rotations`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Finishes the key row of each token in `keys`, as wide as `weight`, in place: normed as
    /// [`RowKernels::norm_rows`] does, its last `rope` values turned as [`Kernels::rope_rows`] does
    /// and rounded as [`Kernels::fp8_rows`] does; its f16 into the last rows of `halves`, when
    /// given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `keys` is not a row a rotation, of blocks of 32 values, [`MOST_KEY`] at most.
    pub(crate) fn finish_keys(
        &self,
        keys: &mut Slice<f32>,
        weight: &Slice<f32>,
        eps: f32,
        (rotations, rope): (&Slice<f32>, usize),
        halves: Option<&mut Buffer<u16>>,
    ) -> Result<(), GpuError> {
        let (n, tokens) = (weight.len(), rotations.len() / rope);
        assert_eq!(keys.len(), tokens * n, "a row a rotation");
        assert!(n.is_multiple_of(32) && n <= MOST_KEY, "blocks of 32");
        assert!(rope <= n && rope.is_multiple_of(2), "pairs within a key");
        let mut halves = halves.map(|halves| {
            let chunk = halves.len() - keys.len();
            halves.slice_mut(chunk..)
        });
        let (sizes, null) = ([n, rope].map(int), 0_u64);
        let mut launch = self.gpu.launcher(&self.functions.finish_keys);
        launch.arg(keys).arg(weight).arg(rotations);
        match halves.as_mut() {
            Some(halves) => launch.arg(halves),
            None => launch.arg(&null),
        };
        launch.arg(&sizes[0]).arg(&sizes[1]).arg(&eps);
        self.gpu.timed(c"finish_keys", 0, || {
            // SAFETY: a block reads its token's row of `keys` and of `rotations` and the weights,
            // and writes its row of `keys` and, when given, of the chunk's `halves`.
            unsafe { launch.launch(per_token(tokens)) }?;
            Ok(())
        })
    }

    /// The index keys of the rows of `latents`: their products with `project`, normed by `norm`, their last `rope`
    /// values turned by `rotations` and rounded as [`Kernels::fp4_rows`] does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn index_keys(
        &self,
        project: &Weights,
        latents: &Slice<f32>,
        norm: &Norm,
        turns: (&Slice<f32>, usize),
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, groups) = (self.gpu, latents.len() / project.cols());
        let clustered = project.matrix_on(gpu).and_then(|matrix| {
            let fits = matrix.kind() == Some(WeightType::BF16) && matrix.rows() <= MOST_INDEX_KEY;
            // TODO: read `project` in the other types of floats too.
            (self.index_keys_in_cluster.as_ref().filter(|_| fits)).map(|by| (by, matrix))
        });
        let choice = Choice::IndexKeys {
            rows: int(project.rows()).cast_unsigned(),
            columns: int(project.cols()).cast_unsigned(),
        };
        let begun = if clustered.is_some() && gpu.runs_clusters(groups) {
            Way::InCluster
        } else {
            Way::Spread
        };
        let runs = |way| way == Way::Spread || (way == Way::InCluster && clustered.is_some());
        gpu.choose(choice, groups, begun, runs, |way| match clustered {
            Some(by) if way == Way::InCluster => {
                self.index_keys_in_cluster(by, latents, norm, turns)
            }
            _ => self.index_keys_in_turn(project, latents, norm, turns),
        })
    }

    /// [`Kernels::index_keys`] in a launch for each step.
    fn index_keys_in_turn(
        &self,
        project: &Weights,
        latents: &Slice<f32>,
        norm: &Norm,
        (rotations, rope): (&Slice<f32>, usize),
    ) -> Result<Buffer<f32>, GpuError> {
        let mut keys = project.apply_on_gpu(self.gpu, latents)?;
        // TODO: norm, turn and round these in one launch, and the queries and compressor's: 0.02 ms a token less (A40, calculated).
        self.rows.norm_rows(&mut keys, norm)?;
        self.rope_rows(&mut keys, rotations, project.rows(), rope, Turn::Forward)?;
        self.fp4_rows(&mut keys)?;
        Ok(keys)
    }

    /// [`Kernels::index_keys`] in one launch of `function`, a cluster of blocks to each row of `latents`.
    fn index_keys_in_cluster(
        &self,
        (function, project): (&Function, &GpuMatrix),
        latents: &Slice<f32>,
        norm: &Norm,
        (rotations, rope): (&Slice<f32>, usize),
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, n, cols) = (self.gpu, project.rows(), project.cols());
        let groups = latents.len() / cols;
        assert!(n.is_multiple_of(32) && n <= MOST_INDEX_KEY, "blocks of 32");
        assert!(rope <= n && rope.is_multiple_of(2), "pairs within a key");
        assert_eq!((norm.weight.len(), rotations.len()), (n, groups * rope));
        // SAFETY: a cluster writes its group's key.
        let mut keys = unsafe { gpu.unwritten(groups * n) }?;
        let (weights, sizes) = (project.bytes(), [n, cols, rope].map(int));
        let rows = int(n).cast_unsigned();
        let blocks = gpu.cluster(rows.div_ceil(KEY_WARPS));
        let mut launch = gpu.clustered_launcher(function, blocks);
        launch.arg(&weights).arg(latents).arg(norm.weight);
        launch.arg(rotations).arg(&mut keys);
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&norm.eps);
        let config = LaunchConfig {
            grid_dim: (blocks, int(groups).cast_unsigned(), 1),
            block_dim: (32 * KEY_WARPS, 1, 1),
            shared_mem_bytes: 0,
        };
        gpu.timed(c"index_keys_in_cluster", 0, || {
            // SAFETY: a cluster reads its group's latents and rotations, the matrix and the norm, and writes its key.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(keys)
    }

    /// Rounds each block of 32 floats of `x` to e4m3, as `rounding::fp8` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks.
    pub fn fp8_rows(&self, x: &mut Slice<f32>) -> Result<(), GpuError> {
        let n = x.len();
        assert!(n.is_multiple_of(32), "blocks of 32");
        let mut launch = self.gpu.launcher(&self.functions.fp8_rows);
        launch.arg(x).arg(&n);
        self.gpu.timed(c"fp8_rows", 0, || {
            // SAFETY: a warp rounds one block of 32 floats of `x`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Rounds each block of 32 floats of `x` to e2m1 by a power of two, as `rounding::fp4` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks of 32.
    pub fn fp4_rows(&self, x: &mut Slice<f32>) -> Result<(), GpuError> {
        let n = x.len();
        assert!(n.is_multiple_of(32), "blocks of 32");
        let mut launch = self.gpu.launcher(&self.functions.fp4_rows);
        launch.arg(x).arg(&n);
        self.gpu.timed(c"fp4_rows", 0, || {
            // SAFETY: a warp rounds whole blocks of `x`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Rounds the rows of `from`, `width` floats each, into the rows of `to` in 4 bits, as
    /// [`fours::write`] does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not whole rows of blocks of 32, or `to` not as many.
    pub fn write_fours(
        &self,
        from: &Slice<f32>,
        to: &mut ViewMut<u8>,
        width: usize,
    ) -> Result<(), GpuError> {
        let n = from.len();
        assert!(width.is_multiple_of(32), "blocks of 32");
        assert!(n.is_multiple_of(width), "whole rows");
        assert_eq!(
            to.len(),
            n / width * fours::row_bytes(width),
            "as many rows"
        );
        let width = int(width);
        let mut launch = self.gpu.launcher(&self.functions.write_fours);
        launch.arg(to).arg(from).arg(&n).arg(&width);
        self.gpu.timed(c"write_fours", 0, || {
            // SAFETY: a warp reads 32 floats of a row of `from` and writes their bytes of its row in `to`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Each group of `ratio` rows of `keys`, `width` floats a row, pooled into one row, value by
    /// value, weighed by a softmax of the group's `scores` for that value.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When `keys` and `scores` differ in length or are not whole groups.
    pub fn pool_groups(
        &self,
        keys: &View<f32>,
        scores: &View<f32>,
        width: usize,
        ratio: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let groups = keys.len() / (width * ratio);
        assert!(
            keys.len() == groups * width * ratio && scores.len() == keys.len(),
            "whole groups"
        );
        // SAFETY: pool_groups writes each value, a thread each.
        let mut out = unsafe { self.gpu.unwritten(groups * width) }?;
        let sizes = [width, groups, ratio].map(int);
        let mut launch = self.gpu.launcher(&self.functions.pool_groups);
        launch.arg(keys).arg(scores).arg(&mut out);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"pool_groups", 0, || {
            // SAFETY: a thread reads a value of each row of its group and writes it pooled.
            unsafe { launch.launch(spread(groups * width)) }?;
            Ok(())
        })?;
        Ok(out)
    }

    /// The `k` index keys with the highest `scores` that each token sees, in key order, into its
    /// `k` slots of `picks`, and how many into `counts`; among the rows of its `blocks` alone,
    /// when given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn index_pick(
        &self,
        scores: &Slice<f32>,
        seen: Seen,
        blocks: Option<Blocks>,
        k: usize,
        picks: &mut ViewMut<u32>,
        counts: &mut ViewMut<i32>,
    ) -> Result<(), GpuError> {
        let Some(blocks) = blocks else {
            return self.index.pick(scores, seen, k, picks, counts);
        };
        let [key_count, _, start, ratio] = seen.args();
        let (stride, k) = (int(seen.keys), int(k));
        let (keep, block) = (int(blocks.keep), int(blocks.block));
        let f = &self.functions;
        let forms = [
            &f.candidate_pick_8,
            &f.candidate_pick_16,
            &f.candidate_pick_32,
            &f.candidate_pick_64,
        ];
        let functions = (forms, self.candidate_pick_in_cluster.as_ref());
        let scores_each = seen.most().min(blocks.keep * blocks.block);
        let choice = |keys| Choice::PickedKeys {
            keys,
            of_blocks: true,
        };
        pick_keys(
            self.gpu,
            functions,
            (seen.tokens, scores_each),
            choice,
            |mut launch, config| {
                launch.arg(scores).arg(&stride);
                launch
                    .arg(blocks.list)
                    .arg(blocks.counts)
                    .arg(&keep)
                    .arg(&block);
                launch
                    .arg(picks)
                    .arg(counts)
                    .arg(&k)
                    .arg(&key_count)
                    .arg(&start)
                    .arg(&ratio);
                self.gpu.timed(c"candidate_pick", 0, || {
                    // SAFETY: a block, or a cluster of them, reads its token's scores and blocks and writes its picks and
                    // count.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })
            },
        )
    }

    /// The blocks of `block` index keys each token may pick from later, in order, into its
    /// `keep` slots of `list`, and how many into `counts`: every block it sees when they are at
    /// most `keep`, else the newest and the `keep - 1` others with the highest best `scores`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    pub fn candidate_blocks(
        &self,
        scores: &Slice<f32>,
        seen: Seen,
        block: usize,
        keep: usize,
        list: &mut ViewMut<u32>,
        counts: &mut ViewMut<i32>,
    ) -> Result<(), GpuError> {
        let [key_count, tokens, start, ratio] = seen.args();
        let best_stride = seen.keys.div_ceil(block).max(1);
        let blocks_each = seen.most().div_ceil(block);
        // SAFETY: block_best writes the best of each block a token sees, of which candidate_blocks
        // reads all but the newest.
        let mut best = unsafe { self.gpu.unwritten::<f32>(seen.tokens * best_stride) }?;
        let (stride, best_width, block, keep) =
            (int(seen.keys), int(best_stride), int(block), int(keep));
        let mut launch = self.gpu.launcher(&self.functions.block_best);
        launch
            .arg(scores)
            .arg(&stride)
            .arg(&mut best)
            .arg(&best_width)
            .arg(&block);
        launch.arg(&tokens).arg(&key_count).arg(&start).arg(&ratio);
        self.gpu.timed(c"block_best", 0, || {
            // SAFETY: a thread reads one block of its token's scores and writes its best.
            unsafe { launch.launch(spread(seen.tokens * best_stride)) }?;
            Ok(())
        })?;
        let f = &self.functions;
        let forms = [
            &f.candidate_blocks_8,
            &f.candidate_blocks_16,
            &f.candidate_blocks_32,
            &f.candidate_blocks_64,
        ];
        let functions = (forms, self.candidate_blocks_in_cluster.as_ref());
        pick_keys(
            self.gpu,
            functions,
            (seen.tokens, blocks_each),
            |blocks| Choice::KeptBlocks { blocks },
            |mut launch, config| {
                launch
                    .arg(&best)
                    .arg(&best_width)
                    .arg(list)
                    .arg(counts)
                    .arg(&keep)
                    .arg(&block);
                launch.arg(&key_count).arg(&start).arg(&ratio);
                self.gpu.timed(c"candidate_blocks", 0, || {
                    // SAFETY: a block, or a cluster of them, reads its token's best scores and writes its
                    // blocks and count.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })
            },
        )
    }

    /// Each of `tokens` tokens' key rows as [`Kernels::attend`] numbers them across the slots of
    /// `ring`, the chunk's keys and the compressed rows: those of the ring it reaches, oldest first,
    /// then its `picked` rows. Gives the lists, `stride` entries a token, how many of each it reads,
    /// and the stride.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When the positions or sizes pass `i32`.
    pub fn key_lists(
        &self,
        picked: Option<Picked>,
        start: Position,
        tokens: usize,
        ring: Ring,
    ) -> Result<(Buffer<u32>, Buffer<i32>, usize), GpuError> {
        let per_token = picked.map_or(0, |p| p.per_token);
        let [reach, slots] = [ring.reach, ring.slots].map(|count| count.0 as usize);
        let stride = reach + per_token;
        // SAFETY: key_lists writes each entry of each list, a thread each, and each count.
        let (mut lists, mut counts) = unsafe {
            (
                self.gpu.unwritten::<u32>(tokens * stride)?,
                self.gpu.unwritten::<i32>(tokens)?,
            )
        };
        let start = i32::try_from(start.0).expect("positions fit in i32");
        let sizes = [per_token, tokens, stride].map(int);
        let [reach, slots] = [reach, slots].map(int);
        let mut launch = self.gpu.launcher(&self.functions.key_lists);
        launch.arg(&mut lists).arg(&mut counts);
        let none = 0_u64;
        match &picked {
            Some(picked) => launch.arg(picked.rows).arg(picked.counts),
            None => launch.arg(&none).arg(&none),
        };
        for size in &sizes {
            launch.arg(size);
        }
        launch.arg(&start).arg(&reach).arg(&slots);
        self.gpu.timed(c"key_lists", 0, || {
            // SAFETY: a thread writes one entry of a token's list, reading the token's picks.
            unsafe { launch.launch(spread(tokens * stride)) }?;
            Ok(())
        })?;
        Ok((lists, counts, stride))
    }

    /// Copies `width` floats of each row of `from`, at `from_at`, into `to`, at `to_at`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When either side is not whole rows as many as the other, or the columns run past them.
    pub fn copy_columns(
        &self,
        from: &Slice<f32>,
        from_at: Columns,
        to: &mut Slice<f32>,
        to_at: Columns,
        width: usize,
    ) -> Result<(), GpuError> {
        let rows = from.len() / from_at.width;
        assert_eq!(from.len(), rows * from_at.width, "whole rows");
        assert_eq!(to.len(), rows * to_at.width, "as many rows");
        assert!(from_at.offset + width <= from_at.width && to_at.offset + width <= to_at.width);
        let config = spread(rows * width);
        let [from_width, from_offset, to_width, to_offset, width, rows] = [
            from_at.width,
            from_at.offset,
            to_at.width,
            to_at.offset,
            width,
            rows,
        ]
        .map(int);
        let mut launch = self.gpu.launcher(&self.functions.copy_columns);
        launch.arg(from).arg(&from_width).arg(&from_offset);
        launch.arg(to).arg(&to_width).arg(&to_offset);
        launch.arg(&width).arg(&rows);
        self.gpu.timed(c"copy_columns", 0, || {
            // SAFETY: a thread copies a float within the rows of both buffers.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Each head of each token's query in `queries`, turned by the token's rotation in `rotations`,
    /// attends over the key rows of `keys` its list names, each key also its value, with its sink
    /// of `sinks` taking a share; the outputs are turned back and, when `round`, rounded to e4m3.
    /// `queries` may be left turned.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When heads are wider than [`MOST_DIMS`] or not whole blocks of 32, the buffers do not fit
    /// `heads` and a list a token.
    pub fn attend(
        &self,
        queries: &mut Slice<f32>,
        keys: &KeyRows,
        sinks: &Slice<f32>,
        rotations: &Slice<f32>,
        heads: Heads,
        round: bool,
    ) -> Result<Buffer<f32>, GpuError> {
        if self.in_tiles(heads) {
            let to = HeadsTo::Groups {
                count: 1,
                halves: false,
            };
            return self
                .attend_to(queries, keys, sinks, rotations, heads, round, to)
                .map(HeadRows::into_whole);
        }
        self.rope_rows(queries, rotations, heads.dim, heads.rope, Turn::Forward)?;
        let split = Split::of(keys.stride, heads.count, heads.dim);
        self.attend_split(queries, keys, sinks, rotations, heads, round, split)
    }

    /// [`Kernels::attend`] with the outputs as `to` names them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Kernels::attend`] does, and when the heads do not split into the groups or rows of
    /// `to`.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments and where the heads go"
    )]
    pub(crate) fn attend_to(
        &self,
        queries: &mut Slice<f32>,
        keys: &KeyRows,
        sinks: &Slice<f32>,
        rotations: &Slice<f32>,
        heads: Heads,
        round: bool,
        to: HeadsTo,
    ) -> Result<HeadRows, GpuError> {
        let all = heads.count * heads.dim;
        let groups = match to {
            HeadsTo::Groups { count, .. } => count,
            HeadsTo::Int8 { width } => all / width,
        };
        assert!(
            groups > 0 && heads.count.is_multiple_of(groups),
            "whole groups of heads"
        );
        if self.in_tiles(heads) && groups <= MOST_GROUPS {
            let tokens = TokenCount::of(queries.len() / all);
            let split = match Launches::of(tokens, heads, keys.stride, self.at_once()) {
                Launches::Two => {
                    return self.attend_apart(queries, keys, sinks, rotations, heads, round, to);
                }
                Launches::Parts => Some(PART_KEYS),
                Launches::One => None,
            };
            return self.attend_in_tiles(queries, keys, sinks, rotations, heads, round, to, split);
        }
        if matches!(to, HeadsTo::Int8 { .. }) {
            self.rope_rows(queries, rotations, heads.dim, heads.rope, Turn::Forward)?;
            let split = Split::of(keys.stride, heads.count, heads.dim);
            return self.attend_in_parts(queries, keys, sinks, rotations, heads, round, to, split);
        }
        let out = self.attend(queries, keys, sinks, rotations, heads, round)?;
        let (tokens, width) = (out.len() / all, all / groups);
        let parts = (0..groups)
            .map(|g| {
                // SAFETY: the copy writes every column of the part.
                let mut part = unsafe { self.gpu.unwritten(tokens * width) }?;
                let from = Columns {
                    width: all,
                    offset: g * width,
                };
                let whole = Columns { width, offset: 0 };
                self.copy_columns(&out, from, &mut part, whole, width)?;
                Ok(Written::Floats(part))
            })
            .collect::<Result<_, GpuError>>()?;
        Ok(HeadRows::Groups(parts))
    }

    /// Whether `attend_tiles` takes heads of `heads`.
    pub(crate) fn in_tiles(&self, heads: Heads) -> bool {
        matches!(self.attend_wide, AttendWide::Tiles { .. })
            && tiled(heads.count, heads.dim, heads.rope)
    }

    /// The blocks of the tensor cores' attention that the GPU runs at once.
    fn at_once(&self) -> AtOnce {
        AtOnce {
            tiles: self.gpu.multiprocessors() as usize,
            sums: self.gpu.blocks_sharing(SUMS_SHARED),
        }
    }

    /// [`Kernels::attend_to`] on the tensor cores in f16, a block a token's 32 heads, over an
    /// f16 copy of the ring's and the chunk's rows and the compressed rows, in the order
    /// the lists number them; with `split`, a block a part of `split` keys of a token's, the parts
    /// then merged.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments, where the heads go and the split"
    )]
    pub(crate) fn attend_in_tiles(
        &self,
        queries: &Slice<f32>,
        keys: &KeyRows,
        sinks: &Slice<f32>,
        rotations: &Slice<f32>,
        heads: Heads,
        round: bool,
        to: HeadsTo,
        split: Option<usize>,
    ) -> Result<HeadRows, GpuError> {
        let tokens = attended_tokens(queries, keys, sinks, rotations, heads);
        if tokens == 0 {
            // SAFETY: no token has values.
            return unsafe { self.head_room(tokens, heads, to) };
        }
        // A merge writes int8 rows itself, and heads without one are rounded after they are done.
        let first_to = match to {
            HeadsTo::Int8 { .. } if split.is_none() => HeadsTo::Groups {
                count: 1,
                halves: false,
            },
            _ => to,
        };
        // SAFETY: attend_tiles below writes each value, a block each of a token's 32 heads, or
        // attend_merge does.
        let mut out = unsafe { self.head_room(tokens, heads, first_to) }?;
        let own = keys.slots + tokens;
        let rows = keys.halves.expect("f16 rows for tiles");
        assert_eq!(
            rows.len(),
            own * heads.dim,
            "the ring's and the chunk's rows"
        );
        let part = split.unwrap_or(keys.stride).max(1);
        let most_parts = keys.stride.div_ceil(part).max(1);
        let mut parts = split
            // SAFETY: attend_tiles writes the slots of every part that holds keys, the parts
            // attend_merge reads.
            .map(|_| unsafe {
                self.gpu
                    .unwritten::<f32>(tokens * heads.count * most_parts * (heads.dim + 2))
            })
            .transpose()?;
        let [own, stride, rope, head_count] = [own, keys.stride, heads.rope, heads.count].map(int);
        let [part_keys, most] = [part, most_parts].map(int);
        let round = i32::from(round);
        let (attend, block_heads, shared) = self.tiles(tokens * heads.count * most_parts);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens * heads.count / block_heads).expect("blocks fit in u32"),
                u32::try_from(most_parts).expect("parts fit in u32"),
                1,
            ),
            block_dim: (
                u32::try_from(block_heads * 8).expect("threads fit in u32"),
                1,
                1,
            ),
            shared_mem_bytes: shared,
        };
        let queue = out.queue();
        let (groups, written) = match &mut out {
            HeadRows::Groups(groups) => HeadGroups::of(groups, heads, 0, &queue),
            HeadRows::Int8 { .. } => (HeadGroups::at([], heads.count, false), Vec::new()),
        };
        let null = 0_u64;
        let mut launch = self.gpu.launcher(attend);
        launch.arg(&groups).arg(queries).arg(rows);
        match keys.compressed {
            Some(compressed) => launch.arg(compressed),
            None => launch.arg(&null),
        };
        launch.arg(&own);
        launch.arg(keys.lists).arg(keys.counts).arg(&stride);
        launch.arg(sinks).arg(rotations).arg(&rope).arg(&head_count);
        launch.arg(&heads.scale).arg(&round);
        match &mut parts {
            Some(parts) => launch.arg(parts),
            None => launch.arg(&null),
        };
        launch.arg(&part_keys).arg(&most);
        self.gpu.timed(c"attend_tiles", 0, || {
            // SAFETY: a block reads its token's query, list and rotation, the rows its list
            // names, numbered across `rows`' `own` and the compressed rows, and its heads' sinks;
            // it writes its token's rows of its heads' groups in `out`, whose addresses `groups`
            // holds, or with a split its part's slots of its heads in `parts`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(written);
        if let Some(parts) = &parts {
            let merge = Merge {
                parts,
                counts: keys.counts.slice(..),
                part,
                most_parts,
                rotations: rotations.slice(..),
            };
            self.merge((&mut out, 0), &merge, sinks, heads, round != 0, tokens)?;
        }
        match (to, out) {
            (HeadsTo::Int8 { width }, out @ HeadRows::Groups(_)) => Ok(HeadRows::Int8 {
                rows: self.gpu.rounded_to_int8(&out.into_whole(), width)?,
                width,
            }),
            (_, out) => Ok(out),
        }
    }

    /// The `attend_tiles` for `heads` heads of tokens' parts, the heads a block of it takes and its
    /// shared memory.
    fn tiles(&self, heads: usize) -> (&Function, usize, u32) {
        let AttendWide::Tiles {
            all, few, shared, ..
        } = &self.attend_wide
        else {
            panic!("heads the GPU takes in tiles");
        };
        // Blocks of fewer heads are done sooner while each has a multiprocessor of its own.
        if heads / FEW_TILE_HEADS <= self.gpu.multiprocessors() as usize {
            (few, FEW_TILE_HEADS, *shared)
        } else {
            (all, TILE_HEADS, *shared)
        }
    }

    /// [`Kernels::attend_in_tiles`] without a split, bit for bit, in two launches: the scores, a
    /// block [`SCORED_KEYS`] keys, then the sums, a block [`SUMMED_DIMS`] dims.
    // TODO: time two launches for `attend_groups` and `attend_lists` of the other families too.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments and where the heads go"
    )]
    pub(crate) fn attend_apart(
        &self,
        queries: &Slice<f32>,
        keys: &KeyRows,
        sinks: &Slice<f32>,
        rotations: &Slice<f32>,
        heads: Heads,
        round: bool,
        to: HeadsTo,
    ) -> Result<HeadRows, GpuError> {
        let AttendWide::Tiles {
            shared,
            scores: score,
            sums: sum,
            ..
        } = &self.attend_wide
        else {
            panic!("heads the GPU takes in tiles");
        };
        let tokens = attended_tokens(queries, keys, sinks, rotations, heads);
        assert!(keys.stride <= APART_KEYS, "lists of {APART_KEYS} keys");
        // SAFETY: attend_sums below writes every head of every token.
        let mut out = unsafe { self.head_room(tokens, heads, to) }?;
        if tokens == 0 {
            return Ok(out);
        }
        let own = keys.slots + tokens;
        let halves = keys.halves.expect("f16 rows for tiles");
        assert_eq!(
            halves.len(),
            own * heads.dim,
            "the ring's and the chunk's rows"
        );
        // SAFETY: attend_scores writes the scores of every tile that holds keys, those attend_sums
        // counts.
        let mut scores = unsafe { self.gpu.unwritten::<f32>(tokens * heads.count * APART_KEYS) }?;
        let [own, stride, rope, count, part] =
            [own, keys.stride, heads.rope, heads.count, SCORED_KEYS].map(int);
        let (null, round) = (0_u64, i32::from(round));
        let grid = |block_heads, slices, threads, shared| LaunchConfig {
            grid_dim: (
                u32::try_from(tokens * heads.count / block_heads).expect("blocks fit in u32"),
                u32::try_from(slices).expect("blocks fit in u32"),
                1,
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: shared,
        };
        let parts = keys.stride.div_ceil(SCORED_KEYS).max(1);
        let mut launch = self.gpu.launcher(score);
        launch.arg(&mut scores).arg(queries).arg(halves);
        match keys.compressed {
            Some(compressed) => launch.arg(compressed),
            None => launch.arg(&null),
        };
        launch.arg(&own);
        launch.arg(keys.lists).arg(keys.counts).arg(&stride);
        launch.arg(rotations).arg(&rope).arg(&count);
        launch.arg(&heads.scale).arg(&part);
        self.gpu.timed(c"attend_scores", 0, || {
            // SAFETY: a block reads its token's query, list and rotation and the rows its part of
            // the list names, numbered across `halves`' `own` and the compressed rows; it writes
            // its part's scores of its heads.
            unsafe { launch.launch(grid(TILE_HEADS, parts, THREADS, *shared)) }?;
            Ok(())
        })?;
        let queue = scores.queue();
        let HeadsAt {
            groups,
            written,
            mut rows,
            width,
        } = out.at(heads, 0..tokens, &queue);
        let slices = heads.dim / SUMMED_DIMS;
        let mut launch = self.gpu.launcher(sum);
        launch.arg(&groups);
        match &mut rows {
            Some(rows) => launch.arg(rows),
            None => launch.arg(&null),
        };
        launch.arg(&width).arg(&scores).arg(halves);
        match keys.compressed {
            Some(compressed) => launch.arg(compressed),
            None => launch.arg(&null),
        };
        launch.arg(&own);
        launch.arg(keys.lists).arg(keys.counts).arg(&stride);
        launch.arg(sinks).arg(rotations).arg(&rope);
        launch.arg(&count).arg(&round);
        self.gpu.timed(c"attend_sums", 0, || {
            // SAFETY: a block reads its token's scores, list and rotation, its heads' sinks and its
            // dims of the rows the list names, as above; it writes those dims of its heads into the
            // groups' rows, whose addresses `groups` holds, or into its token's int8 `rows`.
            unsafe { launch.launch(grid(FEW_TILE_HEADS, slices, THREADS / 2, SUMS_SHARED)) }?;
            Ok(())
        })?;
        drop((written, rows));
        Ok(out)
    }

    /// Room for `tokens` tokens' `heads` as `to` names them.
    ///
    /// # Safety
    ///
    /// The heads are written before they are read.
    unsafe fn head_room(
        &self,
        tokens: usize,
        heads: Heads,
        to: HeadsTo,
    ) -> Result<HeadRows, GpuError> {
        let len = tokens * heads.count * heads.dim;
        match to {
            HeadsTo::Groups { count, halves } => (0..count)
                // SAFETY: the caller writes the heads before reading them.
                .map(|_| unsafe { Written::unwritten(self.gpu, len / count, halves) })
                .collect::<Result<_, _>>()
                .map(HeadRows::Groups),
            HeadsTo::Int8 { width } => {
                // SAFETY: as above.
                let rows = unsafe { self.gpu.unwritten(len / width * int8_row_bytes(width)) }?;
                Ok(HeadRows::Int8 { rows, width })
            }
        }
    }

    /// The rows of the `ring`'s `slots` slots in f16 and after them room for those of a chunk of
    /// `tokens`, where attention with `heads` reads them so.
    ///
    /// # Safety
    ///
    /// The chunk's rows are written before they are read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) unsafe fn ring_halves(
        &self,
        ring: &Slice<f32>,
        slots: usize,
        tokens: usize,
        heads: Heads,
    ) -> Result<Option<Buffer<u16>>, GpuError> {
        if !self.in_tiles(heads) {
            return Ok(None);
        }
        let ring = ring.slice(..slots * heads.dim);
        // SAFETY: the halves below write the ring's rows and the caller the chunk's.
        let mut rows = unsafe { (self.gpu).unwritten::<u16>(ring.len() + tokens * heads.dim) }?;
        self.halves(&ring, &mut rows.slice_mut(..ring.len()))?;
        Ok(Some(rows))
    }

    /// The rows of the `ring`'s `slots` slots and after them the `chunk`'s in f16, where attention
    /// with `heads` reads them so.
    #[cfg(test)]
    pub(crate) fn own_halves(
        &self,
        ring: &Slice<f32>,
        slots: usize,
        chunk: &Slice<f32>,
        heads: Heads,
    ) -> Option<Buffer<u16>> {
        let tokens = chunk.len() / heads.dim;
        // SAFETY: the halves below write the chunk's rows.
        let mut rows = unsafe { self.ring_halves(ring, slots, tokens, heads) }.unwrap()?;
        let at = rows.len() - chunk.len();
        self.halves(&chunk.slice(..), &mut rows.slice_mut(at..))
            .unwrap();
        Some(rows)
    }

    /// Each float of `from` as an f16 into `to`, rounded to the nearest.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `to` does not hold a value a float.
    pub(crate) fn halves(&self, from: &View<f32>, to: &mut ViewMut<u16>) -> Result<(), GpuError> {
        let n = from.len();
        assert_eq!(to.len(), n, "a value a float");
        let count = n as u64;
        let mut launch = self.gpu.launcher(&self.functions.halves);
        launch.arg(to).arg(from).arg(&count);
        self.gpu.timed(c"halves", 0, || {
            // SAFETY: a thread reads a float of `from` and writes its f16 within `to`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Folds each head's parts in `merge`, in order, into a softmax its sink of `sinks` starts,
    /// into its row of the heads from a token on, turned back by the token's rotation and, when
    /// `round`, rounded to e4m3: a warp a head's 32 dims.
    fn merge(
        &self,
        (out, first): (&mut HeadRows, usize),
        merge: &Merge,
        sinks: &Slice<f32>,
        heads: Heads,
        round: bool,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let [part, most, head_count, head_dim, rope] = [
            merge.part,
            merge.most_parts,
            heads.count,
            heads.dim,
            heads.rope,
        ]
        .map(int);
        let round = i32::from(round);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens).expect("tokens fit in u32"),
                u32::try_from(heads.count.div_ceil(8)).expect("heads fit in u32"),
                u32::try_from(heads.dim / 32).expect("dims fit in u32"),
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let queue = merge.parts.queue();
        let null = 0_u64;
        let HeadsAt {
            groups,
            written,
            mut rows,
            width,
        } = out.at(heads, first..first + tokens, &queue);
        let mut launch = self.gpu.launcher(&self.functions.attend_merge);
        launch.arg(&groups).arg(merge.parts).arg(&merge.counts);
        launch
            .arg(&part)
            .arg(&most)
            .arg(sinks)
            .arg(&merge.rotations);
        launch
            .arg(&head_count)
            .arg(&head_dim)
            .arg(&rope)
            .arg(&round);
        match &mut rows {
            Some(rows) => launch.arg(rows),
            None => launch.arg(&null),
        };
        launch.arg(&width);
        self.gpu.timed(c"attend_merge", 0, || {
            // SAFETY: a block reads the parts its token's count gives for its heads, each written
            // before, and writes its token's rows of its heads, whose addresses `groups` holds,
            // or its token's int8 rows of them in `rows`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(written);
        Ok(())
    }

    /// [`Kernels::attend`] of `queries` already turned, with its work split as `split` gives: a
    /// block a part of a token's keys for eight heads, then a block a token's eight heads merging
    /// their parts in order.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments and the split"
    )]
    pub(crate) fn attend_split(
        &self,
        queries: &Slice<f32>,
        keys: &KeyRows,
        sinks: &Slice<f32>,
        rotations: &Slice<f32>,
        heads: Heads,
        round: bool,
        split: Split,
    ) -> Result<Buffer<f32>, GpuError> {
        let to = HeadsTo::Groups {
            count: 1,
            halves: false,
        };
        self.attend_in_parts(queries, keys, sinks, rotations, heads, round, to, split)
            .map(HeadRows::into_whole)
    }

    /// [`Kernels::attend_split`] with the outputs as `to` names them.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments, where the heads go and the split"
    )]
    fn attend_in_parts(
        &self,
        queries: &Slice<f32>,
        keys: &KeyRows,
        sinks: &Slice<f32>,
        rotations: &Slice<f32>,
        heads: Heads,
        round: bool,
        to: HeadsTo,
        split: Split,
    ) -> Result<HeadRows, GpuError> {
        let width = heads.count * heads.dim;
        let tokens = attended_tokens(queries, keys, sinks, rotations, heads);
        // SAFETY: the merges below write every head of every token.
        let mut out = unsafe { self.head_room(tokens, heads, to) }?;
        if tokens == 0 {
            return Ok(out);
        }
        let most_parts = keys.stride.div_ceil(split.keys).max(1);
        let launched = split.tokens.min(tokens);
        let left = launched * heads.count * most_parts;
        // SAFETY: a merge reads the parts its token's count reaches, which the launch before wrote.
        let mut parts = unsafe { self.gpu.unwritten(left * (heads.dim + 2)) }?;
        let [
            slots,
            chunk_tokens,
            stride,
            part,
            most,
            head_count,
            head_dim,
        ] = [
            keys.slots,
            tokens,
            keys.stride,
            split.keys,
            most_parts,
            heads.count,
            heads.dim,
        ]
        .map(int);
        let null = 0_u64;
        let head_blocks = u32::try_from(heads.count.div_ceil(8)).expect("heads fit in u32");
        for first in (0..tokens).step_by(launched) {
            let here = launched.min(tokens - first);
            let queries = queries.slice(first * width..(first + here) * width);
            let lists = keys
                .lists
                .slice(first * keys.stride..(first + here) * keys.stride);
            let counts = keys.counts.slice(first..first + here);
            let rotations = rotations.slice(first * heads.rope..(first + here) * heads.rope);
            let blocks = u32::try_from(here).expect("tokens fit in u32");
            let grid = |z: usize| LaunchConfig {
                grid_dim: (
                    blocks,
                    head_blocks,
                    u32::try_from(z).expect("parts fit in u32"),
                ),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.gpu.launcher(&self.functions.attend_part);
            launch.arg(&mut parts).arg(&queries);
            launch.arg(keys.ring).arg(keys.chunk);
            match keys.compressed {
                Some(compressed) => launch.arg(compressed),
                None => launch.arg(&null),
            };
            launch.arg(&slots).arg(&chunk_tokens);
            launch
                .arg(&lists)
                .arg(&counts)
                .arg(&stride)
                .arg(&part)
                .arg(&most);
            launch.arg(&head_count).arg(&head_dim).arg(&heads.scale);
            self.gpu.timed(c"attend_part", 0, || {
                // SAFETY: a block reads its token's query and list, and the key rows of its part,
                // which the caller numbers within the ring, the chunk and the compressed rows; it
                // writes its part's slot of each of its heads in `parts`.
                unsafe { launch.launch(grid(most_parts)) }?;
                Ok(())
            })?;
            let merge = Merge {
                parts: &parts,
                counts,
                part: split.keys,
                most_parts,
                rotations,
            };
            self.merge((&mut out, first), &merge, sinks, heads, round, here)?;
        }
        Ok(out)
    }

    /// Averages each token's [`COPIES`] copies in `streams`, as [`averaged`] does, into its row of
    /// `out`, at the columns `at`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `streams` is not whole tokens, or `out` not a row for each.
    pub(crate) fn average_streams(
        &self,
        streams: &View<f32>,
        dim: usize,
        out: &mut Slice<f32>,
        at: Columns,
    ) -> Result<(), GpuError> {
        let tokens = streams.len() / (COPIES * dim);
        assert_eq!(streams.len(), tokens * COPIES * dim, "whole tokens");
        assert_eq!(out.len(), tokens * at.width, "a row a token");
        assert!(at.offset + dim <= at.width, "columns within a row");
        let sizes = [tokens, COPIES, dim, at.width].map(int);
        let mut out = out.slice_mut(at.offset..);
        let mut launch = self.gpu.launcher(&self.functions.average_streams);
        launch.arg(streams).arg(&mut out);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"average_streams", 0, || {
            // SAFETY: a thread reads a column of its token's streams and writes it to the token's
            // row, which lies within `out`.
            unsafe { launch.launch(spread(tokens * dim)) }?;
            Ok(())
        })
    }

    /// Writes the keys in `chunk` of the tokens from `start`, the last `slots` of them, into their
    /// slots of `ring`, which holds so many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `chunk` is not whole keys as wide as the ring's.
    pub fn store_window(
        &self,
        ring: &mut Slice<f32>,
        chunk: &View<f32>,
        start: Position,
        slots: usize,
    ) -> Result<(), GpuError> {
        let head_dim = ring.len() / slots;
        let tokens = chunk.len() / head_dim;
        assert_eq!(chunk.len(), tokens * head_dim, "whole keys");
        let config = spread(tokens.min(slots) * head_dim);
        let start = i32::try_from(start.0).expect("positions fit in i32");
        let sizes = [tokens, slots, head_dim].map(int);
        let mut launch = self.gpu.launcher(&self.functions.store_window);
        launch.arg(ring).arg(chunk).arg(&start);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"store_window", 0, || {
            // SAFETY: a thread copies a float of one of the chunk's last keys to its ring slot.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}

/// The average of the `copies` copies, `dim` values each, of each token in `streams`.
// TODO: add the four copies in one go: 5.6 us for 8.1 at one token and 38 for 69 at eight, to the same bits.
pub(crate) fn averaged(streams: &[f32], copies: usize, dim: usize) -> Vec<f32> {
    let mut rows = vec![0.0; streams.len() / copies];
    let count = f32::from(u8::try_from(copies).expect("copies are few"));
    let tokens = streams.chunks_exact(copies * dim);
    for (token, row) in tokens.zip(rows.chunks_exact_mut(dim)) {
        for copy in token.chunks_exact(dim) {
            (row.iter_mut().zip(copy)).for_each(|(row, value)| *row += value);
        }
        for value in row {
            *value /= count;
        }
    }
    rows
}

/// What `attend_merge` folds: the parts of `part` keys a token's head, `most_parts` slots each,
/// the tokens' counts of keys and their rotations.
struct Merge<'m> {
    parts: &'m Slice<f32>,
    counts: View<'m, i32>,
    part: usize,
    most_parts: usize,
    rotations: View<'m, f32>,
}

/// How many tokens' queries `queries` holds, once the buffers [`Kernels::attend`] takes are
/// checked to fit `heads` and each other.
fn attended_tokens(
    queries: &Slice<f32>,
    keys: &KeyRows,
    sinks: &Slice<f32>,
    rotations: &Slice<f32>,
    heads: Heads,
) -> usize {
    let width = heads.count * heads.dim;
    let tokens = queries.len() / width;
    assert_eq!(queries.len(), tokens * width, "whole tokens");
    assert!(
        heads.dim <= MOST_DIMS && heads.dim.is_multiple_of(32),
        "heads of whole warps"
    );
    assert_eq!(sinks.len(), heads.count, "a sink a head");
    assert_eq!(rotations.len(), tokens * heads.rope, "a rotation a token");
    assert_eq!(keys.chunk.len(), tokens * heads.dim, "a key a token");
    assert_eq!(
        keys.ring.len(),
        keys.slots * heads.dim,
        "a ring of its slots"
    );
    assert!(keys.lists.len() == tokens * keys.stride && keys.counts.len() == tokens);
    tokens
}
