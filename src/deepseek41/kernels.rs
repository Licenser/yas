//! DeepSeek-V4.1's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;

use crate::gpu::{Gpu, GpuError};
use crate::tokens::Position;
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, LaunchConfig, PushKernelArg};

/// The kernels of `kernels/deepseek.cu`, compiled by the build script.
const DEEPSEEK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/deepseek.fatbin"));

/// The copies of a token's residual stream the kernels are written for.
pub const COPIES: usize = 4;

/// The coefficients of a token's hyper-connection: pre, post, then comb by source and target.
pub const COEFFICIENTS: usize = (2 + COPIES) * COPIES;

/// Threads of a block of the kernels that walk a token's floats.
pub(crate) const THREADS: u32 = 256;

/// The widest head [`Kernels::attend`] takes.
pub const MOST_DIMS: usize = 512;

/// Key rows a block of [`Kernels::attend`] takes of a token's: a token's result depends on these
/// alone, never on how many tokens a chunk holds.
pub(crate) const PART_KEYS: usize = 64;

/// Most bytes of the parts one launch of [`Kernels::attend`] leaves before merging them.
pub(crate) const PARTS_BYTES: usize = 64 << 20;

/// How [`Kernels::attend_split`] splits its work: each token's keys into parts of `keys` rows,
/// and the tokens into launches of at most `tokens`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Split {
    pub keys: usize,
    pub tokens: usize,
}

/// DeepSeek-V4.1's kernels on `gpu`.
#[derive(Debug)]
pub struct Kernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) hyper_coefficients: CudaFunction,
    pub(crate) hyper_post_collapse: CudaFunction,
    pub(crate) engram_gate: CudaFunction,
    norm_rows: CudaFunction,
    rope_rows: CudaFunction,
    fp8_rows: CudaFunction,
    copy_columns: CudaFunction,
    attend_part: CudaFunction,
    attend_merge: CudaFunction,
    store_window: CudaFunction,
    gather_rows: CudaFunction,
    scatter_add_rows: CudaFunction,
    add_picks: CudaFunction,
    route: CudaFunction,
    activate: CudaFunction,
    add: CudaFunction,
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

/// The key rows a chunk's tokens attend to, numbered across the ring, then the chunk's own rows,
/// then the compressed rows; and the list of them each token reads.
#[derive(Clone, Copy, Debug)]
pub struct KeyRows<'k> {
    /// `window` slots of the keys of earlier tokens.
    pub ring: &'k CudaSlice<f32>,
    pub window: usize,
    /// The keys of the chunk's own tokens.
    pub chunk: &'k CudaSlice<f32>,
    pub compressed: Option<&'k CudaSlice<f32>>,
    /// Per token, `stride` row numbers, of which it reads the first `counts[token]`.
    pub lists: &'k CudaSlice<u32>,
    pub counts: &'k CudaSlice<i32>,
    pub stride: usize,
}

/// `n` as the kernels take sizes.
fn int(n: usize) -> i32 {
    i32::try_from(n).expect("sizes fit in i32")
}

/// Blocks of [`THREADS`] threads, enough for `threads` of them.
fn spread(threads: usize) -> LaunchConfig {
    let blocks = threads.div_ceil(THREADS as usize);
    LaunchConfig {
        grid_dim: (u32::try_from(blocks).expect("blocks fit in u32"), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl<'g> Kernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let module = gpu.module(DEEPSEEK)?;
        let load = |name: &str| module.load_function(name);
        Ok(Self {
            gpu,
            hyper_coefficients: load("hyper_coefficients")?,
            hyper_post_collapse: load("hyper_post_collapse")?,
            engram_gate: load("engram_gate")?,
            norm_rows: load("norm_rows")?,
            rope_rows: load("rope_rows")?,
            fp8_rows: load("fp8_rows")?,
            copy_columns: load("copy_columns")?,
            attend_part: load("attend_part")?,
            attend_merge: load("attend_merge")?,
            store_window: load("store_window")?,
            gather_rows: load("gather_rows")?,
            scatter_add_rows: load("scatter_add_rows")?,
            add_picks: load("add_picks")?,
            route: load("route")?,
            activate: load("activate")?,
            add: load("add")?,
        })
    }

    /// Scales each row of `x`, as wide as `weight`, to a root mean square of one, then by
    /// `weight`, in place, as `ops::rms_norm` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows.
    pub fn norm_rows(
        &self,
        x: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<(), GpuError> {
        let n = weight.len();
        let rows = x.len() / n;
        assert_eq!(x.len(), rows * n, "whole rows");
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).expect("rows fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let n = int(n);
        let mut launch = self.gpu.launcher(&self.norm_rows);
        launch.arg(x).arg(weight).arg(&n).arg(&eps);
        self.gpu.timed(c"norm_rows", 0, || {
            // SAFETY: a block reads and writes its row of `x` and reads `weight`, all `n` long.
            unsafe { launch.launch(config) }?;
            Ok(())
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
        x: &mut CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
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
        let mut launch = self.gpu.launcher(&self.rope_rows);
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

    /// Rounds each block of 32 floats of `x` to e4m3, as `rounding::fp8` does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole blocks.
    pub fn fp8_rows(&self, x: &mut CudaSlice<f32>) -> Result<(), GpuError> {
        let n = x.len();
        assert!(n.is_multiple_of(32), "blocks of 32");
        let mut launch = self.gpu.launcher(&self.fp8_rows);
        launch.arg(x).arg(&n);
        self.gpu.timed(c"fp8_rows", 0, || {
            // SAFETY: a warp rounds one block of 32 floats of `x`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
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
        from: &CudaSlice<f32>,
        from_at: Columns,
        to: &mut CudaSlice<f32>,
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
        let mut launch = self.gpu.launcher(&self.copy_columns);
        launch.arg(from).arg(&from_width).arg(&from_offset);
        launch.arg(to).arg(&to_width).arg(&to_offset);
        launch.arg(&width).arg(&rows);
        self.gpu.timed(c"copy_columns", 0, || {
            // SAFETY: a thread copies a float within the rows of both buffers.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Each head of each token's query in `queries` attends over the key rows of `keys` its list
    /// names, each key also its value, with its sink of `sinks` taking a share; the outputs are
    /// turned back by the tokens' `rotations` and, when `round`, rounded to e4m3.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When heads are wider than [`MOST_DIMS`] or not whole blocks of 32, or the buffers do not
    /// fit `heads` and a list a token.
    pub fn attend(
        &self,
        queries: &CudaSlice<f32>,
        keys: &KeyRows,
        sinks: &CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        heads: Heads,
        round: bool,
    ) -> Result<CudaSlice<f32>, GpuError> {
        let most_parts = keys.stride.div_ceil(PART_KEYS).max(1);
        let per_token = heads.count * most_parts * (heads.dim + 2) * size_of::<f32>();
        let split = Split {
            keys: PART_KEYS,
            tokens: (PARTS_BYTES / per_token).max(1),
        };
        self.attend_split(queries, keys, sinks, rotations, heads, round, split)
    }

    /// [`Kernels::attend`] with its work split as `split` gives: a block a part of a token's keys
    /// for eight heads, then a block a token's eight heads merging their parts in order.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments and the split"
    )]
    pub(crate) fn attend_split(
        &self,
        queries: &CudaSlice<f32>,
        keys: &KeyRows,
        sinks: &CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        heads: Heads,
        round: bool,
        split: Split,
    ) -> Result<CudaSlice<f32>, GpuError> {
        let width = heads.count * heads.dim;
        let tokens = attended_tokens(queries, keys, sinks, rotations, heads);
        let mut out = self.gpu.zeros(tokens * width)?;
        if tokens == 0 {
            return Ok(out);
        }
        let most_parts = keys.stride.div_ceil(split.keys).max(1);
        let launched = split.tokens.min(tokens);
        let mut parts = self
            .gpu
            .zeros(launched * heads.count * most_parts * (heads.dim + 2))?;
        let [
            window,
            chunk_tokens,
            stride,
            part,
            most,
            head_count,
            head_dim,
            rope,
        ] = [
            keys.window,
            tokens,
            keys.stride,
            split.keys,
            most_parts,
            heads.count,
            heads.dim,
            heads.rope,
        ]
        .map(int);
        let round = i32::from(round);
        let compressed = keys.compressed.unwrap_or(keys.chunk);
        let head_blocks = u32::try_from(heads.count.div_ceil(8)).expect("heads fit in u32");
        for first in (0..tokens).step_by(launched) {
            let here = launched.min(tokens - first);
            let queries = queries.slice(first * width..(first + here) * width);
            let lists = keys
                .lists
                .slice(first * keys.stride..(first + here) * keys.stride);
            let counts = keys.counts.slice(first..first + here);
            let rotations = rotations.slice(first * heads.rope..(first + here) * heads.rope);
            let mut out = out.slice_mut(first * width..(first + here) * width);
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
            let mut launch = self.gpu.launcher(&self.attend_part);
            launch.arg(&mut parts).arg(&queries);
            launch.arg(keys.ring).arg(keys.chunk).arg(compressed);
            launch.arg(&window).arg(&chunk_tokens);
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
            let mut launch = self.gpu.launcher(&self.attend_merge);
            launch
                .arg(&mut out)
                .arg(&parts)
                .arg(&counts)
                .arg(&part)
                .arg(&most);
            launch.arg(sinks).arg(&rotations);
            launch
                .arg(&head_count)
                .arg(&head_dim)
                .arg(&rope)
                .arg(&round);
            self.gpu.timed(c"attend_merge", 0, || {
                // SAFETY: a block reads the parts its token's count gives for its heads, each
                // written above, and writes its token's heads of `out`.
                unsafe { launch.launch(grid(1)) }?;
                Ok(())
            })?;
        }
        Ok(out)
    }

    /// Writes the keys in `chunk` of the tokens from `start`, the last `window` of them, into their
    /// slots of `ring`.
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
        ring: &mut CudaSlice<f32>,
        chunk: &CudaSlice<f32>,
        start: Position,
        window: usize,
    ) -> Result<(), GpuError> {
        let head_dim = ring.len() / window;
        let tokens = chunk.len() / head_dim;
        assert_eq!(chunk.len(), tokens * head_dim, "whole keys");
        let config = spread(tokens.min(window) * head_dim);
        let start = i32::try_from(start.0).expect("positions fit in i32");
        let sizes = [tokens, window, head_dim].map(int);
        let mut launch = self.gpu.launcher(&self.store_window);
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

    /// The rows of `from`, `width` floats each, that `rows` names, in its order.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not whole rows.
    pub fn gather_rows(
        &self,
        from: &CudaSlice<f32>,
        rows: &CudaView<u32>,
        width: usize,
    ) -> Result<CudaSlice<f32>, GpuError> {
        assert!(from.len().is_multiple_of(width), "whole rows");
        let mut to = self.gpu.zeros(rows.len() * width)?;
        if rows.is_empty() {
            return Ok(to);
        }
        let config = spread(to.len());
        let [count, width] = [rows.len(), width].map(int);
        let mut launch = self.gpu.launcher(&self.gather_rows);
        launch
            .arg(from)
            .arg(rows)
            .arg(&mut to)
            .arg(&count)
            .arg(&width);
        self.gpu.timed(c"gather_rows", 0, || {
            // SAFETY: a thread copies a float of a listed row, each a row of `from`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(to)
    }

    /// Adds each row of `from` to the row of `to` that `rows` names in its place; no two name the
    /// same row.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not a row per name, or `to` not whole rows as wide.
    pub fn scatter_add_rows(
        &self,
        from: &CudaSlice<f32>,
        rows: &CudaView<u32>,
        to: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        if rows.is_empty() {
            assert!(from.is_empty(), "a row per name");
            return Ok(());
        }
        let width = from.len() / rows.len();
        assert_eq!(from.len(), rows.len() * width, "a row per name");
        assert!(to.len().is_multiple_of(width), "whole rows");
        let config = spread(from.len());
        let [count, width] = [rows.len(), width].map(int);
        let mut launch = self.gpu.launcher(&self.scatter_add_rows);
        launch.arg(from).arg(rows).arg(to).arg(&count).arg(&width);
        self.gpu.timed(c"scatter_add_rows", 0, || {
            // SAFETY: a thread adds a float to a named row of `to`, which no other thread writes.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Each token's `used` experts of the router's `logits`, highest biased score first, and their
    /// weights: a row of ids and a row of weights a token.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the tokens need more blocks than a launch takes.
    pub fn route(
        &self,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        used: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(CudaSlice<u32>, CudaSlice<f32>), GpuError> {
        let experts = bias.len();
        let tokens = logits.len() / experts;
        let mut ids = self.gpu.upload(&vec![0_u32; tokens * used])?;
        let mut weights = self.gpu.zeros(tokens * used)?;
        let warps = THREADS as usize / 32;
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens.div_ceil(warps)).expect("blocks fit in u32"),
                1,
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let [experts, used, normalize, tokens] =
            [experts, used, usize::from(normalize), tokens].map(int);
        let mut launch = self.gpu.launcher(&self.route);
        launch
            .arg(logits)
            .arg(bias)
            .arg(&mut ids)
            .arg(&mut weights)
            .arg(&experts)
            .arg(&used)
            .arg(&normalize)
            .arg(&scale)
            .arg(&tokens);
        self.gpu.timed(c"route", 0, || {
            // SAFETY: a warp reads its token's logits and writes its token's ids and weights.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok((ids, weights))
    }

    /// Adds to each token's row of `to` the rows of `from` its `per_token` entries of `picks`
    /// name, in order; an entry past the rows of `from` ends a token's.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn add_picks(
        &self,
        from: &CudaSlice<f32>,
        picks: &CudaSlice<u32>,
        to: &mut CudaSlice<f32>,
        per_token: usize,
    ) -> Result<(), GpuError> {
        let tokens = picks.len() / per_token;
        let width = to.len() / tokens;
        let count = from.len() / width;
        let config = spread(to.len());
        let [per_token, count, width, tokens] = [per_token, count, width, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.add_picks);
        launch
            .arg(from)
            .arg(picks)
            .arg(to)
            .arg(&per_token)
            .arg(&count)
            .arg(&width)
            .arg(&tokens);
        self.gpu.timed(c"add_picks", 0, || {
            // SAFETY: a thread reads its token's picked rows of `from` and writes one value of `to`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Turns each row of `gate` into its `weights` entry times `silu(gate) * up`, the two clamped
    /// to `limit` when it is positive, as [`crate::deepseek41::moe::activate`] does.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `gate` and `up` differ in length or are not a row per weight.
    pub fn activate(
        &self,
        gate: &mut CudaSlice<f32>,
        up: &CudaSlice<f32>,
        weights: &CudaView<f32>,
        limit: f32,
    ) -> Result<(), GpuError> {
        let hidden = gate.len() / weights.len();
        assert!(
            gate.len() == up.len() && gate.len() == weights.len() * hidden,
            "a row per weight"
        );
        let config = spread(gate.len());
        let (hidden, n) = (int(hidden), gate.len());
        let mut launch = self.gpu.launcher(&self.activate);
        launch
            .arg(gate)
            .arg(up)
            .arg(weights)
            .arg(&hidden)
            .arg(&n)
            .arg(&limit);
        self.gpu.timed(c"activate", 0, || {
            // SAFETY: a thread turns a value of `gate`, reading the same place of `up`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds `from` to `to` in place.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the two differ in length.
    pub fn add(&self, to: &mut CudaSlice<f32>, from: &CudaSlice<f32>) -> Result<(), GpuError> {
        assert_eq!(to.len(), from.len(), "as long");
        let config = spread(to.len());
        let n = to.len();
        let mut launch = self.gpu.launcher(&self.add);
        launch.arg(to).arg(from).arg(&n);
        self.gpu.timed(c"add", 0, || {
            // SAFETY: a thread adds a float within both buffers.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}

/// How many tokens' queries `queries` holds, once the buffers [`Kernels::attend`] takes are
/// checked to fit `heads` and each other.
fn attended_tokens(
    queries: &CudaSlice<f32>,
    keys: &KeyRows,
    sinks: &CudaSlice<f32>,
    rotations: &CudaSlice<f32>,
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
        keys.window * heads.dim,
        "a ring of the window"
    );
    assert!(keys.lists.len() == tokens * keys.stride && keys.counts.len() == tokens);
    tokens
}
