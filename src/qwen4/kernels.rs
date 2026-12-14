//! Qwen4's own kernels, loaded onto the GPU that runs its layers.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Gpu, GpuError, Modules};
use crate::rows::{RowKernels, THREADS, int, spread};
use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use half::f16;

/// The kernels of `kernels/qwen4.cuh`, compiled from `kernels/<architecture>/qwen4.cu` by the build
/// script.
const QWEN4: Modules = Modules {
    ampere: include_bytes!(concat!(env!("OUT_DIR"), "/ampere/qwen4.fatbin")),
    turing: include_bytes!(concat!(env!("OUT_DIR"), "/turing/qwen4.fatbin")),
};

/// The head width `attend_groups` takes, and the query heads that share a key head.
const GROUP_DIM: usize = 256;
const GROUP: usize = 8;

/// The warps of a block of `attend_groups`, and the tokens and keys it takes at a time: a warp's
/// rows of the products are two tokens' query heads.
const GROUP_WARPS: usize = 4;
const GROUP_TOKENS: usize = 2 * GROUP_WARPS;
const GROUP_KEYS: usize = 32;

/// Shared memory of a block of `attend_groups`: its tokens' queries, a tile of keys and one of
/// values.
const GROUP_BYTES: u32 = (8 * 8 + 2 * 32) * 256 * 2;
const _: () = assert!(
    GROUP_BYTES as usize == (GROUP * GROUP_TOKENS + 2 * GROUP_KEYS) * GROUP_DIM * size_of::<f16>()
);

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

/// How heads are prepared for attention: normed by a weight, and their leading dimensions turned
/// by position.
#[derive(Clone, Copy, Debug)]
pub struct Prepare<'w> {
    pub norm: Option<&'w CudaSlice<f32>>,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
}

/// The kernels, loaded onto one GPU.
#[derive(Debug)]
pub struct Kernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) rows: RowKernels<'g>,
    group_norm: CudaFunction,
    hyper_low: CudaFunction,
    hyper_mix: CudaFunction,
    hyper_write: CudaFunction,
    prepare_heads: CudaFunction,
    attend_groups: CudaFunction,
    merge_groups: CudaFunction,
    add_gated: CudaFunction,
    ple_gate: CudaFunction,
    ple_conv: CudaFunction,
    ple_history: CudaFunction,
}

/// A block of [`THREADS`] threads for each of `blocks`.
fn blocks(blocks: (usize, usize)) -> LaunchConfig {
    let count = |n: usize| u32::try_from(n).expect("blocks fit in u32");
    LaunchConfig {
        grid_dim: (count(blocks.0), count(blocks.1), 1),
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
        let module = gpu.module(&QWEN4)?;
        let load = |name: &str| module.load_function(name);
        let attend_groups = load("attend_groups")?;
        attend_groups.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            GROUP_BYTES.cast_signed(),
        )?;
        Ok(Self {
            gpu,
            rows: RowKernels::new(gpu)?,
            group_norm: load("group_norm")?,
            hyper_low: load("hyper_low")?,
            hyper_mix: load("hyper_mix")?,
            hyper_write: load("hyper_write")?,
            prepare_heads: load("prepare_heads")?,
            attend_groups,
            merge_groups: load("merge_groups")?,
            add_gated: load("add_gated")?,
            ple_gate: load("ple_gate")?,
            ple_conv: load("ple_conv")?,
            ple_history: load("ple_history")?,
        })
    }

    /// Each row of `n` floats of `x` scaled to a root mean square of one, then by its part of
    /// `weight`: rows take the parts of `weight`, `n` floats each, in turn.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows or `weight` not whole parts.
    pub fn group_norm(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        n: usize,
        eps: f32,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(
            x.len().is_multiple_of(n) && weight.len().is_multiple_of(n),
            "whole rows"
        );
        // SAFETY: the kernel writes every row.
        let mut out = unsafe { self.gpu.unwritten::<f32>(x.len()) }?;
        let [width, groups] = [n, weight.len() / n].map(int);
        let mut launch = self.gpu.launcher(&self.group_norm);
        launch
            .arg(x)
            .arg(weight)
            .arg(&mut out)
            .arg(&width)
            .arg(&groups)
            .arg(&eps);
        self.gpu.timed(c"group_norm", 0, || {
            // SAFETY: a block reads and writes one row, and reads its part of `weight`.
            unsafe { launch.launch(blocks((x.len() / n, 1))) }?;
            Ok(())
        })?;
        Ok(out)
    }

    /// The bottleneck of a hyper-connection's read: silu of the first `rank` values of each row of
    /// `projected` over `copies`; rows are `rank + copies` wide when they carry the injections.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn hyper_low(
        &self,
        projected: &CudaSlice<f32>,
        stride: usize,
        rank: usize,
        copies: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let tokens = projected.len() / stride;
        // SAFETY: the kernel writes every value.
        let mut low = unsafe { self.gpu.unwritten::<f32>(tokens * rank) }?;
        let sizes = [rank, stride, copies, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.hyper_low);
        launch.arg(projected).arg(&mut low);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"hyper_low", 0, || {
            // SAFETY: a thread reads a value of `projected` and writes one of `low`.
            unsafe { launch.launch(spread(tokens * rank)) }?;
            Ok(())
        })?;
        Ok(low)
    }

    /// A token's `dim` values: the mean over its `copies` normed streams, each gated by the
    /// sigmoid of its gates.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When there is not a gate for each value.
    pub fn hyper_mix(
        &self,
        normed: &CudaSlice<f32>,
        gates: &CudaSlice<f32>,
        dim: usize,
        copies: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        assert_eq!(normed.len(), gates.len(), "a gate a value");
        let tokens = normed.len() / (dim * copies);
        // SAFETY: the kernel writes every value.
        let mut mixed = unsafe { self.gpu.unwritten::<f32>(tokens * dim) }?;
        let sizes = [dim, copies, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.hyper_mix);
        launch.arg(normed).arg(gates).arg(&mut mixed);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"hyper_mix", 0, || {
            // SAFETY: a thread reads a value of each stream and writes one of `mixed`.
            unsafe { launch.launch(spread(tokens * dim)) }?;
            Ok(())
        })?;
        Ok(mixed)
    }

    /// Adds a block's output `out` to each of a token's `copies` streams, weighted by 2 sigmoid of
    /// the stream's injection over `copies`: the values from `rank` on of the token's row of
    /// `projected`, `rank + copies` wide.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `streams` is not a stream a copy of each token.
    pub fn hyper_write(
        &self,
        streams: &mut CudaSlice<f32>,
        out: &CudaSlice<f32>,
        projected: &CudaSlice<f32>,
        rank: usize,
        copies: usize,
    ) -> Result<(), GpuError> {
        let stride = rank + copies;
        let tokens = projected.len() / stride;
        let dim = out.len() / tokens;
        assert_eq!(streams.len(), tokens * copies * dim, "a stream a copy");
        let sizes = [dim, copies, stride, rank, tokens].map(int);
        let n = streams.len();
        let mut launch = self.gpu.launcher(&self.hyper_write);
        launch.arg(streams).arg(out).arg(projected);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"hyper_write", 0, || {
            // SAFETY: a thread adds to one value of `streams`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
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
        from: &CudaSlice<f32>,
        layout: HeadsIn,
        prepare: Prepare,
        to: &mut CudaSlice<f16>,
        head_dim: usize,
        first_row: usize,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        assert!(
            head_dim.is_multiple_of(32) && head_dim <= 256,
            "whole warps"
        );
        let heads = layout.heads;
        assert!(
            to.len() >= (first_row + tokens) * heads * head_dim,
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
        let mut launch = self.gpu.launcher(&self.prepare_heads);
        launch.arg(from).arg(&stride).arg(&offset).arg(&from_heads);
        // A null weight leaves the heads unnormed.
        let null: u64 = 0;
        match prepare.norm {
            Some(norm) => launch.arg(norm),
            None => launch.arg(&null),
        };
        launch
            .arg(to)
            .arg(&heads)
            .arg(&head_dim)
            .arg(&rope_dim)
            .arg(&prepare.rope_base)
            .arg(&first_row)
            .arg(&start)
            .arg(&prepare.eps);
        self.gpu.timed(c"prepare_heads", 0, || {
            // SAFETY: a warp reads one head of a token and writes its row of `to`.
            unsafe { launch.launch(blocks((tokens, 1))) }?;
            Ok(())
        })
    }

    /// Each of `tokens` tokens' queries, `heads` heads of `head_dim`, attending over the rows of
    /// `keys` and `values` up to its own, `start + token`; its output gated by the sigmoid of its
    /// gate, laid out in `gates` as `gate_layout` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When heads are not 256 wide and 8 to a key head, or the rows end before the last token's.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        queries: &CudaSlice<f16>,
        keys: &CudaSlice<f16>,
        values: &CudaSlice<f16>,
        gates: &CudaSlice<f32>,
        gate_layout: HeadsIn,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let tokens = queries.len() / (gate_layout.heads * head_dim);
        // Splits of the rows fill the multiprocessors where the tokens' blocks alone leave some idle.
        let blocks = tokens.div_ceil(GROUP_TOKENS) * kv_heads;
        let processors = self.gpu.multiprocessors() as usize;
        let part = (blocks < processors).then(|| {
            let splits = processors.div_ceil(blocks);
            (start + tokens)
                .div_ceil(splits)
                .next_multiple_of(GROUP_KEYS)
        });
        let heads = [queries, keys, values];
        self.attend_split(heads, gates, gate_layout, kv_heads, head_dim, start, part)
    }

    /// [`Self::attend`] with the rows split in parts of `part`, merged after, or whole.
    #[allow(clippy::too_many_arguments)]
    fn attend_split(
        &self,
        [queries, keys, values]: [&CudaSlice<f16>; 3],
        gates: &CudaSlice<f32>,
        gate_layout: HeadsIn,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
        part: Option<usize>,
    ) -> Result<Buffer<f32>, GpuError> {
        let heads = gate_layout.heads;
        assert!(
            head_dim == GROUP_DIM && heads == GROUP * kv_heads,
            "heads of 256, 8 a key head"
        );
        let tokens = queries.len() / (heads * head_dim);
        let rows = start + tokens;
        let width = kv_heads * head_dim;
        assert!(
            keys.len().min(values.len()) >= rows * width,
            "rows up to the last token's"
        );
        let part = part.filter(|&part| part < rows);
        let splits = part.map_or(1, |part| rows.div_ceil(part));
        // SAFETY: a block writes each head of its tokens, or the merge does from the parts.
        let mut out = unsafe { self.gpu.unwritten::<f32>(tokens * heads * head_dim) }?;
        let slots = tokens * heads * splits * (GROUP_DIM + 2);
        // SAFETY: the blocks write every slot the merge reads: those of the parts up to a token's row.
        let mut parts = (part.is_some())
            .then(|| unsafe { self.gpu.unwritten::<f32>(slots) })
            .transpose()?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (head_dim as f32).sqrt();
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
            gate_layout.stride,
            gate_layout.offset,
            heads,
            kv_heads,
            tokens,
            start,
            part.unwrap_or(rows),
            splits,
        ]
        .map(int);
        let mut launch = self.gpu.launcher(&self.attend_groups);
        launch.arg(queries).arg(keys).arg(values).arg(gates);
        launch.arg(&stride).arg(&offset).arg(&mut out);
        launch
            .arg(&heads_arg)
            .arg(&kv)
            .arg(&count)
            .arg(&start)
            .arg(&scale);
        // A null pointer for parts writes the output whole.
        let null: u64 = 0;
        match parts.as_mut() {
            Some(parts) => launch.arg(&mut **parts),
            None => launch.arg(&null),
        };
        launch.arg(&part);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (
                dim(tokens.div_ceil(GROUP_TOKENS)),
                dim(kv_heads),
                dim(splits),
            ),
            block_dim: (dim(32 * GROUP_WARPS), 1, 1),
            shared_mem_bytes: GROUP_BYTES,
        };
        self.gpu.timed(c"attend_groups", 0, || {
            // SAFETY: a block reads its tokens' queries and the rows they see, and writes their heads.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        if let Some(parts) = parts {
            let mut launch = self.gpu.launcher(&self.merge_groups);
            launch
                .arg(&*parts)
                .arg(gates)
                .arg(&stride)
                .arg(&offset)
                .arg(&mut out);
            launch
                .arg(&heads_arg)
                .arg(&splits_arg)
                .arg(&part)
                .arg(&start);
            let config = LaunchConfig {
                grid_dim: (dim(tokens), dim(heads), 1),
                block_dim: (dim(GROUP_DIM), 1, 1),
                shared_mem_bytes: 0,
            };
            self.gpu.timed(c"merge_groups", 0, || {
                // SAFETY: a block reads its head's parts and gate, and writes its head.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        Ok(out)
    }

    /// Adds to `out` the shared expert's output `shared`, each token's row times the sigmoid of
    /// the token's row of `x` dotted with `weight`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the rows differ in width.
    pub fn add_gated(
        &self,
        out: &mut CudaSlice<f32>,
        shared: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let dim = weight.len();
        let tokens = x.len() / dim;
        assert!(
            out.len() == shared.len() && x.len() == out.len(),
            "rows as wide"
        );
        let width = int(dim);
        let mut launch = self.gpu.launcher(&self.add_gated);
        launch.arg(out).arg(shared).arg(x).arg(weight).arg(&width);
        self.gpu.timed(c"add_gated", 0, || {
            // SAFETY: a block reads and writes its token's rows.
            unsafe { launch.launch(blocks((tokens, 1))) }?;
            Ok(())
        })
    }

    /// The per-layer embedding's gated values on each of a token's streams, and those normed for
    /// its convolution: `[gated, normed]`, each as wide as `streams`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the keys, streams and values are not rows of the same tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate(
        &self,
        keys: &CudaSlice<f32>,
        streams: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        norms: [&CudaSlice<f32>; 3],
        copies: usize,
        eps: f32,
    ) -> Result<[Buffer<f32>; 2], GpuError> {
        let dim = norms[0].len() / copies;
        let tokens = streams.len() / (copies * dim);
        assert!(
            keys.len() == streams.len() && values.len() == tokens * dim,
            "rows a token"
        );
        // SAFETY: the kernel writes every value of both.
        let (mut gated, mut normed) = unsafe {
            (
                self.gpu.unwritten::<f32>(streams.len())?,
                self.gpu.unwritten::<f32>(streams.len())?,
            )
        };
        let [width, copies_] = [dim, copies].map(int);
        let mut launch = self.gpu.launcher(&self.ple_gate);
        launch.arg(keys).arg(streams).arg(values);
        for norm in norms {
            launch.arg(norm);
        }
        launch
            .arg(&mut gated)
            .arg(&mut normed)
            .arg(&width)
            .arg(&copies_)
            .arg(&eps);
        self.gpu.timed(c"ple_gate", 0, || {
            // SAFETY: a block reads one stream of one token and writes its rows.
            unsafe { launch.launch(blocks((copies, tokens))) }?;
            Ok(())
        })?;
        Ok([gated, normed])
    }

    /// Adds to `streams` the gated values and the silu of the causal convolution over the normed
    /// rows, `taps` of them `dilation` apart, the earliest from `history`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `history` does not hold the rows the earliest taps read.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(
        &self,
        streams: &mut CudaSlice<f32>,
        gated: &CudaSlice<f32>,
        normed: &CudaSlice<f32>,
        history: &CudaSlice<f32>,
        weights: &CudaSlice<f16>,
        taps: usize,
        dilation: usize,
    ) -> Result<(), GpuError> {
        let width = weights.len() / taps;
        let tokens = streams.len() / width;
        assert_eq!(
            history.len(),
            (taps - 1) * dilation * width,
            "the rows before"
        );
        let sizes = [width, taps, dilation, tokens].map(int);
        let n = streams.len();
        let mut launch = self.gpu.launcher(&self.ple_conv);
        launch
            .arg(streams)
            .arg(gated)
            .arg(normed)
            .arg(history)
            .arg(weights);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"ple_conv", 0, || {
            // SAFETY: a thread reads its channel's rows and adds to one value of `streams`.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })
    }

    /// Moves the last of `normed`'s rows into `history`, which keeps as many rows as it holds.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `history` holds more than 16 rows.
    pub fn ple_history(
        &self,
        history: &mut CudaSlice<f32>,
        normed: &CudaSlice<f32>,
        width: usize,
    ) -> Result<(), GpuError> {
        let held = history.len() / width;
        assert!(held <= 16, "at most 16 rows held");
        let tokens = normed.len() / width;
        let sizes = [width, held, tokens].map(int);
        let mut launch = self.gpu.launcher(&self.ple_history);
        launch.arg(history).arg(normed);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"ple_history", 0, || {
            // SAFETY: a thread reads and writes its channel of `history`.
            unsafe { launch.launch(spread(width)) }?;
            Ok(())
        })
    }
}
