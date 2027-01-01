//! Products of attention heads that each have a matrix of floats of their own: one launch for all heads.

use super::{
    Buffer, FEW_TOKENS, Gpu, GpuError, GpuMatrix, Kernel, LaunchConfig, ROWS_PER_BLOCK, Reads,
    Slice,
};
use crate::backend::Heads;
use crate::quant::WeightType;
use std::fmt;
use std::sync::Arc;

/// Matrices of one shape in one type of floats, one a head, by their addresses on the GPU for a kernel to read there.
pub(crate) struct FloatHeads {
    kernel: Kernel,
    addresses: Buffer<u64>,
    /// The memory that the matrices lie in.
    _held: Vec<Arc<Slice<u8>>>,
    /// The bytes of all matrices.
    bytes: usize,
    rows: usize,
    cols: usize,
}

impl fmt::Debug for FloatHeads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FloatHeads")
            .field("kernel", &self.kernel.name)
            .finish_non_exhaustive()
    }
}

impl Gpu {
    /// The `matrices`, one a head, for [`Gpu::float_head_products`]; none where they are not of one shape and one type
    /// of floats that has a kernel for them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load the kernel or hold the addresses.
    pub(crate) fn float_heads(
        &self,
        matrices: &[&GpuMatrix],
    ) -> Result<Option<FloatHeads>, GpuError> {
        let Some(first) = matrices.first() else {
            return Ok(None);
        };
        let of = |matrix: &GpuMatrix| (matrix.kind(), matrix.rows, matrix.cols);
        if matrices.iter().any(|matrix| of(matrix) != of(first)) {
            return Ok(None);
        }
        let of_kind = match first.kind() {
            Some(WeightType::F32) => |heads: Heads<Kernel>| heads.heads_f32,
            Some(WeightType::F16) => |heads: Heads<Kernel>| heads.heads_f16,
            Some(WeightType::BF16) => |heads: Heads<Kernel>| heads.heads_bf16,
            _ => return Ok(None),
        };
        let kernels = (self.backend().heads()).load(|entry| self.kernels.kernel(entry))?;
        let mut read = Reads::new(&self.stream);
        let addresses: Vec<u64> = matrices.iter().map(|m| read.address(m)).collect();
        drop(read);
        Ok(Some(FloatHeads {
            kernel: of_kind(kernels),
            addresses: self.upload(&addresses)?,
            _held: matrices.iter().map(|m| Arc::clone(&m.memory)).collect(),
            bytes: matrices.iter().map(|m| m.at.len()).sum(),
            rows: first.rows(),
            cols: first.cols(),
        }))
    }

    /// Multiplies each of `heads` with its own inputs of the tokens of `x`, a token's heads one after another, into the
    /// same places of `out`: one launch.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not up to [`FEW_TOKENS`] whole tokens or `out` does not hold their products.
    pub(crate) fn float_head_products(
        &self,
        heads: &FloatHeads,
        x: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let count = heads.addresses.len();
        let tokens = x.len() / (count * heads.cols);
        assert_eq!(x.len(), tokens * count * heads.cols, "whole tokens");
        assert!((1..=FEW_TOKENS).contains(&tokens), "a few tokens");
        assert_eq!(
            out.len(),
            tokens * count * heads.rows,
            "a row for each head"
        );
        let in_u32 = |n: usize| u32::try_from(n).expect("heads and their rows fit in u32");
        let config = LaunchConfig {
            grid_dim: (
                in_u32(heads.rows).div_ceil(ROWS_PER_BLOCK),
                in_u32(count),
                1,
            ),
            block_dim: (ROWS_PER_BLOCK * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        let [rows, cols, tokens] = [heads.rows, heads.cols, tokens]
            .map(|n| i32::try_from(n).expect("a head's shape fits in i32"));
        let mut launch = self.launcher(&heads.kernel.function);
        launch.arg(&*heads.addresses).arg(x).arg(out);
        launch.arg(&rows).arg(&cols).arg(&tokens);
        self.timed(heads.kernel.name, heads.bytes, || {
            // SAFETY: a warp reads a row of its head's matrix, held by `heads`, and the head's `cols` floats of each
            // token of `x`, and writes the row's float of each token in `out`, which holds `rows` a head and token.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}
