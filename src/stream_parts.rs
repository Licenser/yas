//! How the kernels of `kernels/stream_parts.cuh` share the columns and the tokens of residual streams.

use crate::gpu::LaunchConfig;

/// The residual streams of a token, the kernels' `COPIES`.
pub(crate) const COPIES: usize = 4;

/// Columns of a token's streams a block takes, one a thread of its `STREAM_WARPS` warps.
// TODO: time fewer for one token, for more blocks: at most 0.02 ms a token less on an A40.
const PART_COLUMNS: usize = 128;

/// Most tokens a block takes, the kernels' `STREAM_RUN`.
pub(crate) const RUN: usize = 96;

/// The parts of `dim` columns.
pub(crate) const fn count(dim: usize) -> usize {
    dim.div_ceil(PART_COLUMNS)
}

/// Tokens a block takes in a pass of `tokens` whose streams it projects: a quarter of them, from 4 up to [`RUN`], so
/// that few tokens spread over the GPU and many read the projection's columns once for many.
pub(crate) fn run(tokens: usize) -> usize {
    (tokens / 4).clamp(4, RUN)
}

/// Blocks for the streams of `tokens` tokens, `dim` columns each, `run` tokens a block.
///
/// # Panics
///
/// When a block takes no token or more than [`RUN`].
pub(crate) fn blocks(dim: usize, tokens: usize, run: usize) -> LaunchConfig {
    assert!((1..=RUN).contains(&run), "a block takes 1 to {RUN} tokens");
    let fits = |n: usize| u32::try_from(n).expect("fits in u32");
    LaunchConfig {
        grid_dim: (fits(count(dim)), fits(tokens.div_ceil(run)), 1),
        block_dim: (fits(PART_COLUMNS), 1, 1),
        shared_mem_bytes: 0,
    }
}
