//! Qwen4: gated delta nets and gated attention over a residual of hyper-connected streams, with
//! routed experts and an embedding of hashed n-grams.

pub mod behind;
pub mod config;
pub mod draft;
#[cfg(test)]
pub(crate) mod fixture;
pub mod head_ids;
pub mod kernels;
pub mod model;
pub mod moe;
