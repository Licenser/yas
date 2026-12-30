//! Qwen4: gated delta nets and gated attention over a residual of hyper-connected streams, with
//! routed experts and an embedding of hashed n-grams.

pub mod config;
pub mod draft;
#[cfg(test)]
pub(crate) mod fixture;
pub mod kernels;
pub(crate) mod memory;
pub mod model;
pub mod moe;
