//! DeepSeek-V4.1: its settings and its forward pass on the CPU, after the reference
//! `inference/model.py` published with the model.

pub mod attention;
pub mod compressor;
pub mod config;
pub mod engram;
#[cfg(test)]
pub(crate) mod fixture;
pub mod hyper;
pub mod indexer;
pub mod kernels;
pub mod load;
pub mod model;
pub mod moe;
pub mod profile;
pub mod rope;
pub mod rounding;
