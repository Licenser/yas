//! GLM-5.4, whose GGUFs name their architecture `glm-loop`: attention over a latent that the heads share, among the rows
//! that an indexer picks, and layers in the middle that run twice.

pub mod attention;
pub mod config;
pub mod draft;
#[cfg(test)]
pub(crate) mod fixture;
mod gate;
mod load;
pub mod memory;
pub mod model;
