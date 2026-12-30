//! Hy4.1 Flash, whose GGUFs name their architecture `hy_v4_flash`: attention over a latent that the heads share, among
//! the rows that an indexer picks or in a window, and experts of a width of their own.

mod attention;
pub mod config;
pub mod draft;
#[cfg(test)]
pub mod fixture;
mod load;
pub mod memory;
pub mod model;
