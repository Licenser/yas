//! Mistral 5, whose GGUFs name their architecture `nemochonk`: layers of delta nets that update their
//! state three times a token, between them some that attend over the rows an indexer picks, and experts
//! of a narrower width of their own.

mod attention;
mod by_head;
pub mod config;
pub mod draft;
#[cfg(test)]
pub(crate) mod fixture;
mod layers;
mod memory;
pub mod model;
pub mod moe;
pub(crate) mod streams;
