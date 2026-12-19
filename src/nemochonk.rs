//! Mistral 5, whose GGUFs name their architecture `nemochonk`: layers of delta nets that update their
//! state three times a token, between them some that attend over the rows an indexer picks, and experts
//! of a narrower width of their own.

pub mod config;
