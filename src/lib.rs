#![deny(clippy::pedantic)]
//! yas: an LLM inference server with an OpenAI-compatible API.

pub mod cli;
pub mod openai;
pub mod server;
pub mod tokens;
