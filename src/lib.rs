#![deny(clippy::pedantic)]
//! yas: an LLM inference server with an OpenAI-compatible API.

pub mod api;
pub mod calls;
pub mod chat;
pub mod cli;
pub mod console;
pub mod deepseek41;
pub mod delta;
pub mod engine;
pub mod generate;
pub mod gguf;
pub mod gpu;
pub mod gui;
pub mod index;
pub mod markdown;
pub mod matrix;
pub mod model;
pub mod ngram;
pub mod openai;
pub mod ops;
pub mod probes;
pub mod progress;
pub mod prompt;
pub mod quant;
pub mod qwen4;
pub mod replay;
pub mod rows;
pub mod sampler;
pub mod server;
pub mod stats;
pub mod stop;
pub mod threads;
pub mod tokenizer;
pub mod tokens;
pub mod variant;
pub mod weights;
