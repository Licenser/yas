#![deny(clippy::pedantic)]
//! yas: an LLM inference server with an OpenAI-compatible API.

#[cfg(feature = "cuda")]
mod alone;
pub mod api;
pub mod aside;
pub mod attention;
mod backend;
pub mod calls;
pub mod catalog;
pub mod chat;
pub mod cli;
pub mod config;
pub mod console;
pub mod deepseek41;
pub mod delta;
pub mod discover;
pub mod download;
pub mod downloads;
pub mod drafting;
pub mod engine;
pub mod experts;
#[cfg(test)]
pub(crate) mod fixture;
pub mod generate;
pub mod glm;
pub mod gpu;
pub mod grammar;
pub mod gui;
mod host;
pub mod index;
pub mod installed;
mod instructions;
mod kernels;
pub mod logits;
pub mod logprobs;
pub mod lookup;
pub mod lora;
pub mod losses;
pub mod markdown;
pub mod matrix;
pub mod model;
pub mod model_files;
pub mod nemochonk;
pub mod ngram;
pub mod openai;
pub mod ops;
mod pass;
pub mod payoff;
pub mod probes;
mod products;
pub mod profile;
#[cfg(feature = "glados-program")]
mod program;
pub mod progress;
pub mod prompt;
pub mod quant;
pub mod quickest;
pub mod qwen4;
pub mod replay;
pub mod rows;
pub mod sampler;
pub mod sequence;
pub mod server;
pub mod settings;
#[cfg(feature = "share-weights")]
pub mod shared;
pub mod stats;
pub mod stop;
pub mod tensors;
pub mod threads;
mod timings;
pub mod tokenizer;
pub mod tokens;
pub mod tools;
pub mod variant;
pub mod vision;
pub mod weights;
