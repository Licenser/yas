//! The test vocabulary, and the tokenizer it makes.

use super::Tokenizer;
use crate::model_files::{Metadata, Value};
use serde::Deserialize;
use std::sync::LazyLock;

/// A vocabulary in GGUF's form, and how Hugging Face's tokenizers handles texts with it under
/// DeepSeek-V4.1's pre-tokenizer and decoder, written by `testdata/generate.py`.
#[derive(Deserialize)]
pub struct Vocabulary {
    pub tokens: Vec<String>,
    pub types: Vec<i32>,
    pub merges: Vec<String>,
    pub cases: Vec<Case>,
}

#[derive(Deserialize)]
pub struct Case {
    pub text: String,
    pub ids: Vec<u32>,
    pub decoded: String,
}

pub static VOCABULARY: LazyLock<Vocabulary> =
    LazyLock::new(|| serde_json::from_str(include_str!("testdata/vocabulary.json")).unwrap());

pub static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(tokenizer);

/// The tokenizer of the fixture vocabulary.
pub fn tokenizer() -> Tokenizer {
    Tokenizer::from_metadata(&metadata(|_| {})).unwrap()
}

pub fn strings(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::String).collect())
}

/// The fixture vocabulary's metadata, as `change` leaves it.
pub fn metadata(change: impl FnOnce(&mut Vec<(&'static str, Value)>)) -> Metadata {
    let mut pairs = vec![
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String("joyai-llm".into())),
        ("tokenizer.ggml.tokens", strings(&VOCABULARY.tokens)),
        (
            "tokenizer.ggml.token_type",
            Value::Array(VOCABULARY.types.iter().copied().map(Value::I32).collect()),
        ),
        ("tokenizer.ggml.merges", strings(&VOCABULARY.merges)),
        ("tokenizer.ggml.bos_token_id", Value::U32(0)),
        ("tokenizer.ggml.eos_token_id", Value::U32(1)),
    ];
    change(&mut pairs);
    pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
}
