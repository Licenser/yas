//! Mistral's `tekken.json`: its vocabulary under the settings of GGUF, and what it leaves to be derived.

use crate::model_files::Value;
use crate::tokenizer::byte_level;
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use serde::{Deserialize, de};
use std::collections::HashMap;

/// The types that GGUF gives tokens of text, those that steer, and those that only a maker's text holds.
const TEXT: i32 = 1;
const CONTROL: i32 = 3;
const DEFINED: i32 = 4;

/// What yas reads of the file.
#[derive(Deserialize)]
struct Tekken {
    special_tokens: Vec<Special>,
    vocab: Vec<Token>,
    config: Config,
}

#[derive(Deserialize)]
struct Special {
    rank: u32,
    token_str: String,
    is_control: bool,
}

#[derive(Deserialize)]
struct Token {
    token_bytes: String,
}

#[derive(Deserialize)]
struct Config {
    default_vocab_size: usize,
}

/// The settings of the tokenizer that `text`, a `tekken.json`, describes: its special tokens by their ranks,
/// then those of text by theirs, as many as the model has.
pub(in crate::model_files) fn settings(
    text: &str,
) -> Result<Vec<(String, Value)>, serde_json::Error> {
    let tekken: Tekken = serde_json::from_str(text)?;
    let (mut tokens, mut types) = (Vec::new(), Vec::new());
    let mut steering = HashMap::new();
    for Special {
        rank,
        token_str,
        is_control,
    } in tekken.special_tokens
    {
        steering.insert(token_str.clone(), rank);
        tokens.push(Value::String(token_str));
        types.push(Value::I32(if is_control { CONTROL } else { DEFINED }));
    }
    let left = tekken
        .config
        .default_vocab_size
        .saturating_sub(tokens.len());
    for token in tekken.vocab.into_iter().take(left) {
        let bytes = BASE64_STANDARD.decode(token.token_bytes);
        tokens.push(Value::String(byte_level(
            &bytes.map_err(de::Error::custom)?,
        )));
        types.push(Value::I32(TEXT));
    }
    let mut settings = vec![
        ("model", Value::String("gpt2".into())),
        ("tokens", Value::Array(tokens)),
        ("token_type", Value::Array(types)),
    ];
    for (key, token) in [
        ("bos_token_id", "<s>"),
        ("eos_token_id", "</s>"),
        ("padding_token_id", "<pad>"),
    ] {
        settings.extend(steering.get(token).map(|&rank| (key, Value::U32(rank))));
    }
    let named = |(key, value)| (format!("tokenizer.ggml.{key}"), value);
    Ok(settings.into_iter().map(named).collect())
}

/// The merges of BPE, best first, for the tokens of `texts` that are `plain`, which are in the order of
/// their ranks: every cut of a token into two others, as the lower rank of what a cut gives goes first.
pub(super) fn merges(texts: &[&str], plain: impl Fn(usize) -> bool) -> Vec<String> {
    let ranks: HashMap<&str, usize> = (texts.iter().enumerate())
        .filter(|(rank, _)| plain(*rank))
        .map(|(rank, text)| (*text, rank))
        .collect();
    let mut merges = Vec::new();
    for text in texts
        .iter()
        .enumerate()
        .filter_map(|(rank, text)| plain(rank).then_some(*text))
    {
        let cuts = text.char_indices().skip(1).map(|(at, _)| text.split_at(at));
        let mut cuts: Vec<_> = cuts
            .filter_map(|(a, b)| Some((ranks.get(a)?, ranks.get(b)?, a, b)))
            .collect();
        cuts.sort_unstable();
        merges.extend(cuts.into_iter().map(|(.., a, b)| format!("{a} {b}")));
    }
    merges
}
