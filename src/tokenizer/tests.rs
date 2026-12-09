use super::{Tokenizer, TokenizerError};
use crate::gguf::{Metadata, MetadataError, Value};
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;
use serde::Deserialize;
use std::sync::LazyLock;

/// A vocabulary in GGUF's form, and how Hugging Face's tokenizers handles texts with it under
/// DeepSeek-V4.1's pre-tokenizer and decoder, written by `testdata/generate.py`.
#[derive(Deserialize)]
struct Vocabulary {
    tokens: Vec<String>,
    types: Vec<i32>,
    merges: Vec<String>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    decoded: String,
}

static VOCABULARY: LazyLock<Vocabulary> =
    LazyLock::new(|| serde_json::from_str(include_str!("testdata/vocabulary.json")).unwrap());

static TOKENIZER: LazyLock<Tokenizer> =
    LazyLock::new(|| Tokenizer::from_metadata(&metadata(|_| {})).unwrap());

fn strings(values: &[String]) -> Value {
    Value::Array(values.iter().cloned().map(Value::String).collect())
}

/// The fixture vocabulary's metadata, as `change` leaves it.
fn metadata(change: impl FnOnce(&mut Vec<(&'static str, Value)>)) -> Metadata {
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

fn set(pairs: &mut [(&'static str, Value)], key: &str, value: Value) {
    pairs.iter_mut().find(|(k, _)| *k == key).unwrap().1 = value;
}

fn ids(raw: &[u32]) -> Vec<TokenId> {
    raw.iter().copied().map(TokenId).collect()
}

/// The text a stream of `tokens` decodes to.
fn streamed(tokens: &[TokenId]) -> String {
    let mut decoder = TOKENIZER.decoder();
    let mut text: String = tokens.iter().map(|&t| decoder.push(t).unwrap()).collect();
    text.push_str(&decoder.finish());
    text
}

#[test]
fn texts_encode_as_the_reference_encodes_them() {
    for case in &VOCABULARY.cases {
        assert_eq!(
            TOKENIZER.encode(&case.text).unwrap(),
            ids(&case.ids),
            "{:?}",
            case.text
        );
    }
}

#[test]
fn tokens_decode_as_the_reference_decodes_them() {
    for case in &VOCABULARY.cases {
        assert_eq!(streamed(&ids(&case.ids)), case.decoded, "{:?}", case.text);
    }
}

#[test]
fn a_replacement_character_in_the_text_is_kept() {
    let text = "ok \u{FFFD}";
    assert_eq!(streamed(&TOKENIZER.encode(text).unwrap()), text);
}

#[test]
fn an_unfinished_character_ends_as_a_replacement() {
    let tokens = TOKENIZER.encode("龦").unwrap();
    assert!(tokens.len() > 1, "the fixture splits 龦 over tokens");
    assert_eq!(streamed(&tokens[..tokens.len() - 1]), "\u{FFFD}");
}

#[test]
fn bos_and_eos_come_from_the_metadata() {
    assert_eq!(TOKENIZER.bos(), TokenId(0));
    assert_eq!(TOKENIZER.eos(), TokenId(1));
}

#[test]
fn ids_outside_the_vocabulary_are_refused() {
    let outside = vocabulary_size();
    assert!(matches!(
        TOKENIZER.decoder().push(TokenId(outside)),
        Err(TokenizerError::Unknown(TokenId(id))) if id == outside
    ));
    let error = Tokenizer::from_metadata(&metadata(|m| {
        set(m, "tokenizer.ggml.eos_token_id", Value::U32(outside));
    }));
    assert!(matches!(
        error,
        Err(TokenizerError::Unknown(TokenId(id))) if id == outside
    ));
}

#[test]
fn unusable_metadata_is_refused() {
    let refused = |change: fn(&mut Vec<(&'static str, Value)>)| {
        Tokenizer::from_metadata(&metadata(change)).err().unwrap()
    };
    assert!(matches!(
        refused(|m| set(m, "tokenizer.ggml.model", Value::String("llama".into()))),
        TokenizerError::Model(name) if name == "llama"
    ));
    assert!(matches!(
        refused(|m| set(m, "tokenizer.ggml.pre", Value::String("qwen2".into()))),
        TokenizerError::PreTokenizer(name) if name == "qwen2"
    ));
    assert!(matches!(
        refused(|m| set(
            m,
            "tokenizer.ggml.token_type",
            Value::Array(vec![Value::I32(1)])
        )),
        TokenizerError::Types { types: 1, .. }
    ));
    assert!(matches!(
        refused(|m| set(m, "tokenizer.ggml.token_type", Value::U32(1))),
        TokenizerError::Metadata(MetadataError::Type { .. })
    ));
    assert!(matches!(
        refused(|m| {
            let mut tokens = VOCABULARY.tokens.clone();
            tokens[5] = tokens[4].clone();
            set(m, "tokenizer.ggml.tokens", strings(&tokens));
        }),
        TokenizerError::Duplicate(_)
    ));
    assert!(matches!(
        refused(|m| set(m, "tokenizer.ggml.merges", strings(&["ab".into()]))),
        TokenizerError::Merge(merge) if merge == "ab"
    ));
    assert!(matches!(
        refused(|m| m.retain(|(k, _)| *k != "tokenizer.ggml.merges")),
        TokenizerError::Metadata(MetadataError::Missing { .. })
    ));
}

fn vocabulary_size() -> u32 {
    u32::try_from(VOCABULARY.tokens.len()).unwrap()
}

/// Text built from pieces that exercise each pre-tokenizer rule.
fn text() -> impl Strategy<Value = String> {
    vec(
        prop_oneof![
            any::<String>(),
            "[0-9]{1,8}",
            "[一-龥ぁ-んァ-ン]{1,4}",
            "[ \t\r\n]{1,4}",
            "[!-/:-@]{1,3}[a-zA-Z]{0,4}",
            Just("<think>".to_owned()),
            Just("</think>".to_owned()),
        ],
        0..8,
    )
    .prop_map(|pieces| pieces.concat())
}

proptest! {
    /// Byte-level BPE loses nothing: encoded text decodes to itself.
    #[test]
    fn text_survives_encoding_and_decoding(text in text()) {
        prop_assert_eq!(streamed(&TOKENIZER.encode(&text).unwrap()), text);
    }

    /// Any run of tokens, including ones that split characters, streams to the text the
    /// library decodes all at once.
    #[test]
    fn streaming_decodes_as_decoding_at_once(raw in vec(0..vocabulary_size(), 0..24)) {
        let at_once = TOKENIZER.encoder.decode(&raw, true).unwrap();
        prop_assert_eq!(streamed(&ids(&raw)), at_once);
    }
}
