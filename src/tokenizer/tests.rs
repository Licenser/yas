use super::fixture::{TOKENIZER, VOCABULARY, metadata, strings};
use super::{Tokenizer, TokenizerError};
use crate::model_files::{MetadataError, Value};
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;
use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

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
    assert_eq!(TOKENIZER.bos(), Some(TokenId(0)));
    assert_eq!(TOKENIZER.eos(), TokenId(1));
}

/// A vocabulary whose metadata names no sentence start begins none.
#[test]
fn a_vocabulary_without_a_bos_has_none() {
    let tokenizer = Tokenizer::from_metadata(&metadata(|m| {
        m.retain(|(k, _)| *k != "tokenizer.ggml.bos_token_id");
    }));
    assert_eq!(tokenizer.unwrap().bos(), None);
}

/// The fixture vocabulary under Qwen's pre-tokenizer, by each of its names.
fn qwen() -> [Tokenizer; 2] {
    ["qwen35", "qwen4"].map(|name| {
        Tokenizer::from_metadata(&metadata(|m| {
            set(m, "tokenizer.ggml.pre", Value::String(name.into()));
        }))
        .unwrap()
    })
}

/// The text of each of `text`'s tokens under `tokenizer`.
fn pieces(tokenizer: &Tokenizer, text: &str) -> Vec<String> {
    let tokens = tokenizer.encode(text).unwrap();
    let mut decoder = tokenizer.decoder();
    tokens.iter().map(|&t| decoder.push(t).unwrap()).collect()
}

/// Qwen splits each digit apart, where DeepSeek-V4.1 keeps runs of up to three; the fixture's
/// merges join digits across that split.
#[test]
fn qwen_splits_every_digit_apart() {
    let text = "1234567 and 3.14159, 99999";
    let digits = |piece: &String| piece.chars().filter(char::is_ascii_digit).count();
    for qwen in qwen() {
        assert!(pieces(&qwen, text).iter().all(|p| digits(p) <= 1));
    }
    assert!(pieces(&TOKENIZER, text).iter().any(|p| digits(p) > 1));
}

/// Qwen keeps a run of letters of any script whole, where DeepSeek-V4.1 splits Han and kana
/// from the rest.
#[test]
fn qwen_keeps_a_run_of_letters_of_any_script_whole() {
    let text = "abc中文def";
    for qwen in qwen() {
        let pieces = pieces(&qwen, text);
        assert_eq!(pieces.concat(), text);
        assert!(pieces.iter().any(|p| p.contains('c') && p.contains('中')));
    }
    assert!(
        !pieces(&TOKENIZER, text)
            .iter()
            .any(|p| p.contains('c') && p.contains('中'))
    );
}

/// Qwen3.8-Flash-Next's tokenizer composes an accent written apart from its letter, and Qwen4's
/// reads the text as it is. A token written in the text stays whole in front of an accent.
#[test]
fn flash_next_composes_accents_around_whole_tokens() {
    let [flash_next, qwen4] = qwen();
    let encoded = |tokenizer: &Tokenizer, text| tokenizer.encode(text).unwrap();
    let (apart, composed) = ("cafe\u{301}", "caf\u{e9}");
    assert_eq!(encoded(&flash_next, apart), encoded(&flash_next, composed));
    assert_ne!(encoded(&qwen4, apart), encoded(&qwen4, composed));
    let mark = encoded(&flash_next, "<think>");
    assert_eq!(mark.len(), 1);
    assert_eq!(encoded(&flash_next, "<think>\u{338}")[0], mark[0]);
}

/// The fixture vocabulary under the pre-tokenizer `name`, as `change` leaves it.
fn named(name: &str, change: impl FnOnce(&mut Vec<(&'static str, Value)>)) -> Tokenizer {
    Tokenizer::from_metadata(&metadata(|m| {
        set(m, "tokenizer.ggml.pre", Value::String(name.into()));
        change(m);
    }))
    .unwrap()
}

/// The pieces that `tokenizer` splits `text` into before its merges.
fn split(tokenizer: &Tokenizer, text: &str) -> Vec<String> {
    let mut pieces = PreTokenizedString::from(text);
    let pre_tokenizer = tokenizer.encoder.get_pre_tokenizer().unwrap();
    pre_tokenizer.pre_tokenize(&mut pieces).unwrap();
    let splits = pieces.get_splits(OffsetReferential::Original, OffsetType::Byte);
    let of = |(_, (from, to), _): &(_, (usize, usize), _)| text[*from..*to].to_owned();
    splits.iter().map(of).collect()
}

/// Hy4.1 splits as DeepSeek does: numbers in threes from their start, and scripts without spaces as runs of their own.
#[test]
fn hy_splits_numbers_from_their_start() {
    let hy = named("hy_v4", |_| {});
    let pieces = ["In", " ", "202", "6", "年に说", " don", "'t", "!\n"];
    assert_eq!(split(&hy, &pieces.concat()), pieces);
}

/// GLM splits a number in threes from its start, an accent written apart from its letter, and what an
/// apostrophe shortens, and keeps line ends with the marks in front of them.
#[test]
fn glm_splits_numbers_from_their_start() {
    let glm = named("glm4", |_| {});
    for (text, pieces) in [
        ("1234567 12", &["123", "456", "7", " ", "12"][..]),
        ("They'LL see", &["They", "'LL", " see"]),
        ("cafe\u{301}s", &["cafe", "\u{301}s"]),
        ("x = a;//\n  y", &["x", " =", " a", ";//\n", " ", " y"]),
        ("中文abc", &["中文abc"]),
    ] {
        assert_eq!(split(&glm, text), pieces);
    }
}

/// Mistral 5 splits a number in threes from its end, words before a capital that follows a small
/// letter, and keeps slashes and line ends with the marks in front of them.
#[test]
fn mistral_splits_numbers_from_their_end_and_words_at_capitals() {
    let mistral = named("tekken-num3", |_| {});
    let split = |text| split(&mistral, text);
    assert_eq!(
        split("1234567 12 123"),
        ["1", "234", "567", " ", "12", " ", "123"]
    );
    assert_eq!(
        split("camelCase HTTPServer"),
        ["camel", "Case", " HTTPServer"]
    );
    assert_eq!(
        split("x = a;//\n  y"),
        ["x", " =", " a", ";//\n", " ", " y"]
    );
    assert_eq!(split("中文abc"), ["中文abc"]);
}

/// Mistral 5 and GLM take a piece that is a token as that token, where no merges lead to it.
#[test]
fn a_piece_that_is_a_token_is_taken_whole() {
    let unmerged = |m: &mut Vec<(&'static str, Value)>| {
        let mut tokens = VOCABULARY.tokens.clone();
        tokens.push("qzxj".into());
        let types = VOCABULARY.types.iter().copied().chain([1]);
        set(m, "tokenizer.ggml.tokens", strings(&tokens));
        set(
            m,
            "tokenizer.ggml.token_type",
            Value::Array(types.map(Value::I32).collect()),
        );
    };
    let whole = [TokenId(vocabulary_size())];
    for name in ["tekken-num3", "glm4"] {
        assert_eq!(named(name, unmerged).encode("qzxj").unwrap(), whole);
    }
    let merged = Tokenizer::from_metadata(&metadata(unmerged)).unwrap();
    assert!(merged.encode("qzxj").unwrap().len() > 1);
}

/// Token types mean the same whatever width of integers a file states them in.
#[test]
fn token_types_are_read_at_any_width() {
    let wide = Tokenizer::from_metadata(&metadata(|m| {
        let types = VOCABULARY
            .types
            .iter()
            .map(|&kind| Value::U64(u64::try_from(kind).unwrap()));
        set(
            m,
            "tokenizer.ggml.token_type",
            Value::Array(types.collect()),
        );
    }))
    .unwrap();
    let mut ids = (0..vocabulary_size()).map(TokenId);
    assert!(ids.all(|id| wide.is_control(id) == TOKENIZER.is_control(id)));
    let text = "a<think>b</think><|im_end|>c";
    assert_eq!(wide.encode(text).unwrap(), TOKENIZER.encode(text).unwrap());
}

/// `<think>` and `</think>` mark an answer's reasoning in its text: a vocabulary that types them
/// as control tokens shows and matches them whole as one that types them as its own does.
#[test]
fn reasoning_marks_are_text_under_either_type() {
    let marks = TOKENIZER.encode("<think></think>").unwrap();
    assert_eq!(marks.len(), 2);
    let retyped = Tokenizer::from_metadata(&metadata(|m| {
        let typed = |(id, &kind): (usize, &i32)| {
            let mark = marks.iter().any(|t| t.0 as usize == id);
            Value::I32(if mark { 3 } else { kind })
        };
        let all = VOCABULARY.types.iter().enumerate().map(typed).collect();
        set(m, "tokenizer.ggml.token_type", Value::Array(all));
    }))
    .unwrap();
    assert_eq!(retyped.encode("<think></think>").unwrap(), marks);
    assert!(marks.iter().all(|&mark| !retyped.is_control(mark)));
    let text = "a<think>b</think>c";
    assert_eq!(pieces(&retyped, text), pieces(&TOKENIZER, text));
}

/// The marks of a tool call are text in a vocabulary that types them as control tokens, so that the
/// answer's text shows where its calls are.
#[test]
fn the_marks_of_a_tool_call_are_text() {
    let (open, close) = (TokenId(738), TokenId(739));
    let renamed = Tokenizer::from_metadata(&metadata(|m| {
        let mut tokens = VOCABULARY.tokens.clone();
        tokens[open.0 as usize] = "<tool_call>".into();
        tokens[close.0 as usize] = "</tool_call>".into();
        set(m, "tokenizer.ggml.tokens", strings(&tokens));
    }))
    .unwrap();
    assert!(TOKENIZER.is_control(open) && TOKENIZER.is_control(close));
    assert_eq!(
        renamed.encode("<tool_call></tool_call>").unwrap(),
        [open, close]
    );
    assert!(!renamed.is_control(open) && !renamed.is_control(close));
    assert_eq!(
        pieces(&renamed, "<tool_call></tool_call>").concat(),
        "<tool_call></tool_call>"
    );
}

/// The control tokens are the ones the metadata types so, of the tokens matched whole in text.
#[test]
fn control_tokens_are_the_ones_the_metadata_types_so() {
    let control: Vec<u32> = (0..=vocabulary_size())
        .filter(|&id| TOKENIZER.is_control(TokenId(id)))
        .collect();
    assert_eq!(control, [0, 1, 2, 738, 739]);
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

/// A control token's text is the vocabulary's and reads back as the token; other tokens, those
/// matched whole in text among them, have none.
#[test]
fn a_control_tokens_text_reads_back_as_the_token() {
    for id in [0, 1, 2, 738, 739] {
        let text = TOKENIZER.control_text(TokenId(id)).unwrap();
        assert_eq!(text, VOCABULARY.tokens[id as usize]);
        assert_eq!(TOKENIZER.encode(&text).unwrap(), [TokenId(id)]);
    }
    assert_eq!(TOKENIZER.control_text(TokenId(740)), None);
    assert_eq!(TOKENIZER.control_text(TokenId(5)), None);
}
