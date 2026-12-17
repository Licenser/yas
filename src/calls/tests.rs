use super::{Call, CallLog};
use crate::openai::FinishReason;
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::{TOKENIZER, tokenizer};
use crate::tokens::{TokenCount, TokenId};
use proptest::option;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, SystemTime};

/// The fixture's tokenizer, as a log shares it.
static SHARED: LazyLock<Arc<Tokenizer>> = LazyLock::new(|| Arc::new(tokenizer()));

/// Has the log at `path` record `calls`, and waits until it has.
fn record(path: &Path, calls: impl IntoIterator<Item = Call>) {
    let log = CallLog::open(path, Arc::clone(&SHARED)).unwrap();
    for call in calls {
        log.record(call);
    }
}

/// The text of `tokens` as the fixture's tokenizer decodes them.
fn decoded(tokens: &[TokenId]) -> String {
    let mut decoder = TOKENIZER.decoder();
    let mut text: String = (tokens.iter())
        .map(|&token| decoder.push(token).unwrap())
        .collect();
    text.push_str(&decoder.finish());
    text
}

/// A call with `prompt` and `answer`, the rest fixed.
fn call(prompt: &str, answer: &[TokenId]) -> Call {
    Call {
        at: SystemTime::UNIX_EPOCH,
        prompt: prompt.into(),
        kept: TokenCount(0),
        answer: answer.into(),
        finish: None,
        prefill: None,
        decode: None,
    }
}

/// The log's lines, each read as JSON.
fn lines(path: &Path) -> Vec<Value> {
    let written = fs::read_to_string(path).unwrap();
    assert!(written.is_empty() || written.ends_with('\n'), "{written:?}");
    written
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn finish() -> impl Strategy<Value = Option<(FinishReason, &'static str)>> {
    option::of(prop_oneof![
        Just((FinishReason::Stop, "stop")),
        Just((FinishReason::Length, "length")),
    ])
}

proptest! {
    /// A call is one line, whatever its prompt holds, with its time and durations in milliseconds
    /// and its answer both as text and as the ids the model holds.
    #[test]
    fn a_call_is_one_line_of_its_fields(
        prompt in any::<String>(),
        kept in any::<u32>(),
        answer in proptest::collection::vec(2..738_u32, 0..12),
        at in 0..4_000_000_000_000_u64,
        finish in finish(),
        prefill in option::of(0..10_000_000_u32),
        decode in option::of(0..10_000_000_u32),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("calls.jsonl");
        let answer: Vec<TokenId> = answer.into_iter().map(TokenId).collect();
        let call = Call {
            at: SystemTime::UNIX_EPOCH + Duration::from_millis(at),
            kept: TokenCount(kept),
            finish: finish.map(|(reason, _)| reason),
            prefill: prefill.map(|micros| Duration::from_micros(micros.into())),
            decode: decode.map(|micros| Duration::from_micros(micros.into())),
            ..call(&prompt, &answer)
        };
        record(&path, [call]);

        let ms = |micros: Option<u32>| micros.map(|micros| f64::from(micros) / 1000.0);
        let ids: Vec<u32> = answer.iter().map(|token| token.0).collect();
        prop_assert_eq!(lines(&path), vec![json!({
            "at": at,
            "prompt": prompt,
            "kept": kept,
            "answer": decoded(&answer),
            "answer_ids": ids,
            "finish": finish.map(|(_, name)| name),
            "prefill_ms": ms(prefill),
            "decode_ms": ms(decode),
        })]);
    }
}

/// Opening the log again appends to it, and a new log is readable by its owner alone, as it holds
/// every conversation.
#[test]
fn the_log_is_appended_to_and_kept_from_others() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("calls.jsonl");
    record(&path, [call("first", &[])]);
    let mode = fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    record(&path, [call("second", &[]), call("third", &[])]);
    let prompts: Vec<Value> = lines(&path)
        .into_iter()
        .map(|line| line["prompt"].clone())
        .collect();
    assert_eq!(prompts, ["first", "second", "third"]);
}
