use super::{LEAST, Scores};
use crate::openai::{TokenLogprob, TopLogprobs};
use crate::tokenizer::fixture::{TOKENIZER, VOCABULARY};
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::Index;

fn scores(top: u32) -> Scores<'static> {
    Scores::new(&TOKENIZER, TopLogprobs::try_from(top).unwrap())
}

/// The bytes of each of `tokens`, in order.
fn bytes(tokens: &[TokenLogprob]) -> Vec<Vec<u8>> {
    let bytes = tokens.iter().map(|scored| scored.token.bytes.clone());
    bytes.map(Option::unwrap).collect()
}

/// The fixture's token for `text`.
fn token(text: &str) -> TokenId {
    let tokens = TOKENIZER.encode(text).unwrap();
    assert_eq!(tokens.len(), 1, "{text}");
    tokens[0]
}

/// The log probability of each token under the softmax of `logits`, summed token by token.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let total: f64 = logits.iter().map(|&logit| f64::from(logit).exp()).sum();
    let logprobs = logits.iter().map(|&logit| f64::from(logit) - total.ln());
    logprobs.collect()
}

/// Logits for the fixture's vocabulary, with ties and impossible tokens.
fn logits() -> impl Strategy<Value = Vec<f32>> {
    let logit = prop_oneof![
        8 => -20.0_f32..20.0,
        1 => Just(3.0_f32),
        1 => Just(f32::NEG_INFINITY),
    ];
    vec(logit, VOCABULARY.tokens.len()).prop_filter("a possible token", |logits| {
        logits.iter().any(|logit| logit.is_finite())
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// A token's score is its log softmax, and its place tells the likeliest tokens with theirs,
    /// the lower id first among equals.
    #[test]
    fn scores_are_the_log_softmax(logits in logits(), picked in any::<Index>(), top in 0..=20_u32) {
        let picked = picked.index(logits.len());
        let want = log_softmax(&logits);
        let scored = scores(top).score(TokenId(u32::try_from(picked).unwrap()), &logits);
        let mut order: Vec<usize> = (0..logits.len()).filter(|&i| logits[i].is_finite()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        order.truncate(top as usize);
        let told: Vec<_> = scored.top_logprobs.iter().chain([&scored.token]).collect();
        let order: Vec<usize> = order.into_iter().chain([picked]).collect();
        prop_assert_eq!(told.len(), order.len());
        for (told, id) in told.into_iter().zip(order) {
            let token = TokenId(u32::try_from(id).unwrap());
            let bytes = (!TOKENIZER.is_control(token)).then(|| TOKENIZER.bytes(token).unwrap());
            prop_assert_eq!(told.bytes.as_deref(), bytes);
            let want = want[id].max(f64::from(LEAST));
            prop_assert!((f64::from(told.logprob) - want).abs() < 1e-4, "{told:?}, expected {want}");
        }
    }
}

/// A token that steers the model is told by its name, and one that begins a character by its
/// bytes.
#[test]
fn tokens_are_told_by_name_or_by_bytes() {
    let character = TOKENIZER.encode("龦").unwrap();
    let mut logits = vec![0.0; VOCABULARY.tokens.len()];
    logits[TOKENIZER.eos().0 as usize] = 2.0;
    logits[character[0].0 as usize] = 1.0;
    let told = scores(2).score(token("a"), &logits).top_logprobs;
    assert_eq!(told[0].token, "<｜end▁of▁sentence｜>");
    assert_eq!(told[0].bytes, None);
    assert_eq!(told[1].token, "\u{FFFD}");
    let begins = TOKENIZER.bytes(character[0]).unwrap();
    assert_eq!(told[1].bytes.as_deref(), Some(begins));
}

/// A token is told once, with the first of its text that is sent; one whose text is left out is
/// not told, unless it wrote on after it.
#[test]
fn a_token_is_told_with_the_first_of_its_text_that_is_sent() {
    let logits = vec![0.0; VOCABULARY.tokens.len()];
    let mut scores = scores(0);
    // `..` is text, `99` and the first byte of `12` are left out, and `br` has no text yet.
    for text in ["..", "99", "12"] {
        scores.token(token(text), &logits, text.len());
    }
    scores.token(token("br"), &logits, 0);
    scores.read(2);
    scores.skip(3);
    scores.read(1);
    assert_eq!(bytes(&scores.tell(1)), [b".."]);
    assert!(scores.tell(1).is_empty(), "a token is told once");
    assert_eq!(bytes(&scores.tell(1)), [b"12"]);
    scores.wrote(2);
    scores.read(2);
    assert_eq!(bytes(&scores.tell(2)), [b"br"]);
}

/// The token that ends a turn writes no text, so none is told with it.
#[test]
fn a_control_token_is_not_told() {
    let logits = vec![0.0; VOCABULARY.tokens.len()];
    let mut scores = scores(0);
    scores.token(token("<｜User｜>"), &logits, 0);
    scores.token(token("br"), &logits, 2);
    scores.read(2);
    assert_eq!(bytes(&scores.tell(2)), [b"br"]);
}
