use super::Model;
use crate::experts::places::{Places, Settings};
use crate::fixture::assert_close;
use crate::hy::config::Config;
use crate::hy::fixture::{LOGITS, PICTURED, TINY};
use crate::logits::{Logits, Needs};
use crate::lookup::given::Given;
use crate::tokens::{Position, TokenId};
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::LazyLock;

/// How far logits may be from the reference's: a key that rounds to its other neighbour in f16 moves them by 2e-3.
const TOLERANCE: f32 = 4e-3;

/// The tiny model on the CPU.
static MODEL: LazyLock<Model<'static>> = LazyLock::new(|| {
    let (files, config) = &*TINY;
    let places = Places::new(&[], Settings::default()).unwrap();
    Model::load_among(files, None, config.clone(), places).unwrap()
});

/// The same, whose n-grams know the token of a picture.
static SHOWN: LazyLock<Model<'static>> = LazyLock::new(|| {
    let (files, config) = &*TINY;
    let places = Places::new(&[], Settings::default()).unwrap();
    let picture = Some(PICTURED.picture);
    let config = Config {
        picture,
        ..config.clone()
    };
    Model::load_among(files, None, config, places).unwrap()
});

/// The logits of the model without pictures after each of `tokens`, fed as [`each_of`] does.
fn each(tokens: &[TokenId], lengths: &[usize]) -> Vec<f32> {
    each_of(&MODEL, (tokens, Given::default()), lengths)
}

/// The logits of `model` after each of `tokens`, some of which enter as rows `given`, fed in runs of `lengths` tokens, the
/// last of them again until none are left.
fn each_of(model: &Model, (tokens, given): (&[TokenId], Given), lengths: &[usize]) -> Vec<f32> {
    let mut sequence = model.sequence();
    sequence.give(given);
    let mut logits = Vec::new();
    let mut rest = tokens;
    let last = *lengths.last().unwrap();
    for length in lengths.iter().copied().chain(std::iter::repeat(last)) {
        if rest.is_empty() {
            break;
        }
        let (run, after) = rest.split_at(length.min(rest.len()));
        let each = model.forward_each(run, &mut sequence, Needs::All).unwrap();
        logits.extend(each.into_iter().flat_map(Logits::into_all));
        rest = after;
    }
    logits
}

/// The model gives the logits that Transformers gives, past the rows that the indexer picks and the window, with a pad
/// token among the others.
#[test]
fn logits_match_the_reference() {
    let (tokens, want) = &*LOGITS;
    let (_, config) = &*TINY;
    let window = config.window.0 as usize;
    assert!(
        tokens.len() > 2 * window.max(config.indexer.top_k),
        "long enough"
    );
    assert!(tokens.contains(&config.engram.pad), "a pad token");
    assert_close(&each(tokens, &[tokens.len()]), want, TOLERANCE, "at once");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// A picture's rows, which begin and end within groups, and the tokens after it give the logits that Transformers
    /// gives, however they are split into passes.
    #[test]
    fn a_picture_gives_the_logits_of_the_reference(lengths in vec(1_usize..40, 1..5)) {
        let shown = &*PICTURED;
        let got = each_of(&SHOWN, (&shown.tokens, shown.given.clone()), &lengths);
        assert_close(&got, &shown.logits, TOLERANCE, &format!("in runs of {lengths:?}"));
    }

    /// Tokens give the same logits however they are split into passes.
    #[test]
    fn passes_carry_on_where_the_last_ended(lengths in vec(1_usize..12, 1..8)) {
        let (tokens, want) = &*LOGITS;
        assert_close(&each(tokens, &lengths), want, TOLERANCE, &format!("in runs of {lengths:?}"));
    }

    /// A conversation cut back to a mark goes on as if the tokens after it had never been.
    #[test]
    fn a_marked_conversation_takes_other_tokens(kept in 1_usize..12, dropped in 1_usize..12) {
        let (tokens, want) = &*LOGITS;
        let mut sequence = MODEL.sequence();
        MODEL.forward(&tokens[..kept], &mut sequence).unwrap();
        sequence.mark(None).unwrap();
        let others: Vec<TokenId> = tokens[..dropped].iter().rev().copied().collect();
        MODEL.forward(&others, &mut sequence).unwrap();
        sequence.rewind(None, Position::after(kept)).unwrap();
        let got = MODEL.forward(&tokens[kept..], &mut sequence).unwrap();
        assert_close(&got, &want[want.len() - got.len()..], TOLERANCE, "after the mark");
    }
}
