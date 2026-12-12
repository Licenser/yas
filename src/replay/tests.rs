use super::{from_bytes, greedy, replay, to_bytes};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::tokens::{TokenCount, TokenId};
use crate::weights::plan::Readers;
use proptest::collection::vec;
use proptest::prelude::*;

/// The reference's first tokens, as a prompt.
fn prompt(reference: &Reference) -> Vec<TokenId> {
    let ids = reference.ints("model.tokens").into_iter().take(8);
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// A model replaying its own greedy answer times every token of it and picks as the answer did at
/// every step; an answer that starts elsewhere disagrees at its first step.
#[test]
fn a_models_own_greedy_answer_replays_in_agreement_at_every_step() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(
        tiny.gguf(),
        tiny.config(),
        &[],
        Readers::default(),
        TokenCount(64),
        None,
    );
    let model = model.unwrap();
    let prompt = prompt(&Reference::open("model.gguf"));
    let answer = greedy(&model, &prompt, TokenCount(6));
    assert_eq!(answer.len(), 6);
    let replayed = replay(&model, &prompt, &answer);
    assert_eq!(replayed.steps.len(), answer.len());
    assert_eq!(replayed.agreed, TokenCount(6));
    let mut elsewhere = answer.clone();
    elsewhere[0] = TokenId(answer[0].0.checked_sub(1).unwrap_or(1));
    let replayed = replay(&model, &prompt, &elsewhere);
    assert!(replayed.agreed.0 < 6, "{:?}", replayed.agreed);
}

proptest! {
    /// Tokens written as bytes read back as they were; bytes that are not whole tokens read as none.
    #[test]
    fn tokens_read_back_from_their_bytes(ids in vec(any::<u32>(), 0..64), cut in 1_usize..4) {
        let tokens: Vec<TokenId> = ids.into_iter().map(TokenId).collect();
        let bytes = to_bytes(&tokens);
        prop_assert_eq!(from_bytes(&bytes), Some(tokens.clone()));
        let ragged = &bytes[..bytes.len().saturating_sub(cut)];
        prop_assert_eq!(from_bytes(ragged).is_none(), !tokens.is_empty());
    }
}
