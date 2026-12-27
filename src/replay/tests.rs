use super::{Hash, Logits, Replay, draft_everywhere, from_bytes, greedy, replay, to_bytes};
use crate::chat::ChatTemplate;
use crate::drafting::Pass;
use crate::gpu::own_of_each_architecture;
use crate::logits::Needs;
use crate::model::fixture::{
    BEGIN, END, deepseek41, deepseek41_files, drafts_of, ids, on_each, thinker,
};
use crate::model::{Drafting, Model};
use crate::payoff::Phase;
use crate::prompt::Prompt;
use crate::prompt::form::Form;
use crate::qwen4::config::Config;
use crate::qwen4::fixture::{LEVELS, VOCAB, among, tiny};
use crate::tokens::{TokenCount, TokenId};
use proptest::collection::vec;
use proptest::prelude::*;
use std::slice;
use std::sync::{Arc, LazyLock};
use yas_plan::units::StepTokens;

/// A form whose answers may reason, between [`BEGIN`] and [`END`].
static FORM: LazyLock<Form> = LazyLock::new(|| {
    let template = ChatTemplate::new(String::new(), "", "").unwrap();
    Form::of(&template, Arc::new(thinker()))
});

/// A prompt of the ids `raw`.
fn prompt(raw: &[u32]) -> Prompt {
    Prompt {
        text: String::new(),
        tokens: ids(raw),
        users: Vec::new(),
    }
}

/// Replays `answer` to the prompt of most tests, its logits hashed.
fn hashed(model: &Model, drafting: Option<&Drafting>, answer: &[TokenId]) -> Replay {
    let prompt = prompt(&[2, 3, 4, 5, 6]);
    replay(model, drafting, &prompt, &FORM, answer, Logits::Hash(&[])).unwrap()
}

/// A model replaying its own greedy answer times every token of it and picks as the answer did at
/// every step, up to a token of another answer.
#[test]
fn a_models_own_greedy_answer_replays_in_agreement_at_every_step() {
    on_each(|tiny| {
        let model = &tiny.model;
        let prompt = prompt(&[2, 3, 4, 5, 6]);
        let replayed = |answer: &[TokenId]| {
            replay(
                model,
                None,
                &prompt,
                &FORM,
                answer,
                Logits::Read(Needs::Greedy),
            )
            .unwrap()
        };
        let answer = greedy(model, &prompt.tokens, TokenCount(6));
        assert_eq!(answer.len(), 6);
        let own = replayed(&answer);
        assert_eq!(own.steps.len(), answer.len());
        assert_eq!((own.agreed, own.greedy), (TokenCount(6), TokenCount(6)));
        assert_eq!(own.hashes, Vec::new());
        let mut other = answer.clone();
        other[2] = another(answer[2]);
        let other = replayed(&other);
        assert_eq!(other.greedy, TokenCount(2));
        assert!((2..6).contains(&other.agreed.0), "{:?}", other.agreed);
    });
}

/// The steps of a replay teach a model on a card what steps take, as those of an answer do.
#[test]
fn a_replay_times_the_steps_of_its_model() {
    let gguf = tiny(LEVELS, VOCAB);
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let experts = config.layers.len() * config.moe.experts;
    for gpu in own_of_each_architecture() {
        let model = among(&gguf, slice::from_ref(&gpu), false, experts / 2, 0);
        let model = Model::Qwen4(Box::new(model));
        let places = model.places();
        places.steps_of_up_to(StepTokens::ONE);
        places.on_trial(|| {
            let prompt = prompt(&[2]);
            let answer = greedy(&model, &prompt.tokens, TokenCount(16));
            assert!(!places.steps_are_timed());
            replay(
                &model,
                None,
                &prompt,
                &FORM,
                &answer,
                Logits::Read(Needs::Greedy),
            )
            .unwrap();
        });
        assert!(places.steps_are_timed());
    }
}

/// A replay and a decoding that drafts from every token begin as a server's answer does: from then on plans
/// alone move experts in steps.
#[test]
fn replays_begin_as_answers_do() {
    let files = deepseek41_files();
    let (prompt, answer) = (prompt(&[2, 3, 4, 5, 6]), ids(&[7, 8]));
    let replayed = |model: &Model| {
        replay(
            model,
            None,
            &prompt,
            &FORM,
            &answer,
            Logits::Read(Needs::Greedy),
        )
        .unwrap();
    };
    let drafted = |model: &Model| {
        draft_everywhere(model, None, &prompt, &FORM, &answer).unwrap();
    };
    let decodings: [&dyn Fn(&Model); 2] = [&replayed, &drafted];
    for decode in decodings {
        let model = deepseek41(&files, &[]).model;
        assert!(!model.places().moves_by_plans());
        decode(&model);
        assert!(model.places().moves_by_plans());
    }
}

/// Any token but `token`.
fn another(token: TokenId) -> TokenId {
    TokenId(token.0.checked_sub(1).unwrap_or(1))
}

/// Replays of one answer hash the same logits after the prompt and after every step, decoded with
/// drafts or without; an answer that differs at a token hashes as the first did up to that token's
/// step, and otherwise from there.
#[test]
fn replays_hash_the_logits_after_the_prompt_and_after_every_step() {
    on_each(|tiny| {
        let (model, plain) = (&tiny.model, None);
        let answer = greedy(model, &ids(&[2, 3, 4, 5, 6]), TokenCount(6));
        let first = hashed(model, plain, &answer);
        assert_eq!(first.hashes.len(), 1 + answer.len());
        let waits = first.waits.as_ref().map(Vec::len);
        assert!(waits.is_none_or(|waits| waits == 1 + answer.len()));
        let again = hashed(model, plain, &answer);
        assert_eq!(again.hashes, first.hashes);
        let drafts = drafts_of(model, tiny.drafter.as_ref(), true);
        let drafted = hashed(model, drafts.as_ref(), &answer);
        assert!(drafted.drafts.read > 0, "{:?}", drafted.drafts);
        assert_eq!(drafted.hashes, first.hashes);
        assert_eq!(first.passes, []);
        let (drafts, passes) = (drafted.drafts, &drafted.passes);
        let sum = |of: fn(&Pass) -> usize| passes.iter().map(of).sum::<usize>();
        assert_eq!(passes.len(), drafts.steps);
        assert_eq!(
            (sum(|pass| pass.read), sum(|pass| pass.kept)),
            (drafts.drafted, drafts.kept)
        );
        assert_eq!(passes.len() + drafts.kept, answer.len());
        let mut elsewhere = answer.clone();
        elsewhere[3] = another(answer[3]);
        let other = hashed(model, plain, &elsewhere);
        assert_eq!(other.hashes[..4], first.hashes[..4]);
        assert_ne!(other.hashes[4], first.hashes[4]);
        assert_ne!(Hash::all(&other.hashes), Hash::all(&first.hashes));
    });
}

/// Each step tells what the answer does after its token: it reasons up to the mark that closes its
/// reasoning.
#[test]
fn each_step_tells_whether_the_answer_reasons_after_it() {
    on_each(|tiny| {
        let answer = [BEGIN, TokenId(7), TokenId(8), END, TokenId(9)];
        let drafts = drafts_of(&tiny.model, tiny.drafter.as_ref(), true);
        let replayed = hashed(&tiny.model, drafts.as_ref(), &answer);
        let phases = replayed.steps.iter().map(|step| step.phase);
        let (reasons, says) = (Phase::Thinking, Phase::Answer);
        assert!(phases.eq([reasons, reasons, reasons, says, says]));
    });
}

/// The hash stays the one it was, as builds of yas are compared by it.
#[test]
fn a_hash_is_fnv_1a_of_the_bits() {
    assert_eq!(Hash::of(&[]).to_string(), "cbf29ce484222325");
    assert_eq!(Hash::of(&[1.0, -2.0]).to_string(), "08332700d86b6fed");
    assert_ne!(
        Hash::of(&[0.0]),
        Hash::of(&[-0.0]),
        "the bits, not the values"
    );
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

/// Every token of the answer begins a step that drafts, and none of the drafts is kept, as each is taken
/// back.
#[test]
fn drafting_everywhere_begins_a_step_with_every_token() {
    on_each(|tiny| {
        let (model, prompt) = (&tiny.model, prompt(&[2, 3, 4, 5, 6]));
        let answer = greedy(model, &prompt.tokens, TokenCount(6));
        let drafts = drafts_of(model, tiny.drafter.as_ref(), true);
        let drafts = draft_everywhere(model, drafts.as_ref(), &prompt, &FORM, &answer).unwrap();
        assert_eq!((drafts.steps, drafts.kept), (answer.len(), 0));
        assert_eq!(drafts.read, answer.len());
    });
}
