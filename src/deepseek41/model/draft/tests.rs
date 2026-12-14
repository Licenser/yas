use super::{Draft, Drafter};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::model::Model;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::plan::Readers;

/// The tiny model and its drafter.
fn tiny<'a>(tiny: &'a Reference, draft: &'a Reference) -> (Model<'a>, Drafter<'a>) {
    let config = tiny.config();
    let model = Model::load(
        tiny.gguf(),
        config.clone(),
        &[],
        Readers::default(),
        TokenCount(64),
        None,
    );
    let model = model.unwrap();
    let drafter = Drafter::load(draft.gguf(), &config, model.vocab(), Readers::default()).unwrap();
    (model, drafter)
}

/// The reference's tokens.
fn tokens(reference: &Reference) -> Vec<TokenId> {
    let ids = reference.ints("model.tokens").into_iter();
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// The drafts of the tiny drafter, its windows filled one position at a time from the reference's
/// inputs, or `prefilled` at once first: one from each position after the first, its anchor the
/// token after the position.
fn drafts(drafter: &Drafter, model: &Model, prefilled: usize) -> Vec<Draft> {
    let reference = Reference::open("dspark.gguf");
    let hidden = reference.floats("draft.hidden");
    let tokens = tokens(&Reference::open("model.gguf"));
    let width = hidden.len() / tokens.len();
    let mut memory = drafter.memory();
    drafter.remember(&hidden[..prefilled * width], Position(0), &mut memory);
    let mut drafts = Vec::new();
    for p in prefilled..tokens.len() {
        drafter.remember(
            &hidden[p * width..(p + 1) * width],
            position(p),
            &mut memory,
        );
        if p >= 1 && p + 1 < tokens.len() {
            drafts.push(drafter.draft(model, tokens[p + 1], position(p), &memory));
        }
    }
    drafts
}

fn position(p: usize) -> Position {
    Position(u32::try_from(p).unwrap())
}

/// Fed the reference's inputs to the target layers, the stages draft the reference's tokens with
/// its logits, Markov bias included, and its confidences; windows filled from many positions at
/// once draft as those filled one at a time.
#[test]
fn stages_draft_what_the_reference_drafts() {
    let (tiny_model, draft_model) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let (model, drafter) = tiny(&tiny_model, &draft_model);
    let reference = Reference::open("dspark.gguf");
    let got = drafts(&drafter, &model, 0);
    let tokens: Vec<i32> = got
        .iter()
        .flat_map(|d| &d.tokens)
        .map(|t| i32::try_from(t.0).unwrap())
        .collect();
    let block = got[0].tokens.len();
    let want: Vec<i32> = (reference.ints("draft.tokens").chunks_exact(block + 1))
        .flat_map(|draft| draft[1..].to_vec())
        .collect();
    assert_eq!(tokens, want);
    let logits: Vec<f32> = got.iter().flat_map(|d| d.logits.iter().copied()).collect();
    assert_close(&logits, &reference.floats("draft.logits"), 4e-6, "logits");
    let confidence: Vec<f32> = got
        .iter()
        .flat_map(|d| d.confidence.iter().copied())
        .collect();
    assert_close(
        &confidence,
        &reference.floats("draft.confidence"),
        4e-6,
        "confidence",
    );
    // Eleven positions at once pass the window of four.
    let prefilled = drafts(&drafter, &model, 11);
    let bits = |drafts: &[Draft]| -> Vec<u32> {
        drafts
            .iter()
            .flat_map(|d| d.logits.iter().map(|l| l.to_bits()))
            .collect()
    };
    assert_eq!(bits(&prefilled), bits(&got[got.len() - prefilled.len()..]));
}
