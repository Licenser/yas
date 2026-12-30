use super::{DraftMemory, DraftSettings, Drafter};
use crate::drafting::{Drafts, Made};
use crate::experts::places::{Places, Settings};
use crate::fixture::assert_close;
use crate::hy::fixture::{BLOCKS, Block, DRAFTER, LOGITS, TINY};
use crate::hy::memory::Sequence;
use crate::hy::model::Model;
use crate::logits::Needs;
use crate::payoff::Plan;
use crate::sampler::greedy;
use crate::tokens::TokenId;
use std::sync::LazyLock;

/// How far chances may be from the reference's, by the keys that round to their other neighbour in f16.
const TOLERANCE: f32 = 2e-3;

/// The tiny model on the CPU, and its drafter.
static MODEL: LazyLock<(Model<'static>, Drafter<'static>)> = LazyLock::new(loaded);

fn loaded() -> (Model<'static>, Drafter<'static>) {
    let (files, config) = &*TINY;
    let places = Places::new(&[], Settings::default()).unwrap();
    let model = Model::load_among(files, None, config.clone(), places).unwrap();
    let drafter = Drafter::load(&DRAFTER, config, model.vocab(), None).unwrap();
    (model, drafter)
}

/// The drafts after the tokens of `sequence` and `block`'s first.
fn drafts(sequence: &mut Sequence, memory: &mut DraftMemory, block: &Block) -> Made {
    let (model, drafter) = &*MODEL;
    let most = block.drafts.len();
    let made = drafter.draft(
        model,
        sequence,
        block.anchor,
        most,
        &Plan::Count(most),
        memory,
    );
    made.unwrap().expect("drafts after a token that was read")
}

fn assert_drafts(made: &Made, block: &Block, how: &str) {
    let of = format!("after {} tokens {how}", block.read);
    assert_eq!(made.tokens, block.drafts, "{of}");
    assert_close(&made.chances, &block.chances, TOLERANCE, &of);
}

/// The drafts are the reference's where the model attends over all its keys and where it picks among them, after each place
/// in a group.
#[test]
fn drafts_match_the_reference() {
    let ((model, drafter), (tokens, _)) = (&*MODEL, &*LOGITS);
    for block in &*BLOCKS {
        let (mut sequence, mut memory) = (model.sequence(), drafter.memory());
        let read = &tokens[..block.read];
        let logits = drafter.read(model, &mut sequence, read, &mut memory);
        assert_eq!(
            greedy(&logits.unwrap()),
            block.anchor,
            "the token drafted from"
        );
        let made = drafts(&mut sequence, &mut memory, block);
        assert_drafts(&made, block, "read at once");
    }
}

/// A step whose first drafts hit leaves what the next drafts are made of, and the drafts' own keys change nothing.
#[test]
fn drafts_go_on_from_the_token_a_step_ends_at() {
    let ((model, drafter), (tokens, _)) = (&*MODEL, &*LOGITS);
    for block in &*BLOCKS {
        let (mut sequence, mut memory) = (model.sequence(), drafter.memory());
        let (before, step) = tokens[..block.read].split_at(block.read - 3);
        drafter
            .read(model, &mut sequence, before, &mut memory)
            .unwrap();
        drafts(&mut sequence, &mut memory, block);
        // The step reads two tokens more than stay.
        let read: Vec<TokenId> = [step, &[block.anchor; 2]].concat();
        let mut pass = drafter
            .pass(model, &mut sequence, &read, Needs::All)
            .unwrap();
        for row in 0..step.len() {
            drafter.take(&mut pass, row, &mut memory);
        }
        assert!(drafter.cut(model, &mut sequence, memory.next()).unwrap());
        let made = drafts(&mut sequence, &mut memory, block);
        assert_drafts(&made, block, "read in steps");
    }
}

/// Without a confidence head a draft's chance is its share of the softmax.
#[test]
fn chances_are_shares_without_a_confidence_head() {
    let (tokens, _) = &*LOGITS;
    let (model, mut drafter) = loaded();
    drafter.weights.confidence = None;
    let drafter = &drafter;
    for block in &*BLOCKS {
        let (mut sequence, mut memory) = (model.sequence(), drafter.memory());
        let read = &tokens[..block.read];
        drafter
            .read(&model, &mut sequence, read, &mut memory)
            .unwrap();
        let most = block.drafts.len();
        let plan = Plan::Count(most);
        let made = drafter.draft(
            &model,
            &mut sequence,
            block.anchor,
            most,
            &plan,
            &mut memory,
        );
        let made = made.unwrap().expect("drafts after a token that was read");
        assert_eq!(made.tokens, block.drafts);
        assert_close(
            &made.chances,
            &block.shares,
            TOLERANCE,
            &format!("after {}", block.read),
        );
    }
}

/// A drafter made for a model of other sizes is refused.
#[test]
fn a_drafter_of_another_model_is_refused() {
    let (_, config) = &*TINY;
    let mut other = config.clone();
    other.indexer.top_k *= 2;
    let read = |config| DraftSettings::from_metadata(DRAFTER.metadata(), config);
    assert!(read(config).is_ok());
    assert!(read(&other).is_err());
}
