use super::fixture::{Tiny, ids, on_each};
use super::{Model, Sequence};
use crate::gpu::{Bytes, own_of_each_architecture};
use crate::logits::Needs;
use crate::nemochonk;
use crate::tokens::{Position, TokenId};
use std::ops::Range;
use std::slice;

/// Runs `check` with a tiny model of each architecture: `DeepSeek`'s on the CPU, Qwen4's on the GPUs
/// and Mistral's on one.
fn of_each_architecture(check: impl Fn(&Model)) {
    on_each(|Tiny { model, .. }| check(model));
    let experts = 3 * nemochonk::fixture::EXPERTS;
    for gpu in own_of_each_architecture().take(1) {
        let (files, gpus) = (&nemochonk::fixture::LEVELLED_LOGIT, slice::from_ref(&gpu));
        let model = nemochonk::fixture::among(files, gpus, true, experts, 0);
        println!("with Mistral's model");
        check(&Model::NemoChonk(Box::new(model)));
    }
}

/// Reads `tokens` in one pass that gives a row for each, as drafts are read, and cuts it at `to`.
fn read_and_cut(model: &Model, tokens: &[TokenId], sequence: &mut Sequence, to: Position) {
    let cut = match (model, sequence) {
        (Model::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
            model.forward_each(tokens, sequence);
            model.cut(sequence, to)
        }
        (Model::Qwen4(model), Sequence::Qwen4(sequence)) => {
            model.forward_each(tokens, sequence, Needs::All).unwrap();
            model.cut(sequence, to)
        }
        (Model::NemoChonk(model), Sequence::NemoChonk(sequence)) => {
            model.forward_each(tokens, sequence, Needs::All).unwrap();
            model.cut(sequence, to)
        }
        _ => unreachable!("a sequence of another model"),
    };
    assert!(cut.unwrap(), "inside the last pass");
}

/// A sequence whose drafts were refused gives the same logits from there on whether it stays, goes to
/// host memory and back, whole or a part at a time, or is marked and goes back to the mark.
#[test]
fn a_cut_sequence_goes_on_alike_where_it_stays_and_where_it_was_saved_or_marked() {
    let tokens = ids(&[3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let kept = 4;
    of_each_architecture(|model| {
        let read = |sequence: &mut Sequence, at: Range<usize>| -> Vec<u32> {
            let logits = model.forward(&tokens[at], sequence).unwrap();
            logits.into_iter().map(f32::to_bits).collect()
        };
        let cut_after_drafts = || {
            let mut sequence = model.sequence();
            read(&mut sequence, 0..3);
            read_and_cut(model, &tokens[3..7], &mut sequence, Position::after(kept));
            sequence
        };
        let goes_on =
            |sequence: &mut Sequence| [kept..6, 6..7, 7..tokens.len()].map(|at| read(sequence, at));
        let want = goes_on(&mut cut_after_drafts());

        let mut saved = cut_after_drafts();
        let copy = model.saved(&mut saved).unwrap();
        assert!(goes_on(&mut saved) == want, "beside its copy");
        assert!(
            goes_on(&mut model.restore(copy).unwrap()) == want,
            "saved whole"
        );

        let mut saved = cut_after_drafts();
        while model
            .save_piece(&mut saved, Bytes(1 << 12))
            .unwrap()
            .is_some()
        {}
        let copy = model.saved(&mut saved).unwrap();
        assert!(
            goes_on(&mut model.restore(copy).unwrap()) == want,
            "saved in parts"
        );

        let mut marked = cut_after_drafts();
        model.mark(&mut marked).unwrap();
        read(&mut marked, kept..8);
        let back = model.rewind(&mut marked, Position::after(kept)).unwrap();
        assert_eq!(back, Some(Position::after(kept)));
        assert!(goes_on(&mut marked) == want, "marked");
    });
}
