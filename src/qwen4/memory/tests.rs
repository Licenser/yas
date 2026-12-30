use super::{Drafted, state_bytes, token_bytes};
use crate::attention::kept::Precision;
use crate::gpu::own_of_each_architecture;
use crate::logits::Needs;
use crate::qwen4::fixture::{FLOATS, LEVELS, VOCAB, keeping, tiny};
use crate::qwen4::model::Model;
use crate::qwen4::moe::FEW;
use crate::sequence::MARKS;
use crate::tokens::{Position, TokenId};

/// Memory of a pass that the count of its tokens leaves out: the lists its launches read.
const LISTS: usize = 2 << 20;

/// The tokens of the pass measured.
const PASS: usize = 1024;

/// A pass holds no more memory than is counted for its tokens, and not much less, whatever its
/// matrices are stored as and whether the next-token layer reads along.
#[test]
fn a_pass_holds_what_is_counted_for_its_tokens() {
    for (kinds, drafts) in [(LEVELS, false), (LEVELS, true), (FLOATS, true)] {
        let gguf = tiny(kinds, VOCAB);
        for gpu in own_of_each_architecture() {
            let model = Model::load(&gguf, std::slice::from_ref(&gpu), drafts, None).unwrap();
            let mut sequence = model.sequence();
            let rows = Position::after(2 * PASS);
            sequence.make_room(Some(&gpu), rows).unwrap();
            model.forward(&[TokenId(7); 40], &mut sequence).unwrap();
            let text = vec![TokenId(7); PASS];
            let (_, held) = gpu.held_by(|| model.forward(&text, &mut sequence).unwrap());
            let counted = text.len() * token_bytes(model.config(), drafts);
            let what = format!(
                "{:?}, {kinds:?}, drafts {drafts}: {held:?} of {counted}",
                gpu.architecture()
            );
            assert!(held.0 <= counted + LISTS, "{what}");
            assert!(held.0 > counted / 2, "{what}");
        }
    }
}

/// A sequence holds beside its rows, which lie apart from others' pages, no more than is counted for its
/// states, with as many marks as it keeps and after a pass that can be taken back inside.
#[test]
fn a_sequence_holds_what_is_counted_for_its_states() {
    let gguf = tiny(LEVELS, VOCAB);
    for gpu in own_of_each_architecture() {
        for kept in [Precision::Halves, Precision::Bytes] {
            let model = keeping(&gguf, &gpu, kept);
            let mut sequence = model.sequence().on(None);
            for _ in 0..=MARKS {
                (model.forward_each(&[TokenId(7); FEW], &mut sequence, Needs::All)).unwrap();
                assert!(sequence.mark(Some(&gpu)).unwrap());
            }
            let rows = sequence.room() * model.config().row_bytes(true).0;
            let (held, counted) = (
                sequence.bytes().0,
                state_bytes(model.config(), Drafted::Next) + rows,
            );
            let what = format!("{:?}, {kept:?}: {held} of {counted}", gpu.architecture());
            assert!(held <= counted + LISTS, "{what}");
            assert!(held > counted / 2, "{what}");
        }
    }
}
