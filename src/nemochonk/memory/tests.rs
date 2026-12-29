use super::{state_bytes, token_bytes};
use crate::gpu::own_of_each_architecture;
use crate::logits::Needs;
use crate::nemochonk::fixture::{EXPERTS, FLOATING, LEVELLED, among, on_each};
use crate::nemochonk::moe::FEW;
use crate::sequence::MARKS;
use crate::tokens::{Position, TokenId};
use std::slice;

/// The tokens of the pass measured.
const PASS: usize = 1024;

/// Memory of a pass that the count of its tokens leaves out: the lists its launches read.
const LISTS: usize = 2 << 20;

/// A pass holds no more memory than is counted for its tokens, and not much less, whatever its
/// matrices are stored as and whether the next-token layer reads along.
#[test]
fn a_pass_holds_what_is_counted_for_its_tokens() {
    for (kinds, gguf, drafts) in [("levels", &*LEVELLED, false), ("floats", &*FLOATING, true)] {
        for gpu in own_of_each_architecture() {
            let model = among(gguf, slice::from_ref(&gpu), drafts, 3 * EXPERTS, 0);
            let mut sequence = model.sequence();
            let rows = Position::after(2 * PASS);
            sequence.make_room(Some(&gpu), rows).unwrap();
            model.forward(&[TokenId(7); 40], &mut sequence).unwrap();
            let text = vec![TokenId(7); PASS];
            let (_, held) = gpu.held_by(|| model.forward(&text, &mut sequence).unwrap());
            let counted = text.len() * token_bytes(model.config(), drafts);
            let on = gpu.architecture();
            let what = format!("{on:?}, {kinds}, drafts {drafts}: {held:?} of {counted}");
            assert!(held.0 <= counted + LISTS, "{what}");
            assert!(held.0 > counted / 2, "{what}");
        }
    }
}

/// A sequence holds beside its rows, which lie apart from others' pages, no more than is counted for its
/// states, with as many marks as it keeps and after a pass that can be taken back inside.
#[test]
fn a_sequence_holds_what_is_counted_for_its_states() {
    on_each(|model| {
        let gpu = model.gpu();
        let mut sequence = model.sequence().on(None);
        for _ in 0..=MARKS {
            (model.forward_each(&[TokenId(7); FEW], &mut sequence, Needs::All)).unwrap();
            assert!(sequence.mark(Some(gpu)).unwrap());
        }
        let rows = sequence.room() * model.config().row_bytes(true).0;
        let (held, counted) = (sequence.bytes().0, state_bytes(model.config(), true) + rows);
        let what = format!("{:?}: {held} of {counted}", gpu.architecture());
        assert!(held <= counted + LISTS, "{what}");
        assert!(held > counted / 2, "{what}");
    });
}
