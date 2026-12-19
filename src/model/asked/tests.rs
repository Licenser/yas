use super::{Answer, Answers, Asked, DraftSource, Drafts, Note};
use crate::engine::Slots;
use crate::gpu::Ordinal;
use proptest::prelude::*;
use std::num::NonZeroUsize;

/// What a command line without options asks of a model on the GPU CUDA numbers 0.
pub fn nothing() -> Asked {
    Asked {
        tables: Vec::new(),
        loras: Vec::new(),
        cards: vec![Ordinal(0)],
        expert_profile: None,
        learned_profile: None,
        expert_ram: None,
        free_memory: None,
        expert_bonus: None,
        drafts: None,
        slots: Slots(NonZeroUsize::MIN),
        cache_ram: None,
    }
}

/// The drafts of `from`, with every option beside them.
fn drafts(from: DraftSource) -> Drafts {
    Drafts {
        from,
        rule: Some("gated:1:0.5".parse().unwrap()),
        card: Some(Ordinal(2)),
        out: Some("3:256:4096".parse().unwrap()),
    }
}

proptest! {
    /// What a model cannot act on of its drafts is left out and told once by the option's name, and
    /// what it acts on is kept as given.
    #[test]
    fn each_option_is_acted_on_or_told(acts in any::<[bool; 4]>(), own in any::<bool>()) {
        let from = if own { DraftSource::Own } else { DraftSource::File("drafter".into()) };
        let asked = Asked { drafts: Some(drafts(from)), ..nothing() };
        let given = acts.map(|acts| if acts { Answer::Acts } else { Answer::Cannot("why") });
        let [drafter, draft_card, drafter_out, own_drafts] = given;
        let answers = Answers { drafter, draft_card, drafter_out, own_drafts };
        let (kept, notes) = asked.clone().within(answers);
        let [file, card, out, itself] = acts;
        let drafting = if own { itself } else { file };
        let drafts = asked.drafts.filter(|_| drafting).map(|drafts| Drafts {
            card: drafts.card.filter(|_| card),
            out: drafts.out.filter(|_| out),
            ..drafts
        });
        prop_assert_eq!(kept.drafts, drafts);
        let source = if own { "--own-drafts" } else { "--drafter" };
        let options = [
            (drafting, source),
            (card || !drafting, "--draft-card"),
            (out || !drafting, "--drafter-out"),
        ];
        let named: Vec<_> = notes.iter().map(|note| note.option).collect();
        let missed: Vec<_> = options.iter().filter(|(acts, _)| !acts).map(|(_, o)| *o).collect();
        prop_assert_eq!(named, missed);
        prop_assert_eq!(nothing().within(answers).1, []);
    }
}

/// A note says which option does nothing, and why.
#[test]
fn a_note_names_the_option_and_the_reason() {
    let note = Note {
        option: "--draft-card",
        why: "why",
    };
    assert_eq!(note.to_string(), "--draft-card does nothing: why");
}
