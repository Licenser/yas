use super::{Answer, Answers, Asked, DraftSource, Drafts, Note};
use crate::engine::Slots;
use crate::gpu::{Bytes, Ordinal};
use proptest::prelude::*;
use std::array;
use std::num::NonZeroUsize;

/// What a command line without options asks of a model on the GPU CUDA numbers 0.
pub fn nothing() -> Asked {
    Asked {
        tables: Vec::new(),
        cards: vec![Ordinal(0)],
        expert_profile: None,
        learned_profile: None,
        expert_ram: None,
        expert_bonus: None,
        drafts: None,
        slots: Slots(NonZeroUsize::MIN),
        cache_ram: Bytes(0),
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

/// Everything a command line can ask of a model, drafting with the network `from`.
fn everything(from: DraftSource) -> Asked {
    Asked {
        cards: vec![Ordinal(1), Ordinal(0)],
        expert_profile: Some("profile".into()),
        learned_profile: Some("learned".into()),
        expert_ram: Some(Bytes(7)),
        expert_bonus: Some("0.5".parse().unwrap()),
        drafts: Some(drafts(from)),
        ..nothing()
    }
}

/// `answers` in the order of the fields.
fn answers(answers: [Answer; 9]) -> Answers {
    let [
        more_cards,
        expert_profile,
        learned_profile,
        expert_ram,
        expert_bonus,
        drafter,
        draft_card,
        drafter_out,
        own_drafts,
    ] = answers;
    Answers {
        more_cards,
        expert_profile,
        learned_profile,
        expert_ram,
        expert_bonus,
        drafter,
        draft_card,
        drafter_out,
        own_drafts,
    }
}

proptest! {
    /// What a model cannot act on is left out and told once by the option's name, and what it acts
    /// on, in full or in part, is kept as given.
    #[test]
    fn each_option_is_acted_on_or_told(acts in any::<[bool; 9]>(), own in any::<bool>()) {
        let from = if own { DraftSource::Own } else { DraftSource::File("drafter".into()) };
        let asked = everything(from);
        let given = acts.map(|acts| if acts { Answer::Acts } else { Answer::Cannot("why") });
        let (kept, notes) = asked.clone().within(answers(given));
        let [cards, profile, learned, ram, bonus, file, card, out, itself] = acts;
        prop_assert_eq!(&kept.cards[..], &asked.cards[..if cards { 2 } else { 1 }]);
        prop_assert_eq!(kept.expert_profile, asked.expert_profile.filter(|_| profile));
        prop_assert_eq!(kept.learned_profile, asked.learned_profile.filter(|_| learned));
        prop_assert_eq!(kept.expert_ram, asked.expert_ram.filter(|_| ram));
        prop_assert_eq!(kept.expert_bonus.is_some(), bonus);
        let drafting = if own { itself } else { file };
        let drafts = asked.drafts.filter(|_| drafting).map(|drafts| Drafts {
            card: drafts.card.filter(|_| card),
            out: drafts.out.filter(|_| out),
            ..drafts
        });
        prop_assert_eq!(kept.drafts, drafts);
        let source = if own { "--own-drafts" } else { "--drafter" };
        let options = [
            (cards, "--gpu beyond its first card"),
            (profile, "--expert-profile"),
            (learned, "--learned-profile"),
            (ram, "--expert-ram"),
            (bonus, "--expert-bonus"),
            (drafting, source),
            (card || !drafting, "--draft-card"),
            (out || !drafting, "--drafter-out"),
        ];
        let mut named: Vec<_> = notes.iter().map(|note| note.option).collect();
        let mut missed: Vec<_> = options.iter().filter(|(acts, _)| !acts).map(|(_, o)| *o).collect();
        named.sort_unstable();
        missed.sort_unstable();
        prop_assert_eq!(named, missed);
    }
}

/// An option given is told where the model acts on a part of it; what is not given is not told.
#[test]
fn only_options_given_are_told() {
    let partly = answers(array::from_fn(|_| Answer::Partly("how")));
    let (kept, notes) = everything(DraftSource::Own).within(partly);
    assert_eq!(kept.expert_ram, Some(Bytes(7)));
    assert_eq!(notes.len(), 8);
    assert_eq!(notes[0].to_string(), "--gpu beyond its first card: how");
    let cannot = answers(array::from_fn(|_| Answer::Cannot("why")));
    let (_, notes) = nothing().within(cannot);
    assert_eq!(notes, []);
    let no_ram = Asked {
        expert_ram: Some(Bytes(0)),
        ..nothing()
    };
    assert_eq!(no_ram.within(cannot).1, []);
    let note = Note {
        option: "--tables",
        partly: false,
        why: "why",
    };
    assert_eq!(note.to_string(), "--tables does nothing: why");
}
