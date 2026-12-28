use super::{
    Answer, Answers, Asked, DraftSource, Drafts, MaxContext, Named, NoGpuName, Note, OnAda,
    ordinals,
};
use crate::attention::kept::Precision;
use crate::engine::Slots;
use crate::gpu::Ordinal;
use crate::tokens::TokenCount;
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::num::{NonZeroU32, NonZeroUsize};

/// What a command line without options asks of a model on the GPU CUDA numbers 0.
pub fn nothing() -> Asked {
    Asked {
        tables: Vec::new(),
        loras: Vec::new(),
        cards: vec![Named::One(Ordinal(0))],
        expert_profile: None,
        profiles: None,
        expert_ram: None,
        free_memory: None,
        expert_bonus: None,
        drafts: Some(Drafts {
            from: DraftSource::Own,
            full_precision: false,
            card: None,
        }),
        slots: Slots(NonZeroUsize::MIN),
        max_context: None,
        cache_ram: None,
        cache_precision: None,
        f16_products: false,
        on_ada: OnAda::default(),
        rounded_connections: false,
        mmproj: None,
        #[cfg(feature = "share-weights")]
        shared_weights: None,
    }
}

/// The most tokens of a conversation that a model reads.
const CONTEXT: TokenCount = TokenCount(100);

/// A GPU is named by its number, or with the others by `all`.
#[test]
fn gpus_are_named_by_number_or_all() {
    assert_eq!("3".parse(), Ok(Named::One(Ordinal(3))));
    assert_eq!("all".parse(), Ok(Named::All));
    for wrong in ["", "-1", "one", "All"] {
        assert_eq!(wrong.parse::<Named>(), Err(NoGpuName), "{wrong}");
    }
}

proptest! {
    /// With `all` beside other names every usable GPU is used once: those named keep their places, and the rest
    /// stand where `all` does, in the order they are told.
    #[test]
    fn all_stands_for_the_gpus_not_named(
        usable in Just((0..6).map(Ordinal).collect::<Vec<_>>()).prop_shuffle(),
        named in prop::sample::subsequence((0..6).map(Ordinal).collect::<Vec<_>>(), 0..=6).prop_shuffle(),
        at in any::<prop::sample::Index>(),
    ) {
        let at = at.index(named.len() + 1);
        let mut names: Vec<Named> = named.iter().copied().map(Named::One).collect();
        names.insert(at, Named::All);
        let got = ordinals(&names, || Ok::<_, Infallible>(usable.clone())).unwrap();
        let rest: Vec<Ordinal> = usable.iter().copied().filter(|gpu| !named.contains(gpu)).collect();
        prop_assert_eq!(&got[..at], &named[..at]);
        prop_assert_eq!(&got[at..at + rest.len()], &rest[..]);
        prop_assert_eq!(&got[at + rest.len()..], &named[at..]);
        prop_assert_eq!(got.iter().collect::<BTreeSet<_>>().len(), usable.len());
    }

    /// What a model cannot act on of what is asked is left out and told once by the option's name, and
    /// what it acts on is kept as given. No option asks for the model's own layer, only for its precision.
    #[test]
    fn each_option_is_acted_on_or_told(acts in any::<[bool; 8]>(), own in any::<bool>(), full in any::<bool>()) {
        let from = if own { DraftSource::Own } else { DraftSource::File("drafter".into()) };
        let asked = Asked {
            drafts: Some(Drafts { from, full_precision: full, card: Some(Ordinal(2)) }),
            cache_precision: Some(Precision::Bytes),
            f16_products: true,
            on_ada: OnAda { kernels: true, fp8_products: true },
            mmproj: Some("encoder".into()),
            ..nothing()
        };
        let given = acts.map(|acts| if acts { Answer::Acts } else { Answer::Cannot("why") });
        let [drafter, draft_card, own_drafts, cache_precision, f16_products, ada, fp8_products, mmproj] = given;
        let answers = Answers {
            drafter,
            draft_card,
            own_drafts,
            cache_precision,
            f16_products,
            ada,
            fp8_products,
            mmproj,
        };
        let (kept, notes) = asked.clone().within(answers, CONTEXT);
        let [file, card, itself, precision, products, own_kernels, fp8, encoder] = acts;
        // Products in FP8 are kernels of Ada's own.
        let own_kernels = own_kernels || fp8;
        let drafting = if own { itself } else { file };
        let drafts = asked.drafts.filter(|_| drafting).map(|drafts| Drafts {
            card: drafts.card.filter(|_| card),
            ..drafts
        });
        prop_assert_eq!(kept.drafts, drafts);
        prop_assert_eq!(kept.cache_precision, precision.then_some(Precision::Bytes));
        prop_assert_eq!(kept.f16_products, products);
        prop_assert_eq!(kept.mmproj, encoder.then(|| "encoder".into()));
        prop_assert_eq!(kept.on_ada, OnAda { kernels: own_kernels, fp8_products: fp8 });
        let source = if own { "--full-drafter-precision" } else { "--drafter" };
        let options = [
            (drafting || (own && !full), source),
            (card || !drafting, "--draft-card"),
            (products, "--f16-products"),
            (fp8, "--fp8-products"),
            (own_kernels, "--ada"),
            (precision, "--cache-precision"),
            (encoder, "--mmproj"),
        ];
        let named: Vec<_> = notes.iter().map(|note| note.option).collect();
        let missed: Vec<_> = options.iter().filter(|(acts, _)| !acts).map(|(_, o)| *o).collect();
        prop_assert_eq!(named, missed);
        prop_assert_eq!(nothing().within(answers, CONTEXT).1, []);
    }
}

/// The answers of a model that acts on every option.
const ON_ALL: Answers = Answers {
    drafter: Answer::Acts,
    draft_card: Answer::Acts,
    own_drafts: Answer::Acts,
    cache_precision: Answer::Acts,
    f16_products: Answer::Acts,
    ada: Answer::Acts,
    fp8_products: Answer::Acts,
    mmproj: Answer::Acts,
};

/// Products in FP8 asked for without the kernels that make them do nothing, and the start names the option they need.
#[test]
fn fp8_products_need_adas_own_kernels() {
    let asked = Asked {
        on_ada: OnAda {
            kernels: false,
            fp8_products: true,
        },
        ..nothing()
    };
    let (kept, notes) = asked.within(ON_ALL, CONTEXT);
    assert_eq!(kept.on_ada, OnAda::default());
    let [note] = &notes[..] else {
        panic!("one note: {notes:?}");
    };
    assert_eq!(note.option, "--fp8-products");
    assert!(note.why.contains("--ada"), "{note}");
}

/// A cap on the context is kept where the model reads more tokens than that, and else told to do nothing.
#[test]
fn a_cap_that_the_model_never_reaches_is_told() {
    for (most, acts) in [(1, true), (99, true), (100, false), (101, false)] {
        let max_context = NonZeroU32::new(most).map(MaxContext);
        let asked = Asked {
            max_context,
            ..nothing()
        };
        let (kept, notes) = asked.within(ON_ALL, CONTEXT);
        assert_eq!(kept.max_context, max_context.filter(|_| acts), "{most}");
        let told = notes.iter().any(|note| note.option == "--max-context");
        assert_eq!(told, !acts, "{most}");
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
