use super::{
    Answer, Answers, Asked, DraftSource, Drafts, FreeVram, FreeVramError, MaxContext, Named,
    NoGpuName, Note, Roundings, Steers, opened, ordinals, unused_on,
};
use crate::attention::kept::Precision;
use crate::engine::Slots;
use crate::gpu::{Bytes, BytesError, Ordinal, OwnKernels};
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
        free_vram: Vec::new(),
        expert_bonus: None,
        steers: Steers::Named,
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
        own_kernels: OwnKernels::default(),
        held: Vec::new(),
        fp8_products: false,
        rounded_connections: false,
        roundings: Roundings::Listed,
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

/// Memory is left unused on the GPU that is named, or without a name on each that is not named beside it.
#[test]
fn memory_is_left_on_one_gpu_or_on_all() {
    let left = |texts: &[&str]| {
        let free = texts.iter().map(|text| text.parse::<FreeVram>().unwrap());
        let free: Vec<_> = free.collect();
        [0, 1].map(|gpu| unused_on(&free, Ordinal(gpu)))
    };
    let [mb, gb] = [300_000_000, 1_000_000_000].map(|bytes| Some(Bytes(bytes)));
    assert_eq!(left(&[]), [None, None]);
    assert_eq!(left(&["1=300MB", "0=1GB"]), [gb, mb]);
    assert_eq!(left(&["1=300MB"]), [None, mb]);
    assert_eq!(left(&["300MB"]), [mb, mb]);
    assert_eq!(left(&["1=1GB", "300MB"]), [mb, gb]);
    assert_eq!(left(&["all=300MB", "1=1GB"]), [mb, gb]);
    assert_eq!(left(&["1=300MB", "1=1GB"]), [None, gb]);
    for (wrong, error) in [
        ("1=300", FreeVramError::Size(BytesError::Unit)),
        ("300", FreeVramError::Size(BytesError::Unit)),
        ("1=", FreeVramError::Size(BytesError::Amount)),
        ("=300MB", FreeVramError::Gpu(NoGpuName)),
        ("one=300MB", FreeVramError::Gpu(NoGpuName)),
    ] {
        assert_eq!(wrong.parse::<FreeVram>(), Err(error), "{wrong}");
    }
}

/// A GPU that another program filled keeps no model from the rest, unless it was named or is the only one.
#[test]
fn full_gpus_are_left_out_unless_named() {
    let open = |Ordinal(gpu)| match gpu {
        1 => Err("full"),
        2 => Ok((Bytes(1), gpu)),
        _ => Ok((Bytes(9), gpu)),
    };
    let of = |gpus: &[usize], named: &[usize]| {
        let gpus = gpus.iter().copied().map(Ordinal);
        opened(gpus, |Ordinal(gpu)| named.contains(&gpu), open, Bytes(1))
    };
    assert_eq!(of(&[0, 1, 2, 3], &[]), Ok(vec![0, 3]));
    assert_eq!(of(&[1, 2, 3], &[]), Ok(vec![3]));
    assert_eq!(of(&[0, 1, 2, 3], &[2]), Ok(vec![0, 2, 3]));
    assert_eq!(of(&[0, 1, 2, 3], &[1]), Err("full"));
    assert_eq!(of(&[2], &[]), Ok(vec![2]));
    assert_eq!(of(&[1], &[]), Err("full"));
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
    /// what it acts on is kept as given. No option asks for the model's own layer, only for its precision, and ways to
    /// round that were allowed all at once are told only where none applies.
    #[test]
    fn each_option_is_acted_on_or_told(
        acts in any::<[bool; 8]>(),
        own in any::<bool>(),
        full in any::<bool>(),
        any_rounding in any::<bool>(),
    ) {
        let from = if own { DraftSource::Own } else { DraftSource::File("drafter".into()) };
        let asked = Asked {
            drafts: Some(Drafts { from, full_precision: full, card: Some(Ordinal(2)) }),
            cache_precision: Some(Precision::Bytes),
            f16_products: true,
            own_kernels: OwnKernels { ada: false, blackwell: false, rdna4: false },
            fp8_products: true,
            roundings: if any_rounding { Roundings::Any } else { Roundings::Listed },
            mmproj: Some("encoder".into()),
            ..nothing()
        };
        let given = acts.map(|acts| if acts { Answer::Acts } else { Answer::Cannot("why") });
        let [drafter, draft_card, own_drafts, cache_precision, f16_products, no_ada, fp8_products, mmproj] = given;
        let answers = Answers {
            drafter,
            draft_card,
            own_drafts,
            cache_precision,
            f16_products,
            no_ada,
            fp8_products,
            mmproj,
        };
        let (kept, notes) = asked.clone().within(answers, CONTEXT);
        let [file, card, itself, precision, products, no_ada, fp8, encoder] = acts;
        // Ada and RDNA 4 cards multiply in FP8 by kernels of their own.
        let no_ada = no_ada || fp8;
        let drafting = if own { itself } else { file };
        let drafts = asked.drafts.filter(|_| drafting).map(|drafts| Drafts {
            card: drafts.card.filter(|_| card),
            ..drafts
        });
        prop_assert_eq!(kept.drafts, drafts);
        prop_assert_eq!(kept.cache_precision, precision.then_some(Precision::Bytes));
        prop_assert_eq!(kept.f16_products, products);
        prop_assert_eq!(kept.mmproj, encoder.then(|| "encoder".into()));
        prop_assert_eq!(kept.own_kernels, OwnKernels { ada: !no_ada, blackwell: false, rdna4: !no_ada });
        prop_assert_eq!(kept.fp8_products, fp8);
        let source = if own { "--full-drafter-precision" } else { "--drafter" };
        let options = [
            (drafting || (own && !full), source),
            (card || !drafting, "--draft-card"),
            (products || any_rounding, "--with-scissors=f16"),
            (fp8 || any_rounding, "--with-scissors=fp8"),
            (products || fp8 || !any_rounding, "--with-scissors"),
            (no_ada, "--no-ada"),
            (no_ada, "--no-rdna4"),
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
    no_ada: Answer::Acts,
    fp8_products: Answer::Acts,
    mmproj: Answer::Acts,
};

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

/// Picks that were to be steered without a known bonus are told of, but not in a model without experts where every way
/// was allowed at once.
#[test]
fn picks_without_a_bonus_are_told_of() {
    let told = |steers, bonus: Option<&str>, roundings, experts| {
        let asked = Asked {
            steers,
            expert_bonus: bonus.map(|bonus| bonus.parse().unwrap()),
            roundings,
            ..nothing()
        };
        asked.unsteered(experts).is_some()
    };
    for roundings in [Roundings::Any, Roundings::Listed] {
        assert!(told(Steers::Known, None, roundings, true));
        assert!(!told(Steers::Known, Some("0.1"), roundings, true));
        assert!(!told(Steers::Named, None, roundings, true));
        assert_eq!(
            told(Steers::Known, None, roundings, false),
            roundings == Roundings::Listed
        );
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
