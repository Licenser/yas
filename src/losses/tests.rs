use super::{Chances, Mean, Nats, Norm, Reader, Reading, Search, Text, WORTH, steps};
use crate::chat::ChatTemplate;
use crate::model::fixture::{BEGIN, END, deepseek41, deepseek41_files, drafts_of, ids, thinker};
use crate::prompt::Prompt;
use crate::prompt::form::Form;
use crate::stats::MsPerToken;
use proptest::collection::vec;
use proptest::prelude::*;
use std::convert::Infallible;
use std::sync::Arc;

/// The divergence of the chances of `ours` from those of `theirs`, over every token.
fn whole(ours: &[f32], theirs: &[f32]) -> f64 {
    let (our, their) = (Norm::of(ours), Norm::of(theirs));
    let each = ours.iter().zip(theirs);
    each.map(|(&ours, &theirs)| our.ln(ours).exp() * (our.ln(ours) - their.ln(theirs)))
        .sum()
}

/// The logits of two models at a place.
fn two() -> impl Strategy<Value = Vec<(f32, f32)>> {
    vec((-20.0_f32..20.0, -20.0_f32..20.0), 2..40)
}

proptest! {
    /// Chances are the softmax of the logits.
    #[test]
    fn chances_add_up_to_one(logits in vec(-30.0_f32..30.0, 1..60)) {
        let norm = Norm::of(&logits);
        let sum: f64 = logits.iter().map(|&logit| norm.ln(logit).exp()).sum();
        prop_assert!((sum - 1.0).abs() < 1e-9, "{sum}");
    }

    /// With every token kept, two models lie as far apart as their whole divergence.
    #[test]
    fn all_tokens_tell_the_whole_divergence(both in two()) {
        let (ours, theirs): (Vec<_>, Vec<_>) = both.into_iter().unzip();
        let (got, want) = (Chances::of(&ours, ours.len()).apart(&theirs), whole(&ours, &theirs));
        prop_assert!((got - want).abs() <= 1e-6 * want.max(1.0), "{got}, not {want}");
    }

    /// The likeliest tokens tell no more than that and never less than nothing, so a loss is never made up.
    #[test]
    fn the_likeliest_tokens_tell_no_more_than_the_whole(both in two(), kept in 1_usize..40) {
        let (ours, theirs): (Vec<_>, Vec<_>) = both.into_iter().unzip();
        let (got, most) = (Chances::of(&ours, kept).apart(&theirs), whole(&ours, &theirs));
        prop_assert!((-1e-9..=most + 1e-6 * most.max(1.0)).contains(&got), "{got} of {most}");
    }

    /// A model does not lie apart from itself, to the bit.
    #[test]
    fn the_same_logits_are_not_apart(logits in vec(-20.0_f32..20.0, 1..60), kept in 1_usize..60) {
        prop_assert!(Chances::of(&logits, kept).apart(&logits).abs() < 1e-12);
    }
}

#[test]
fn a_mean_tells_its_standard_error() {
    let mean = Mean::of(&[1.0, 2.0, 3.0, 4.0]);
    assert!((mean.nats.0 - 2.5).abs() < 1e-12);
    assert!((mean.error.0 - (5.0_f64 / 3.0 / 4.0).sqrt()).abs() < 1e-12);
}

/// A model on the CPU reads every token of all texts, and the same again when nothing about it changed, with drafts and
/// without; another text in the place of one surprises it otherwise.
#[test]
fn a_model_read_twice_foresees_the_same() {
    let files = deepseek41_files();
    let tiny = deepseek41(&files, &[]);
    let form = Form::of(
        &ChatTemplate::new(String::new(), "", "").unwrap(),
        Arc::new(thinker()),
    );
    let text = |prompt: &[u32], answer: &[u32]| Text {
        prompt: Prompt {
            tokens: ids(prompt),
            ..Prompt::default()
        },
        answer: ids(answer),
    };
    let texts = [
        text(&[2, 3, 4], &[5, 6, 7, 8]),
        text(&[4, 2], &[3, 3, BEGIN.0, 9, END.0]),
    ];
    for with_drafts in [false, true] {
        let drafting = drafts_of(&tiny.model, tiny.drafter.as_ref(), with_drafts);
        let reader = Reader {
            model: &tiny.model,
            drafting: drafting.as_ref(),
            form: &form,
            texts: &texts,
        };
        let reference = reader.reference().unwrap();
        assert_eq!(reference.0.len(), 9);
        let again = reader.against(&reference).unwrap();
        assert!(again.apart.nats.0.abs() < 1e-12, "{:?}", again.apart);
        assert_eq!(again.texts.nats, Nats(0.0));
        let others = [
            text(&[2, 3, 4], &[8, 7, 6, 5]),
            text(&[4, 2], &[3, 3, BEGIN.0, 9, END.0]),
        ];
        let other = Reader {
            texts: &others,
            ..reader
        };
        let other = other.against(&reference).unwrap();
        assert!(other.apart.nats.0 > 0.0 && other.texts.nats != Nats(0.0));
    }
}

/// A reading that took `pace` milliseconds a token and lies `apart` nats from the reference.
fn reading(pace: f64, apart: f64) -> Reading {
    let mean = Mean {
        nats: Nats(apart),
        error: Nats(0.0),
    };
    Reading {
        pace: MsPerToken(pace),
        apart: mean,
        texts: mean,
    }
}

proptest! {
    /// Whatever bonuses do to a model, each is tried only after one that costs no more than it may, beyond what a second
    /// reading without one does, and that was worth it after the one before; the last such is kept.
    #[test]
    fn the_fastest_bonus_within_the_limit_is_kept(
        plain in (50.0_f64..150.0, 0.0_f64..0.02),
        with in vec((20.0_f64..150.0, 0.0_f64..0.2), 10),
        most in 0.0_f64..0.2,
    ) {
        let mut readings = with.iter().map(|&(pace, apart)| reading(pace, apart));
        let read = |_| Ok::<_, Infallible>(readings.next().unwrap());
        let Ok(search) = Search::run(&reading(plain.0, plain.1), Nats(most), steps(), read);
        let paces = [plain.0].into_iter().chain(search.tried.iter().map(|tried| tried.pace.0));
        let good = (search.tried.iter().zip(paces))
            .take_while(|(tried, before)| {
                tried.loss <= Nats(most) && tried.pace.0 < before * (1.0 - WORTH)
            })
            .count();
        prop_assert_eq!(search.tried.len(), (good + 1).min(with.len()));
        prop_assert_eq!(search.best, good.checked_sub(1).map(|last| search.tried[last]));
    }
}

/// What was tried is told a line each, with the one that is kept.
#[test]
fn a_search_is_told_as_a_table() {
    let mut readings = [reading(80.0, 0.013), reading(50.0, 0.06)].into_iter();
    let read = |_| Ok::<_, Infallible>(readings.next().unwrap());
    let Ok(search) = Search::run(&reading(100.0, 0.003), Nats(0.05), steps(), read);
    let want = "  bonus  tok/s  loss in nats a token
   none   10.0
    0.1   12.5  0.010  kept
    0.2   20.0  0.057";
    assert_eq!(search.to_string(), want);
}

/// A limit is a number from 0 up.
#[test]
fn a_limit_is_no_less_than_nothing() {
    assert_eq!("0.05".parse::<Nats>().unwrap(), Nats(0.05));
    assert_eq!("0".parse::<Nats>().unwrap(), Nats(0.0));
    for text in ["-0.1", "nan", "inf", "much"] {
        assert!(text.parse::<Nats>().is_err(), "{text}");
    }
}
