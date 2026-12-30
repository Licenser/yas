use super::{Copies, Drafting, StepCosts};
use crate::machine::Drafter;
use crate::units::{Belief, Seconds, Tokens};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn costs(plain: f64, each: f64) -> StepCosts {
    StepCosts(
        (0..5)
            .map(|more| Seconds::ms(plain + each * f64::from(more)))
            .collect(),
    )
}

fn drafter(first: f64, further: f64) -> Drafter {
    Drafter {
        first: Seconds::ms(first),
        further: Seconds::ms(further),
    }
}

/// Drafts that never hit are left to tests, which take about a hundredth of the time.
#[test]
fn drafts_that_miss_are_left_to_tests() {
    let mut drafting = Drafting::default();
    let (costs, drafter) = (costs(10.0, 1.0), drafter(3.0, 0.0));
    let sure = [Belief(0.9); 4];
    let mut drafted = Vec::new();
    for step in 0..3000 {
        if let Some(choice) = drafting.choose(costs.clone(), drafter) {
            drafting.drafted(Some(&choice), &sure, choice.reads(sure), 0);
            drafted.push(step);
        } else {
            drafting.rested(Seconds::ms(10.0));
        }
    }
    // A test loses the 3 ms of the drafter, a hundredth of 30 steps.
    let late = drafted.iter().filter(|step| **step >= 2000).count();
    assert!((30..=36).contains(&late), "{late} tests in 1000 steps");
}

/// The share of `steps` that draft, on a text whose drafts hit `rate` times as often as their chances say.
fn drafts_on(drafting: &mut Drafting, rate: f64, steps: usize, rng: &mut StdRng) -> f64 {
    let (costs, drafter) = (costs(10.0, 2.0), drafter(3.0, 0.0));
    let mut drafted = 0;
    for _ in 0..steps {
        let Some(choice) = drafting.choose(costs.clone(), drafter) else {
            drafting.rested(Seconds::ms(10.0));
            continue;
        };
        let chance = rng.random_range(0.6..1.0);
        let read = choice.reads([Belief(chance)]);
        let hits = usize::from(rng.random_bool(chance * rate)).min(read);
        drafting.drafted(Some(&choice), &[Belief(chance)], read, hits);
        drafted += 1;
    }
    f64::from(drafted) / steps as f64
}

/// Where the text turns to one whose drafts hit a fifth as often as said, most steps leave them within some tens.
#[test]
fn a_text_that_drafts_worse_is_soon_left() {
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..50 {
        let mut drafting = Drafting::default();
        assert!(drafts_on(&mut drafting, 1.0, 300, &mut rng) > 0.9);
        drafts_on(&mut drafting, 0.2, 40, &mut rng);
        let late = drafts_on(&mut drafting, 0.2, 100, &mut rng);
        assert!(late < 0.6, "{late} of the steps draft");
    }
}

/// Drafts whose reading costs more, as more of their experts lie off the card, are read no further.
#[test]
fn dearer_drafts_are_read_no_further() {
    let mut rng = StdRng::seed_from_u64(7);
    for _ in 0..500 {
        let mut chance = 1.0;
        let chances: Vec<Belief> = (0..4)
            .map(|_| {
                chance *= rng.random_range(0.0..1.0);
                Belief(chance)
            })
            .collect();
        let reads = |each| {
            let choice = Drafting::default().choose(costs(10.0, each), drafter(1.0, 0.5));
            choice.unwrap().reads(chances.clone())
        };
        let each = rng.random_range(0.0..10.0);
        let dearer = each + rng.random_range(0.0..10.0);
        assert!(reads(dearer) <= reads(each), "{each} {dearer} {chances:?}");
    }
}

/// `drafts` copied after a match of `matched` tokens.
fn copied(matched: u32, drafts: usize) -> Copies {
    Copies {
        matched: Tokens(matched),
        drafts,
    }
}

/// Copied drafts that hit are read as far as they go; those that miss are read at a quarter of the steps at most, but
/// never left for good.
#[test]
fn copied_drafts_that_miss_are_left_and_tried_again() {
    let (costs, drafter) = (costs(10.0, 2.0), drafter(3.0, 0.5));
    for matched in [4, 8, 16, 32] {
        let mut drafting = Drafting::default();
        let copied = copied(matched, 4);
        for _ in 0..100 {
            let read = drafting.alone(&costs, drafter, copied);
            drafting.copied(copied.matched, read, read);
        }
        assert_eq!(drafting.alone(&costs, drafter, copied), 4, "{matched}");
        let mut steps = Vec::new();
        for step in 0..1000 {
            let read = drafting.alone(&costs, drafter, copied);
            drafting.copied(copied.matched, read, 0);
            steps.extend((read > 0).then_some(step));
        }
        let late = steps.iter().filter(|step| **step >= 500).count();
        assert!(
            (1..=500 / 4).contains(&late),
            "{late} tries in 500 steps after {matched}"
        );
    }
}

/// A longer match, a cheaper read and a drafter whose tokens take longer each have no fewer copied drafts read.
#[test]
fn surer_and_cheaper_copies_are_read_no_less() {
    let mut rng = StdRng::seed_from_u64(11);
    for _ in 0..500 {
        let mut drafting = Drafting::default();
        let each = rng.random_range(0.0..10.0);
        let (matched, drafts) = (rng.random_range(4..40), rng.random_range(0..6));
        let read = |drafting: &Drafting, each, matched| {
            drafting.alone(
                &costs(10.0, each),
                drafter(1.0, 0.5),
                copied(matched, drafts),
            )
        };
        let first = read(&drafting, each, matched);
        assert!(first <= drafts.min(4));
        assert!(first <= read(&drafting, each, matched + rng.random_range(0..9)));
        assert!(first <= read(&drafting, each * rng.random_range(0.0..1.0), matched));
        let quick = drafting.choose(costs(10.0, each), drafter(1.0, 0.5));
        drafting.drafted(quick.as_ref(), &[Belief(0.99); 4], 4, 4);
        assert!(first >= read(&drafting, each, matched), "{each} {matched}");
    }
}

/// Copied drafts go on after the drafter's only where it reads some, no further than a step reads, and the further the
/// surer the drafter is of the last.
#[test]
fn copied_drafts_go_on_from_sure_ones() {
    let choice = (Drafting::default().choose(costs(10.0, 2.0), drafter(1.0, 0.5))).unwrap();
    let on = |chance: f64, read| choice.reads_on(read, &[Belief(chance); 4], copied(32, 9));
    assert_eq!(on(0.95, 0), 0);
    for read in 1..=4 {
        assert_eq!(on(0.95, read), 4 - read);
        assert_eq!(on(0.05, read), 0);
        assert!((1..10).all(|tenth| {
            let chance = f64::from(tenth) / 10.0;
            on(chance, read) <= on(chance + 0.09, read)
        }));
    }
}
