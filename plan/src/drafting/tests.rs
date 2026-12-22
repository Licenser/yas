use super::{Drafting, StepCosts};
use crate::machine::Drafter;
use crate::units::{Belief, Seconds};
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
