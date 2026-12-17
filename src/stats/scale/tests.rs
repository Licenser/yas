use super::{LEAST, NAMES, Step};
use proptest::prelude::*;

/// An even share is on the same step in layers of any number of experts.
#[test]
fn an_even_share_is_the_same_step_for_any_number_of_experts() {
    for experts in [1_u32, 8, 60, 128, 256, 384] {
        let even = f64::from(experts).recip();
        // The middle of a step, as the share at its edge rounds to either side.
        let step = |times: f64| Step::of(even * times, experts as usize);
        assert_eq!(step(0.0), Step(0));
        assert_eq!(step(0.05), Step(1));
        assert_eq!(step(0.5), Step(3));
        assert_eq!(step(2.0), Step(4));
        assert_eq!(step(20.0), Step(6));
    }
}

proptest! {
    /// More picks are never a colder step, and each step has a name.
    #[test]
    fn a_hotter_expert_is_on_no_colder_step(
        shares in (0.0..=1.0_f64, 0.0..=1.0_f64),
        experts in 1..1000_usize,
    ) {
        let (less, more) = (shares.0.min(shares.1), shares.0.max(shares.1));
        let (less, more) = (Step::of(less, experts), Step::of(more, experts));
        prop_assert!(less.0 <= more.0 && more.0 < NAMES.len());
    }
}

/// The names tell the shares their steps begin at.
#[test]
fn each_name_tells_where_its_step_begins() {
    for (least, name) in LEAST.iter().zip(&NAMES[2..]) {
        assert!(name.starts_with(&least.to_string()), "{name}: {least}");
    }
}
