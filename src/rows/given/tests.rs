use super::{GIVEN_PICKS, GivenOrder, GivenRows, NO_PICK};
use crate::quant::Rounding;

/// A launch takes as many picks as it has room for and no more, so that more of them go to the GPU instead.
#[test]
fn a_launch_takes_as_many_picks_as_it_has_room_for() {
    for (picks, fits) in [
        (0, true),
        (1, true),
        (GIVEN_PICKS, true),
        (GIVEN_PICKS + 1, false),
    ] {
        let weights = || std::iter::repeat_n(0.5, picks);
        let roundings = std::iter::repeat_n(Rounding::Rotated, picks);
        assert_eq!(
            GivenRows::of(weights(), roundings).is_some(),
            fits,
            "{picks} rounded"
        );
        assert_eq!(
            GivenRows::of(weights(), []).is_some(),
            fits,
            "{picks} weights"
        );
        let order = (0..u32::MAX).take(picks);
        assert_eq!(GivenOrder::of(order).is_some(), fits, "{picks} in order");
    }
}

/// An order names the rows a place has numbers for, and goes to the GPU where it names one past them.
#[test]
fn an_order_names_every_row_it_gives() {
    let last = u32::from(NO_PICK) - 1;
    for (pick, fits) in [(0, true), (last, true), (last + 1, false), (300, false)] {
        assert_eq!(
            GivenOrder::of([0, u32::MAX, pick]).is_some(),
            fits,
            "row {pick}"
        );
    }
}
