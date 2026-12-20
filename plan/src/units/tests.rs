use super::{Measured, Rate, Rates};

/// An amount goes at the rate of the doubling it lies in, or of the nearest that was measured, the
/// lower of two as near.
#[test]
fn an_amount_goes_at_the_nearest_rate_measured() {
    let rate = |from: u64| Measured {
        from,
        rate: Rate(from as f64),
    };
    let rates = Rates([2, 8, 64].map(rate).to_vec());
    let at = |amount| rates.at(amount).0 as u64;
    let expected = [
        (0, 2),
        (1, 2),
        (2, 2),
        (3, 2),
        (4, 2),
        (7, 2),
        (8, 8),
        (15, 8),
        (16, 8),
        (32, 64),
        (1000, 64),
    ];
    for (amount, from) in expected {
        assert_eq!(at(amount), from, "{amount}");
    }
}
