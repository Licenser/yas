use super::{Form, KeepsRows, KeptRows, Precision};
use crate::gpu::Bytes;

/// A family with a layer of two heads of keys and two of values a position, and one that drafts, with a row
/// of its own rounding for each two positions.
struct Made(Precision);

impl KeepsRows for Made {
    fn kept(&self, drafts: bool) -> impl Iterator<Item = KeptRows> {
        let heads = KeptRows {
            per: 1,
            heads: 4,
            dim: 256,
            form: self.0.into(),
        };
        let own = KeptRows {
            per: 2,
            heads: 1,
            dim: 512,
            form: Form::Fours,
        };
        [heads, own].into_iter().take(1 + usize::from(drafts))
    }
}

/// The memory plan goes by these bytes: every layer's rows in their form, an unfinished group's too.
#[test]
fn positions_take_the_bytes_of_their_rows() {
    let taken = |precision, drafts| Made(precision).kept_bytes(drafts, 3);
    assert_eq!(taken(Precision::Halves, false), Bytes(3 * 4 * 512));
    assert_eq!(taken(Precision::Bytes, false), Bytes(3 * 4 * (256 + 16)));
    let own = 2 * (256 + 32);
    assert_eq!(taken(Precision::Halves, true), Bytes(3 * 4 * 512 + own));
}
