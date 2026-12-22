use super::{KeepsHeads, KeptHeads, Precision};
use crate::gpu::Bytes;

/// A family with a layer of two heads of 256, and one of three of 64 where it drafts.
struct Made(Precision);

impl KeepsHeads for Made {
    fn kept(&self, drafts: bool) -> impl Iterator<Item = KeptHeads> {
        let layers = [
            KeptHeads { heads: 2, dim: 256 },
            KeptHeads { heads: 3, dim: 64 },
        ];
        layers.into_iter().take(1 + usize::from(drafts))
    }

    fn precision(&self) -> Precision {
        self.0
    }
}

/// The memory plan goes by these bytes: the keys and values of every layer, a scale for each 32 values in 8 bits.
#[test]
fn a_position_takes_the_bytes_of_its_precision() {
    let taken = |precision| [false, true].map(|drafts| Made(precision).kept_bytes(drafts));
    let trunk = 2 * 2 * 512;
    assert_eq!(
        taken(Precision::Halves),
        [Bytes(trunk), Bytes(trunk + 2 * 3 * 128)]
    );
    let trunk = 2 * 2 * (256 + 16);
    assert_eq!(
        taken(Precision::Bytes),
        [Bytes(trunk), Bytes(trunk + 2 * 3 * (64 + 4))]
    );
}
