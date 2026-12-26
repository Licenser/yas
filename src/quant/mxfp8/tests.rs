use super::{BYTES, VALUES, decoder, plain};
use proptest::collection::vec;
use proptest::prelude::*;

proptest! {
    /// This CPU's vectors give the bits that a value at a time gives, for every code and scale.
    #[test]
    fn vectors_decode_as_a_value_at_a_time(blocks in vec(vec(any::<u8>(), BYTES), 1..4)) {
        let bytes = blocks.concat();
        let [mut got, mut want] = [(); 2].map(|()| vec![0.0; blocks.len() * VALUES]);
        decoder()(&bytes, &mut got);
        plain(&bytes, &mut want);
        for (got, want) in got.iter().zip(&want) {
            prop_assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan());
        }
    }
}
