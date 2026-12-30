use super::{BYTES, VALUES, decoder_in, each_scale};
use crate::instructions::Runnable;
use crate::quant::f8_e4m3;
use proptest::collection::vec;
use proptest::prelude::*;

proptest! {
    /// Each set that this CPU runs gives the bits of a code's value times its scale, for every code and scale.
    #[test]
    fn vectors_decode_as_a_value_at_a_time(blocks in vec(vec(any::<u8>(), BYTES), 1..4)) {
        let bytes = blocks.concat();
        let [mut got, mut want] = [(); 2].map(|()| vec![0.0; blocks.len() * VALUES]);
        each_scale(&bytes, &mut want, |scale, codes, values| {
            *values = codes.map(|code| f8_e4m3(code) * scale);
        });
        for on in Runnable::all() {
            let Some(decode) = decoder_in(*on) else {
                continue;
            };
            decode(&bytes, &mut got);
            for (got, want) in got.iter().zip(&want) {
                let alike = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
                prop_assert!(alike, "{}", on.set());
            }
        }
    }
}
