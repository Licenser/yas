use super::{BYTES, NONE, RUN, SHARED, VALUES, decoder_in, each_scale, plain_runs};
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
            let Some(forms) = decoder_in(*on) else {
                continue;
            };
            (forms.blocks)(&bytes, &mut got);
            for (got, want) in got.iter().zip(&want) {
                let alike = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
                prop_assert!(alike, "{}", on.set());
            }
        }
    }

    /// A run holds its codes' values times two to the power of its scale less 127, and 0 where the code or the scale
    /// stands for no number; each set gives the same.
    #[test]
    fn runs_decode_to_their_values(runs in vec(vec(any::<u8>(), RUN), 1..9)) {
        let bytes = runs.concat();
        let mut want = vec![0.0; runs.len() * SHARED];
        plain_runs(&bytes, &mut want);
        let own = |at: usize| {
            let run = &runs[at / SHARED];
            let code = f64::from(f8_e4m3(run[1 + at % SHARED]));
            let none = code.is_nan() || run[0] == NONE;
            let own = if none { 0.0 } else { code * 2_f64.powi(i32::from(run[0]) - 127) };
            // f32 has no value as large as the largest codes under the largest scales.
            #[expect(clippy::cast_possible_truncation, reason = "the nearest f32 is meant")]
            let own = own as f32;
            own
        };
        prop_assert_eq!(&want, &(0..want.len()).map(own).collect::<Vec<_>>());
        for on in Runnable::all() {
            let Some(forms) = decoder_in(*on) else {
                continue;
            };
            let mut got = vec![1.0; want.len()];
            (forms.runs)(&bytes, &mut got);
            prop_assert_eq!(&got, &want, "{}", on.set());
        }
    }
}
