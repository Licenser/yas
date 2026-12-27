use super::{Half, decoder_in};
use crate::instructions::Runnable;
use half::{bf16, f16};

/// Every set decodes each of the 65,536 codes to the bits that `half` gives, and the few after its last vector.
#[test]
fn every_code_decodes_alike() {
    let codes: Vec<u16> = (0..=u16::MAX).chain(0..7).collect();
    let bytes: Vec<u8> = codes.iter().flat_map(|code| code.to_le_bytes()).collect();
    for of in [Half::F16, Half::BF16] {
        let want = codes.iter().map(|code| match of {
            Half::F16 => f16::from_bits(*code).to_f32().to_bits(),
            Half::BF16 => bf16::from_bits(*code).to_f32().to_bits(),
        });
        let want: Vec<u32> = want.collect();
        for on in Runnable::all() {
            let Some(decode) = decoder_in(*on, of) else {
                continue;
            };
            let mut got = vec![0.0; codes.len()];
            decode(&bytes, &mut got);
            let same = got.iter().map(|x| x.to_bits()).eq(want.iter().copied());
            assert!(same, "{of:?} in {}", on.set());
        }
    }
}
