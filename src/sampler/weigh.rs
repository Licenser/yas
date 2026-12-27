//! The weights of many tokens at once, to the bits that `f32::exp` gives.
//!
//! The polynomial is `expf`'s in Arm's Optimized Routines, which glibc's is too, under their MIT licence in
//! `third_party/arm/LICENSE`.

#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};

/// How many tokens are weighed at once.
#[cfg(target_arch = "x86_64")]
const AT_ONCE: usize = 16;

/// Turns each logit of `candidates` into its weight: `exp((logit - max) / temperature)`, 0 for NaN.
pub(super) fn weigh(candidates: &mut [(f32, u32)], max: f32, temperature: f32) {
    weigh_in(Runnable::latest(), candidates, max, temperature);
}

/// [`weigh`] as compiled for a set of this CPU.
fn weigh_in(on: Runnable, candidates: &mut [(f32, u32)], max: f32, temperature: f32) {
    let rest = match on.set() {
        InstructionSet::Portable => candidates,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(
            // TODO: AVX-512.
            X86::Avx2 | X86::AvxVnni | X86::Avx512 | X86::Avx512Vnni | X86::Avx512Vbmi,
        ) => {
            let (runs, rest) = candidates.as_chunks_mut();
            // SAFETY: the CPU has AVX2 and FMA.
            unsafe { avx2::weigh(runs, max, temperature) };
            rest
        }
    };
    for (weight, _) in rest {
        *weight = one(*weight, max, temperature);
    }
}

/// The weight of a token of `logit`.
pub(super) fn one(logit: f32, max: f32, temperature: f32) -> f32 {
    ((logit - max) / temperature).exp().max(0.0)
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::AT_ONCE;
    use std::array;
    use std::f64::consts::LOG2_E;
    use std::sync::LazyLock;

    /// The parts of a doubling whose powers of 2 are in the table.
    const PARTS: usize = 32;

    /// Parts in each power of e.
    const PER_E: f64 = LOG2_E * 32.0;

    /// The polynomial for 2 to the power of a part's fraction, in parts.
    const CUBIC: [f64; 3] = [
        f64::from_bits(0x3fac_6af8_4b91_2394) / (32.0 * 32.0 * 32.0),
        f64::from_bits(0x3fce_bfce_50fa_c4f3) / (32.0 * 32.0),
        f64::from_bits(0x3fe6_2e42_ff0c_52d6) / 32.0,
    ];

    /// Added to a number, leaves it rounded to an integer in the lowest bits.
    const ROUND: f64 = f64::from_bits(0x4338_0000_0000_0000);

    /// Below this the weight is 0 in f32.
    const LEAST: f32 = -150.0;

    /// Where a count of parts lies so that whole doublings add to an f64's exponent.
    const EXPONENT: u32 = 52 - PARTS.ilog2();

    /// The bits of 2 to the power of each part, less those that adding the parts to the exponent brings.
    static POWERS: LazyLock<[u64; PARTS]> = LazyLock::new(|| {
        let mut powers = [0; PARTS];
        for (part, power) in (0_u32..).zip(&mut powers) {
            let exact = (f64::from(part) / 32.0).exp2();
            *power = exact.to_bits() - (u64::from(part) << EXPONENT);
        }
        powers
    });

    #[target_feature(enable = "avx2,fma")]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an index is taken within the table, and a weight is rounded to f32"
    )]
    pub(super) fn weigh(runs: &mut [[(f32, u32); AT_ONCE]], max: f32, temperature: f32) {
        let powers = &*POWERS;
        for run in runs {
            let weights: [f32; AT_ONCE] = array::from_fn(|at| {
                let x = f64::from(((run[at].0 - max) / temperature).max(LEAST));
                let rounded = x.mul_add(PER_E, ROUND);
                let parts = rounded.to_bits();
                let rest = x.mul_add(PER_E, -(rounded - ROUND));
                let power = powers[parts as usize % PARTS].wrapping_add(parts << EXPONENT);
                let [cube, square, slope] = CUBIC;
                let high = cube.mul_add(rest, square);
                let fraction = high.mul_add(rest * rest, slope.mul_add(rest, 1.0));
                (fraction * f64::from_bits(power)) as f32
            });
            for ((logit, _), weight) in run.iter_mut().zip(weights) {
                *logit = weight;
            }
        }
    }
}
