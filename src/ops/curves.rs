//! Curves over many values at once, in plain steps that a compiler makes vectors of: every form gives the same bits.

#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LOG2_E};
use std::hint::black_box;
use std::sync::OnceLock;

/// Puts each value of its slice on a curve.
type Kernel = fn(&mut [f32]);

/// `e` to the power of `x`, within three units of the last place from -87 to 88, and as at the nearer of them beyond.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    /// Added to a number, leaves it rounded to an integer in the lowest bits.
    const ROUND: f32 = 12_582_912.0;
    /// The logarithm of 2 in two parts, the first short enough that its multiples are exact.
    const LN_2: [f32; 2] = [0.693_359_4, -2.121_944_4e-4];
    /// Those of a power series, the highest first.
    const FACTORS: [f32; 7] = [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ];
    let x = if x < 88.0 { x } else { 88.0 };
    let x = if x > -87.0 { x } else { -87.0 };
    let rounded = x * LOG2_E + ROUND;
    let doublings = rounded - ROUND;
    let rest = x - doublings * LN_2[0] - doublings * LN_2[1];
    let mut power = FACTORS[0];
    for factor in &FACTORS[1..] {
        power = power * rest + factor;
    }
    // One in f32, its exponent raised by the doublings.
    power * f32::from_bits((rounded.to_bits() << 23).wrapping_add(1.0_f32.to_bits()))
}

/// Puts each of `values` on the curve of GELU that a hyperbolic tangent comes near.
pub(crate) fn gelu_by_tanh(values: &mut [f32]) {
    static QUICKEST: OnceLock<Kernel> = OnceLock::new();
    let kernel = QUICKEST.get_or_init(|| {
        let mut values = [0.0; 1024];
        let forms = Runnable::forms(kernel_in);
        quickest::raced(HostKernel::Gelu, &forms, |kernel| {
            values.fill(1.0);
            kernel(black_box(&mut values));
        })
    });
    kernel(values);
}

/// The kernel compiled for a set of this CPU, unless that of an earlier set serves it too.
fn kernel_in(on: Runnable) -> Option<Kernel> {
    Some(match on.set() {
        InstructionSet::Portable => by_tanh,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            // SAFETY: the CPU has AVX.
            X86::Avx => |values| unsafe { vectors::avx(values) },
            // SAFETY: the CPU has AVX2.
            X86::Avx2 => |values| unsafe { vectors::avx2(values) },
            // SAFETY: the CPU has AVX-512.
            X86::Avx512 => |values| unsafe { vectors::avx512(values) },
            X86::Sse41
            | X86::AvxF16c
            | X86::AvxFma
            | X86::AvxVnni
            | X86::Avx512Vnni
            | X86::Avx512Vbmi => return None,
        },
    })
}

#[inline(always)]
fn by_tanh(values: &mut [f32]) {
    /// Twice what the tangent takes a value times.
    const STEEP: f32 = 2.0 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
    for value in values {
        let x = *value;
        // Half of one more than a tangent is one over one more than a power of e.
        *value = x / (1.0 + exp(-STEEP * (x + 0.044_715 * x * x * x)));
    }
}

#[cfg(target_arch = "x86_64")]
mod vectors {
    #[target_feature(enable = "avx")]
    pub(super) fn avx(values: &mut [f32]) {
        super::by_tanh(values);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn avx2(values: &mut [f32]) {
        super::by_tanh(values);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    pub(super) fn avx512(values: &mut [f32]) {
        super::by_tanh(values);
    }
}

/// `x` on the curve of GELU: `x` times the share of a normal distribution that lies below it.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the values are of single precision"
)]
pub(crate) fn gelu(x: f32) -> f32 {
    // Equation 7.1.26 of Abramowitz and Stegun, within 1.5e-7.
    const FACTORS: [f64; 5] = [
        1.061_405_429,
        -1.453_152_027,
        1.421_413_741,
        -0.284_496_736,
        0.254_829_592,
    ];
    let away = f64::from(x).abs() * std::f64::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * away);
    let sum = FACTORS.iter().fold(0.0, |sum, factor| (sum + factor) * t);
    let above = 0.5 * sum * (-away * away).exp();
    let below = if x < 0.0 { above } else { 1.0 - above };
    (f64::from(x) * below) as f32
}
