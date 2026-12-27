//! What the forms of the CPU's kernels took here, each timed as its kernel is first used.

#[cfg(test)]
mod tests;

use super::{Compared, Race, WayTimes};
use crate::ops::{gelu_by_tanh, time_dots};
use crate::quant::{TURNED, WeightType, decoder, int8, packed, rotate, stq};
use crate::sampler::{Sampler, Settings};
use crate::tokens::TokenCount;
use crate::vision::attention;
use serde::Serialize;
use std::fmt::{self, Display};
use std::sync::{Mutex, PoisonError};

/// A kernel of the CPU that is compiled for several instruction sets, but the products of STQ, which
/// [`stq::compared`] tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kernel", rename_all = "snake_case")]
pub enum HostKernel {
    /// Products of rows of levels with `tokens` tokens in int8, and with any count between the same powers of two.
    Products {
        weights: WeightType,
        tokens: TokenCount,
    },
    /// Rounding tokens to int8.
    RoundTokens,
    /// Rounding tokens for STQ.
    RoundTokensForStq,
    /// Rotating tokens for STQ.
    RotateTokens,
    /// Decoding rows to f32.
    DecodeRows { weights: WeightType },
    /// Dot products of a vector of f32 with several.
    DotProducts { vectors: usize },
    /// Unpacking rows of packed experts.
    UnpackRows,
    /// Unpacking columns of packed experts.
    UnpackColumns,
    /// Putting values on the curve of GELU.
    Gelu,
    /// Attention among the patches of a picture.
    AttendPatches,
    /// Turning logits into the weights that tokens are drawn by.
    WeighTokens,
}

impl Display for HostKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Products { weights, tokens } => {
                write!(f, "products of {weights} with {} tokens", tokens.0)
            }
            Self::RoundTokens => f.write_str("rounding tokens to int8"),
            Self::RoundTokensForStq => f.write_str("rounding tokens for STQ"),
            Self::RotateTokens => f.write_str("rotating tokens"),
            Self::DecodeRows { weights } => write!(f, "decoding rows of {weights}"),
            Self::DotProducts { vectors } => write!(f, "dot products with {vectors} vectors"),
            Self::UnpackRows => f.write_str("unpacking rows of experts"),
            Self::UnpackColumns => f.write_str("unpacking columns of experts"),
            Self::Gelu => f.write_str("GELU"),
            Self::AttendPatches => f.write_str("attention among patches"),
            Self::WeighTokens => f.write_str("weights of tokens"),
        }
    }
}

/// The form of a kernel that yas took.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Taken {
    #[serde(flatten)]
    pub kernel: HostKernel,
    /// The form's name, as it is among the ways.
    pub taken: String,
}

/// What was told of each kernel, in the order of their first uses.
static KNOWN: Mutex<Vec<Compared<Taken, String>>> = Mutex::new(Vec::new());

/// Keeps what the forms of `kernel` took in `race`, which `names` names.
pub(super) fn keep(kernel: HostKernel, names: Vec<String>, race: &Race) {
    let of = Taken {
        kernel,
        taken: names[race.quickest].clone(),
    };
    let ways = names.into_iter().zip(&race.times);
    let ways = ways.map(|(way, times)| WayTimes {
        way,
        milliseconds: times.each().collect(),
    });
    let ways = ways.collect();
    let mut known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    known.push(Compared { of, ways });
}

/// The forms of each kernel that was used, with their times where the CPU has several.
#[must_use]
pub fn compared() -> Vec<Compared<Taken, String>> {
    let known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    known.clone()
}

/// Times the forms of all kernels that were not used yet, which takes seconds on a CPU with many.
pub(crate) fn time_all() {
    for &weights in WeightType::ALL {
        let _ = decoder(weights);
        if let Some(products) = int8::product(weights) {
            products.time();
        }
    }
    let _ = int8::Q8Token::of(WeightType::Q8_0, &[0.0; int8::BLOCK]);
    rotate(&mut [0.0; TURNED]);
    stq::time_kernels();
    time_dots();
    gelu_by_tanh(&mut [0.0]);
    attention::time_kernels();
    packed::time_kernels();
    Sampler::new(Settings::default(), &[]).sample(&mut [0.0; 1000]);
}
