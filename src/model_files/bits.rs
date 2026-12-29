//! How many bits a model's weights take.

#[cfg(test)]
mod tests;

use super::{ModelFiles, TensorRef};
use crate::tensors::of_experts;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The bits a weight takes on average, with its share of the scales it is stored under, to a hundredth.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BitsPerWeight(f64);

impl BitsPerWeight {
    /// Those of the matrices among `tensors`, if there are any; the vectors beside them hold their scales.
    fn of<'a>(tensors: impl Iterator<Item = TensorRef<'a>>) -> Option<Self> {
        let (mut bytes, mut weights) = (0, 0);
        for tensor in tensors {
            bytes += tensor.size() as u64;
            if tensor.shape.dims().len() > 1 {
                weights += tensor.shape.elements();
            }
        }
        let hundredths = (800 * bytes + weights / 2).checked_div(weights)?;
        Some(Self(f64::from(u32::try_from(hundredths).ok()?) / 100.0))
    }
}

impl fmt::Display for BitsPerWeight {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:.2} bpw", self.0)
    }
}

impl ModelFiles {
    /// The bits per weight of the experts among the tensors that `counts` by their names, or of the layers where none
    /// of those is an expert's.
    pub(crate) fn bits_per_weight(&self, counts: impl Fn(&str) -> bool) -> Option<BitsPerWeight> {
        let of = |part: fn(&str) -> bool| {
            let tensors = self.tensors();
            let tensors = tensors.filter(|(name, _)| part(name) && counts(name));
            BitsPerWeight::of(tensors.map(|(_, tensor)| tensor))
        };
        of(of_experts).or_else(|| of(|name| name.starts_with("blk.")))
    }
}
