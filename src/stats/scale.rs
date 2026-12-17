//! The scale an expert's heat is drawn on.

#[cfg(test)]
mod tests;

use serde::Serialize;

/// The shares of its layer's picks from which an expert takes each step from the third on, as
/// multiples of an even one: the same step tells the same of layers of any number of experts.
const LEAST: [f64; 5] = [0.1, 0.3, 1.0, 3.0, 10.0];

/// What each step of the scale stands for, the coldest first.
pub const NAMES: [&str; LEAST.len() + 2] = [
    "no picks",
    "under 0.1×",
    "0.1–0.3×",
    "0.3–1×",
    "1–3×",
    "3–10×",
    "10× and up",
];

/// A step of the scale, the coldest 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Step(usize);

impl Step {
    /// The step of an expert that takes `share` of the picks of a layer of `experts`.
    #[must_use]
    pub fn of(share: f64, experts: usize) -> Self {
        if share <= 0.0 {
            return Self(0);
        }
        let experts = f64::from(u32::try_from(experts).unwrap_or(u32::MAX));
        let reached = LEAST.iter().take_while(|least| share * experts >= **least);
        Self(1 + reached.count())
    }
}
