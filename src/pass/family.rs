//! What sets the layers of a model's family apart: how often each runs, and on how many tokens.

#[cfg(test)]
mod tests;

use crate::pass::reach::{Keeps, Rows, reaches};
use crate::tokens::TokenCount;
use yas_plan::model::LayerType;

/// How the layers of a model run, which each family tells of its own and the experts' places go by.
pub trait Family {
    /// How `layer` runs.
    fn runs(&self, layer: usize) -> Runs;
}

/// How a layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Runs {
    /// In a step of an answer.
    pub steps: LayerType,
    /// The most of a prompt's last tokens that run through its experts as the prompt is read.
    pub reads: TokenCount,
}

impl Runs {
    /// Once in each step, and on every token of a prompt.
    pub const ALL: Self = Self {
        steps: LayerType::Once,
        reads: TokenCount(u32::MAX),
    };

    /// As layer `layer` of those that keep `keeps`, once in each step, where a read gives the logits of `rows`.
    #[must_use]
    pub fn of(keeps: &[Keeps], rows: Rows, layer: usize) -> Self {
        let reach = reaches(keeps, rows, u32::MAX as usize, 0)[layer];
        Self {
            reads: TokenCount::of(reach.experts),
            ..Self::ALL
        }
    }
}
