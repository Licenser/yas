//! The next-token layer as what drafts for Qwen4.

use super::model::{Model, Remembered, Sequence};
use crate::drafting::{Drafts, Made};
use crate::gpu::{Gpu, GpuError};
use crate::payoff::Plan;
use crate::sequence;
use crate::tokens::{Position, TokenCount, TokenId};
use std::mem;
use yas_plan::drafting::StepCosts;

/// The model's own next-token layer.
#[derive(Clone, Copy, Debug)]
pub struct NextToken;

impl Drafts for NextToken {
    type Model<'m> = Model<'m>;
    type Held = Remembered;
    /// Its rows lie in the model's sequence.
    type Kept = ();
    /// The logits after each token.
    type Pass = Vec<Vec<f32>>;

    fn memory(&self) -> sequence::Sequence<()> {
        sequence::Sequence::new((), TokenCount(u32::MAX))
    }

    fn gpu(&self) -> Option<&Gpu> {
        None
    }

    fn foreseen(&self, model: &Model) -> Option<StepCosts> {
        model.places().foreseen()
    }

    fn read(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
        _: &mut sequence::Sequence<()>,
    ) -> Result<Vec<f32>, GpuError> {
        model.forward(tokens, sequence)
    }

    fn draft(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        token: TokenId,
        most: usize,
        plan: &Plan,
        _: &mut sequence::Sequence<()>,
    ) -> Result<Option<Made>, GpuError> {
        let (drafts, further) = model.draft(sequence, token, most, plan)?;
        let mut all = 1.0;
        let chances = drafts.iter().map(|drafted| {
            all *= drafted.chance;
            all
        });
        Ok(Some(Made {
            chances: chances.collect(),
            tokens: drafts.iter().map(|drafted| drafted.token).collect(),
            further,
        }))
    }

    fn pass(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        model.forward_each(tokens, sequence)
    }

    fn take(
        &self,
        pass: &mut Vec<Vec<f32>>,
        row: usize,
        _: &mut sequence::Sequence<()>,
    ) -> Vec<f32> {
        mem::take(&mut pass[row])
    }

    fn cut(&self, model: &Model, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        model.cut(sequence, to)
    }
}
