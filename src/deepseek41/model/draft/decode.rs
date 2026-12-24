//! A drafter's file as what drafts for `DeepSeek`.

use yas_plan::drafting::StepCosts;
#[cfg(test)]
mod tests;

use super::{Drafter, Handout, Kept};
use crate::deepseek41::model::{Model, Remembered, Rows, Sequence, Tapped, Taps};
use crate::drafting::{Drafts, Made};
use crate::gpu::{Gpu, GpuError};
use crate::logits::{Logits, Needs};
use crate::ops::sigmoid;
use crate::payoff::Plan;
use crate::sequence;
use crate::tokens::{Position, TokenId};
use std::mem;

/// The chance of each draft that it and all before it hit, by the drafter's `confidence`.
pub(super) fn chances(confidence: &[f32]) -> Vec<f32> {
    let mut all = 1.0;
    let chance = |c: &f32| {
        all *= sigmoid(*c);
        all
    };
    confidence.iter().map(chance).collect()
}

/// A step's pass: where it starts, the tokens it read, and what the backbone handed out for each.
#[derive(Debug)]
pub struct Pass {
    at: Position,
    tokens: usize,
    tapped: Tapped,
}

impl Drafts for &Drafter<'_> {
    type Model<'m> = Model<'m>;
    type Held = Remembered;
    type Kept = Kept;
    type Pass = Pass;

    fn memory(&self) -> sequence::Sequence<Kept> {
        Drafter::memory(self)
    }

    fn gpu(&self) -> Option<&Gpu> {
        Drafter::gpu(self)
    }

    fn foreseen(&self, model: &Model) -> Option<StepCosts> {
        model.places().foreseen()
    }

    fn read(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
        memory: &mut sequence::Sequence<Kept>,
    ) -> Result<Vec<f32>, GpuError> {
        let taps = self.taps(self.reads(tokens.len()));
        let mut tapped = model.forward_tapped(tokens, sequence, Rows::Last, taps);
        let handout = Handout {
            last: Position(sequence.next().0 - 1),
            hidden: &tapped.hidden,
            normed: &tapped.normed,
            picks: tapped.picks.last().map_or(&[], Vec::as_slice),
        };
        self.keep(handout, memory);
        let logits = tapped.logits.pop().expect("those after the last token");
        Ok(logits.into_all())
    }

    fn draft(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        token: TokenId,
        _: usize,
        plan: &Plan,
        memory: &mut sequence::Sequence<Kept>,
    ) -> Result<Option<Made>, GpuError> {
        let draft = self.draft_next(model, sequence, token, memory, plan);
        Ok(draft.map(|draft| Made {
            chances: chances(&draft.confidence),
            tokens: draft.tokens,
            further: draft.further,
        }))
    }

    fn pass(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
        needs: Needs,
    ) -> Result<Pass, GpuError> {
        let taps = Taps {
            needs,
            ..self.taps(tokens.len())
        };
        Ok(Pass {
            at: sequence.next(),
            tokens: tokens.len(),
            tapped: model.forward_tapped(tokens, sequence, Rows::Each, taps),
        })
    }

    fn take(&self, pass: &mut Pass, row: usize, memory: &mut sequence::Sequence<Kept>) -> Logits {
        let Pass { at, tokens, tapped } = pass;
        let of = |all: &[f32]| {
            let width = all.len() / *tokens;
            row * width..(row + 1) * width
        };
        let handout = Handout {
            last: Position(at.0 + u32::try_from(row).expect("blocks fit in u32")),
            hidden: &tapped.hidden[of(&tapped.hidden)],
            normed: &tapped.normed[of(&tapped.normed)],
            picks: tapped.picks.get(row).map_or(&[], Vec::as_slice),
        };
        self.keep(handout, memory);
        mem::take(&mut tapped.logits[row])
    }

    fn cut(&self, model: &Model, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        model.cut(sequence, to)
    }
}
