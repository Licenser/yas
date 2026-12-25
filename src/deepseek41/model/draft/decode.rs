//! A drafter's file as what drafts for `DeepSeek`.

use yas_plan::drafting::StepCosts;
#[cfg(test)]
mod tests;

use super::{Drafter, Handout, Kept, Kind, Read};
use crate::deepseek41::model::{Hidden, Model, Remembered, Rows, Sequence, Tapped, Taps};
use crate::drafting::{Drafts, Made};
use crate::gpu::{Gpu, GpuError};
use crate::logits::{Logits, Needs};
use crate::ops::sigmoid;
use crate::payoff::Plan;
use crate::sequence;
use crate::tokens::{Position, TokenId};
use std::mem;

/// The position `tokens` after `start`.
fn after(start: Position, tokens: usize) -> Position {
    Position(start.0 + u32::try_from(tokens).expect("chunks fit in u32"))
}

/// The chance of each draft that it and all before it hit, by the drafter's `confidence`.
pub(super) fn chances(confidence: &[f32]) -> Vec<f32> {
    let mut all = 1.0;
    let chance = |c: &f32| {
        all *= sigmoid(*c);
        all
    };
    confidence.iter().map(chance).collect()
}

/// A step's pass: where it starts, the tokens it read, what the backbone handed out for each, and
/// what the drafter read of them.
#[derive(Debug)]
pub struct Pass {
    at: Position,
    tokens: usize,
    tapped: Tapped,
    read: Vec<Read>,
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
        let mut start = after(sequence.next(), tokens.len() - taps.tokens);
        let mut reader = |hidden: Hidden| {
            let read = self.read_tokens(hidden, start);
            self.remember(&read, read.positions(), memory);
            start = read.positions().end;
        };
        let mut tapped = model.forward_tapped(tokens, sequence, Rows::Last, taps, &mut reader);
        if self.settings.kind == Kind::DFly2 {
            let handout = Handout {
                last: Position(sequence.next().0 - 1),
                normed: &tapped.normed,
                picks: tapped.picks.last().map_or(&[], Vec::as_slice),
            };
            self.keep(handout, memory);
        }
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
        let at = sequence.next();
        let mut read: Vec<Read> = Vec::new();
        let mut reader = |hidden: Hidden| {
            let start = read.last().map_or(at, |read| read.positions().end);
            read.push(self.read_tokens(hidden, start));
        };
        let tapped = model.forward_tapped(tokens, sequence, Rows::Each, taps, &mut reader);
        Ok(Pass {
            at,
            tokens: tokens.len(),
            tapped,
            read,
        })
    }

    fn take(&self, pass: &mut Pass, row: usize, memory: &mut sequence::Sequence<Kept>) -> Logits {
        let Pass {
            at,
            tokens,
            tapped,
            read,
        } = pass;
        let last = after(*at, row);
        if self.settings.kind == Kind::DSpark {
            let holds = |read: &&Read| read.positions().contains(&last);
            let read = read.iter().find(holds).expect("each token is read");
            self.remember(read, last..after(last, 1), memory);
        } else {
            let width = tapped.normed.len() / *tokens;
            let handout = Handout {
                last,
                normed: &tapped.normed[row * width..(row + 1) * width],
                picks: tapped.picks.get(row).map_or(&[], Vec::as_slice),
            };
            self.keep(handout, memory);
        }
        mem::take(&mut tapped.logits[row])
    }

    fn cut(&self, model: &Model, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        model.cut(sequence, to)
    }
}
