//! A `DFlash 2` drafter as what drafts for Qwen4.

use super::{Dflash2, Kept};
use crate::drafting::{Drafts, Made};
use crate::gpu::{Buffer, Gpu, GpuError};
use crate::logits::{Logits, Needs};
use crate::payoff::Plan;
use crate::qwen4::memory::Handed;
use crate::qwen4::model::{Model, Remembered, Taps};
use crate::sequence::Sequence;
use crate::tokens::{Position, TokenId};
use std::mem;
use std::time::Duration;
use yas_plan::drafting::StepCosts;

/// A step's pass: where it starts, the keys and values that each layer makes of its tokens, and the logits after each.
pub struct Pass {
    at: usize,
    heads: Vec<[Buffer<f32>; 2]>,
    logits: Vec<Logits>,
}

impl Dflash2<'_> {
    /// What its model hands it.
    pub(crate) fn handed(&self) -> Handed {
        Handed {
            layers: self.settings.targets.len(),
            tokens: self.settings.window,
            kept: self.settings.kept_bytes(),
        }
    }
}

impl Drafts for &Dflash2<'_> {
    type Model<'m> = Model<'m>;
    type Held = Remembered;
    type Kept = Kept;
    type Pass = Pass;

    fn memory(&self) -> Sequence<Kept> {
        Dflash2::memory(self)
    }

    fn gpu(&self) -> Option<&Gpu> {
        Some(self.gpu)
    }

    fn foreseen(&self, model: &Model) -> Option<StepCosts> {
        model.places().foreseen()
    }

    fn read(
        &self,
        model: &Model,
        sequence: &mut Sequence<Remembered>,
        tokens: &[TokenId],
        memory: &mut Sequence<Kept>,
    ) -> Result<Vec<f32>, GpuError> {
        let end = Position::after(sequence.next().0 as usize + tokens.len());
        memory.make_room(Some(self.gpu), end)?;
        let mut reader = |rows: Buffer<f32>, at: Position| {
            let heads = self.heads(&rows)?;
            self.keep(&heads, at.0 as usize, memory.parts_mut())
        };
        let taps = &mut Taps {
            layers: &self.settings.targets,
            mixed: self.settings.causal,
            tokens: self.settings.window,
            reader: &mut reader,
        };
        let mut logits = model.forward_tapped(tokens, sequence, (false, Needs::All), taps)?;
        memory.read_to(end);
        Ok(logits.pop().unwrap_or_default().into_all())
    }

    fn draft(
        &self,
        model: &Model,
        sequence: &mut Sequence<Remembered>,
        token: TokenId,
        most: usize,
        _: &Plan,
        memory: &mut Sequence<Kept>,
    ) -> Result<Option<Made>, GpuError> {
        let (s, end) = (&self.settings, sequence.next());
        if memory.next() != end || most == 0 {
            return Ok(None);
        }
        // A causal block's first rows are the same without those after them.
        let block = if s.causal {
            s.block.min(most + 1)
        } else {
            s.block
        };
        let end = end.0 as usize;
        memory.make_room(Some(self.gpu), Position::after(end + block))?;
        let mut tokens = vec![s.mask; block];
        tokens[0] = token;
        let x = model.embedded(&tokens)?;
        let rows = self.run(x, end, memory.parts_mut())?;
        let rows = self.gpu.suffix(&rows, s.dim)?;
        // TODO: score with the rough head first, as the next-token layer's drafts do.
        let logits = model.output().apply_on_gpu(self.gpu, &*rows)?;
        let logits =
            (self.rows).queue_logits(&logits, block - 1, Needs::Likeliest(s.candidates))?;
        let values = self.selector.values(self.gpu, &rows)?;
        let picked = self.selector.select(token, &logits.read()?, &values);
        let mut all = 1.0;
        let chances = picked.iter().map(|picked| {
            all *= picked.chance;
            all
        });
        Ok(Some(Made {
            chances: chances.take(most).collect(),
            tokens: picked
                .iter()
                .map(|picked| picked.token)
                .take(most)
                .collect(),
            further: Duration::ZERO,
        }))
    }

    fn pass(
        &self,
        model: &Model,
        sequence: &mut Sequence<Remembered>,
        tokens: &[TokenId],
        needs: Needs,
    ) -> Result<Pass, GpuError> {
        let at = sequence.next().0 as usize;
        let mut heads = Vec::new();
        let mut reader = |rows: Buffer<f32>, _: Position| {
            heads = self.heads(&rows)?;
            Ok(())
        };
        let taps = &mut Taps {
            layers: &self.settings.targets,
            mixed: self.settings.causal,
            tokens: self.settings.window,
            reader: &mut reader,
        };
        let logits = model.forward_tapped(tokens, sequence, (true, needs), taps)?;
        Ok(Pass { at, heads, logits })
    }

    fn take(&self, pass: &mut Pass, row: usize, memory: &mut Sequence<Kept>) -> Logits {
        let end = Position::after(pass.at + row + 1);
        let heads = mem::take(&mut pass.heads);
        if !heads.is_empty() {
            // Those of the tokens that do not stay lie in slots that no token attends over before they are written anew.
            let last = Position::after(pass.at + pass.logits.len());
            let kept = memory.make_room(Some(self.gpu), last);
            kept.and_then(|()| self.keep(&heads, pass.at, memory.parts_mut()))
                .expect("the GPU keeps the window");
        }
        memory.read_to(end);
        mem::take(&mut pass.logits[row])
    }

    fn cut(
        &self,
        model: &Model,
        sequence: &mut Sequence<Remembered>,
        to: Position,
    ) -> Result<bool, GpuError> {
        model.cut(sequence, to)
    }
}
