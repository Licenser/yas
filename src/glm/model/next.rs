//! The next-token layer of a [`Model`], which reads each token beside the row that the trunk left of the one before.

use super::Model;
use super::gpu::{OnGpu, Pass};
use crate::drafting::{behind, next_token};
use crate::experts::STEP_TOKENS;
use crate::experts::places::Held;
use crate::glm::memory::{LayerRows, Remembered, Sequence};
use crate::gpu::{Buffer, Forms, GpuError, Slice, TokenFloats, View};
use crate::lookup::{self, given::Given};
use crate::pass::Layers;
use crate::pass::reach::Reach;
use crate::payoff::Plan;
use crate::rows::Likeliest;
use crate::tokens::{Position, TokenId};
use std::time::Duration;

impl<'a> Model<'a> {
    /// The next-token layer's drafts after `token`, the trunk's next, with their chances among the ids its head reads: up
    /// to `most`, as far as a step of `plan` goes by the chances' product; and the time the drafts after the first took.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn draft(
        &self,
        sequence: &mut Sequence,
        token: TokenId,
        most: usize,
        plan: &Plan,
    ) -> Result<(Vec<Likeliest>, Duration), GpuError> {
        let none = (Vec::new(), Duration::ZERO);
        let Some(on_gpu) = self.on_gpu.as_ref().filter(|_| most > 0 && self.drafts()) else {
            return Ok(none);
        };
        let gpu = on_gpu.gpu;
        self.catch_up(on_gpu, sequence)?;
        let row = self.config.routed().count();
        let at = sequence.next().0 as usize;
        sequence.make_room(Some(gpu), Position::after(at + most))?;
        let count = sequence.parts().notes.waiting() + 1;
        // TODO: enter the layer before each draft, as `pass::run` does, to tell the executor that it runs again.
        let mut held = self.hold(on_gpu, row..row + 1, 1, sequence)?;
        let given = sequence.given().clone();
        let Remembered {
            layers,
            next: Some(rows),
            notes,
        } = sequence.parts_mut()
        else {
            return Ok(none);
        };
        // SAFETY: a few tokens' layer reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = (count <= STEP_TOKENS).then(|| unsafe { gpu.untracked() });
        let drafts = rows.draft(
            &on_gpu.kernels.rows,
            notes,
            token,
            most,
            plan,
            &self.head,
            self.rough.as_ref(),
            |read, kept| self.next_row(on_gpu, &given, read, kept, layers, &mut held),
            |row| {
                let int8 = self.head.takes_int8(gpu, 1);
                let rounded = int8.then(|| gpu.rounded_to_int8(row, row.len()));
                Ok(TokenFloats::new(gpu.suffix(row, 0)?, rounded.transpose()?))
            },
        )?;
        held.end()?;
        Ok(drafts)
    }

    /// Has the next-token layer read what it has yet to of the trunk's rows that `sequence` keeps, where that is a few
    /// tokens or more; the last pass then stays read.
    pub(super) fn catch_up(
        &self,
        on_gpu: &OnGpu<'a>,
        sequence: &mut Sequence,
    ) -> Result<(), GpuError> {
        sequence.settle();
        let given = sequence.given().clone();
        let Remembered {
            layers,
            next: Some(rows),
            notes,
        } = sequence.parts_mut()
        else {
            return Ok(());
        };
        rows.catch_up(on_gpu.gpu, notes, |read, kept| {
            let x = self.next_rows(on_gpu, &given, read, kept)?;
            self.keep_next(on_gpu, x, Position::after(read.start), layers)
        })
    }

    /// Keeps the rows of a trunk pass over `tokens` for the next-token layer, normed from what it left of them, `x`, where
    /// they are not `normed` yet; the layer catches up on what it has yet to read once that is a few tokens or more, but
    /// for a pass that can be taken `back` with the next.
    pub(super) fn keep_for_next(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        x: &Slice<f32>,
        normed: Option<&Slice<f32>>,
        sequence: &mut Sequence,
        back: bool,
    ) -> Result<(), GpuError> {
        let given = sequence.given().clone();
        let Remembered {
            layers,
            next: Some(rows),
            notes,
        } = sequence.parts_mut()
        else {
            return Ok(());
        };
        let read;
        let normed = if let Some(normed) = normed {
            normed
        } else {
            read = on_gpu.head.of(&on_gpu.kernels.rows, x, Forms::FLOATS)?;
            read.floats()
        };
        rows.keep(on_gpu.gpu, notes, tokens, normed, back, |read, kept| {
            let x = self.next_rows(on_gpu, &given, read, kept)?;
            self.keep_next(on_gpu, x, Position::after(read.start), layers)
        })
    }

    /// The rows that enter the next-token layer for the tokens of `read`, each made of its embedding and its row of the
    /// trunk's in `kept`.
    fn next_rows(
        &self,
        on_gpu: &OnGpu<'a>,
        given: &Given,
        read: &behind::Read,
        kept: &View<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (next, norms) = self
            .next
            .as_ref()
            .zip(on_gpu.next.as_ref())
            .expect("a next-token layer");
        let (gpu, rows) = (on_gpu.gpu, &on_gpu.kernels.rows);
        let entering = given.over(Position::after(read.start), &read.tokens);
        let embedded = lookup::embeddings_on_gpu(gpu, &self.embedding.matrix(), entering)?;
        let int8 = next.pair.takes_int8(gpu, read.tokens.len());
        let norms = norms.pair.each_ref().map(|norm| &**norm);
        let paired = rows.next_rows(&embedded, kept, norms, self.config.norm_eps, int8)?;
        next.pair.apply_on_gpu(gpu, paired.tokens())
    }

    /// Has the next-token layer read the tokens of `read`, each beside its row of the trunk's in `kept`; its row after the
    /// last of them, normed for the head.
    fn next_row(
        &self,
        on_gpu: &OnGpu<'a>,
        given: &Given,
        read: &behind::Read,
        kept: &View<f32>,
        rows: &mut [LayerRows],
        held: &mut Held<'_, 'a>,
    ) -> Result<Buffer<f32>, GpuError> {
        // TODO: capture a later draft's launches while the one before is awaited.
        let x = self.next_rows(on_gpu, given, read, kept)?;
        // TODO: read the tokens before the last in the last one's launches.
        let (before, last) = next_token::split_last(on_gpu.gpu, x, self.config.dim)?;
        if let Some(before) = before {
            self.keep_next(on_gpu, before, Position::after(read.start), rows)?;
        }
        let order = [self.config.next_run().expect("a next-token layer")];
        let every = Reach {
            tokens: 1,
            experts: 1,
        };
        let start = Position::after(read.start + read.tokens.len() - 1);
        let mut pass = Pass::new(self, on_gpu, (&order, vec![every]), (last, start), rows);
        let started = pass.start(0, None, held)?;
        pass.finish(0, started, held)?;
        let next = on_gpu.next.as_ref().expect("a next-token layer");
        let normed = (pass.streams).read(&on_gpu.kernels.rows, &next.head, Forms::FLOATS)?;
        Ok(normed.into_floats())
    }

    /// Has the next-token layer leave in its part of `rows` what its later reads need of the tokens `x`, which stand from
    /// `start` on.
    fn keep_next(
        &self,
        on_gpu: &OnGpu<'a>,
        x: Buffer<f32>,
        start: Position,
        rows: &mut [LayerRows],
    ) -> Result<(), GpuError> {
        let order = [self.config.next_run().expect("a next-token layer")];
        let reach = Reach {
            tokens: x.len() / self.config.dim,
            experts: 0,
        };
        Pass::new(self, on_gpu, (&order, vec![reach]), (x, start), rows).keep(0)
    }
}
