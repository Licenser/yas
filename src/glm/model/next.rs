//! The next-token layer of a [`Model`], which reads each token beside the row that the trunk left of the one before.

use super::Model;
use super::gpu::{OnGpu, Pass};
use crate::drafting::behind;
use crate::glm::memory::{LayerRows, Remembered, Sequence};
use crate::gpu::{Buffer, Forms, GpuError, Slice, View};
use crate::lookup::{self, given::Given};
use crate::pass::Layers;
use crate::pass::reach::Reach;
use crate::tokens::{Position, TokenId};

impl<'a> Model<'a> {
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
        let norms = norms.each_ref().map(|norm| &**norm);
        let paired = rows.next_rows(&embedded, kept, norms, self.config.norm_eps, int8)?;
        next.pair.apply_on_gpu(gpu, paired.tokens())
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
