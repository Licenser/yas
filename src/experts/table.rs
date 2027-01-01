//! A layer's experts on a card in tables the GPU picks among by its own routes: it runs a few tokens'
//! picks before the host knows them, and the host adds what the picked experts elsewhere give.

use crate::experts::activation::Activation;
use crate::experts::card::Card;
use crate::experts::matrices::Matrices;
use crate::experts::{
    Choice, Copies, ExpertId, Inputs, Moe, Pick, Picked, Spread, Sums, activate_steps,
    activated_to_int8, each_pick, picked_of,
};
use crate::gpu::{
    Beside, Buffer, Bytes, Download, EachRounding, ForkPoint, Gpu, GpuError, GpuMatrix, Int8Rows,
    Lane, MatrixTable, Slice, TokenPicks, Tokens, int8_row_bytes,
};
#[cfg(feature = "glados-program")]
use crate::program;
use crate::rows::{Activated, RowKernels};
use crate::tokens::TokenCount;
use std::time::Duration;

/// The matrices of a layer's experts on a card, by the experts' ids, with gaps for those of experts elsewhere.
#[derive(Debug)]
pub(super) struct Table {
    /// The gates, where there are some, then the ups, for one launch to multiply the picks with both.
    inner: MatrixTable,
    downs: MatrixTable,
    activation: Activation,
}

impl Table {
    /// The table of `copies` on `gpu`, when there are some and the GPU multiplies a single token with
    /// them in int8, whatever their types, or in STQ or EXL3 at any rates, all of one shape.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the table.
    pub(super) fn of(gpu: &Gpu, copies: &Copies) -> Result<Option<Self>, GpuError> {
        let there = || copies.experts.iter().flatten();
        let Some(activation) = there().next().map(|expert| expert.activation) else {
            return Ok(None);
        };
        let matrices: Vec<Option<Matrices<&GpuMatrix>>> = (copies.experts.iter())
            .map(|copy| copy.as_ref()?.matrices_on(gpu))
            .collect();
        let step = |step: usize| {
            matrices
                .iter()
                .map(move |m| Some(m.as_ref()?.inner()[step]))
        };
        let inner: Vec<Option<&GpuMatrix>> = (0..activation.inner()).flat_map(step).collect();
        let downs: Vec<Option<&GpuMatrix>> =
            matrices.iter().map(|m| Some(m.as_ref()?.down)).collect();
        let together = |matrices: &[Option<&GpuMatrix>]| {
            let there: Vec<&GpuMatrix> = matrices.iter().copied().flatten().collect();
            gpu.picks_among(&there)
        };
        let one = there().all(|expert| expert.activation == activation);
        // TODO: a table for each type, where a layer's gates and ups have several.
        if !(one && together(&inner) && together(&downs)) {
            return Ok(None);
        }
        Ok(Some(Self {
            inner: gpu.matrix_table(&inner)?,
            downs: gpu.matrix_table(&downs)?,
            activation,
        }))
    }

    /// Lets go of the matrices of expert `id`, whose copy in use changed.
    pub(super) fn let_go(&mut self, id: ExpertId) {
        for step in 0..self.activation.inner() {
            self.inner.let_go(step * self.downs.len() + id.0);
        }
        self.downs.let_go(id.0);
    }

    /// The bytes the GPU goes over for `used` picks of each of `tokens` tokens, each as likely of any expert, of
    /// those elsewhere none.
    pub(super) fn over(&self, tokens: usize, used: usize) -> Bytes {
        let all = self.inner.all_bytes() + self.downs.all_bytes();
        Bytes(tokens * used * all / self.downs.len())
    }

    /// Whether it has the copies in use of every expert.
    pub(super) fn is_whole(&self) -> bool {
        self.downs.is_whole()
    }

    /// Puts the copies that `copies` has by now on `gpu` in the places let go of, where they are of the
    /// others' shape, types and activation; gives whether they are.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take them.
    pub(super) fn mend(&mut self, gpu: &Gpu, copies: &Copies) -> Result<bool, GpuError> {
        if self.is_whole() {
            return Ok(true);
        }
        let of = |id: usize| copies.experts[id].as_ref()?.matrices_on(gpu);
        let fits = |id: usize| {
            copies.experts[id].as_ref().is_none_or(|expert| {
                let alike = |of: Matrices<&GpuMatrix>| {
                    of.inner().iter().all(|inner| self.inner.takes(inner))
                        && self.downs.takes(of.down)
                };
                expert.activation == self.activation && of(id).is_some_and(alike)
            })
        };
        if copies.count() == 0 || !self.downs.open().all(fits) {
            return Ok(false);
        }
        let count = copies.experts.len();
        let inner = |place: usize| Some(of(place % count)?.inner()[place / count]);
        gpu.mend_table(&mut self.inner, inner)?;
        gpu.mend_table(&mut self.downs, |id| Some(of(id)?.down))?;
        Ok(true)
    }

    /// The tokens of `x`, each `dim` values, as the inner matrices read them.
    fn read<'t>(&self, gpu: &Gpu, x: Tokens<'t>, dim: usize) -> Result<Rows<'t>, GpuError> {
        if self.inner.is_in_stq() {
            return Ok(Rows::Floats(x.floats().expect("the tokens in f32")));
        }
        let roundings = self.inner.roundings();
        let rounded = roundings.each(|rounding| x.int8_rows(gpu, dim, rounding))?;
        Ok(Rows::Int8(rounded))
    }

    /// The outputs of the experts that `picks` name, each times its one of `weights`: the picks read
    /// the tokens' `rows`. Where the table has `gaps`, those of a pick that names one are zeros.
    fn products(
        &self,
        kernels: &RowKernels,
        rows: &Rows,
        picks: TokenPicks,
        weights: &Slice<f32>,
        gaps: bool,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let (count, hidden) = (picks.ids.len(), self.inner.rows());
        let steps = self.activation.inner();
        let room = |floats| {
            if gaps {
                return gpu.zeros(floats);
            }
            // SAFETY: the products of picks that each name a matrix write every float before any work reads it.
            unsafe { gpu.unwritten(floats) }
        };
        let mut hiddens = room(steps * count * hidden)?;
        rows.picked(gpu, &self.inner, picks, steps, &mut hiddens)?;
        let (weights, by) = (weights.slice(..), self.activation);
        let activated = if self.downs.is_in_stq() {
            let to = Activated::InPlace;
            activate_steps(kernels, &mut hiddens, hidden, &weights, by, to)?;
            Rows::Floats(&hiddens)
        } else {
            let roundings = self.downs.roundings();
            Rows::Int8(activated_to_int8(
                kernels,
                &mut hiddens,
                hidden,
                &weights,
                by,
                roundings,
                None,
                count,
            )?)
        };
        let mut products = room(count * self.downs.rows())?;
        let picks = TokenPicks {
            per_row: 1,
            awaited: false,
            ..picks
        };
        activated.picked(gpu, &self.downs, picks, 1, &mut products)?;
        Ok(products)
    }
}

/// Rows one after another, as the matrices of a [`MatrixTable`] read them.
enum Rows<'t> {
    Int8(EachRounding<Int8Rows<'t>>),
    /// For matrices in STQ or EXL3.
    Floats(&'t Slice<f32>),
}

impl Rows<'_> {
    /// Writes into `out` the products of the matrices of `table` that `picks` name in each of its `runs`, each
    /// with its row of these.
    fn picked(
        &self,
        gpu: &Gpu,
        table: &MatrixTable,
        picks: TokenPicks,
        runs: usize,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        match self {
            Self::Int8(rounded) => {
                let stride = int8_row_bytes(table.cols());
                gpu.picked_int8_products(table, picks, (rounded, stride), runs, out)
            }
            Self::Floats(x) => gpu.picked_stq_products(table, picks, x, runs, out),
        }
    }
}

/// A few tokens' picks that a card runs by its own routes.
pub struct Picking<'g> {
    /// The picks' weighted outputs, a row each in the routes' order, zeros for an expert elsewhere.
    products: Buffer<f32>,
    /// How many tokens there are, and how many experts each picks.
    tokens: usize,
    used: usize,
    /// The bytes the card goes over for them.
    pub(super) bytes: Bytes,
    back: Option<Back<'g>>,
    /// The point after they went to the host, where this waits for them.
    pub(super) sent: Option<ForkPoint<'g>>,
}

impl Picking<'_> {
    /// Whether the rest of them waits for the routes, as experts of the layer lie elsewhere.
    #[must_use]
    pub fn waits(&self) -> bool {
        matches!(self.back, Some(Back::Whole(_)))
    }
}

/// What of a few tokens' picks is on its way to the host.
enum Back<'g> {
    /// The picks' ids, where the card runs the whole layer.
    Ids(Download<'g, u32>),
    /// The ids' bits, the weights and the tokens' rows, where experts of the layer lie elsewhere.
    Whole(Download<'g, f32>),
}

/// What the host knows of a layer's picks once they are complete.
pub(super) enum Known<'g> {
    /// The experts picked, and the bytes the host went over for those it ran, with how long that took.
    Picked(Vec<Picked>, Option<(Bytes, Duration)>),
    /// The experts' ids, still on their way.
    Later(Download<'g, u32>),
    /// Nothing, as nothing is to learn.
    Nothing,
}

impl<'a> Moe<'a> {
    /// Runs the picks `ids`, each of its one of `weights`, of the few tokens of `x` from the table of
    /// `card`; what the host `learns` goes there, and what it has to run as well unless the card runs
    /// the `whole` layer.
    pub(super) fn start_picks(
        &self,
        card: &Card<'a>,
        x: Tokens,
        (ids, weights): (&Slice<u32>, &Slice<f32>),
        learns: bool,
        whole: bool,
    ) -> Result<Picking<'a>, GpuError> {
        let (gpu, dim) = (card.gpu, self.width());
        let (tokens, used) = (x.len() / dim, self.router.picking.used);
        let floats = x.floats().expect("the tokens in f32");
        let back = || {
            Ok::<_, GpuError>(if whole {
                Back::Ids(gpu.queue_download(ids)?)
            } else {
                Back::Whole(card.kernels.picks_and_rows(ids, weights, floats)?)
            })
        };
        let (back, sent) = if whole {
            // The card changes engines for a copy, so in a capture its kernels go on without waiting for these.
            let back = learns.then(|| gpu.fork(back)).transpose()?;
            (back.map(Beside::leave), None)
        } else {
            // The host waits for these, so no other kernel takes the card's cores from theirs.
            let back = learns.then(back).transpose()?;
            (back, Some(gpu.fork_point()?))
        };
        let table = card.table(self.run.owner).expect("a layer with a table");
        let rows = table.read(gpu, x, dim)?;
        let picks = TokenPicks {
            ids,
            tokens,
            per_row: used,
            awaited: true,
        };
        let bytes = table.over(tokens, used);
        let products = || table.products(&card.kernels, &rows, picks, weights, !whole);
        Ok(Picking {
            products: (card.timings(tokens)).time(gpu, Lane::Work, bytes, products)?,
            tokens,
            used,
            bytes,
            back,
            sent,
        })
    }

    /// The picks' outputs of `picking` on `gpu`, a row each in the routes' order: once the routes are
    /// back, the sum of a token's experts elsewhere, run where `spread` says they lie, is in the row
    /// of the first of them.
    pub(super) fn finish_picks(
        &self,
        gpu: &Gpu,
        picking: Picking<'a>,
        mut spread: Spread<'_, 'a>,
    ) -> Result<(Buffer<f32>, Known<'a>), GpuError> {
        let Picking {
            mut products,
            tokens,
            used,
            back,
            ..
        } = picking;
        let back = match back {
            Some(Back::Whole(back)) => back,
            Some(Back::Ids(ids)) => return Ok((products, Known::Later(ids))),
            None => return Ok((products, Known::Nothing)),
        };
        #[cfg(feature = "glados-program")]
        program::queued(gpu);
        let (ids, rest) = back.read()?.split_at(tokens * used);
        let (weights, rows) = rest.split_at(tokens * used);
        let chosen = ids.iter().zip(weights);
        let chosen: Vec<Choice> = chosen
            .map(|(id, &weight)| Choice {
                expert: ExpertId(id.to_bits() as usize),
                weight,
            })
            .collect();
        let routes: Vec<Vec<Choice>> = chosen.chunks_exact(used).map(<[_]>::to_vec).collect();
        let picks = self.counted(each_pick(&routes), TokenCount::of(routes.len()));
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        spread.bring(&groups)?;
        self.tell_placed(&groups, routes.len(), &spread, &[], &[]);
        let lacks = |id: ExpertId| spread.here(id).is_none();
        let elsewhere: Vec<&[Pick]> = groups
            .iter()
            .copied()
            .filter(|group| lacks(group[0].0))
            .collect();
        let mut host = None;
        if !elsewhere.is_empty() {
            let dim = self.width();
            let mut sums = vec![0.0; rows.len()];
            let ((), took) = self.add_routed(
                &elsewhere,
                Inputs::There(rows),
                |token| token,
                Sums::Onto(&mut sums),
                &spread,
                || Ok(()),
            )?;
            host = self.hosted(&elsewhere, &spread).map(|bytes| (bytes, took));
            #[cfg(feature = "glados-program")]
            program::queues(gpu);
            for (token, (route, sums)) in routes.iter().zip(sums.chunks_exact(dim)).enumerate() {
                if let Some(pick) = route.iter().position(|choice| lacks(choice.expert)) {
                    let row = (token * used + pick) * dim;
                    gpu.upload_into(sums, &mut products.slice_mut(row..row + dim))?;
                }
            }
        }
        #[cfg(feature = "glados-program")]
        program::queues(gpu);
        Ok((products, Known::Picked(picked_of(&groups), host)))
    }
}
