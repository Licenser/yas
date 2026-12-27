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
    Beside, Buffer, Bytes, Download, EachRounding, Gpu, GpuError, GpuMatrix, Int8Rows, Lane,
    MatrixTable, Slice, TokenPicks, Tokens, int8_row_bytes,
};
#[cfg(feature = "glados-program")]
use crate::program;
use crate::rows::{Activated, RowKernels};
use crate::tokens::TokenCount;
use std::sync::Arc;
use std::time::Duration;

/// The matrices of a layer's experts on a card, by the experts' ids; zeros stand for those of an
/// expert elsewhere, so that its outputs are zeros.
#[derive(Debug)]
pub(super) struct Table {
    /// The gates, where there are some, then the ups, for one launch to multiply the picks with both.
    inner: MatrixTable,
    downs: MatrixTable,
    activation: Activation,
}

impl Table {
    /// The table of `copies` on `gpu`, when there are some and the GPU multiplies a single token with
    /// them in int8, whatever their types, or in STQ at any rates, all of one shape; `gap` holds the zeros of every
    /// table, grown where short.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the table.
    pub(super) fn of(
        gpu: &Gpu,
        copies: &Copies,
        gap: &mut Option<Arc<Buffer<u8>>>,
    ) -> Result<Option<Self>, GpuError> {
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
        if copies.count() < copies.experts.len() {
            let matrices = inner.iter().chain(&downs).flatten();
            let by_zeros = matrices.filter(|matrix| !matrix.is_in_stq());
            let most = by_zeros.map(|m| m.bytes().len()).max().unwrap_or(0);
            grow(gap, gpu, most)?;
        }
        Ok(Some(Self {
            inner: gpu.matrix_table(&inner, gap.as_ref())?,
            downs: gpu.matrix_table(&downs, gap.as_ref())?,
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

    /// The bytes the GPU goes over for `used` picks of each of `tokens` tokens, each of an expert of mean
    /// size.
    pub(super) fn over(&self, tokens: usize, used: usize) -> Bytes {
        let all = self.inner.all_bytes() + self.downs.all_bytes();
        Bytes(tokens * used * all / self.downs.len())
    }

    /// Whether it has the copies in use of every expert.
    pub(super) fn is_whole(&self) -> bool {
        self.downs.is_whole()
    }

    /// Puts the copies that `copies` has by now on `gpu` in the places let go of, where they are of the
    /// others' shape, types and activation, with `gap` as in [`Table::of`]; gives whether they are.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take them.
    pub(super) fn mend(
        &mut self,
        gpu: &Gpu,
        copies: &Copies,
        gap: &mut Option<Arc<Buffer<u8>>>,
    ) -> Result<bool, GpuError> {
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
        if copies.count() < copies.experts.len() {
            let most = self.inner.gap_bytes().max(self.downs.gap_bytes());
            grow(gap, gpu, most)?;
        }
        let count = copies.experts.len();
        let inner = |place: usize| Some(of(place % count)?.inner()[place / count]);
        gpu.mend_table(&mut self.inner, inner, gap.as_ref())?;
        gpu.mend_table(&mut self.downs, |id| Some(of(id)?.down), gap.as_ref())?;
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
    /// the tokens' `rows`.
    fn products(
        &self,
        kernels: &RowKernels,
        rows: &Rows,
        picks: TokenPicks,
        weights: &Slice<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let (count, hidden) = (picks.ids.len(), self.inner.rows());
        let steps = self.activation.inner();
        // TODO: time both products and the activation in one launch: 0.1 ms a token less on Mistral 5 Nano by plain reads (A40).
        // SAFETY: the products write every float before the activation reads it.
        let mut hiddens = unsafe { gpu.unwritten::<f32>(steps * count * hidden) }?;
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
        // SAFETY: the products write every float before the sum reads it.
        let mut products = unsafe { gpu.unwritten::<f32>(count * self.downs.rows()) }?;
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
    /// For matrices in STQ.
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

/// Has `gap` hold at least `bytes` zeros on `gpu`.
fn grow(gap: &mut Option<Arc<Buffer<u8>>>, gpu: &Gpu, bytes: usize) -> Result<(), GpuError> {
    if gap.as_ref().map_or(0, |gap| gap.len()) < bytes {
        *gap = Some(Arc::new(gpu.lasting_zeros(bytes)?));
    }
    Ok(())
}

/// A few tokens' picks that a card runs by its own routes.
pub struct Picking<'g> {
    /// The picks' weighted outputs, a row each in the routes' order, zeros for an expert elsewhere.
    products: Buffer<f32>,
    /// How many experts each token picks.
    used: usize,
    /// The bytes the card goes over for them.
    pub(super) bytes: Bytes,
    back: Option<Back<'g>>,
}

impl Picking<'_> {
    /// Whether the rest of them waits for the routes, as experts of the layer lie elsewhere.
    #[must_use]
    pub fn waits(&self) -> bool {
        self.back
            .as_ref()
            .is_some_and(|back| back.missing.is_some())
    }
}

/// What of a few tokens' picks is on its way to the host.
struct Back<'g> {
    ids: Download<'g, u32>,
    /// The picks' weights and the tokens' rows, when experts of the layer lie elsewhere.
    missing: Option<[Download<'g, f32>; 2]>,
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
        let missing =
            || Ok::<_, GpuError>([gpu.queue_download(weights)?, gpu.queue_download(floats)?]);
        let back = || {
            Ok::<_, GpuError>(Back {
                ids: gpu.queue_download(ids)?,
                missing: (!whole).then(missing).transpose()?,
            })
        };
        // The card changes engines for a copy, so in a capture its kernels go on without waiting for these.
        let back = learns.then(|| gpu.fork(back)).transpose()?;
        let back = back.map(Beside::leave);
        let table = card.table(self.row).expect("a layer with a table");
        let rows = table.read(gpu, x, dim)?;
        let picks = TokenPicks {
            ids,
            tokens,
            per_row: used,
            awaited: true,
        };
        let bytes = table.over(tokens, used);
        let products = || table.products(&card.kernels, &rows, picks, weights);
        Ok(Picking {
            products: (card.timings(tokens)).time(gpu, Lane::Work, bytes, products)?,
            used,
            bytes,
            back,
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
            used,
            back,
            ..
        } = picking;
        let Some(Back { ids, missing }) = back else {
            return Ok((products, Known::Nothing));
        };
        let Some([weights, rows]) = missing else {
            return Ok((products, Known::Later(ids)));
        };
        #[cfg(feature = "glados-program")]
        program::queued(gpu);
        let chosen = ids.read()?.iter().zip(weights.read()?);
        let chosen: Vec<Choice> = chosen
            .map(|(&id, &weight)| Choice {
                expert: ExpertId(id as usize),
                weight,
            })
            .collect();
        let routes: Vec<Vec<Choice>> = chosen.chunks_exact(used).map(<[_]>::to_vec).collect();
        let picks = self.counted(each_pick(&routes), TokenCount::of(routes.len()));
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        spread.bring(&groups)?;
        self.tell_placed(&groups, routes.len(), &spread, &[]);
        let lacks = |id: ExpertId| spread.here(id).is_none();
        let elsewhere: Vec<&[Pick]> = groups
            .iter()
            .copied()
            .filter(|group| lacks(group[0].0))
            .collect();
        let mut host = None;
        if !elsewhere.is_empty() {
            let (rows, dim) = (rows.read()?, self.width());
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
            let sums = gpu.upload_filled(sums.len(), |to| to.copy_from_slice(&sums))?;
            for (token, route) in routes.iter().enumerate() {
                if let Some(pick) = route.iter().position(|choice| lacks(choice.expert)) {
                    let row = (token * used + pick) * dim;
                    let mut to = products.slice_mut(row..row + dim);
                    gpu.copy_into(&sums.slice(token * dim..(token + 1) * dim), &mut to)?;
                }
            }
        }
        #[cfg(feature = "glados-program")]
        program::queues(gpu);
        Ok((products, Known::Picked(picked_of(&groups), host)))
    }
}
