//! Mistral 5's experts: routed ones that run rows of a narrower width of their own, made of the
//! streams as they were before the layer's mixer, and a shared one that runs the streams after it. In
//! Flash's next-token layer both read the row after the mixer.

use super::streams::Read;
use crate::experts::places::Held;
use crate::experts::table::Picking;
use crate::experts::{self, Early, Expert};
use crate::gpu::{Buffer, Formed, Forms, Gpu, GpuError};
use crate::rows::{Norm, RowKernels, Squares};
use crate::weights::Weights;

/// Most tokens of a pass whose experts the GPU picks and multiplies without the host.
pub const FEW: usize = experts::STEP_TOKENS;

/// The experts of one layer.
pub struct Moe<'a> {
    /// How the routed experts read the streams before the mixer, where they have a read of their own.
    pub(super) read: Option<Read>,
    /// To the width of the routed experts.
    pub(super) down: Weights<'a>,
    pub(super) routed: experts::Moe<'a>,
    /// The norm of the routed experts' sum.
    pub(super) norm: Buffer<f32>,
    /// From the width of the routed experts.
    pub(super) up: Weights<'a>,
    /// How the shared expert reads the streams.
    pub(super) read_shared: Read,
    pub(super) shared: Expert<'a>,
}

/// The routed experts' work that waits for no routes.
pub(super) enum Started<'g> {
    /// All of it: their sum at the streams' width.
    Summed(Buffer<f32>),
    /// The routes on their way to the host, and the rows the experts run.
    Routed { early: Early<'g>, x: Buffer<f32> },
    /// The picks of a few tokens, of which the GPU runs those it holds by itself, and the rows the experts run.
    Picked {
        picking: Picking<'g>,
        x: Buffer<f32>,
    },
}

impl Started<'_> {
    /// Whether the rest waits for the routes.
    pub fn waits(&self) -> bool {
        !matches!(self, Self::Summed(_))
    }
}

impl<'a> Moe<'a> {
    /// The matrices every token is multiplied with.
    pub(super) fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        ([&mut self.down, &mut self.up].into_iter())
            .chain(self.routed.weights_mut())
            .chain(self.shared.weights_mut())
    }

    /// The forms in which the routed experts and their router read `tokens` tokens of the streams on `gpu`.
    pub(super) fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        self.down.reads(gpu, tokens) | self.routed.router().reads(gpu, tokens)
    }

    /// Queues what of the routed experts' work for the tokens of `x`, their read of the streams, waits
    /// for no routes, the experts where `held` has them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn start(
        &self,
        kernels: &RowKernels,
        held: &mut Held<'_, 'a>,
        x: &Formed,
    ) -> Result<Started<'a>, GpuError> {
        // TODO: multiply by `down` and the router in one launch in a long read: 235 us a layer for 393 at 512 tokens (RTX 2080 Ti).
        // TODO: time both beside each other for a few tokens: 16.8 us for 21.3 at one (A40), 18.3 for 21.4 (RTX 2080 Ti).
        let rows = self.down.apply_on_gpu(kernels.gpu, x.tokens())?;
        let tokens = rows.len() / self.down.rows();
        if held.picks_here(&self.routed, tokens) {
            let (router, lifted) = (self.routed.router(), held.lifted(&self.routed));
            let (ids, weights) = router.pick_on_gpu(kernels, x.tokens(), lifted.as_ref())?;
            let picks = || held.start_picks(&self.routed, (&rows).into(), (&ids, &weights));
            let ((), picking) = held.beside_picks(&self.routed, || Ok(()), picks)?;
            let waits = picking.waits();
            let started = Started::Picked { picking, x: rows };
            if waits {
                return Ok(started);
            }
            return (self.finish(kernels, held, started)).map(Started::Summed);
        }
        let early = held.start(&self.routed, x.tokens(), (&rows).into())?;
        Ok(Started::Routed { early, x: rows })
    }

    /// The sum of each token's routed experts at the streams' width, after the work `started`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub(super) fn finish(
        &self,
        kernels: &RowKernels,
        held: &mut Held<'_, 'a>,
        started: Started<'a>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, width) = (kernels.gpu, self.norm.len());
        let norm = Norm {
            weight: &self.norm,
            width,
            eps: self.read_shared.eps,
            squares: Squares::Floats,
        };
        let sums = match started {
            Started::Summed(update) => return Ok(update),
            Started::Routed { early, x } => held.finish(&self.routed, (&x).into(), early)?,
            Started::Picked { picking, x } => {
                let tokens = x.len() / self.down.rows();
                let used = self.routed.router().used();
                let picked = held.finish_picks(&self.routed, picking, (&x).into())?;
                let forms = self.up.reads(gpu, tokens);
                let normed = kernels.normed_sums(&picked, used, &norm, forms)?;
                return self.up.apply_on_gpu(gpu, normed.tokens());
            }
        };
        let int8 = self.up.takes_int8(gpu, sums.len() / width);
        let normed = kernels.normed_rows(&sums, &norm, int8)?;
        self.up.apply_on_gpu(gpu, normed.tokens())
    }
}
