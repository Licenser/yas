//! Qwen4's feed-forward layer: its routed experts, where they lie, and beside them its shared expert
//! on the GPU that runs the layer.

use crate::experts::places::Held;
use crate::experts::table::Picking;
use crate::experts::{self, Early, Expert};
use crate::gpu::{Buffer, Choice, Formed, Forms, GpuError, Slice, Tokens, Way};
use crate::quant::Rounding;
use crate::qwen4::kernels::{Kernels, Route, SharedGates};
use crate::weights::Weights;
use std::sync::Arc;

/// The experts of one layer: routed experts, of which a router picks some for each token, and a
/// shared expert every token passes through, gated by its own product with the token.
pub struct Moe<'a> {
    pub(crate) routed: experts::Moe<'a>,
    pub(crate) shared: Expert<'a>,
    pub(crate) shared_gate: Arc<Buffer<f32>>,
    /// A one for each of up to [`FEW`] tokens: the weights of their shared expert.
    pub(crate) ones: Arc<Buffer<f32>>,
}

/// A few tokens' picked experts' ids and their outputs' weights.
type Chosen<'c> = (&'c Slice<u32>, &'c Slice<f32>);

/// Most tokens of a pass whose experts the GPU picks and multiplies without the host.
pub const FEW: usize = experts::STEP_TOKENS;

/// The output of a mixture of experts: summed, or a few tokens' in parts, which the write into
/// the streams sums.
pub enum Output {
    Summed(Buffer<f32>),
    /// The shared expert's output, ungated, with what gates it, and the picked experts' outputs, weighted,
    /// a row each.
    Parts {
        shared: Buffer<f32>,
        gates: Gates,
        picked: Buffer<f32>,
    },
}

/// What gates a few tokens' shared expert, as [`SharedGates`] says.
pub enum Gates {
    Made(Buffer<f32>),
    Of {
        x: Buffer<f32>,
        weight: Arc<Buffer<f32>>,
    },
}

impl Gates {
    /// The gates as the kernels take them.
    #[must_use]
    pub fn of(&self) -> SharedGates<'_> {
        match self {
            Self::Made(gates) => SharedGates::Made(gates),
            Self::Of { x, weight } => SharedGates::Of { x, weight },
        }
    }
}

/// The work of a layer's experts queued ahead of its routes.
pub enum Started<'g> {
    /// The shared expert's outputs, gated, and the routes on their way to the host.
    Routed(Early<'g>),
    /// A few tokens' shared expert's outputs, ungated, their gates where they are made ahead of the write,
    /// and the picks the GPU runs by itself.
    Picked {
        shared: Buffer<f32>,
        gates: Option<Buffer<f32>>,
        picking: Box<Picking<'g>>,
    },
}

impl Started<'_> {
    /// Whether the rest waits for the routes.
    #[must_use]
    pub fn waits(&self) -> bool {
        match self {
            Self::Routed(_) => true,
            Self::Picked { picking, .. } => picking.waits(),
        }
    }
}

impl<'a> Moe<'a> {
    /// The matrices every token is multiplied with: the router's and the shared expert's.
    pub(crate) fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        self.routed.weights_mut().chain(self.shared.weights_mut())
    }

    /// The forms in which a pass of `tokens` tokens reads the rows that [`Moe::start`] takes, its experts
    /// where `held` has them.
    #[must_use]
    pub(crate) fn reads(&self, kernels: &Kernels, held: &Held, tokens: usize) -> Forms {
        // The shared expert's gate reads f32.
        let read = if held.picks_here(&self.routed, tokens) {
            Forms::int8(Rounding::Plain)
        } else {
            self.routed.reads(&kernels.rows, tokens) | self.shared.reads(kernels.gpu, tokens)
        };
        read | Forms::FLOATS
    }

    /// The experts' work for the tokens of `x` that waits for no routes, the routed experts where
    /// `held` has them; a single token's experts read its int8 row where given, its picks are `route`
    /// where its read routed it, and the GPU picks a few tokens' experts by itself where it can.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn start(
        &self,
        kernels: &Kernels,
        held: &Held<'_, 'a>,
        x: &Formed,
        route: Option<Route>,
    ) -> Result<Started<'a>, GpuError> {
        let tokens = x.tokens().len() / self.routed.width();
        if held.picks_here(&self.routed, tokens) {
            if !held.whole(&self.routed) {
                return self.start_few(kernels, held, x, route, Way::WithRouter);
            }
            // Outside a capture the work beside other work goes in the order it is queued.
            let orders = route.is_none() && kernels.gpu.is_capturing();
            let runs = |way| way == Way::WithRouter || (way == Way::WithRoute && orders);
            let (choice, begun) = (self.shared_expert(kernels), Way::WithRouter);
            return (kernels.gpu).choose(choice, tokens, begun, runs, |order| {
                self.start_few(kernels, held, x, route, order)
            });
        }
        let mut early = held.start(&self.routed, x.tokens(), x.tokens())?;
        // The shared expert runs while the host waits for the routes.
        early.add_to(self.gated(kernels, x)?);
        Ok(Started::Routed(early))
    }

    /// The choice of when the shared expert starts beside the routing.
    fn shared_expert(&self, kernels: &Kernels) -> Choice {
        let down = (self.shared.down().matrix_on(kernels.gpu))
            .expect("a shared expert on the GPU of its layer");
        Choice::shared_expert(down, self.routed.count(), self.routed.router().used())
    }

    /// [`Moe::start`] for a few tokens, whose experts the GPU picks by itself where `held` has them, the
    /// shared expert in `order` where the tokens are still to be routed.
    fn start_few(
        &self,
        kernels: &Kernels,
        held: &Held<'_, 'a>,
        x: &Formed,
        route: Option<Route>,
        order: Way,
    ) -> Result<Started<'a>, GpuError> {
        let (gpu, rows, dim) = (kernels.gpu, &kernels.rows, self.routed.width());
        let tokens = x.tokens().len() / dim;
        let rounded = &*x.tokens().int8_rows(gpu, dim, Rounding::Plain)?;
        let read = || Tokens::Rounded(x.floats(), rounded);
        let ones = self.ones.slice(..tokens);
        let shared = || self.shared.weighed_on_gpu(rows, read(), &ones);
        let gates = || kernels.shared_gates(x.floats(), &self.shared_gate);
        let (router, lifted) = (self.routed.router(), held.lifted(&self.routed));
        let start_picks = |x: Tokens, chosen: Chosen| held.start_picks(&self.routed, x, chosen);
        // TODO: time all gates and ups in one launch, all downs in one: 0.033 ms less at most at one token, more at 4 (Qwen4-35B, A40).
        let (shared, gates, picking) = if order == Way::WithRoute && route.is_none() {
            let gates = gpu.fork(gates)?;
            let scores = router.scores_on_gpu(gpu, x.floats().into())?;
            let routing = gpu.fork_point()?;
            let (ids, weights) = router.pick_by(rows, &scores, lifted.as_ref())?;
            let shared = gpu.fork_from(routing, shared)?;
            let picking = start_picks(read(), (&ids, &weights))?;
            (shared.join()?, Some(gates.join()?), picking)
        } else {
            // The shared expert and its gates read the tokens alone, so they run beside the routing and the picks.
            let ((shared, gates), picking) = held.beside_picks(
                &self.routed,
                || {
                    // TODO: fork the gates at one token: 0.05 to 0.07 ms less on an A40, 0.1 to 0.12 on a 2080 Ti, more at 2 to 8.
                    let shared = shared()?;
                    // Queued, not beside the experts, the launch takes an A40 longer than the write takes to make them.
                    // TODO: queue it from 4 tokens on, for the read to add the write: 0.9 to 1.5 us a layer less by an A40's sums.
                    let gates = gpu.is_capturing().then(gates);
                    Ok((shared, gates.transpose()?))
                },
                || {
                    let (ids, weights) = match route {
                        Some(Route { ids, weights }) => (ids, weights),
                        None => router.pick_on_gpu(rows, x.floats().into(), lifted.as_ref())?,
                    };
                    start_picks(read(), (&ids, &weights))
                },
            )?;
            (shared, gates, picking)
        };
        Ok(Started::Picked {
            shared,
            gates,
            picking: Box::new(picking),
        })
    }

    /// The sum of each token's experts' outputs, weighed as the router says, and of its shared
    /// expert's output, gated by `shared_gate`, after the work `started` for the tokens of `x`; a few
    /// tokens' output comes in parts where the GPU picks their experts by itself.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the write makes the gates and `x` is not in f32.
    pub fn finish(
        &self,
        held: &mut Held<'_, 'a>,
        mut x: Formed,
        started: Started<'a>,
    ) -> Result<Output, GpuError> {
        match started {
            Started::Routed(early) => {
                let summed = held.finish(&self.routed, x.tokens(), early)?;
                Ok(Output::Summed(summed))
            }
            Started::Picked {
                shared,
                gates,
                picking,
            } => {
                let picked = held.finish_picks(&self.routed, *picking, x.tokens())?;
                let gates = gates.map_or_else(
                    || Gates::Of {
                        x: x.floats.take().expect("the tokens in f32"),
                        weight: Arc::clone(&self.shared_gate),
                    },
                    Gates::Made,
                );
                Ok(Output::Parts {
                    shared,
                    gates,
                    picked,
                })
            }
        }
    }

    /// The shared expert's output for the tokens of `x`, gated.
    fn gated(&self, kernels: &Kernels, x: &Formed) -> Result<Buffer<f32>, GpuError> {
        let shared = self.shared.alone_on_gpu(&kernels.rows, x.tokens())?;
        // TODO: write the gated rows in a kernel, -0 as +0: the zeros take an A40 90 us at 7,172 tokens.
        let mut out = kernels.gpu.zeros(shared.len())?;
        kernels.add_gated(&mut out, &shared, x.floats(), &self.shared_gate)?;
        Ok(out)
    }
}
