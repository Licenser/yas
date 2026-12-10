//! The feed-forward layer: a router sends each token to a few experts, and a shared expert sees
//! every token.

#[cfg(test)]
mod tests;

use crate::deepseek41::config;
use crate::deepseek41::kernels::Kernels;
use crate::gpu::{Gpu, GpuError};
use crate::probes;
use crate::weights::Weights;
use cudarc::driver::{CudaSlice, CudaView};

/// An expert's index within its layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertId(pub usize);

/// An expert a token goes to, and the weight of its output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub expert: ExpertId,
    pub weight: f32,
}

/// Scores the experts for each token and picks the ones it goes to.
#[derive(Debug)]
pub struct Router<'a> {
    project: Weights<'a>,
    /// Steers which experts are picked, leaving their weights alone.
    bias: Vec<f32>,
    used: usize,
    scale: f32,
    normalize: bool,
}

/// A gated feed-forward network whose activations are clamped to `limit`, when positive.
#[derive(Debug)]
pub struct Expert<'a> {
    gate: Weights<'a>,
    up: Weights<'a>,
    down: Weights<'a>,
    limit: f32,
}

/// The routed experts of a layer and its shared expert.
#[derive(Debug)]
pub struct Moe<'a> {
    router: Router<'a>,
    experts: Vec<Expert<'a>>,
    shared: Expert<'a>,
}

impl<'a> Router<'a> {
    /// # Panics
    ///
    /// When `project` and `bias` do not score `sizes.experts` experts, or when `sizes.used` is not
    /// between one and that.
    #[must_use]
    pub fn new(project: Weights<'a>, bias: Vec<f32>, sizes: &config::Moe) -> Self {
        assert!(
            project.rows() == sizes.experts && bias.len() == sizes.experts,
            "a score per expert"
        );
        assert!((1..=sizes.experts).contains(&sizes.used), "experts used");
        Self {
            project,
            bias,
            used: sizes.used,
            scale: sizes.scale,
            normalize: sizes.normalize,
        }
    }

    /// The experts each token of `x` goes to, highest biased score first.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    #[must_use]
    pub fn route(&self, x: &[f32]) -> Vec<Vec<Choice>> {
        let mut logits = vec![0.0; x.len() / self.project.cols() * self.bias.len()];
        self.project.apply(x, &mut logits);
        self.routes(&logits)
    }

    /// The experts each token goes to, from its row of the router's `logits`.
    fn routes(&self, logits: &[f32]) -> Vec<Vec<Choice>> {
        logits
            .chunks_exact(self.bias.len())
            .map(|logits| self.choose(&logits.iter().map(|l| score(*l)).collect::<Vec<_>>()))
            .collect()
    }

    /// Picks the `used` experts with the highest biased `scores`, weighed by their unbiased ones.
    fn choose(&self, scores: &[f32]) -> Vec<Choice> {
        let biased: Vec<f32> = scores.iter().zip(&self.bias).map(|(s, b)| s + b).collect();
        let higher = |a: &usize, b: &usize| biased[*b].total_cmp(&biased[*a]);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.select_nth_unstable_by(self.used - 1, higher);
        order.truncate(self.used);
        order.sort_unstable_by(higher);
        let total: f32 = order.iter().map(|e| scores[*e]).sum();
        let divisor = if self.normalize && self.used > 1 {
            total + 1e-20
        } else {
            1.0
        };
        order
            .into_iter()
            .map(|e| Choice {
                expert: ExpertId(e),
                weight: scores[e] / divisor * self.scale,
            })
            .collect()
    }
}

/// `sqrt(softplus(logit))`, with softplus taken as the identity past 20 as torch does.
fn score(logit: f32) -> f32 {
    let softplus = if logit > 20.0 {
        logit
    } else {
        logit.exp().ln_1p()
    };
    softplus.sqrt()
}

impl<'a> Expert<'a> {
    /// # Panics
    ///
    /// When the matrices do not chain from the model width to a hidden width and back.
    #[must_use]
    pub fn new(gate: Weights<'a>, up: Weights<'a>, down: Weights<'a>, limit: f32) -> Self {
        assert!(
            gate.rows() == up.rows() && gate.rows() == down.cols(),
            "hidden width"
        );
        assert!(
            gate.cols() == up.cols() && gate.cols() == down.rows(),
            "model width"
        );
        Self {
            gate,
            up,
            down,
            limit,
        }
    }

    /// Writes into `out` each token's output, scaled by its entry in `weights`.
    ///
    /// # Panics
    ///
    /// When `x` and `out` are not a token per weight.
    pub fn apply(&self, x: &[f32], weights: &[f32], out: &mut [f32]) {
        let (dim, hidden) = (self.gate.cols(), self.gate.rows());
        assert!(
            x.len() == weights.len() * dim && out.len() == x.len(),
            "a token per weight"
        );
        let mut gate = vec![0.0; weights.len() * hidden];
        let mut up = vec![0.0; gate.len()];
        self.gate.apply(x, &mut gate);
        self.up.apply(x, &mut up);
        activate(&mut gate, &up, weights, self.limit);
        self.down.apply(&gate, out);
    }

    /// [`Expert::apply`] for the tokens of `x` on the GPU of `kernels`, with `weights` there;
    /// gives their outputs there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not a token per weight.
    pub fn apply_on_gpu(
        &self,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
        weights: &CudaView<f32>,
    ) -> Result<CudaSlice<f32>, GpuError> {
        let gpu = kernels.gpu;
        assert_eq!(
            x.len(),
            weights.len() * self.gate.cols(),
            "a token per weight"
        );
        let mut gate = self.gate.apply_on_gpu(gpu, x)?;
        let up = self.up.apply_on_gpu(gpu, x)?;
        kernels.activate(&mut gate, &up, weights, self.limit)?;
        self.down.apply_on_gpu(gpu, &gate)
    }

    /// Whether its three matrices are on `gpu`.
    fn is_on(&self, gpu: &Gpu) -> bool {
        [&self.gate, &self.up, &self.down]
            .iter()
            .all(|weights| weights.is_on(gpu))
    }
}

/// Turns each row of `gate` into its token's `weights` entry times `silu(gate) * up`, the two
/// clamped to `limit` when it is positive.
pub(crate) fn activate(gate: &mut [f32], up: &[f32], weights: &[f32], limit: f32) {
    let hidden = gate.len() / weights.len();
    let rows = gate.chunks_exact_mut(hidden).zip(up.chunks_exact(hidden));
    for ((gate, up), weight) in rows.zip(weights) {
        for (gate, &up) in gate.iter_mut().zip(up) {
            let (g, u) = if limit > 0.0 {
                (gate.min(limit), up.clamp(-limit, limit))
            } else {
                (*gate, up)
            };
            *gate = weight * (g / (1.0 + (-g).exp()) * u);
        }
    }
}

impl<'a> Moe<'a> {
    /// # Panics
    ///
    /// When there is not an expert per router score, or the experts differ in model width.
    #[must_use]
    pub fn new(router: Router<'a>, experts: Vec<Expert<'a>>, shared: Expert<'a>) -> Self {
        assert_eq!(experts.len(), router.bias.len(), "an expert per score");
        let dim = router.project.cols();
        assert!(
            experts
                .iter()
                .chain([&shared])
                .all(|e| e.gate.cols() == dim),
            "model width"
        );
        Self {
            router,
            experts,
            shared,
        }
    }

    /// The matrices every token is multiplied with, the router's and the shared expert's; and
    /// each routed expert's three.
    pub fn weights_mut(
        &mut self,
    ) -> (
        impl Iterator<Item = &mut Weights<'a>>,
        impl Iterator<Item = [&mut Weights<'a>; 3]>,
    ) {
        let shared = &mut self.shared;
        let always = [
            &mut self.router.project,
            &mut shared.gate,
            &mut shared.up,
            &mut shared.down,
        ];
        let routed = (self.experts.iter_mut()).map(|e| [&mut e.gate, &mut e.up, &mut e.down]);
        (always.into_iter(), routed)
    }

    /// Writes into `out` the experts' weighted outputs for each token of `x`, plus the shared one.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` differs from it in length.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        let dim = self.router.project.cols();
        assert!(
            x.len().is_multiple_of(dim) && out.len() == x.len(),
            "whole tokens"
        );
        let picks = picks(self.router.route(x));
        out.fill(0.0);
        self.add_routed(picks.chunk_by(|a, b| a.0 == b.0), x, out);
        let mut shared = vec![0.0; x.len()];
        probes::expert_start(self.experts.len(), x.len() / dim);
        self.shared.apply(x, &vec![1.0; x.len() / dim], &mut shared);
        probes::expert_done(self.experts.len());
        for (out, shared) in out.iter_mut().zip(&shared) {
            *out += shared;
        }
    }

    /// [`Moe::apply`] for the tokens of `x` on the GPU of `kernels`; gives their outputs there. The
    /// routed experts held there run there, queued before the host runs the others.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    pub fn apply_on_gpu(
        &self,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>, GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.project.cols();
        let tokens = x.len() / dim;
        assert_eq!(x.len(), tokens * dim, "whole tokens");
        let logits = self.router.project.apply_on_gpu(gpu, x)?;
        let picks = picks(self.router.routes(&gpu.download(&logits)?));
        let (here, elsewhere): (Vec<&[Pick]>, Vec<&[Pick]>) = picks
            .chunk_by(|a, b| a.0 == b.0)
            .partition(|group| self.experts[group[0].0.0].is_on(gpu));
        // The host reads its experts' rows before the GPU's experts hold the stream.
        let on_host = if elsewhere.is_empty() {
            Vec::new()
        } else {
            gpu.download(x)?
        };

        let token = |(_, token, _): &Pick| u32::try_from(*token).expect("tokens fit in u32");
        let rows: Vec<u32> = here.iter().flat_map(|g| g.iter().map(token)).collect();
        let weights: Vec<f32> = here.iter().flat_map(|g| g.iter().map(|p| p.2)).collect();
        let (rows, weights) = (gpu.upload(&rows)?, gpu.upload(&weights)?);
        let ones = gpu.upload(&vec![1.0; tokens])?;
        let mut out = self.shared.apply_on_gpu(kernels, x, &ones.slice(..))?;
        let mut at = 0;
        for group in &here {
            let span = at..at + group.len();
            at = span.end;
            let rows = rows.slice(span.clone());
            let inputs = kernels.gather_rows(x, &rows, dim)?;
            let expert = &self.experts[group[0].0.0];
            let outputs = expert.apply_on_gpu(kernels, &inputs, &weights.slice(span))?;
            kernels.scatter_add_rows(&outputs, &rows, &mut out)?;
        }

        if !elsewhere.is_empty() {
            let mut sums = vec![0.0; x.len()];
            self.add_routed(elsewhere.into_iter(), &on_host, &mut sums);
            kernels.add(&mut out, &gpu.upload(&sums)?)?;
        }
        Ok(out)
    }

    /// Adds into `out` the weighted outputs of the experts of `groups`, each an expert's picks,
    /// for their tokens of `x`.
    fn add_routed<'p>(&self, groups: impl Iterator<Item = &'p [Pick]>, x: &[f32], out: &mut [f32]) {
        let dim = self.router.project.cols();
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        for group in groups {
            inputs.clear();
            for (_, token, _) in group {
                inputs.extend_from_slice(&x[token * dim..(token + 1) * dim]);
            }
            let weights: Vec<f32> = group.iter().map(|(_, _, weight)| *weight).collect();
            outputs.resize(inputs.len(), 0.0);
            probes::expert_start(group[0].0.0, group.len());
            self.experts[group[0].0.0].apply(&inputs, &weights, &mut outputs);
            probes::expert_done(group[0].0.0);
            for ((_, token, _), y) in group.iter().zip(outputs.chunks_exact(dim)) {
                for (out, y) in out[token * dim..].iter_mut().zip(y) {
                    *out += y;
                }
            }
        }
    }
}

/// An expert, a token that picked it, and the weight of its output for the token.
type Pick = (ExpertId, usize, f32);

/// Every token's picks of `routes`, by expert and then by token.
fn picks(routes: Vec<Vec<Choice>>) -> Vec<Pick> {
    let mut picks: Vec<Pick> = (routes.into_iter().enumerate())
        .flat_map(|(token, choices)| {
            choices
                .into_iter()
                .map(move |c| (c.expert, token, c.weight))
        })
        .collect();
    // Each expert runs once on all its tokens; adding in expert order matches the reference.
    picks.sort_unstable_by_key(|(expert, token, _)| (*expert, *token));
    picks
}
