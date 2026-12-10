//! The feed-forward layer: a router sends each token to a few experts, and a shared expert sees
//! every token.

#[cfg(test)]
mod tests;

use crate::deepseek41::config;
use crate::gguf::Gguf;
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::probes;
use crate::weights::{self, Weights};
use std::io;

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
        let experts = self.bias.len();
        let mut logits = vec![0.0; x.len() / self.project.cols() * experts];
        self.project.apply(x, &mut logits);
        logits
            .chunks_exact(experts)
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

    /// Reads the expert onto `gpu` when it is still in `gguf`'s files, `gpu` has kernels for its
    /// types and it fits in `room`, which it then takes from.
    fn place(&mut self, gguf: &Gguf, gpu: &'a Gpu, room: &mut Bytes) -> Result<(), GpuError> {
        let [Some(gate), Some(up), Some(down)] =
            [&self.gate, &self.up, &self.down].map(Weights::mapped)
        else {
            return Ok(());
        };
        let size = Bytes(gate.bytes().len() + up.bytes().len() + down.bytes().len());
        if size > *room {
            return Ok(());
        }
        let read = |matrix| gpu.read(gguf, matrix);
        let copies = (read(&gate), read(&up), read(&down));
        let (gate, up, down) = match copies {
            (Ok(gate), Ok(up), Ok(down)) => (gate, up, down),
            (Err(GpuError::Unsupported(_)), ..)
            | (_, Err(GpuError::Unsupported(_)), _)
            | (.., Err(GpuError::Unsupported(_))) => return Ok(()),
            (Err(err), ..) | (_, Err(err), _) | (.., Err(err)) => return Err(err),
        };
        self.gate = Weights::Gpu(gpu, gate);
        self.up = Weights::Gpu(gpu, up);
        self.down = Weights::Gpu(gpu, down);
        room.0 -= size.0;
        Ok(())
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
        for ((gate, up), weight) in gate
            .chunks_exact_mut(hidden)
            .zip(up.chunks_exact(hidden))
            .zip(weights)
        {
            for (gate, &up) in gate.iter_mut().zip(up) {
                let (g, u) = if self.limit > 0.0 {
                    (gate.min(self.limit), up.clamp(-self.limit, self.limit))
                } else {
                    (*gate, up)
                };
                *gate = weight * (g / (1.0 + (-g).exp()) * u);
            }
        }
        self.down.apply(&gate, out);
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

    /// Reads the routed experts still in `gguf`'s files onto `gpu`, in order, each that fits in
    /// what is left of `room`.
    ///
    /// # Errors
    ///
    /// [`GpuError`] when an expert cannot be read onto the GPU.
    pub fn place_experts(
        &mut self,
        gguf: &Gguf,
        gpu: &'a Gpu,
        room: &mut Bytes,
    ) -> Result<(), GpuError> {
        for expert in &mut self.experts {
            expert.place(gguf, gpu, room)?;
        }
        Ok(())
    }

    /// Reads the routed experts still in `gguf`'s files into one region of memory.
    ///
    /// # Errors
    ///
    /// As [`weights::read_in`].
    pub fn read_in(&mut self, gguf: &Gguf) -> io::Result<()> {
        let experts = self.experts.iter_mut();
        weights::read_in(
            gguf,
            experts.flat_map(|e| [&mut e.gate, &mut e.up, &mut e.down]),
        )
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
        let mut work: Vec<(ExpertId, usize, f32)> = (self.router.route(x).into_iter().enumerate())
            .flat_map(|(token, choices)| {
                choices
                    .into_iter()
                    .map(move |c| (c.expert, token, c.weight))
            })
            .collect();
        // Each expert runs once on all its tokens; adding in expert order matches the reference.
        work.sort_unstable_by_key(|(expert, token, _)| (*expert, *token));
        out.fill(0.0);
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        for group in work.chunk_by(|a, b| a.0 == b.0) {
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
        let mut shared = vec![0.0; x.len()];
        probes::expert_start(self.experts.len(), x.len() / dim);
        self.shared.apply(x, &vec![1.0; x.len() / dim], &mut shared);
        probes::expert_done(self.experts.len());
        for (out, shared) in out.iter_mut().zip(&shared) {
            *out += shared;
        }
    }
}
