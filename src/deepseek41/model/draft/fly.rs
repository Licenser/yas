//! `DFly2`'s parts around its stages: the anchor's row fused with the backbone's last row, and the
//! correction that picks each draft in turn from the stages' rows.
//!
//! Its parts, the fusion's slot-0 gate and the correction follow `AngelSpec`, Apache-2.0.
//! Its reading of the backbone's picks, keys and last row follows Jucee, Apache-2.0.

use super::{Draft, Logits, likeliest};
use crate::deepseek41::attention::attend;
use crate::deepseek41::config::{AttentionSizes, Config};
use crate::deepseek41::model::Model;
use crate::deepseek41::rope::{Rope, Rotation};
use crate::experts::activation::Activation;
use crate::ops::{dot, rms_norm, sigmoid};
use crate::payoff;
use crate::tokens::{Position, TokenId};
use crate::weights::Weights;
use std::time::{Duration, Instant};

/// Fuses the anchor's embedding with the backbone's last row into the anchor's row of a block.
#[derive(Debug)]
pub struct Fusion<'a> {
    /// Projects the normed embedding and the normed row, one after the other, to the model width.
    pub project: Weights<'a>,
    pub embed_norm: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    /// Each channel's gate on the projection.
    pub gate: Vec<f32>,
}

/// From each of the stages' rows after the anchor's and the token picked before it, the logits of
/// the next draft: a feed-forward, and attention over the keys the last stage read and over the
/// block's own.
#[derive(Debug)]
pub struct Correction<'a> {
    pub hidden_norm: Vec<f32>,
    pub embed_norm: Vec<f32>,
    pub gate: Weights<'a>,
    pub up: Weights<'a>,
    pub down: Weights<'a>,
    pub q_a: Weights<'a>,
    pub q_norm: Vec<f32>,
    pub q_b: Weights<'a>,
    pub kv: Weights<'a>,
    pub kv_norm: Vec<f32>,
    /// A logit per head beside the keys the last stage read.
    pub sinks: Vec<f32>,
    /// A logit per head beside the block's keys.
    pub block_sinks: Vec<f32>,
    /// Each head's bias on a block key's score by how many rows back the key is, a run of slots a
    /// head.
    pub distance_bias: Vec<f32>,
    /// Projects a joined row to each head's gate on what it reads of the block.
    pub block_gate: Weights<'a>,
    /// Each head's bias on its gate by the row's place in the block, a run of slots a head.
    pub gate_bias: Vec<f32>,
    pub out_a: Vec<Weights<'a>>,
    pub out_b: Weights<'a>,
}

/// What `DFly2` adds around its stages.
#[derive(Debug)]
pub struct FlyWeights<'a> {
    pub fusion: Fusion<'a>,
    /// The norm after the last stage.
    pub norm: Vec<f32>,
    pub correction: Correction<'a>,
}

impl Fusion<'_> {
    /// What the anchor's row gains from its `embedding` and the backbone's last row `hidden`.
    #[must_use]
    pub fn fused(&self, embedding: &[f32], hidden: &[f32], eps: f32) -> Vec<f32> {
        let dim = embedding.len();
        let mut joined = vec![0.0; 2 * dim];
        rms_norm(embedding, &self.embed_norm, eps, &mut joined[..dim]);
        rms_norm(hidden, &self.hidden_norm, eps, &mut joined[dim..]);
        let mut fused = vec![0.0; dim];
        self.project.apply(&joined, &mut fused);
        for (fused, gate) in fused.iter_mut().zip(&self.gate) {
            *fused *= gate;
        }
        fused
    }
}

/// A block's correction under way: its settings, and the keys of the rows it has read.
struct Correcting<'c, 'a, 'm> {
    weights: &'c Correction<'a>,
    model: &'c Model<'m>,
    sizes: &'c AttentionSizes,
    eps: f32,
    rope: Rope,
    scale: f32,
    keys: Vec<Vec<f32>>,
}

impl Correction<'_> {
    /// Picks each draft of the block whose stages gave the normed `rows`, the anchor's first, at
    /// positions from `start`, the anchor `anchor`: each from its row and the token before, over
    /// `context`, the keys the last stage read, as far as a step of `plan` goes. Each draft's chance
    /// is its softmax share, as a logit.
    ///
    /// # Panics
    ///
    /// When a position or a token passes `u32`.
    #[must_use]
    pub fn pick(
        &self,
        model: &Model,
        config: &Config,
        rows: &[f32],
        context: &[&[f32]],
        (anchor, start): (TokenId, Position),
        plan: &payoff::Plan,
    ) -> Draft {
        let sizes = &config.attention;
        #[expect(clippy::cast_precision_loss, reason = "head widths are small")]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference scales in f32"
        )]
        let scale = (sizes.head_dim as f64).powf(-0.5) as f32;
        let mut correcting = Correcting {
            weights: self,
            model,
            sizes,
            eps: config.norm_eps,
            rope: Rope::new(
                sizes.rope_dim,
                config.rope.compressed_theta,
                Some(&config.rope.yarn),
            ),
            scale,
            keys: Vec::new(),
        };
        let dim = config.dim;
        let joined = correcting.joined(&rows[..dim], anchor);
        let key = correcting.key(&joined, start);
        correcting.keys.push(key);
        let vocab = model.vocab();
        let (mut tokens, mut logits, mut confidence) = (Vec::new(), Vec::new(), Vec::new());
        let (mut previous, mut all) = (anchor, 1.0);
        let mut first = None;
        for (k, row) in rows.chunks_exact(dim).enumerate().skip(1) {
            let position = Position(start.0 + u32::try_from(k).expect("blocks fit in u32"));
            let y = correcting.row(row, previous, k, position, context);
            // TODO: find the token by a rough head, once a draft's chance does without every logit.
            let mut row_logits = vec![0.0; vocab];
            model.head.apply(&y, &mut row_logits);
            let best = likeliest(&row_logits);
            let score = chance(&row_logits, best);
            confidence.push(score);
            all *= sigmoid(score);
            previous = TokenId(u32::try_from(best).expect("vocabularies fit in u32"));
            tokens.push(previous);
            logits.extend(row_logits);
            first.get_or_insert_with(Instant::now);
            if !plan.goes_on(tokens.len(), all) {
                break;
            }
        }
        Draft {
            tokens,
            logits: Logits::Host(logits),
            confidence,
            further: first.map_or(Duration::ZERO, |first| first.elapsed()),
        }
    }
}

impl Correcting<'_, '_, '_> {
    /// The normed `row` and the normed embedding of `token`, one after the other.
    fn joined(&self, row: &[f32], token: TokenId) -> Vec<f32> {
        let dim = row.len();
        let mut joined = vec![0.0; 2 * dim];
        rms_norm(row, &self.weights.hidden_norm, self.eps, &mut joined[..dim]);
        let embedding = self.model.embeddings([token][..].into());
        let embed_norm = &self.weights.embed_norm;
        rms_norm(&embedding, embed_norm, self.eps, &mut joined[dim..]);
        joined
    }

    /// The block key of a `joined` row at `position`.
    fn key(&self, joined: &[f32], position: Position) -> Vec<f32> {
        let AttentionSizes {
            head_dim, rope_dim, ..
        } = *self.sizes;
        let mut raw = vec![0.0; head_dim];
        self.weights.kv.apply(joined, &mut raw);
        let mut key = vec![0.0; head_dim];
        rms_norm(&raw, &self.weights.kv_norm, self.eps, &mut key);
        self.rope
            .at(position)
            .apply(&mut key[head_dim - rope_dim..]);
        key
    }

    /// The input to the head for the `k`th `row` of the block at `position`, after `previous`.
    fn row(
        &mut self,
        row: &[f32],
        previous: TokenId,
        k: usize,
        position: Position,
        context: &[&[f32]],
    ) -> Vec<f32> {
        let w = self.weights;
        let AttentionSizes {
            heads,
            head_dim,
            rope_dim,
            q_rank,
            ..
        } = *self.sizes;
        let dim = row.len();
        let joined = self.joined(row, previous);
        let (mut gate, mut up) = (vec![0.0; w.gate.rows()], vec![0.0; w.up.rows()]);
        w.gate.apply(&joined, &mut gate);
        w.up.apply(&joined, &mut up);
        Activation::SwiGlu { limit: 0.0 }.apply(&mut gate, Some(&up), &[1.0]);
        let mut y = vec![0.0; dim];
        w.down.apply(&gate, &mut y);
        let mut low_rank = vec![0.0; q_rank];
        w.q_a.apply(&joined, &mut low_rank);
        let mut normed = vec![0.0; q_rank];
        rms_norm(&low_rank, &w.q_norm, self.eps, &mut normed);
        let mut query = vec![0.0; heads * head_dim];
        w.q_b.apply(&normed, &mut query);
        let rotation = self.rope.at(position);
        let tail = head_dim - rope_dim;
        for head in query.chunks_exact_mut(head_dim) {
            rotation.apply(&mut head[tail..]);
        }
        let key = self.key(&joined, position);
        self.keys.push(key);
        let mut read = vec![0.0; heads * head_dim];
        attend(&query, context, &w.sinks, self.scale, &mut read);
        let mut gates = vec![0.0; heads];
        w.block_gate.apply(&joined, &mut gates);
        self.read_block(&query, &gates, k, &mut read);
        let out = self.project_out(&mut read, &rotation);
        for ((y, out), row) in y.iter_mut().zip(&out).zip(row) {
            *y += out + row;
        }
        y
    }

    /// Adds to each head's `read` what it reads of the block's keys up to the `k`th, gated.
    fn read_block(&self, query: &[f32], gates: &[f32], k: usize, read: &mut [f32]) {
        let w = self.weights;
        let (heads, head_dim) = (self.sizes.heads, self.sizes.head_dim);
        let slots = w.gate_bias.len() / heads;
        let per_head = read
            .chunks_exact_mut(head_dim)
            .zip(query.chunks_exact(head_dim));
        for (h, (read, query)) in per_head.enumerate() {
            let bias = &w.distance_bias[h * slots..(h + 1) * slots];
            let scores: Vec<f32> = (self.keys.iter().enumerate())
                .map(|(j, key)| dot(query, key) * self.scale + bias[k - j])
                .collect();
            let sink = w.block_sinks[h];
            let max = scores.iter().fold(sink, |max, s| max.max(*s));
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total = weights.iter().sum::<f32>() + (sink - max).exp();
            let gate = (gates[h] + w.gate_bias[h * slots + k]).tanh();
            for (weight, key) in weights.iter().zip(&self.keys) {
                let share = gate * weight / total;
                for (read, value) in read.iter_mut().zip(key) {
                    *read += share * value;
                }
            }
        }
    }

    /// Each head of `read` turned back from `rotation`, its groups projected to their low rank,
    /// then all back to the model width.
    fn project_out(&self, read: &mut [f32], rotation: &Rotation) -> Vec<f32> {
        let w = self.weights;
        let AttentionSizes {
            head_dim,
            rope_dim,
            out_rank,
            ..
        } = *self.sizes;
        for head in read.chunks_exact_mut(head_dim) {
            rotation.undo(&mut head[head_dim - rope_dim..]);
        }
        let width = read.len() / w.out_a.len();
        let mut grouped = vec![0.0; w.out_a.len() * out_rank];
        let groups = (w.out_a.iter()).zip(read.chunks_exact(width));
        for ((matrix, part), out) in groups.zip(grouped.chunks_exact_mut(out_rank)) {
            matrix.apply(part, out);
        }
        let mut out = vec![0.0; w.out_b.rows()];
        w.out_b.apply(&grouped, &mut out);
        out
    }
}

/// The softmax share of `logits` at `best`, the largest, as a logit: the log of its weight over
/// the others'.
fn chance(logits: &[f32], best: usize) -> f32 {
    let top = logits[best];
    let others: f64 = (logits.iter().enumerate())
        .filter(|(i, _)| *i != best)
        .map(|(_, l)| f64::from(l - top).exp())
        .sum();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "confidences are read in f32"
    )]
    let chance = -others.ln() as f32;
    chance
}
