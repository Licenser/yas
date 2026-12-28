//! An image encoder's pass on the CPU.

#[cfg(test)]
mod tests;

use super::attention::Head;
use super::config::{Config, Curve, Feed};
use super::patches::Patches;
use super::places::{Turns, in_tokens, nearest};
use super::{Block, Encoder, Linear, Norm};
use crate::experts::activation::Activation;
use crate::ops::{gelu, gelu_by_tanh, layer_norm, mean_square};
use crate::threads::crew;

/// The patches that a thread takes at most at a time, so few that a core's cache holds their rows.
const AT_ONCE: usize = 60;

impl Encoder<'_> {
    /// The rows that the tokens of the picture in `patches` enter the model as, one after another.
    ///
    /// # Panics
    ///
    /// When the matrices were not read into memory, or the patches are not of this encoder's size.
    #[must_use]
    pub fn rows(&self, patches: &Patches) -> Vec<f32> {
        let config = &self.config;
        let _awake = crew().awake();
        let mut rows = self.enter(patches);
        let turns = Turns::new(patches, config);
        let mut qkv = vec![0.0; 3 * rows.len()];
        for block in &self.blocks {
            block.pass(&mut rows, &mut qkv, config, &turns);
        }
        let rows = self.join(self.whole(rows, patches));
        match &self.marks {
            Some(marks) => marks.around(&rows, patches.columns.div_ceil(config.merge)),
            None => rows,
        }
    }

    /// `rows`, those of `patches`, with rows of zeros, which an RMS norm leaves so, for those that tokens lack.
    fn whole(&self, rows: Vec<f32>, patches: &Patches) -> Vec<f32> {
        let dim = self.config.dim;
        let Some(held) = in_tokens(patches, self.config.merge) else {
            return rows;
        };
        let mut whole = vec![0.0; held.len() * dim];
        for (row, patch) in whole.chunks_exact_mut(dim).zip(held) {
            if let Some(patch) = patch {
                row.copy_from_slice(&rows[patch * dim..][..dim]);
            }
        }
        whole
    }

    /// The rows that the patches enter the first block as.
    fn enter(&self, patches: &Patches) -> Vec<f32> {
        let config = &self.config;
        let values = patches.values(config);
        let count = patches.rows * patches.columns;
        let nearest = config.grid.map(|grid| nearest(patches, config, grid));
        let mut rows = vec![0.0; count * config.dim];
        let each = share(count, 1);
        let tasks = (rows.chunks_mut(each * config.dim))
            .zip(values.chunks(each * values.len() / count))
            .enumerate();
        crew().for_each(tasks.collect(), |(task, (rows, values))| {
            self.patches.apply(values, rows);
            if let (Some(places), Some(nearest)) = (&self.places, &nearest) {
                let nearest = &nearest[task * each..];
                for (row, nearest) in rows.chunks_exact_mut(config.dim).zip(nearest) {
                    for &(place, weight) in nearest {
                        let learned = &places[place as usize * config.dim..];
                        for (value, learned) in row.iter_mut().zip(learned) {
                            *value += weight * learned;
                        }
                    }
                }
            }
            if let Some(norm) = &self.first {
                norm.apply(rows, config.norm_eps);
            }
        });
        rows
    }

    /// The rows of the tokens, from those of their patches after the last block.
    fn join(&self, mut rows: Vec<f32>) -> Vec<f32> {
        let config = &self.config;
        let joined = config.dim * config.merge * config.merge;
        let tokens = rows.len() / joined;
        let mut out = vec![0.0; tokens * config.out];
        let each = share(tokens, 1);
        let tasks = (rows.chunks_mut(each * joined)).zip(out.chunks_mut(each * config.out));
        crew().for_each(tasks.collect(), |(rows, out)| {
            self.norm.apply(rows, config.norm_eps);
            let merged = self.merge.as_ref().map(|merge| merge.products(rows));
            let [first, second] = &self.join;
            let mut hidden = first.products(merged.as_deref().unwrap_or(rows));
            config.parts.last.put(&mut hidden);
            second.apply(&hidden, out);
        });
        out
    }
}

impl Block<'_> {
    /// Passes `rows`, those of all patches, through the block; `qkv` has room for their queries, keys and values.
    fn pass(&self, rows: &mut [f32], qkv: &mut [f32], config: &Config, turns: &Turns) {
        let (dim, eps) = (config.dim, config.norm_eps);
        let each = share(rows.len() / dim, 4);
        let tasks = (rows.chunks(each * dim)).zip(qkv.chunks_mut(3 * each * dim));
        crew().for_each(tasks.enumerate().collect(), |(task, (rows, qkv))| {
            let mut normed = rows.to_vec();
            self.before_attention.apply(&mut normed, eps);
            self.qkv.apply(&normed, qkv);
            for (patch, qkv) in (task * each..).zip(qkv.chunks_exact_mut(3 * dim)) {
                turns.turn(patch, &mut qkv[..2 * dim]);
            }
        });
        let qkv = &*qkv;
        let head = |number| Head::new(qkv, dim, dim / config.heads, number);
        let heads = crew().map((0..config.heads).collect(), head);
        let tasks = (rows.chunks_mut(each * dim)).zip(qkv.chunks(3 * each * dim));
        crew().for_each(tasks.collect(), |(rows, qkv)| {
            let mut taken = vec![0.0; rows.len()];
            for (number, head) in heads.iter().enumerate() {
                head.attend(qkv, dim, number, &mut taken);
            }
            let mut change = vec![0.0; rows.len()];
            self.out.apply(&taken, &mut change);
            add(rows, &change);
            taken.copy_from_slice(rows);
            self.before_mlp.apply(&mut taken, eps);
            let up = self.up.products(&taken);
            let hidden = match (config.parts.feed, &self.gate) {
                (Feed::Gated, Some(gate)) => {
                    let mut gates = gate.products(&taken);
                    let whole = vec![1.0; rows.len() / dim];
                    Activation::SwiGlu { limit: 0.0 }.apply(&mut gates, Some(&up), &whole);
                    gates
                }
                (Feed::Curved(curve), None) => {
                    let mut up = up;
                    curve.put(&mut up);
                    up
                }
                _ => unreachable!("a gate where the network has one"),
            };
            self.down.apply(&hidden, &mut change);
            add(rows, &change);
        });
    }
}

impl Curve {
    /// Puts each of `values` on the curve.
    fn put(self, values: &mut [f32]) {
        match self {
            Self::Gelu => values.iter_mut().for_each(|value| *value = gelu(*value)),
            Self::GeluByTanh => gelu_by_tanh(values),
        }
    }
}

impl Linear<'_> {
    /// What the product makes of each row of `x`.
    fn products(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; x.len() / self.weights.cols() * self.weights.rows()];
        self.apply(x, &mut out);
        out
    }

    /// Writes what the product makes of each row of `x` to `out`.
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        // TODO: multiply by panels of 16 rows, in every model: a third more products a second.
        self.weights.apply(x, out);
        if let Some(bias) = &self.bias {
            for row in out.chunks_exact_mut(bias.len()) {
                add(row, bias);
            }
        }
    }
}

impl Norm {
    /// Norms each of `rows`.
    fn apply(&self, rows: &mut [f32], eps: f32) {
        if let Some(shift) = &self.shift {
            layer_norm(rows, &self.scale, shift, eps);
            return;
        }
        for row in rows.chunks_exact_mut(self.scale.len()) {
            let even = 1.0 / (mean_square(row) + eps).sqrt();
            for (value, scale) in row.iter_mut().zip(&self.scale) {
                *value *= even * scale;
            }
        }
    }
}

impl Turns {
    /// Turns `heads`, the queries or keys of patch `patch`: a head's value and the one half a head on are a pair.
    fn turn(&self, patch: usize, heads: &mut [f32]) {
        let places = self.places[patch];
        for head in heads.chunks_exact_mut(4 * self.pairs) {
            let (first, second) = head.split_at_mut(2 * self.pairs);
            let sides =
                (first.chunks_exact_mut(self.pairs)).zip(second.chunks_exact_mut(self.pairs));
            for (place, (first, second)) in places.into_iter().zip(sides) {
                let turns = &self.by_place[place * self.pairs..];
                for ((a, b), (cos, sin)) in first.iter_mut().zip(second).zip(turns) {
                    (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
                }
            }
        }
    }
}

/// How many of `count` patches or tokens a thread takes at a time, in multiples of `together`.
fn share(count: usize, together: usize) -> usize {
    let threads = crew().threads();
    let tasks = threads * count.div_ceil(threads * AT_ONCE);
    count.div_ceil(tasks).next_multiple_of(together)
}

/// Adds `change` to `values`.
fn add(values: &mut [f32], change: &[f32]) {
    for (value, change) in values.iter_mut().zip(change) {
        *value += change;
    }
}
