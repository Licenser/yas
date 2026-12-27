//! An image encoder's pass on the CPU.

#[cfg(test)]
mod tests;

use super::attention::Head;
use super::config::Config;
use super::patches::{Patches, places};
use super::{Block, Encoder, LayerNorm, Linear};
use crate::ops::{gelu, gelu_by_tanh, layer_norm};
use crate::threads::crew;

/// The patches that a thread takes at most at a time, so few that a core's cache holds their rows.
const AT_ONCE: usize = 60;

/// The first pair of a head's values turns almost this many times as fast as its last.
const SLOWEST: f32 = 10_000.0;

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
        self.join(rows)
    }

    /// The rows that the patches enter the first block as.
    fn enter(&self, patches: &Patches) -> Vec<f32> {
        let config = &self.config;
        let values = patches.values(config);
        let places = places(patches.rows, patches.columns, config.merge);
        let places: Vec<(usize, usize)> = places.collect();
        let mut rows = vec![0.0; places.len() * config.dim];
        let each = share(places.len(), 1);
        let tasks = (rows.chunks_mut(each * config.dim))
            .zip(values.chunks(each * values.len() / places.len()))
            .zip(places.chunks(each));
        crew().for_each(tasks.collect(), |((rows, values), places)| {
            self.patches.apply(values, rows);
            for (row, &(line, column)) in rows.chunks_exact_mut(config.dim).zip(places) {
                let sides = [
                    between(line, patches.rows, config.grid),
                    between(column, patches.columns, config.grid),
                ];
                self.add_place(row, sides);
            }
        });
        rows
    }

    /// Adds to `row` what was learned of the places nearest to its patch, on each side two with their weights.
    fn add_place(&self, row: &mut [f32], [lines, columns]: [[(usize, f32); 2]; 2]) {
        for (line, by_line) in lines {
            for (column, by_column) in columns {
                let place = (line * self.config.grid + column) * row.len();
                let weight = by_line * by_column;
                for (value, learned) in row.iter_mut().zip(&self.places[place..]) {
                    *value += weight * learned;
                }
            }
        }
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
            let mut hidden = vec![0.0; rows.len()];
            let [first, second] = &self.join;
            first.apply(rows, &mut hidden);
            for value in &mut hidden {
                *value = gelu(*value);
            }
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
            let mut hidden = vec![0.0; rows.len() / dim * config.hidden];
            self.up.apply(&taken, &mut hidden);
            gelu_by_tanh(&mut hidden);
            self.down.apply(&hidden, &mut change);
            add(rows, &change);
        });
    }
}

impl Linear<'_> {
    /// Writes what the product makes of each row of `x` to `out`.
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        // TODO: multiply by panels of 16 rows, in every model: a third more products a second.
        self.weights.apply(x, out);
        for row in out.chunks_exact_mut(self.bias.len()) {
            add(row, &self.bias);
        }
    }
}

impl LayerNorm {
    /// Norms each of `rows`.
    fn apply(&self, rows: &mut [f32], eps: f32) {
        layer_norm(rows, &self.scale, &self.shift, eps);
    }
}

/// How the queries and the keys of each patch turn by its place, a half of their pairs by its row and the other by its
/// column.
struct Turns {
    /// The row and the column of each patch.
    places: Vec<(usize, usize)>,
    /// How many pairs turn by a row or a column.
    pairs: usize,
    /// The cosine and the sine of each pair's turn, for each row or column.
    by_place: Vec<(f32, f32)>,
}

impl Turns {
    fn new(patches: &Patches, config: &Config) -> Self {
        let pairs = config.dim / config.heads / 4;
        #[expect(
            clippy::cast_precision_loss,
            reason = "patches a side are far below 2^23"
        )]
        let turn = |place: usize, pair: usize| {
            let (sin, cos) = (place as f32 * SLOWEST.powf(-(pair as f32) / pairs as f32)).sin_cos();
            (cos, sin)
        };
        let side = patches.rows.max(patches.columns);
        Self {
            places: places(patches.rows, patches.columns, config.merge).collect(),
            pairs,
            by_place: (0..side)
                .flat_map(|place| (0..pairs).map(move |pair| turn(place, pair)))
                .collect(),
        }
    }

    /// Turns `heads`, the queries or keys of patch `patch`: a head's value and the one half a head on are a pair.
    fn turn(&self, patch: usize, heads: &mut [f32]) {
        let (row, column) = self.places[patch];
        for head in heads.chunks_exact_mut(4 * self.pairs) {
            let (first, second) = head.split_at_mut(2 * self.pairs);
            let sides =
                (first.chunks_exact_mut(self.pairs)).zip(second.chunks_exact_mut(self.pairs));
            for (place, (first, second)) in [row, column].into_iter().zip(sides) {
                let turns = &self.by_place[place * self.pairs..];
                for ((a, b), (cos, sin)) in first.iter_mut().zip(second).zip(turns) {
                    (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
                }
            }
        }
    }
}

/// The two places of a side of `grid` that the one at `at` of `count` lies between, with the weight of each: the first
/// and the last lie on those of the grid.
#[expect(
    clippy::cast_precision_loss,
    reason = "patches a side are far below 2^23"
)]
fn between(at: usize, count: usize, grid: usize) -> [(usize, f32); 2] {
    let (steps, along) = ((count - 1).max(1), at * (grid - 1));
    let (place, rest) = (along / steps, (along % steps) as f32 / steps as f32);
    [(place, 1.0 - rest), ((place + 1).min(grid - 1), rest)]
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
