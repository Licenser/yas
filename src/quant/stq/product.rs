//! Products of two rows of tiles with tokens rounded to 13 bits, summed in integers.

use super::{Rate, SIDE, TURNED, UNITS, tile, units};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest::Compared;
use crate::tokens::TokenCount;
use serde::Serialize;

/// What the largest value of a run of a token rounds to: a lane's sum over the run stays below 2^31.
pub(super) const LARGEST: f32 = 4095.0;

/// Tiles across a run.
pub(super) const ACROSS: usize = TURNED / SIDE;

/// The sums of a row that are kept apart over a run, one for every fourth pair of inputs.
pub(super) const LANES: usize = 4;

/// The input at each place of a token's 16 for a tile, so that the pairs come in the order of the lanes: those of
/// the windows' first weights, then those of their second.
pub(super) const PLACES: [usize; SIDE] = [0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15];

/// Tokens as [`Stq::products`](super::Stq::products) takes them: scaled and rotated for one matrix, each run
/// of [`TURNED`] values rounded with a scale of its own.
#[derive(Clone, Debug)]
pub struct Tokens {
    /// Each 16 inputs in the order of [`PLACES`].
    values: Vec<i16>,
    scales: Vec<f32>,
    cols: usize,
}

/// A run of a token: its inputs for each tile across, and its scale.
pub(super) type Run<'a> = (&'a [[i16; SIDE]; ACROSS], f32);

impl Tokens {
    /// The tokens of `x`, `cols` values each, which are scaled and rotated.
    pub(super) fn new(x: &[f32], cols: usize) -> Self {
        let round = rounding(Runnable::latest());
        let mut values = vec![0; x.len()];
        let runs = x.as_chunks().0.iter().zip(values.as_chunks_mut().0);
        let scales = runs.map(|(run, values)| round(run, values)).collect();
        Self {
            values,
            scales,
            cols,
        }
    }

    /// How many values a token has.
    pub(super) fn cols(&self) -> usize {
        self.cols
    }

    /// How many tokens there are.
    pub(crate) fn count(&self) -> usize {
        self.values.len() / self.cols
    }

    /// Run `run` of each token.
    pub(super) fn runs(&self, run: usize) -> impl Iterator<Item = Run<'_>> {
        let places = self.values.as_chunks::<SIDE>().0.as_chunks::<ACROSS>().0;
        let runs = places.iter().zip(self.scales.iter().copied());
        runs.skip(run).step_by(self.cols / TURNED)
    }
}

/// Rounds a run of a token into the last, each 16 inputs in the order of [`PLACES`], and gives its scale.
pub(super) type Rounding = fn(&[f32; TURNED], &mut [i16; TURNED]) -> f32;

/// The rounding compiled for a set of this CPU.
pub(super) fn rounding(on: Runnable) -> Rounding {
    match on.set() {
        InstructionSet::Portable => rounded,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(
            // TODO: AVX-512.
            X86::Avx2 | X86::AvxVnni | X86::Avx512 | X86::Avx512Vnni | X86::Avx512Vbmi,
        ) => |run, values| {
            // SAFETY: the CPU has AVX2.
            unsafe { super::avx2::rounded(run, values) }
        },
    }
}

/// The rounding for any CPU.
pub(super) fn rounded(run: &[f32; TURNED], values: &mut [i16; TURNED]) -> f32 {
    let largest = run.iter().fold(0.0_f32, |most, x| most.max(x.abs()));
    let inverse = inverse(largest);
    let inputs = run.as_chunks::<SIDE>().0;
    for (inputs, values) in inputs.iter().zip(values.as_chunks_mut::<SIDE>().0) {
        for (value, col) in values.iter_mut().zip(PLACES) {
            // The scale bounds every value to 4095.
            #[expect(clippy::cast_possible_truncation, reason = "within i16 by the scale")]
            let rounded = (inputs[col] * inverse).round_ties_even() as i16;
            *value = rounded;
        }
    }
    largest / LARGEST
}

/// What the values of a run are multiplied by, whose `largest` rounds to [`LARGEST`].
pub(super) fn inverse(largest: f32) -> f32 {
    if largest > 0.0 {
        LARGEST / largest
    } else {
        0.0
    }
}

/// Fills the last with the products of two rows of tiles at a rate with tokens, a row's products together.
pub(super) type Kernel = fn(Rate, &[u8], &Tokens, &mut [f32]);

/// The windows of a tile that a kernel for a CPU's vectors takes in one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Windows {
    Eight,
    Sixteen,
}

/// A row of tiles at a rate that a kernel multiplies with `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TilesTimed {
    pub rate: Rate,
    pub tokens: TokenCount,
}

/// The latest times of the kernels on this CPU, for every rate and count of tokens that was timed.
#[must_use]
pub fn compared() -> Vec<Compared<TilesTimed, Windows>> {
    match Runnable::latest().set() {
        InstructionSet::Portable => Vec::new(),
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(
            // TODO: AVX-512.
            X86::Avx2 | X86::AvxVnni | X86::Avx512 | X86::Avx512Vnni | X86::Avx512Vbmi,
        ) => super::avx2::compared(),
    }
}

/// The kernels compiled for a set of this CPU.
#[cfg(test)]
pub(super) fn kernels(on: Runnable) -> Vec<Kernel> {
    match on.set() {
        InstructionSet::Portable => vec![portable],
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(
            // TODO: AVX-512.
            X86::Avx2 | X86::AvxVnni | X86::Avx512 | X86::Avx512Vnni | X86::Avx512Vbmi,
        ) => super::avx2::KERNELS.to_vec(),
    }
}

/// The quickest kernel on this CPU for tiles at `rate` with `count` tokens.
pub(super) fn kernel(rate: Rate, count: usize) -> Kernel {
    match Runnable::latest().set() {
        InstructionSet::Portable => portable,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(
            // TODO: AVX-512.
            X86::Avx2 | X86::AvxVnni | X86::Avx512 | X86::Avx512Vnni | X86::Avx512Vbmi,
        ) => super::avx2::kernel(rate, count),
    }
}

/// The kernel for any CPU.
pub(super) fn portable(rate: Rate, tiles: &[u8], tokens: &Tokens, out: &mut [f32]) {
    let count = tokens.count();
    let mut sums = vec![[[0.0; LANES]; 2 * SIDE]; count];
    let runs = tiles.chunks_exact(2 * ACROSS * rate.tile_bytes());
    for (run, tiles) in runs.enumerate() {
        let tiles = tiles.chunks_exact(rate.tile_bytes());
        let tiles: Vec<_> = tiles.map(|bytes| tile(rate, bytes, units)).collect();
        for ((inputs, scale), sums) in tokens.runs(run).zip(&mut sums) {
            let mut totals = [[0; LANES]; 2 * SIDE];
            for (number, weights) in tiles.iter().enumerate() {
                let totals = &mut totals.as_chunks_mut::<SIDE>().0[number % 2];
                for (weights, totals) in weights.iter().zip(totals) {
                    for (place, &x) in inputs[number / 2].iter().enumerate() {
                        totals[place / 2 % LANES] += weights[PLACES[place]] * i32::from(x);
                    }
                }
            }
            let lanes = sums.as_flattened_mut().iter_mut();
            for (sum, &total) in lanes.zip(totals.as_flattened()) {
                #[expect(clippy::cast_precision_loss, reason = "rounds alike in every kernel")]
                let total = total as f32;
                *sum += total * (scale / UNITS);
            }
        }
    }
    for (token, sums) in sums.iter().enumerate() {
        for (row, [a, b, c, d]) in sums.iter().enumerate() {
            out[row * count + token] = (a + b) + (c + d);
        }
    }
}
