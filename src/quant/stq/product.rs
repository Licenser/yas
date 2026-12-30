//! Products of two rows of tiles with tokens rounded to 13 bits, summed in integers.

use super::{CODEBOOKS, Rate, SIDE, SUMMED, TURNED, UNITS, tile, units};
#[cfg(target_arch = "x86_64")]
use super::{avx2, avx512, sse41};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest::host::HostKernel;
use crate::quickest::{self, Compared, Race, WayTimes};
use crate::tokens::TokenCount;
use serde::Serialize;
use std::hint::black_box;
use std::sync::OnceLock;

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
        let round = rounding();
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

/// The quickest rounding on this CPU.
fn rounding() -> Rounding {
    static QUICKEST: OnceLock<Rounding> = OnceLock::new();
    *QUICKEST.get_or_init(|| {
        let runs = [[1.0; TURNED]; 32];
        let mut values = [0; TURNED];
        let forms = Runnable::forms(rounding_in);
        quickest::raced(HostKernel::RoundTokensForStq, &forms, |round| {
            for run in black_box(&runs) {
                black_box(round(run, &mut values));
            }
        })
    })
}

/// The rounding compiled for a set of this CPU, unless that of an earlier set serves it too.
pub(super) fn rounding_in(on: Runnable) -> Option<Rounding> {
    Some(match on.set() {
        InstructionSet::Portable => rounded,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            X86::Sse41 => |run, values| {
                // SAFETY: the CPU has SSE4.1.
                unsafe { sse41::rounded(run, values) }
            },
            X86::Avx2 => |run, values| {
                // SAFETY: the CPU has AVX2.
                unsafe { avx2::rounded(run, values) }
            },
            X86::Avx512 => |run, values| {
                // SAFETY: the CPU has AVX-512.
                unsafe { avx512::rounded(run, values) }
            },
            X86::Avx
            | X86::AvxF16c
            | X86::AvxFma
            | X86::AvxVnni
            | X86::Avx512Vnni
            | X86::Avx512Vbmi => return None,
        },
    })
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

/// The windows of a tile that a kernel takes in one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Windows {
    /// One, in no vector.
    One,
    Eight,
    Sixteen,
    ThirtyTwo,
    /// [`Windows::ThirtyTwo`], whose products with a token VNNI sums.
    ThirtyTwoVnni,
}

/// A row of tiles at a rate that a kernel multiplies with `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TilesTimed {
    pub rate: Rate,
    pub tokens: TokenCount,
    /// What the kernel that was taken takes in one vector.
    pub taken: Windows,
}

/// Counts of tokens less than twice apart are timed as one, and all from the last on.
const COUNTS: usize = 4;

/// The quickest kernel for some tiles, and what each took.
struct Known {
    kernel: Kernel,
    taken: Windows,
    times: Vec<WayTimes<Windows>>,
}

/// What is known by the tiles' rate and the count of tokens.
static KNOWN: [[OnceLock<Known>; COUNTS]; CODEBOOKS.len()] =
    [const { [const { OnceLock::new() }; COUNTS] }; CODEBOOKS.len()];

/// The times of the kernels on this CPU, for every rate and count of tokens that was timed.
#[must_use]
pub fn compared() -> Vec<Compared<TilesTimed, Windows>> {
    let rates = Rate::all().zip(&KNOWN);
    let known = rates.flat_map(|(rate, counts)| {
        let counts = counts.iter().enumerate();
        counts.filter_map(move |(power, known)| {
            let known = known.get()?;
            let of = TilesTimed {
                rate,
                tokens: TokenCount(1 << power),
                taken: known.taken,
            };
            let ways = known.times.clone();
            Some(Compared { of, ways })
        })
    });
    known.collect()
}

/// Times the kernels for the rates and counts of tokens that did not come yet, and the rounding.
pub(crate) fn time_kernels() {
    rounding();
    for rate in Rate::all() {
        for power in 0..COUNTS {
            kernel(rate, 1 << power);
        }
    }
}

/// The kernels compiled for a set of this CPU, none where those of an earlier set serve it too.
pub(super) fn kernels(on: Runnable) -> &'static [(Windows, Kernel)] {
    match on.set() {
        InstructionSet::Portable => &[(Windows::One, portable)],
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            X86::Sse41 => &sse41::KERNELS,
            X86::Avx2 => &avx2::KERNELS,
            // TODO: with AVX-VNNI, sum the products of words in one step in vectors of 32 bytes.
            X86::Avx | X86::AvxF16c | X86::AvxFma | X86::AvxVnni | X86::Avx512Vbmi => &[],
            X86::Avx512 => &avx512::PLAIN,
            X86::Avx512Vnni => &avx512::VNNI,
        },
    }
}

/// The quickest kernel on this CPU for tiles at `rate` with `count` tokens.
pub(super) fn kernel(rate: Rate, count: usize) -> Kernel {
    let power = count.checked_ilog2().unwrap_or(0) as usize;
    let power = power.min(COUNTS - 1);
    let known = KNOWN[rate.index()][power].get_or_init(|| quickest(rate, 1 << power));
    known.kernel
}

/// The quickest kernel for tiles at `rate` with `count` tokens, by the times of a row of them.
fn quickest(rate: Rate, count: usize) -> Known {
    // Runs in the row: enough that what a call costs beside its tiles counts for little.
    const RUNS: usize = 8;
    let sets = Runnable::choices().iter();
    let kernels: Vec<_> = sets.flat_map(|on| kernels(*on)).collect();
    let tokens = Tokens::new(&vec![1.0; count * RUNS * TURNED], RUNS * TURNED);
    let bytes = vec![0; 2 * ACROSS * RUNS * rate.tile_bytes()];
    let mut out = vec![0.0; SUMMED * count];
    let outcome = Race::of(kernels.len(), Runnable::settled(), |way| {
        kernels[way].1(rate, &bytes, &tokens, black_box(&mut out));
    });
    let names = kernels.iter().map(|(way, _)| format!("{way:?} at once"));
    outcome.tell(&format!("STQ at {rate:?} with {count} tokens"), names);
    let ways = kernels.iter().zip(&outcome.times);
    let took = ways.map(|((way, _), took)| WayTimes {
        way: *way,
        milliseconds: took.each().collect(),
    });
    let (taken, kernel) = *kernels[outcome.quickest];
    Known {
        kernel,
        taken,
        times: took.collect(),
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
