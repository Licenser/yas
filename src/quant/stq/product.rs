//! Products of two rows of tiles with tokens rounded to integers, which they are summed in.

use super::{Code, SIDE, SUMMED, TURNED};
#[cfg(target_arch = "x86_64")]
use super::{avx2, avx512, sse41};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::model_files::NumberFormat;
use crate::quickest::host::HostKernel;
use crate::quickest::{self, Compared, Race, WayTimes};
use crate::tokens::TokenCount;
use serde::Serialize;
use std::hint::black_box;
use std::sync::OnceLock;

/// Tiles across a run.
pub(super) const ACROSS: usize = TURNED / SIDE;

/// The tiles, `bytes` each, of run `run` of two rows of `tiles` that lie row by row: each of the upper row before the
/// one below it.
pub(super) fn of_run(tiles: &[u8], run: usize, bytes: usize) -> impl Iterator<Item = &[u8]> {
    let (upper, lower) = tiles.split_at(tiles.len() / 2);
    let [upper, lower] = [upper, lower].map(|row| {
        let own = &row[run * ACROSS * bytes..][..ACROSS * bytes];
        own.chunks_exact(bytes)
    });
    upper.zip(lower).flat_map(|(upper, lower)| [upper, lower])
}

/// The sums of a row that are kept apart over a run, one for every fourth pair of inputs.
pub(super) const LANES: usize = 4;

/// The input at each place of a token's 16 for a tile, so that the pairs of weights that a kernel sums come in the
/// order of the lanes: in STQ the first weights of the windows, then their second.
const STQ_PLACES: [usize; SIDE] = [0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15];

/// The same in EXL3: neighbours, the second first.
const EXL3_PLACES: [usize; SIDE] = [1, 0, 3, 2, 9, 8, 11, 10, 5, 4, 7, 6, 13, 12, 15, 14];

impl Code {
    /// What the largest value of a run of a token rounds to: a lane's sum over the run stays below 2^31.
    pub(super) const fn largest(self) -> f32 {
        match self {
            Self::Stq(_) => 4095.0,
            Self::Exl3(_) => 32767.0,
        }
    }

    /// The input at each place of a token's 16 for a tile.
    pub(super) const fn places(self) -> &'static [usize; SIDE] {
        match self {
            Self::Stq(_) => &STQ_PLACES,
            Self::Exl3(_) => &EXL3_PLACES,
        }
    }
}

/// Tokens as [`Stq::products`](super::Stq::products) takes them: scaled and rotated for one matrix, each run
/// of [`TURNED`] values rounded with a scale of its own.
#[derive(Clone, Debug)]
pub struct Tokens {
    /// Each 16 inputs in the order of [`Code::places`].
    values: Vec<i16>,
    scales: Vec<f32>,
    /// What each token's products gain by [`Code::least`], where that is not 0.
    least: Vec<f32>,
    cols: usize,
}

/// A run of a token: its inputs for each tile across, and its scale.
pub(super) type Run<'a> = (&'a [[i16; SIDE]; ACROSS], f32);

impl Tokens {
    /// The tokens of `x`, `cols` values each, which are scaled and rotated for a matrix in `code`.
    pub(super) fn new(code: Code, x: &[f32], cols: usize) -> Self {
        let round = rounding();
        let mut values = vec![0; x.len()];
        let runs = x.as_chunks().0.iter().zip(values.as_chunks_mut().0);
        let scales: Vec<f32> = runs.map(|(run, values)| round(code, run, values)).collect();
        let least = match code {
            Code::Stq(_) => Vec::new(),
            Code::Exl3(_) => {
                let runs = values.as_chunks::<TURNED>().0.iter().zip(&scales);
                let sums: Vec<f32> = runs.map(|(run, scale)| sum(run) * scale).collect();
                let tokens = sums.chunks_exact(cols / TURNED);
                tokens
                    .map(|sums| sums.iter().sum::<f32>() * code.least())
                    .collect()
            }
        };
        Self {
            values,
            scales,
            least,
            cols,
        }
    }

    /// Adds to `out`, a row's sums with each token together, what the kernels leave out of them.
    pub(super) fn add_least(&self, out: &mut [f32]) {
        if !self.least.is_empty() {
            for sums in out.chunks_exact_mut(self.least.len()) {
                for (sum, least) in sums.iter_mut().zip(&self.least) {
                    *sum += least;
                }
            }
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

/// The sum of a run of a token.
fn sum(run: &[i16; TURNED]) -> f32 {
    let sum: i32 = run.iter().copied().map(i32::from).sum();
    #[expect(clippy::cast_precision_loss, reason = "at most 2^22")]
    let sum = sum as f32;
    sum
}

/// Rounds a run of a token for a matrix in a code into the last, each 16 inputs in the order of [`Code::places`], and
/// gives its scale.
pub(super) type Rounding = fn(Code, &[f32; TURNED], &mut [i16; TURNED]) -> f32;

/// The quickest rounding on this CPU.
fn rounding() -> Rounding {
    static QUICKEST: OnceLock<Rounding> = OnceLock::new();
    *QUICKEST.get_or_init(|| {
        let runs = [[1.0; TURNED]; 32];
        let mut values = [0; TURNED];
        let code = Code::all().next().expect("a code");
        let forms = Runnable::forms(rounding_in);
        quickest::raced(HostKernel::RoundTokensForStq, &forms, |round| {
            for run in black_box(&runs) {
                black_box(round(code, run, &mut values));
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
            X86::Sse41 => |code, run, values| {
                // SAFETY: the CPU has SSE4.1.
                unsafe { sse41::rounded(code, run, values) }
            },
            X86::Avx2 => |code, run, values| {
                // SAFETY: the CPU has AVX2.
                unsafe { avx2::rounded(code, run, values) }
            },
            X86::Avx512 => |code, run, values| {
                // SAFETY: the CPU has AVX-512.
                unsafe { avx512::rounded(code, run, values) }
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
pub(super) fn rounded(code: Code, run: &[f32; TURNED], values: &mut [i16; TURNED]) -> f32 {
    let largest = run.iter().fold(0.0_f32, |most, x| most.max(x.abs()));
    let inverse = inverse(code, largest);
    let inputs = run.as_chunks::<SIDE>().0;
    for (inputs, values) in inputs.iter().zip(values.as_chunks_mut::<SIDE>().0) {
        for (value, &col) in values.iter_mut().zip(code.places()) {
            // The scale bounds every value to the largest.
            #[expect(clippy::cast_possible_truncation, reason = "within i16 by the scale")]
            let rounded = (inputs[col] * inverse).round_ties_even() as i16;
            *value = rounded;
        }
    }
    largest / code.largest()
}

/// What the values of a run are multiplied by, whose `largest` rounds to [`Code::largest`].
pub(super) fn inverse(code: Code, largest: f32) -> f32 {
    if largest > 0.0 {
        code.largest() / largest
    } else {
        0.0
    }
}

/// Fills the last with the products of two rows of tiles in a code with tokens, a row's products together, but for
/// what [`Tokens::add_least`] adds.
pub(super) type Kernel = fn(Code, &[u8], &Tokens, &mut [f32]);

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

/// A row of tiles that a kernel multiplies with `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TilesTimed {
    pub tiles: NumberFormat,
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

/// What is known by the tiles' code and the count of tokens.
static KNOWN: [[OnceLock<Known>; COUNTS]; Code::COUNT] =
    [const { [const { OnceLock::new() }; COUNTS] }; Code::COUNT];

/// The times of the kernels on this CPU, for every code and count of tokens that was timed.
#[must_use]
pub fn compared() -> Vec<Compared<TilesTimed, Windows>> {
    let codes = Code::all().zip(&KNOWN);
    let known = codes.flat_map(|(code, counts)| {
        let counts = counts.iter().enumerate();
        counts.filter_map(move |(power, known)| {
            let known = known.get()?;
            let of = TilesTimed {
                tiles: code.into(),
                tokens: TokenCount(1 << power),
                taken: known.taken,
            };
            let ways = known.times.clone();
            Some(Compared { of, ways })
        })
    });
    known.collect()
}

/// Times the kernels for the codes and counts of tokens that did not come yet, and the rounding.
pub(crate) fn time_kernels() {
    rounding();
    for code in Code::all() {
        for power in 0..COUNTS {
            kernel(code, 1 << power);
        }
    }
}

/// The kernels for tiles in `code` compiled for a set of this CPU, none where those of an earlier set serve it too.
pub(super) fn kernels(on: Runnable, code: Code) -> &'static [(Windows, Kernel)] {
    match on.set() {
        InstructionSet::Portable => &[(Windows::One, portable)],
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            X86::Sse41 => match code {
                Code::Stq(_) => &sse41::KERNELS,
                // TODO: multiply EXL3 in vectors of 16 bytes, which such a CPU does a weight at a time.
                Code::Exl3(_) => &[],
            },
            X86::Avx2 => match code {
                Code::Stq(_) => &avx2::KERNELS,
                Code::Exl3(_) => &avx2::EXL3_KERNELS,
            },
            // TODO: with AVX-VNNI, sum the products of words in one step in vectors of 32 bytes.
            X86::Avx | X86::AvxF16c | X86::AvxFma | X86::AvxVnni | X86::Avx512Vbmi => &[],
            X86::Avx512 => &avx512::PLAIN,
            X86::Avx512Vnni => &avx512::VNNI,
        },
    }
}

/// The quickest kernel on this CPU for tiles in `code` with `count` tokens.
pub(super) fn kernel(code: Code, count: usize) -> Kernel {
    let power = count.checked_ilog2().unwrap_or(0) as usize;
    let power = power.min(COUNTS - 1);
    let known = KNOWN[code.index()][power].get_or_init(|| quickest(code, 1 << power));
    known.kernel
}

/// The quickest kernel for tiles in `code` with `count` tokens, by the times of a row of them.
fn quickest(code: Code, count: usize) -> Known {
    // Runs in the row: enough that what a call costs beside its tiles counts for little.
    const RUNS: usize = 8;
    let sets = Runnable::choices().iter();
    let kernels: Vec<_> = sets.flat_map(|on| kernels(*on, code)).collect();
    let tokens = Tokens::new(code, &vec![1.0; count * RUNS * TURNED], RUNS * TURNED);
    let bytes = vec![0; 2 * ACROSS * RUNS * code.tile_bytes()];
    let mut out = vec![0.0; SUMMED * count];
    let outcome = Race::of(kernels.len(), Runnable::settled(), |way| {
        kernels[way].1(code, &bytes, &tokens, black_box(&mut out));
    });
    let names = kernels.iter().map(|(way, _)| format!("{way:?} at once"));
    let tiles = NumberFormat::from(code);
    outcome.tell(&format!("{tiles} with {count} tokens"), names);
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
pub(super) fn portable(code: Code, tiles: &[u8], tokens: &Tokens, out: &mut [f32]) {
    let count = tokens.count();
    let (across, bytes) = (tokens.cols() / SIDE, code.tile_bytes());
    let mut sums = vec![[[0.0; LANES]; 2 * SIDE]; count];
    for run in 0..across / ACROSS {
        let weights = |down| {
            let at = move |right| code.tile_at([down, run * ACROSS + right], across) * bytes;
            let rights = (0..ACROSS).map(at);
            rights.map(|at| code.units(&tiles[at..][..bytes])).collect()
        };
        let rows: [Vec<_>; 2] = [0, 1].map(weights);
        for ((inputs, scale), sums) in tokens.runs(run).zip(&mut sums) {
            let mut totals = [[0; LANES]; 2 * SIDE];
            for (tiles, totals) in rows.iter().zip(totals.as_chunks_mut::<SIDE>().0) {
                for (weights, inputs) in tiles.iter().zip(inputs) {
                    for (weights, totals) in weights.iter().zip(&mut *totals) {
                        let inputs = inputs.iter().zip(code.places());
                        for (place, (&x, &col)) in inputs.enumerate() {
                            totals[place / 2 % LANES] += weights[col] * i32::from(x);
                        }
                    }
                }
            }
            let lanes = sums.as_flattened_mut().iter_mut();
            for (sum, &total) in lanes.zip(totals.as_flattened()) {
                #[expect(clippy::cast_precision_loss, reason = "rounds alike in every kernel")]
                let total = total as f32;
                *sum += total * (scale * code.unit());
            }
        }
    }
    for (token, sums) in sums.iter().enumerate() {
        for (row, [a, b, c, d]) in sums.iter().enumerate() {
            out[row * count + token] = (a + b) + (c + d);
        }
    }
}
