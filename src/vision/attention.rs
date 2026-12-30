//! Attention among all patches of a picture on the CPU.

#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::ops::exp;
use crate::quickest;
use crate::quickest::host::HostKernel;
use std::cell::RefCell;
use std::hint::black_box;
use std::ops::Range;
use std::sync::OnceLock;

/// The sums made side by side, so the loops run in vector registers.
const LANES: usize = 16;

/// The queries that a kernel takes at a time, a multiple of the rows that each form multiplies at once.
const QUERIES: usize = 12;

/// The rows that a kernel multiplies at once where fewer than its form takes are left.
const FEW: usize = 4;

/// Whether portable code adds a product in one instruction, which on x86 takes FMA.
const PORTABLE_FUSES: bool = cfg!(not(target_arch = "x86_64"));

/// A line of a panel of [`Panels`].
type Line = [f32; LANES];

/// Fills the last with what each query of the second takes from a head's values, by the scores in the third.
type Kernel = fn(&Head, &[f32], &mut [f32], &mut [f32]);

thread_local! {
    /// The queries, the scores and the products of a kernel, reused across runs on this thread.
    static SCRATCH: RefCell<[Vec<f32>; 3]> = const { RefCell::new([const { Vec::new() }; 3]) };
}

/// A matrix in panels of [`LANES`] columns, each panel line by line: what rows are multiplied with.
#[derive(Debug)]
struct Panels {
    lines: Vec<Line>,
    /// The lines of a panel.
    depth: usize,
}

/// The keys and the values of a head, for all patches.
#[derive(Debug)]
pub(super) struct Head {
    /// How wide a query, a key and a value are.
    width: usize,
    patches: usize,
    /// A line for each value of a key, a column for each patch.
    keys: Panels,
    /// A line for each patch, a column for each value.
    values: Panels,
}

impl Panels {
    /// The matrix of `columns` columns and `depth` lines that `value` gives by line and column.
    fn of(columns: usize, depth: usize, value: impl Fn(usize, usize) -> f32) -> Self {
        let panels = columns.div_ceil(LANES);
        let mut lines = Vec::with_capacity(panels * depth);
        for panel in 0..panels {
            for line in 0..depth {
                lines.push(std::array::from_fn(|lane| {
                    let column = panel * LANES + lane;
                    if column < columns {
                        value(line, column)
                    } else {
                        0.0
                    }
                }));
            }
        }
        Self { lines, depth }
    }
}

impl Head {
    /// Head `number` of those `width` wide, from the `rows` of the patches, each `dim` values of queries, of keys and
    /// of values.
    pub(super) fn new(rows: &[f32], dim: usize, width: usize, number: usize) -> Self {
        let patches = rows.len() / (3 * dim);
        let at = |patch: usize, part: usize| patch * 3 * dim + part * dim + number * width;
        Self {
            width,
            patches,
            keys: Panels::of(patches, width, |value, patch| rows[at(patch, 1) + value]),
            values: Panels::of(width, patches, |patch, value| rows[at(patch, 2) + value]),
        }
    }

    /// Fills this head's part of the rows of `out`, that of head `number`, by the queries in `rows`, which are as
    /// [`Head::new`] takes them.
    pub(super) fn attend(&self, rows: &[f32], dim: usize, number: usize, out: &mut [f32]) {
        let (width, at) = (self.width, number * self.width);
        let kernel = quickest();
        SCRATCH.with_borrow_mut(|[queries, scores, taken]| {
            let rows = rows.chunks(QUERIES * 3 * dim);
            for (rows, out) in rows.zip(out.chunks_mut(QUERIES * dim)) {
                queries.clear();
                for row in rows.chunks_exact(3 * dim) {
                    queries.extend_from_slice(&row[at..][..width]);
                }
                taken.resize(queries.len(), 0.0);
                kernel(self, queries, self.scores(scores), taken);
                for (out, taken) in out.chunks_exact_mut(dim).zip(taken.chunks_exact(width)) {
                    out[at..][..width].copy_from_slice(taken);
                }
            }
        });
    }

    /// Room in `scores` for those of a kernel's queries with every patch.
    fn scores<'s>(&self, scores: &'s mut Vec<f32>) -> &'s mut [f32] {
        scores.resize(QUERIES * self.patches, 0.0);
        scores
    }
}

/// The quickest kernel on this CPU.
fn quickest() -> Kernel {
    static QUICKEST: OnceLock<Kernel> = OnceLock::new();
    *QUICKEST.get_or_init(|| {
        const WIDTH: usize = 64;
        let rows = vec![0.5; 256 * 3 * WIDTH];
        let head = Head::new(&rows, WIDTH, WIDTH, 0);
        let mut scores = Vec::new();
        let scores = head.scores(&mut scores);
        let mut out = vec![0.0; QUERIES * WIDTH];
        let forms = Runnable::forms(kernel_in);
        quickest::raced(HostKernel::AttendPatches, &forms, |kernel| {
            let queries = black_box(&rows[..QUERIES * WIDTH]);
            kernel(black_box(&head), queries, scores, black_box(&mut out));
        })
    })
}

/// Times the forms of the kernel, unless it was used.
pub(crate) fn time_kernels() {
    quickest();
}

/// The kernel compiled for a set of this CPU, unless that of an earlier set serves it too.
fn kernel_in(on: Runnable) -> Option<Kernel> {
    Some(match on.set() {
        InstructionSet::Portable => take::<3, PORTABLE_FUSES>,
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            // SAFETY: the CPU has AVX.
            X86::Avx => |head, queries, scores, out| unsafe {
                vectors::avx(head, queries, scores, out);
            },
            // SAFETY: the CPU has AVX and FMA.
            X86::AvxFma => |head, queries, scores, out| unsafe {
                vectors::fma(head, queries, scores, out);
            },
            // SAFETY: the CPU has AVX2 and FMA.
            X86::Avx2 => |head, queries, scores, out| unsafe {
                vectors::avx2(head, queries, scores, out);
            },
            // SAFETY: the CPU has AVX-512 and FMA.
            X86::Avx512 => |head, queries, scores, out| unsafe {
                vectors::avx512(head, queries, scores, out);
            },
            X86::Sse41 | X86::AvxF16c | X86::AvxVnni | X86::Avx512Vnni | X86::Avx512Vbmi => {
                return None;
            }
        },
    })
}

/// The kernel with as many rows at once as keep their sums, a line and a factor in registers.
#[cfg(target_arch = "x86_64")]
mod vectors {
    use super::{Head, take};

    #[target_feature(enable = "avx")]
    pub(super) fn avx(head: &Head, queries: &[f32], scores: &mut [f32], out: &mut [f32]) {
        take::<3, false>(head, queries, scores, out);
    }

    #[target_feature(enable = "avx,fma")]
    pub(super) fn fma(head: &Head, queries: &[f32], scores: &mut [f32], out: &mut [f32]) {
        take::<6, true>(head, queries, scores, out);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn avx2(head: &Head, queries: &[f32], scores: &mut [f32], out: &mut [f32]) {
        take::<6, true>(head, queries, scores, out);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    pub(super) fn avx512(head: &Head, queries: &[f32], scores: &mut [f32], out: &mut [f32]) {
        take::<12, true>(head, queries, scores, out);
    }
}

/// Fills `out` with what each of `queries` takes from the values of `head`, `ROWS` rows multiplied at once, on a CPU
/// that `FUSES` a product with a sum.
#[expect(
    clippy::inline_always,
    reason = "compiled in the vectors of its caller"
)]
#[inline(always)]
fn take<const ROWS: usize, const FUSES: bool>(
    head: &Head,
    queries: &[f32],
    scores: &mut [f32],
    out: &mut [f32],
) {
    let scores = &mut scores[..queries.len() / head.width * head.patches];
    multiply::<ROWS, FUSES>(queries, &head.keys, scores, head.patches);
    #[expect(
        clippy::cast_precision_loss,
        reason = "a head is far less than 2^23 wide"
    )]
    let scale = 1.0 / (head.width as f32).sqrt();
    for scores in scores.chunks_exact_mut(head.patches) {
        share(scores, scale);
    }
    multiply::<ROWS, FUSES>(scores, &head.values, out, head.width);
}

/// Fills `out`, rows of `width` values, with the products of `rows` with the first `width` columns of `panels`.
#[expect(
    clippy::inline_always,
    reason = "compiled in the vectors of its caller"
)]
#[inline(always)]
fn multiply<const ROWS: usize, const FUSES: bool>(
    rows: &[f32],
    panels: &Panels,
    out: &mut [f32],
    width: usize,
) {
    let depth = panels.depth;
    let count = rows.len() / depth;
    let starts = (0..width).step_by(LANES);
    for (panel, start) in panels.lines.chunks_exact(depth).zip(starts) {
        let columns = start..width.min(start + LANES);
        let mut first = 0;
        while first + ROWS <= count {
            let sums = products::<ROWS, FUSES>(&rows[first * depth..], panel);
            put(&sums, &mut out[first * width..], width, columns.clone());
            first += ROWS;
        }
        while first + FEW <= count {
            let sums = products::<FEW, FUSES>(&rows[first * depth..], panel);
            put(&sums, &mut out[first * width..], width, columns.clone());
            first += FEW;
        }
        while first < count {
            let sums = products::<1, FUSES>(&rows[first * depth..], panel);
            put(&sums, &mut out[first * width..], width, columns.clone());
            first += 1;
        }
    }
}

/// The products of the first `ROWS` of `rows` with `panel`, each added in one rounding.
#[expect(
    clippy::inline_always,
    reason = "compiled in the vectors of its caller"
)]
#[inline(always)]
fn products<const ROWS: usize, const FUSES: bool>(rows: &[f32], panel: &[Line]) -> [Line; ROWS] {
    let depth = panel.len();
    let rows: [&[f32]; ROWS] = std::array::from_fn(|row| &rows[row * depth..][..depth]);
    if !FUSES && let Some(sums) = widened(rows, panel) {
        return sums;
    }
    let mut sums = [[0.0; LANES]; ROWS];
    for (at, line) in panel.iter().enumerate() {
        for (sums, row) in sums.iter_mut().zip(&rows) {
            let factor = row[at];
            for (sum, value) in sums.iter_mut().zip(line) {
                *sum = factor.mul_add(*value, *sum);
            }
        }
    }
    sums
}

/// The [`products`] on a CPU without FMA: sums in f64, which holds a product exactly, each rounded to f32. None where
/// one may be rounded twice, which is told of all but sums below the normal numbers.
#[inline(always)]
#[expect(clippy::cast_possible_truncation, reason = "the sums are rounded")]
fn widened<const ROWS: usize>(rows: [&[f32]; ROWS], panel: &[Line]) -> Option<[Line; ROWS]> {
    /// Sums that share a vector, or two.
    const TOGETHER: usize = 4;
    /// The bits that an f64 has beyond an f32's, and those of one halfway between two f32.
    const BEYOND: u64 = (1 << 29) - 1;
    const HALFWAY: u64 = 1 << 28;
    /// Turns the bits beyond into a number that is one for those halfway, else more.
    const ONE: u64 = 1.0_f64.to_bits() | HALFWAY;
    let mut sums = [[0.0; LANES]; ROWS];
    let mut least = [2.0; TOGETHER];
    for (at, line) in panel.iter().enumerate() {
        for (sums, row) in sums.iter_mut().zip(rows) {
            let factor = f64::from(row[at]);
            let values = line.as_chunks::<TOGETHER>().0.iter();
            for (sums, values) in sums.as_chunks_mut::<TOGETHER>().0.iter_mut().zip(values) {
                let exact: [f64; TOGETHER] =
                    std::array::from_fn(|lane| factor * f64::from(values[lane]) + sums[lane]);
                let beyond = exact.map(|sum| f64::from_bits((sum.to_bits() & BEYOND) ^ ONE));
                for (least, beyond) in least.iter_mut().zip(beyond) {
                    *least = if beyond < *least { beyond } else { *least };
                }
                *sums = exact.map(|sum| f64::from(sum as f32));
            }
        }
    }
    let twice = least.contains(&1.0);
    (!twice).then(|| sums.map(|sums| sums.map(|sum| sum as f32)))
}

/// Copies `sums` to the `columns` of as many rows of `out`, `width` values each.
#[expect(
    clippy::inline_always,
    reason = "compiled in the vectors of its caller"
)]
#[inline(always)]
fn put(sums: &[Line], out: &mut [f32], width: usize, columns: Range<usize>) {
    for (out, sums) in out.chunks_exact_mut(width).zip(sums) {
        out[columns.clone()].copy_from_slice(&sums[..columns.len()]);
    }
}

/// Turns `scores`, times `scale`, into shares of one: the powers of e by them, over the sum of those.
#[expect(
    clippy::inline_always,
    reason = "compiled in the vectors of its caller"
)]
#[inline(always)]
fn share(scores: &mut [f32], scale: f32) {
    let (runs, rest) = scores.as_chunks_mut::<LANES>();
    let mut most = [f32::NEG_INFINITY; LANES];
    for run in &*runs {
        for (most, &score) in most.iter_mut().zip(run) {
            *most = if score > *most { score } else { *most };
        }
    }
    let most = most.iter().chain(&*rest).copied();
    let most = most.fold(f32::NEG_INFINITY, f32::max);
    let mut sums = [0.0; LANES];
    for run in runs {
        for (score, sum) in run.iter_mut().zip(&mut sums) {
            *score = exp((*score - most) * scale);
            *sum += *score;
        }
    }
    for (score, sum) in rest.iter_mut().zip(&mut sums) {
        *score = exp((*score - most) * scale);
        *sum += *score;
    }
    let part = 1.0 / sums.iter().sum::<f32>();
    for score in scores {
        *score *= part;
    }
}
