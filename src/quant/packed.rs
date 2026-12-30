//! Experts packed as Aether's files hold them: an expert's two matrices in one run of bytes, which unpack to `MXFP4`
//! without loss.
//!
//! The form is that of Aether's packed experts (`packed_expert.hpp`, Basalt's file), and so is the way their codes are
//! taken apart, under the two projects' MIT licences in `third_party/`. A unit is a row of the matrix up or a column of
//! the matrix down, in runs of 256 weights of 3 or 4 bits. An expert holds
//!
//! - a bit a unit, set for one of 4 bits: those of the matrix up, then those of the matrix down;
//! - per run of the matrix up a scale, then per run 2 bits for each 32 weights: how far theirs lies below;
//! - the same for each 256 weights of the matrix down's rows: per 256 columns the rows' scales, the bits of the first
//!   four 32s, and those of the others;
//! - the units: of the matrix up those of 3 bits and those of 4, and the matrix down's likewise.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod sse41;
#[cfg(test)]
mod tests;

use super::trellis;
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quickest;
use crate::quickest::host::HostKernel;
use std::array::from_fn;
use std::hint::black_box;
use std::io;
use std::sync::OnceLock;

/// The weights of a run, and those that share a scale.
const RUN: usize = 256;
const SHARED: usize = 32;

/// The bytes of a plane of a run: a bit of each weight's number.
const PLANE: usize = RUN / 8;

/// The bytes of an `MXFP4` block: a scale, then the codes of weights `j` and `j + 16` in the halves of byte `j`.
const BLOCK: usize = 17;

/// Which of an expert's two matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// From a token's values to the expert's activations.
    Up,
    /// From the activations back.
    Down,
}

// TODO: multiply experts as they lie here, in 22% fewer bytes than unpacked on Mistral 5 Nano.
/// One of the two matrices of a packed expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packed {
    side: Side,
    hidden: usize,
    /// Runs of a unit.
    runs: usize,
}

/// A packed expert whose bytes are not as many as its flags say.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the {0} bytes of a packed expert are not those that its flags tell")]
pub struct Torn(usize);

impl From<Torn> for io::Error {
    fn from(torn: Torn) -> Self {
        Self::new(io::ErrorKind::InvalidData, torn)
    }
}

impl Packed {
    /// The matrix `side` of a packed expert of `hidden` activations for tokens of `dim` values; `None` where these are
    /// not whole runs.
    #[must_use]
    pub fn new(side: Side, [hidden, dim]: [usize; 2]) -> Option<Self> {
        let whole = |n: usize| n > 0 && n.is_multiple_of(RUN);
        (whole(hidden) && whole(dim)).then_some(Self {
            side,
            hidden,
            runs: dim / RUN,
        })
    }

    /// Which of the expert's matrices it is.
    #[must_use]
    pub fn side(self) -> Side {
        self.side
    }

    /// The rows and columns of the matrix.
    #[must_use]
    pub fn shape(self) -> [usize; 2] {
        let dim = self.runs * RUN;
        match self.side {
            Side::Up => [self.hidden, dim],
            Side::Down => [dim, self.hidden],
        }
    }

    /// The bytes of the matrix in `MXFP4`.
    #[must_use]
    pub fn unpacked(self) -> usize {
        self.hidden * self.runs * RUN / SHARED * BLOCK
    }

    /// Whether some flags tell an expert of `bytes` bytes.
    #[must_use]
    pub fn may_take(self, bytes: usize) -> bool {
        let least = self.units() + 2 * self.hidden * self.short();
        let longer = self.long() - self.short();
        (bytes.checked_sub(least))
            .is_some_and(|more| more.is_multiple_of(longer) && more / longer <= 2 * self.hidden)
    }

    /// The bytes of a unit of 3 bits, and of one of 4.
    fn short(self) -> usize {
        3 * PLANE * self.runs
    }

    fn long(self) -> usize {
        4 * PLANE * self.runs
    }

    /// Where the parts of an expert start behind its flags: the scales up, their steps, the scales down, and the units.
    fn bases(self) -> usize {
        self.hidden / 4
    }

    fn steps(self) -> usize {
        self.bases() + self.hidden * self.runs
    }

    fn scales(self) -> usize {
        self.steps() + 2 * self.hidden * self.runs
    }

    fn units(self) -> usize {
        self.scales() + self.hidden / RUN * 3 * self.runs * RUN
    }

    /// Writes the matrix's rows in `MXFP4` to `out`, from the bytes of its `expert`.
    ///
    /// # Errors
    ///
    /// [`Torn`] when `expert` has more or fewer bytes than its flags tell.
    ///
    /// # Panics
    ///
    /// When `out` is not as long as the matrix.
    pub fn unpack(self, expert: &[u8], out: &mut [u8]) -> Result<(), Torn> {
        assert_eq!(out.len(), self.unpacked(), "as many bytes unpacked");
        let units = self.unit_bytes(expert).ok_or(Torn(expert.len()))?;
        self.write(expert, units, Kernels::quickest(), out);
        Ok(())
    }

    /// The units of the matrix in `expert`, if that has all that its flags tell.
    fn unit_bytes(self, expert: &[u8]) -> Option<Units<'_>> {
        let (flags, _) = expert.split_at_checked(self.bases())?;
        let (up, down) = flags.split_at(flags.len() / 2);
        let bytes = |flags: &[u8]| {
            let long: usize = flags.iter().map(|byte| byte.count_ones() as usize).sum();
            [(self.hidden - long) * self.short(), long * self.long()]
        };
        let (of_up, of_down) = (bytes(up), bytes(down));
        let units = expert.get(self.units()..)?;
        let (first, second) = units.split_at_checked(of_up.iter().sum())?;
        if second.len() != of_down.iter().sum::<usize>() {
            return None;
        }
        let (flags, [short, _], units) = match self.side {
            Side::Up => (up, of_up, first),
            Side::Down => (down, of_down, second),
        };
        let (short, long) = units.split_at(short);
        Some(Units {
            flags,
            short,
            long,
            sizes: [self.short(), self.long()],
            next: 0,
        })
    }

    /// Writes the matrix whose `units` are those of `expert`.
    fn write(self, expert: &[u8], units: Units, kernels: Kernels, out: &mut [u8]) {
        match self.side {
            Side::Up => self.write_rows(expert, units, kernels, out),
            Side::Down => self.write_columns(expert, units, kernels, out),
        }
    }

    /// Writes the matrix up, whose `units` are rows.
    fn write_rows(self, expert: &[u8], units: Units, kernels: Kernels, out: &mut [u8]) {
        let bases = expert[self.bases()..self.steps()].chunks_exact(self.runs);
        let steps = expert[self.steps()..self.scales()].chunks_exact(2 * self.runs);
        let rows = out.chunks_exact_mut(self.runs * RUN / SHARED * BLOCK);
        for ((unit, row), (bases, steps)) in units.zip(rows).zip(bases.zip(steps)) {
            let blocks = row.as_chunks_mut::<BLOCK>().0.as_chunks_mut::<8>().0;
            let steps = steps.as_chunks::<2>().0;
            for (run, (blocks, (&base, &below))) in
                blocks.iter_mut().zip(bases.iter().zip(steps)).enumerate()
            {
                let scales = from_fn(|at| base.wrapping_sub(below[at / 4] >> (2 * (at % 4)) & 3));
                (kernels.row)(unit.run(run), scales, blocks);
            }
        }
    }

    /// Writes the matrix down, whose `units` are columns, 32 columns' blocks at a time.
    fn write_columns(self, expert: &[u8], mut units: Units, kernels: Kernels, out: &mut [u8]) {
        let (dim, width) = (self.runs * RUN, self.hidden / SHARED * BLOCK);
        let scales = &expert[self.scales()..self.units()];
        for group in 0..self.hidden / SHARED {
            let columns: [Unit; SHARED] = from_fn(|_| units.next().expect("a unit to a flag"));
            let (bases, steps) = scales[group / 8 * 3 * dim..][..3 * dim].split_at(dim);
            let steps = &steps[group / 4 % 2 * dim..][..dim];
            for (run, rows) in out.chunks_exact_mut(RUN * width).enumerate() {
                let (bases, steps) = (&bases[run * RUN..], &steps[run * RUN..]);
                let scales =
                    from_fn(|row| bases[row].wrapping_sub(steps[row] >> (2 * (group % 4)) & 3));
                let columns = columns.map(|column| column.run(run));
                (kernels.columns)(&columns, &scales, &mut rows[group * BLOCK..], width);
            }
        }
    }
}

/// Times the forms of the kernels that unpack.
pub(crate) fn time_kernels() {
    Kernels::quickest();
}

/// How the CPU writes the blocks of runs.
#[derive(Clone, Copy)]
struct Kernels {
    /// Those of a run of a row, each of its scale.
    row: fn(Run, [u8; 8], &mut [[u8; BLOCK]; 8]),
    /// Those of a run of each of 32 columns: a block a row, of its scale, as many bytes apart as the last argument says.
    columns: fn(&[Run; SHARED], &[u8; RUN], &mut [u8], usize),
}

impl Kernels {
    /// The quickest on this CPU, a row's and the columns' each.
    fn quickest() -> Self {
        static QUICKEST: OnceLock<Kernels> = OnceLock::new();
        *QUICKEST.get_or_init(|| {
            const RUNS: usize = 32;
            let run = Run {
                planes: &[[0x35; PLANE]; 3],
                long: false,
            };
            let forms = Runnable::forms(Self::compiled);
            let of = |form: &(InstructionSet, Self)| (form.0, form.1.row);
            let rows: Vec<_> = forms.iter().map(of).collect();
            let mut blocks = [[0; BLOCK]; 8];
            let row = quickest::raced(HostKernel::UnpackRows, &rows, |row| {
                for _ in 0..RUNS {
                    row(black_box(run), [1; 8], black_box(&mut blocks));
                }
            });
            let of = |form: &(InstructionSet, Self)| (form.0, form.1.columns);
            let columns: Vec<_> = forms.iter().map(of).collect();
            let mut blocks = vec![0; RUN * BLOCK];
            let columns = quickest::raced(HostKernel::UnpackColumns, &columns, |columns| {
                let runs = black_box([run; SHARED]);
                columns(&runs, &[1; RUN], black_box(&mut blocks), BLOCK);
            });
            Self { row, columns }
        })
    }

    /// Those compiled for a set of this CPU, unless those of an earlier set serve it too.
    fn compiled(on: Runnable) -> Option<Self> {
        Some(match on.set() {
            InstructionSet::Portable => Self {
                row: write_row,
                columns: write_columns,
            },
            #[cfg(target_arch = "x86_64")]
            InstructionSet::X86(set) => match set {
                X86::Sse41 => Self {
                    // SAFETY: the CPU has SSE4.1.
                    row: |run, scales, blocks| unsafe { sse41::write_row(run, scales, blocks) },
                    // SAFETY: as above.
                    columns: |runs, scales, out, width| unsafe {
                        sse41::write_columns(runs, scales, out, width);
                    },
                },
                X86::Avx2 => Self {
                    // SAFETY: the CPU has AVX2.
                    row: |run, scales, blocks| unsafe { avx2::write_row(run, scales, blocks) },
                    // SAFETY: as above.
                    columns: |runs, scales, out, width| unsafe {
                        avx2::write_columns(runs, scales, out, width);
                    },
                },
                X86::Avx512 => Self {
                    // SAFETY: the CPU has AVX-512.
                    row: |run, scales, blocks| unsafe { avx512::write_row(run, scales, blocks) },
                    // SAFETY: as above.
                    columns: |runs, scales, out, width| unsafe {
                        avx512::write_columns(runs, scales, out, width);
                    },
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
}

/// The units of a matrix in their order.
struct Units<'a> {
    flags: &'a [u8],
    short: &'a [u8],
    long: &'a [u8],
    /// The bytes of a short unit and of a long one.
    sizes: [usize; 2],
    /// The number of the unit to come.
    next: usize,
}

/// A unit's runs, one after another.
#[derive(Clone, Copy)]
struct Unit<'a> {
    runs: &'a [u8],
    long: bool,
}

/// The planes of a run, and whether they hold all 4 bits of its numbers.
#[derive(Clone, Copy)]
struct Run<'a> {
    planes: &'a [[u8; PLANE]],
    long: bool,
}

impl<'a> Unit<'a> {
    fn run(self, run: usize) -> Run<'a> {
        let (planes, long) = (if self.long { 4 } else { 3 }, self.long);
        let all = self.runs.as_chunks().0;
        Run {
            planes: &all[run * planes..][..planes],
            long,
        }
    }
}

impl<'a> Iterator for Units<'a> {
    type Item = Unit<'a>;

    #[inline]
    fn next(&mut self) -> Option<Unit<'a>> {
        let long = self.flags.get(self.next / 8)? >> (self.next % 8) & 1 == 1;
        self.next += 1;
        let from = if long {
            &mut self.long
        } else {
            &mut self.short
        };
        let (runs, rest) = from.split_at_checked(self.sizes[usize::from(long)])?;
        *from = rest;
        Some(Unit { runs, long })
    }
}

/// The `MXFP4` codes of a run: half byte `j` of word `w` of the four `g` is that of weight `32 w + 8 g + j`.
type Codes = [[u32; 8]; 4];

/// The codes of `run`.
fn codes(run: Run) -> Codes {
    let word = |plane: usize, w: usize| {
        let words = run.planes[plane].as_chunks::<4>().0;
        u32::from_le_bytes(words[w])
    };
    let top = run.planes.len() - 1;
    let mut codes = [[0; 8]; 4];
    for w in 0..8 {
        let [zeroth, first] = if run.long {
            [word(0, w), word(1, w)]
        } else {
            // The path begins with zeros in each run.
            trellis::lower(word(0, w), if w == 0 { 0 } else { word(0, w - 1) })
        };
        // Numbers count from the lowest weight up: from 8 on they are codes 0 to 7, and below codes from 15 down.
        let below = !word(top, w);
        let bits = [
            zeroth ^ below,
            first ^ below,
            word(top - 1, w) ^ below,
            below,
        ];
        for (g, codes) in codes.iter_mut().enumerate() {
            codes[w] = (0..4).fold(0, |all, bit| all | (bits[bit] >> g & 0x1111_1111) << bit);
        }
    }
    codes
}

/// The half bytes of `low` and of `high` as the halves of eight bytes.
fn join(low: u32, high: u32) -> [u8; 8] {
    let [low, high] = [low, high].map(u32::to_le_bytes);
    let half = |word: [u8; 4], i: usize| word[i / 2] >> (4 * (i % 2)) & 0xF;
    from_fn(|i| half(low, i) | half(high, i) << 4)
}

/// [`Kernels::row`] a word at a time.
fn write_row(run: Run, scales: [u8; 8], blocks: &mut [[u8; BLOCK]; 8]) {
    let codes = codes(run);
    for (w, (block, scale)) in blocks.iter_mut().zip(scales).enumerate() {
        block[0] = scale;
        block[1..9].copy_from_slice(&join(codes[0][w], codes[2][w]));
        block[9..].copy_from_slice(&join(codes[1][w], codes[3][w]));
    }
}

/// [`Kernels::columns`] a word at a time.
fn write_columns(runs: &[Run; SHARED], scales: &[u8; RUN], out: &mut [u8], width: usize) {
    for (row, &scale) in scales.iter().enumerate() {
        out[row * width] = scale;
    }
    for at in 0..SHARED / 2 {
        let (low, high) = (codes(runs[at]), codes(runs[at + SHARED / 2]));
        for w in 0..8 {
            for g in 0..4 {
                for (i, byte) in join(low[g][w], high[g][w]).into_iter().enumerate() {
                    out[(32 * w + 8 * g + i) * width + 1 + at] = byte;
                }
            }
        }
    }
}
