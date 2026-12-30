//! Experts in Basalt's form, which Aether's files share: an expert's three matrices in one run of bytes, which are laid
//! out as blocks without loss.
//!
//! The form is that of Basalt's experts, under its MIT licence in `third_party/basalt/LICENSE`. One in `NVFP4` holds
//!
//! - its matrices gate, up and down, 64 weights in 36 bytes: the UE4M3 scale of each 16, then their codes of 4 bits,
//!   weights `j` and `j + 8` of a 16 in the halves of its byte `j`;
//! - an f32 scale for each matrix, and four bytes of zeros.
//!
//! One in `Q2_0` holds the codes of all its blocks and then all their scales, both row after row: those of gate and up
//! in turn, then those of down.

#[cfg(test)]
mod tests;

use super::NVFP4_BLOCK;
use crate::model_files::NumberFormat;

/// The matrices of an expert, and the number of the last, down.
const MATRICES: usize = 3;
const DOWN: usize = 2;

/// The weights that a file holds together, the bytes they take, and those of them that are scales.
const HELD: usize = 64;
const HELD_BYTES: usize = 36;
const SCALES: usize = 4;

/// The weights of a block of yas, and the bytes that a file holds them in.
const WEIGHTS: usize = 128;
const BLOCK_HELD: usize = WEIGHTS / HELD * HELD_BYTES;

/// The bytes of the scale and of the codes of a `Q2_0` block.
const Q2_SCALE: usize = 2;
const Q2_CODES: usize = 16;

/// The format of an expert's weights, which tells how its bytes hold them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Nvfp4,
    Q2,
}

/// One of the matrices of an expert, whose bytes are those of all three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    form: Form,
    /// Which of the matrices: gate, up or down.
    number: usize,
    rows: usize,
    cols: usize,
}

impl Part {
    /// The matrices gate, up and down of an expert in `form` of `hidden` activations for tokens of `dim` values; `None`
    /// where their rows are not whole blocks.
    #[must_use]
    pub fn of_expert(form: Form, [hidden, dim]: [usize; 2]) -> Option<[Self; MATRICES]> {
        let whole = |n: usize| n > 0 && n.is_multiple_of(form.kind().layout().block);
        let shapes = [[hidden, dim], [hidden, dim], [dim, hidden]];
        let part = |number| {
            let [rows, cols]: [usize; 2] = shapes[number];
            Self {
                form,
                number,
                rows,
                cols,
            }
        };
        (whole(hidden) && whole(dim)).then(|| std::array::from_fn(part))
    }

    /// Whether it is the first of the expert's matrices.
    #[must_use]
    pub fn is_first(self) -> bool {
        self.number == 0
    }

    /// The format of the matrix.
    #[must_use]
    pub fn kind(self) -> NumberFormat {
        self.form.kind()
    }

    /// The rows and columns of the matrix.
    #[must_use]
    pub fn shape(self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// The bytes of the matrix in blocks.
    #[must_use]
    pub fn size(self) -> usize {
        let layout = self.kind().layout();
        self.rows * self.cols / layout.block * layout.bytes
    }

    /// The bytes of the whole expert.
    #[must_use]
    pub fn whole(self) -> usize {
        match self.form {
            Form::Nvfp4 => MATRICES * self.held() + (MATRICES + 1) * size_of::<f32>(),
            Form::Q2 => MATRICES * self.size(),
        }
    }

    /// The bytes of a matrix in `NVFP4` without its scale.
    fn held(self) -> usize {
        self.rows * self.cols / WEIGHTS * BLOCK_HELD
    }

    /// Writes the matrix's blocks out of `expert`, the bytes of all its matrices, into `out`.
    ///
    /// # Panics
    ///
    /// When `expert` or `out` are not as long as [`Part::whole`] and [`Part::size`] tell.
    pub fn lay(self, expert: &[u8], out: &mut [u8]) {
        assert_eq!(expert.len(), self.whole(), "the bytes of an expert");
        assert_eq!(out.len(), self.size(), "the bytes of its matrix");
        match self.form {
            Form::Nvfp4 => self.lay_nvfp4(expert, out),
            Form::Q2 => self.lay_q2(expert, out),
        }
    }

    /// [`Part::lay`] of an expert in `NVFP4`.
    fn lay_nvfp4(self, expert: &[u8], out: &mut [u8]) {
        let (matrices, scales) = expert.split_at(MATRICES * self.held());
        let scale = scales.as_chunks::<4>().0[self.number];
        let held = &matrices[self.number * self.held()..][..self.held()];
        let blocks = out.as_chunks_mut::<NVFP4_BLOCK>().0.iter_mut();
        for (block, held) in blocks.zip(held.as_chunks::<BLOCK_HELD>().0) {
            lay_block(scale, held, block);
        }
    }

    /// [`Part::lay`] of an expert in `Q2_0`.
    fn lay_q2(self, expert: &[u8], out: &mut [u8]) {
        let (codes, scales) = expert.split_at(expert.len() / (Q2_SCALE + Q2_CODES) * Q2_CODES);
        let (codes, scales) = (
            codes.as_chunks::<Q2_CODES>().0,
            scales.as_chunks::<Q2_SCALE>().0,
        );
        // The blocks of a row.
        let own = out.len() / self.rows / (Q2_SCALE + Q2_CODES);
        let rows = out.chunks_exact_mut(own * (Q2_SCALE + Q2_CODES));
        for (row, blocks) in rows.enumerate() {
            let turn = match self.number {
                DOWN => 2 * self.rows + row,
                number => 2 * row + number,
            };
            let held = codes[turn * own..].iter().zip(&scales[turn * own..]);
            let (blocks, _) = blocks.as_chunks_mut::<{ Q2_SCALE + Q2_CODES }>();
            for (block, (codes, scale)) in blocks.iter_mut().zip(held) {
                block[..Q2_SCALE].copy_from_slice(scale);
                block[Q2_SCALE..].copy_from_slice(codes);
            }
        }
    }
}

impl Form {
    /// The format of the blocks that the matrices are laid out as.
    fn kind(self) -> NumberFormat {
        match self {
            Self::Nvfp4 => NumberFormat::NVFP4,
            Self::Q2 => NumberFormat::Q2_0,
        }
    }
}

/// Writes the block of the weights that `held` holds in a matrix of the scale `scale`.
fn lay_block(scale: [u8; 4], held: &[u8; BLOCK_HELD], block: &mut [u8; NVFP4_BLOCK]) {
    let (front, codes) = block.split_at_mut(size_of::<f32>() + WEIGHTS / 16);
    let (matrix, scales) = front.split_at_mut(size_of::<f32>());
    matrix.copy_from_slice(&scale);
    let halves = held.as_chunks::<HELD_BYTES>().0.iter();
    let (scales, _) = scales.as_chunks_mut::<SCALES>();
    let (codes, _) = codes.as_chunks_mut::<{ HELD / 2 }>();
    let to = scales.iter_mut().zip(codes);
    for (held, (scales, codes)) in halves.zip(to) {
        for (to, &scale) in scales.iter_mut().zip(held) {
            // The top bit counts for nothing, and all ones below it stand for zero.
            *to = match scale & 0x7F {
                0x7F => 0,
                scale => scale,
            };
        }
        let (held, _) = held[SCALES..].as_chunks::<8>();
        for ([first, last], to) in held
            .as_chunks::<2>()
            .0
            .iter()
            .zip(codes.as_chunks_mut::<16>().0)
        {
            let [first, last] = [first, last].map(|eight| u64::from_le_bytes(*eight));
            let low = 0x0F0F_0F0F_0F0F_0F0F;
            let lower = first & low | (last & low) << 4;
            let upper = first >> 4 & low | last & !low;
            to[..8].copy_from_slice(&lower.to_le_bytes());
            to[8..].copy_from_slice(&upper.to_le_bytes());
        }
    }
}
