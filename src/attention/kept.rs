//! The rows a sequence keeps for attention: a model's family tells which its layers keep and in what form,
//! and how they are counted, and keys and values laid out and written, is here once.

#[cfg(test)]
mod tests;

use super::{AttentionKernels, HeadsIn, HeadsOut, Prepare, Stored, bytes, fours};
use crate::gpu::{Bytes, GpuError, Slice};
use crate::sequence::{Part, Walk};
use clap::ValueEnum;
use half::f16;
use serde::Serialize;

/// How the values of kept keys and values are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize)]
pub enum Precision {
    /// 16-bit floats.
    #[default]
    #[value(name = "f16")]
    #[serde(rename = "f16")]
    Halves,
    /// 8-bit integers with a scale for every 32.
    #[value(name = "q8")]
    #[serde(rename = "q8")]
    Bytes,
}

/// How the values of rows that a sequence keeps are stored, some by the model's own rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Floats,
    Halves,
    /// 8 bits, as [`bytes`] lays heads out.
    Bytes,
    /// 4 bits, as [`fours`] lays rows out.
    Fours,
}

impl Form {
    /// The bytes `dim` values take.
    #[must_use]
    pub const fn bytes(self, dim: usize) -> Bytes {
        Bytes(match self {
            Self::Floats => dim * size_of::<f32>(),
            Self::Halves => dim * size_of::<f16>(),
            Self::Bytes => bytes::head_bytes(dim),
            Self::Fours => fours::row_bytes(dim),
        })
    }
}

impl From<Precision> for Form {
    fn from(precision: Precision) -> Self {
        match precision {
            Precision::Halves => Self::Halves,
            Precision::Bytes => Self::Bytes,
        }
    }
}

/// What an attention layer keeps of each position: `heads` heads of keys and as many of values, each
/// `dim` wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptHeads {
    pub heads: usize,
    pub dim: usize,
}

/// Rows that a sequence keeps for a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptRows {
    /// The positions a row stands for.
    pub per: usize,
    /// The heads of a row, those of keys and of values counted apart.
    pub heads: usize,
    /// The values of a head.
    pub dim: usize,
    pub form: Form,
}

/// A model's family whose layers keep rows for attention, which each family tells of its own.
pub trait KeepsRows {
    /// The rows each of its layers keeps, those of the network that drafts for it where `drafts`.
    fn kept(&self, drafts: bool) -> impl Iterator<Item = KeptRows>;

    /// The memory the rows of `positions` positions take across the layers.
    fn kept_bytes(&self, drafts: bool, positions: usize) -> Bytes {
        let of = |rows: KeptRows| {
            positions.div_ceil(rows.per) * rows.heads * rows.form.bytes(rows.dim).0
        };
        Bytes(self.kept(drafts).map(of).sum())
    }
}

/// The keys, then the values, of each position in an attention layer.
#[derive(Debug)]
pub struct KeyValues {
    heads: KeptHeads,
    rows: Rows,
}

#[derive(Debug)]
enum Rows {
    Halves([Part<f16>; 2]),
    Bytes([Part<u8>; 2]),
}

impl KeyValues {
    /// Those of a layer that keeps `heads`, before the first token.
    #[must_use]
    pub fn new(heads: KeptHeads, precision: Precision) -> Self {
        let KeptHeads { heads: count, dim } = heads;
        let rows = match precision {
            Precision::Halves => Rows::Halves([(); 2].map(|()| Part::rows(count * dim, 1))),
            Precision::Bytes => {
                let width = count * bytes::head_bytes(dim);
                Rows::Bytes([(); 2].map(|()| Part::rows(width, 1)))
            }
        };
        Self { heads, rows }
    }

    /// Shows both to `walk`, after the layer read `at` tokens.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, at: usize, walk: &mut Walk) -> Result<(), GpuError> {
        match &mut self.rows {
            Rows::Halves(both) => both.iter_mut().try_for_each(|part| walk.part(part, at)),
            Rows::Bytes(both) => both.iter_mut().try_for_each(|part| walk.part(part, at)),
        }
    }

    /// Both as attention reads them, on the GPU that runs the layer.
    #[must_use]
    pub fn stored(&self) -> Stored<'_> {
        match &self.rows {
            Rows::Halves(both) => Stored::Halves(both.each_ref().map(|part| &**part.on_gpu())),
            Rows::Bytes(both) => Stored::Bytes(both.each_ref().map(|part| &**part.on_gpu())),
        }
    }
}

impl AttentionKernels<'_> {
    /// Writes the keys and, beside them, the values of `tokens` tokens from row `start` on into
    /// their rows of `kept`: the heads of `new`, back to back, each prepared as told beside it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When a pass has outgrown the rows' room, or heads are not whole warps of at most 256 values.
    pub fn keep(
        &self,
        [new_keys, new_values]: [(&Slice<f32>, Prepare); 2],
        kept: &mut KeyValues,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let KeptHeads { heads, dim } = kept.heads;
        let layout = HeadsIn::packed(heads, dim);
        match &mut kept.rows {
            Rows::Halves([keys, values]) => {
                let write = |(from, how), to: &mut Part<f16>| {
                    let to = to.on_gpu_mut();
                    let out = HeadsOut::packed(dim);
                    self.prepare_heads(from, layout, how, to, out, start, tokens)
                };
                (self.gpu).beside(|| write(new_keys, keys), || write(new_values, values))?;
            }
            Rows::Bytes([keys, values]) => {
                let write = |(from, how), to: &mut Part<u8>| {
                    let to = to.on_gpu_mut();
                    self.prepare_heads_bytes(from, layout, how, to, dim, start, tokens)
                };
                (self.gpu).beside(|| write(new_keys, keys), || write(new_values, values))?;
            }
        }
        Ok(())
    }
}
