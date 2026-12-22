//! The keys and values a sequence keeps for attention, in the precision asked for: a model's family
//! tells which heads its layers keep, and how they are laid out, counted and written is here once.

#[cfg(test)]
mod tests;

use super::{AttentionKernels, HeadsIn, Prepare, Stored, bytes};
use crate::gpu::{Bytes, GpuError, Slice};
use crate::sequence::{Part, Walk};
use half::f16;

/// How the values of kept keys and values are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    Halves,
    /// 8 bits, as [`bytes`] lays heads out.
    Bytes,
}

impl Precision {
    /// The bytes a head of `dim` values takes.
    #[must_use]
    pub const fn head_bytes(self, dim: usize) -> Bytes {
        Bytes(match self {
            Self::Halves => dim * size_of::<f16>(),
            Self::Bytes => bytes::head_bytes(dim),
        })
    }
}

/// What an attention layer keeps of each position: `heads` heads of keys and as many of values, each
/// `dim` wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptHeads {
    pub heads: usize,
    pub dim: usize,
}

/// A model's family whose layers keep keys and values, which each family tells of its own.
pub trait KeepsHeads {
    /// What each of its attention layers keeps, those of the network that drafts for it where `drafts`.
    fn kept(&self, drafts: bool) -> impl Iterator<Item = KeptHeads>;

    /// How they are stored.
    fn precision(&self) -> Precision;

    /// The memory the keys and values of a position take across the layers.
    fn kept_bytes(&self, drafts: bool) -> Bytes {
        let of = |kept: KeptHeads| 2 * kept.heads * self.precision().head_bytes(kept.dim).0;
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
    /// Writes the keys, then the values, of `tokens` tokens from position `start` on into their rows of
    /// `kept`: the heads of `new`, back to back, each prepared as told beside it.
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
        new: [(&Slice<f32>, Prepare); 2],
        kept: &mut KeyValues,
        start: usize,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let KeptHeads { heads, dim } = kept.heads;
        let layout = HeadsIn::packed(heads, dim);
        match &mut kept.rows {
            Rows::Halves(both) => new.into_iter().zip(both).try_for_each(|((from, how), to)| {
                let to = to.on_gpu_mut();
                self.prepare_heads(from, layout, how, to, dim, start, start, tokens)
            }),
            Rows::Bytes(both) => new.into_iter().zip(both).try_for_each(|((from, how), to)| {
                let to = to.on_gpu_mut();
                self.prepare_heads_bytes(from, layout, how, to, dim, start, start, tokens)
            }),
        }
    }
}
