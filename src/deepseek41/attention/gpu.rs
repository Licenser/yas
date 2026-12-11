//! Attention for a chunk's tokens on a GPU: the matrices, the rope, the rounding, the compressor,
//! the indexer and the attending there.

#[cfg(test)]
mod tests;

use super::{Attention, Memory, Window};
use crate::deepseek41::compressor::GpuPending;
use crate::deepseek41::config::{self, AttentionSizes, Config};
use crate::deepseek41::indexer::GpuLists;
use crate::deepseek41::kernels::{Columns, Heads, Kernels, KeyRows, Turn};
use crate::gpu::{Buffer, Bytes, Gpu, GpuError};
use crate::tokens::Position;
use cudarc::driver::CudaSlice;

/// A layer's norms and sinks, copied to the GPU that runs it.
#[derive(Debug)]
pub struct Vectors {
    q_norm: Buffer<f32>,
    kv_norm: Buffer<f32>,
    sinks: Buffer<f32>,
}

/// The keys a sequence keeps on a GPU: each layer's ring of its window's keys, and what each layer
/// that compresses has written.
#[derive(Clone, Debug)]
pub(super) struct GpuKeys {
    rings: Vec<Buffer<f32>>,
    compressed: Vec<Option<Compressed>>,
}

/// What a compressing layer has written for a sequence on a GPU, a row per group, and the group it
/// is filling.
#[derive(Clone, Debug)]
struct Compressed {
    /// What attention reads.
    keys: Rows,
    /// What indexers read.
    index_keys: Rows,
    pending: GpuPending,
}

/// Floats a row buffer grows by at the least.
const LEAST_GROWTH: usize = 1 << 12;

/// The floats a row buffer grows to when it must hold `len`: a quarter more, so a sequence's keys
/// stay within a bound of their length however its passes fall.
pub(super) fn room_for(len: usize) -> usize {
    len + (len / 4).max(LEAST_GROWTH)
}

/// The floats each compressing layer of `config` keeps on a GPU for a sequence of `tokens`: its
/// keys, then its index keys.
pub(super) fn compressed_floats(config: &Config, tokens: usize) -> impl Iterator<Item = usize> {
    let widths = [config.attention.head_dim, config.indexer.head_dim];
    let rows = config
        .layers
        .iter()
        .filter_map(move |layer| match layer.attention {
            config::Attention::Compressed {
                ratio,
                compresses: true,
                ..
            } => Some(tokens / ratio),
            _ => None,
        });
    rows.flat_map(move |rows| widths.map(|width| rows * width))
}

/// The most GPU memory a sequence's compressed keys take until it holds `tokens`: each row
/// buffer's room, and while it grows, the floats it grows from.
#[must_use]
pub fn key_bytes(config: &Config, tokens: usize) -> Bytes {
    let floats: usize = compressed_floats(config, tokens)
        .map(|len| len + room_for(len))
        .sum();
    Bytes(floats * size_of::<f32>())
}

/// Rows on a GPU that a sequence adds to, with room for more.
#[derive(Clone, Debug)]
struct Rows {
    rows: Buffer<f32>,
    /// How many floats of `rows` hold rows.
    len: usize,
}

impl Rows {
    fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        Ok(Self {
            rows: gpu.lasting_zeros(1)?,
            len: 0,
        })
    }

    /// Adds `new` after the rows, growing them on `gpu` when they are full.
    fn append(&mut self, gpu: &Gpu, new: &CudaSlice<f32>) -> Result<(), GpuError> {
        let len = self.len + new.len();
        if len > self.rows.len() {
            let mut grown = gpu.lasting_zeros(room_for(len))?;
            gpu.copy_into(
                &self.rows.slice(..self.len),
                &mut grown.slice_mut(..self.len),
            )?;
            self.rows = grown;
        }
        gpu.copy_into(&new.slice(..), &mut self.rows.slice_mut(self.len..len))?;
        self.len = len;
        Ok(())
    }
}

impl GpuKeys {
    /// Each compressing layer's rows, keys then index keys: the floats they hold and their room.
    #[cfg(test)]
    pub(super) fn held(&self) -> Vec<(usize, usize)> {
        let rows = self.compressed.iter().flatten();
        let held = rows.flat_map(|c| [&c.keys, &c.index_keys]);
        held.map(|rows| (rows.len, rows.rows.len())).collect()
    }

    /// The keys of `windows` on `gpu`, and room for each layer's compressed rows.
    fn new(gpu: &Gpu, windows: &[Window]) -> Result<Self, GpuError> {
        let rings = windows.iter().map(|w| gpu.upload(&w.keys));
        Ok(Self {
            rings: rings.collect::<Result<_, _>>()?,
            compressed: vec![None; windows.len()],
        })
    }
}

/// What a pass's tokens hand on a GPU from a layer to the layers after it.
#[derive(Debug)]
pub struct GpuHandoff {
    tokens: usize,
    /// Each token's compressed positions, as the last indexer picked them.
    picks: Option<GpuLists>,
    /// Each token's candidate blocks, as the candidate source kept them.
    candidates: Option<GpuLists>,
}

impl GpuHandoff {
    /// An empty handoff for a pass of `tokens`.
    #[must_use]
    pub fn new(tokens: usize) -> Self {
        Self {
            tokens,
            picks: None,
            candidates: None,
        }
    }

    /// Keeps what its last `count` tokens hold alone.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or copy them.
    pub fn keep_last(&mut self, gpu: &Gpu, count: usize) -> Result<(), GpuError> {
        for lists in self.picks.iter_mut().chain(&mut self.candidates) {
            lists.keep_last(gpu, count)?;
        }
        self.tokens = count;
        Ok(())
    }

    /// Each token's picks and candidate blocks, on the host.
    #[cfg(test)]
    pub(crate) fn download(&self, gpu: &Gpu) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let lists = |l: &Option<GpuLists>| {
            l.as_ref()
                .map_or_else(Vec::new, |l| l.download(gpu).unwrap())
        };
        (lists(&self.picks), lists(&self.candidates))
    }
}

impl Attention<'_> {
    /// The layer's norms and sinks on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn vectors(&self, gpu: &Gpu) -> Result<Vectors, GpuError> {
        Ok(Vectors {
            q_norm: gpu.upload(&self.weights.q_norm)?,
            kv_norm: gpu.upload(&self.weights.kv_norm)?,
            sinks: gpu.upload(&self.weights.sinks)?,
        })
    }

    /// [`Attention::forward`] for the tokens of `x` on the GPU of `kernels`, the layer's
    /// `vectors` there; gives their outputs there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `handoff` is not for as many tokens, or `memory` is not for
    /// this model.
    pub fn forward_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: &CudaSlice<f32>,
        start: Position,
        memory: &mut Memory,
        handoff: &mut GpuHandoff,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let AttentionSizes {
            heads,
            head_dim,
            rope_dim,
            window,
            ..
        } = self.sizes;
        let dim = self.weights.q_a.cols();
        let tokens = x.len() / dim;
        assert_eq!(x.len(), tokens * dim, "whole tokens");
        assert_eq!(handoff.tokens, tokens, "a handoff per token");
        let rotations = gpu.upload(&self.rope.table(start, tokens))?;

        let mut low_rank = self.weights.q_a.apply_on_gpu(gpu, x)?;
        kernels.norm_rows(&mut low_rank, &vectors.q_norm, self.norm_eps)?;
        let mut queries = self.weights.q_b.apply_on_gpu(gpu, &low_rank)?;
        kernels.rope_rows(&mut queries, &rotations, head_dim, rope_dim, Turn::Forward)?;
        let mut keys = self.weights.kv.apply_on_gpu(gpu, x)?;
        kernels.norm_rows(&mut keys, &vectors.kv_norm, self.norm_eps)?;
        kernels.rope_rows(&mut keys, &rotations, head_dim, rope_dim, Turn::Forward)?;
        kernels.fp8_rows(&mut keys)?;

        if memory.gpu.is_none() {
            memory.gpu = Some(GpuKeys::new(gpu, &memory.windows)?);
        }
        let on_gpu = memory.gpu.as_mut().expect("keys on the GPU");
        let reaching = self.reach.as_ref();
        if let Some(reach) = reaching {
            if let Some(compressor) = &reach.compressor {
                if on_gpu.compressed[self.layer].is_none() {
                    on_gpu.compressed[self.layer] = Some(Compressed {
                        keys: Rows::new(gpu)?,
                        index_keys: Rows::new(gpu)?,
                        pending: compressor.pending_on(gpu)?,
                    });
                }
                let cache = on_gpu.compressed[self.layer].as_mut().expect("made above");
                if let Some(groups) =
                    compressor.compress_on_gpu(kernels, x, start, &mut cache.pending)?
                {
                    cache.keys.append(gpu, &groups.keys)?;
                    let indexer = reach.indexer.as_ref().expect("layers that compress index");
                    let index_keys = indexer.keys_on_gpu(kernels, &groups.latents, groups.first)?;
                    cache.index_keys.append(gpu, &index_keys)?;
                }
            }
            if let Some(indexer) = &reach.indexer {
                let source = on_gpu.compressed[reach.source].as_ref();
                let source = source.expect("the source compresses first");
                let count = source.keys.len / head_dim;
                let (picks, kept) = indexer.pick_on_gpu(
                    kernels,
                    &low_rank,
                    x,
                    &rotations,
                    &source.index_keys.rows,
                    count,
                    start,
                    handoff.candidates.as_ref(),
                )?;
                handoff.picks = Some(picks);
                if kept.is_some() {
                    handoff.candidates = kept;
                }
            }
        }

        let picked = reaching.and(handoff.picks.as_ref()).map(GpuLists::picked);
        let (lists, counts, stride) = kernels.key_lists(picked, start, tokens, window)?;
        let compressed = reaching.and_then(|r| on_gpu.compressed[r.source].as_ref());
        let rows = KeyRows {
            ring: &on_gpu.rings[self.layer],
            window,
            chunk: &keys,
            compressed: compressed.map(|c| &*c.keys.rows),
            lists: &lists,
            counts: &counts,
            stride,
        };
        let shape = Heads {
            count: heads,
            dim: head_dim,
            rope: rope_dim,
            scale: self.scale,
        };
        let parts = kernels.attend_grouped(
            &queries,
            &rows,
            &vectors.sinks,
            &rotations,
            shape,
            true,
            self.sizes.out_groups,
        )?;
        kernels.store_window(&mut on_gpu.rings[self.layer], &keys, start, window)?;
        self.project_out_on_gpu(kernels, &parts)
    }

    /// [`Attention::project_out`] on the GPU of `kernels`, of the heads' outputs a group a part.
    fn project_out_on_gpu(
        &self,
        kernels: &Kernels,
        parts: &[Buffer<f32>],
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let AttentionSizes {
            heads,
            head_dim,
            out_groups,
            out_rank,
            ..
        } = self.sizes;
        let width = heads * head_dim / out_groups;
        let tokens = parts[0].len() / width;
        // SAFETY: each group's copies write its columns of `grouped`, and together all of them.
        let mut grouped = unsafe { gpu.unwritten(tokens * out_groups * out_rank) }?;
        for (g, (matrix, part)) in self.weights.out_a.iter().zip(parts).enumerate() {
            let whole = |width| Columns { width, offset: 0 };
            let low_rank = matrix.apply_on_gpu(gpu, part)?;
            let grouped_at = Columns {
                width: out_groups * out_rank,
                offset: g * out_rank,
            };
            kernels.copy_columns(
                &low_rank,
                whole(out_rank),
                &mut grouped,
                grouped_at,
                out_rank,
            )?;
        }
        self.weights.out_b.apply_on_gpu(gpu, &grouped)
    }
}
