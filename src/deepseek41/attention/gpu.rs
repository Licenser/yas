//! Attention for a chunk's tokens on a GPU: the matrices, the rope, the rounding and the attending
//! there; the compressor and the indexer still on the host.

#[cfg(test)]
mod tests;

use super::{Attention, CompressedKeys, Handoff, Memory, Window};
use crate::deepseek41::config::AttentionSizes;
use crate::deepseek41::kernels::{Columns, Heads, Kernels, KeyRows, Turn};
use crate::gpu::{Gpu, GpuError};
use crate::tokens::Position;
use cudarc::driver::CudaSlice;

/// A layer's norms and sinks, copied to the GPU that runs it.
#[derive(Debug)]
pub struct Vectors {
    q_norm: CudaSlice<f32>,
    kv_norm: CudaSlice<f32>,
    sinks: CudaSlice<f32>,
}

/// The keys a sequence keeps on a GPU: each layer's ring of its window's keys, and the compressed
/// rows of each layer that compresses, as the host's memory holds them.
#[derive(Clone, Debug)]
pub(super) struct GpuKeys {
    rings: Vec<CudaSlice<f32>>,
    compressed: Vec<Option<Rows>>,
}

/// Rows on a GPU that a sequence adds to, with room for more.
#[derive(Clone, Debug)]
struct Rows {
    rows: CudaSlice<f32>,
    /// How many floats of `rows` hold rows.
    len: usize,
}

impl Rows {
    /// Makes the rows on `gpu` those of `keys`, of which they hold the start.
    fn mirror(&mut self, gpu: &Gpu, keys: &[f32]) -> Result<(), GpuError> {
        if keys.len() > self.rows.len() {
            let mut grown = gpu.zeros((2 * self.rows.len()).max(keys.len()))?;
            gpu.upload_at(keys, &mut grown, 0)?;
            self.rows = grown;
        } else {
            gpu.upload_at(&keys[self.len..], &mut self.rows, self.len)?;
        }
        self.len = keys.len();
        Ok(())
    }
}

impl GpuKeys {
    /// The keys of `windows` and `compressed` on `gpu`.
    fn new(
        gpu: &Gpu,
        windows: &[Window],
        compressed: &[Option<CompressedKeys>],
    ) -> Result<Self, GpuError> {
        let rings = windows.iter().map(|w| gpu.upload(&w.keys));
        let compressed = compressed.iter().map(|cache| {
            cache
                .as_ref()
                .map(|cache| {
                    let mut rows = Rows {
                        rows: gpu.zeros(cache.keys.len().max(1))?,
                        len: 0,
                    };
                    rows.mirror(gpu, &cache.keys)?;
                    Ok::<_, GpuError>(rows)
                })
                .transpose()
        });
        Ok(Self {
            rings: rings.collect::<Result<_, _>>()?,
            compressed: compressed.collect::<Result<_, _>>()?,
        })
    }
}

/// Each token's key rows, as [`Kernels::attend`] numbers them across the ring's `window` slots,
/// the chunk's `tokens` keys and the compressed rows: its window's oldest first, then its picks.
/// Gives the lists, `stride` entries a token, how many of each it reads, and the stride.
fn key_lists(
    start: Position,
    tokens: usize,
    window: usize,
    picks: Option<&[Vec<usize>]>,
) -> (Vec<u32>, Vec<i32>, usize) {
    let longest = picks.map_or(0, |p| p.iter().map(Vec::len).max().unwrap_or(0));
    let stride = window + longest;
    let start = start.0 as usize;
    let number = |row: usize| u32::try_from(row).expect("rows fit in u32");
    let mut lists = vec![0; tokens * stride];
    let mut counts = Vec::with_capacity(tokens);
    for (t, list) in lists.chunks_exact_mut(stride).enumerate() {
        let position = start + t;
        let first = (position + 1).saturating_sub(window);
        let in_window = (first..=position).map(|p| {
            number(if p >= start {
                window + p - start
            } else {
                p % window
            })
        });
        let picked = picks.iter().flat_map(|p| &p[t]);
        let rows = in_window.chain(picked.map(|g| number(window + tokens + g)));
        let mut count = 0;
        for (entry, row) in list.iter_mut().zip(rows) {
            *entry = row;
            count += 1;
        }
        counts.push(count);
    }
    (lists, counts, stride)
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
        handoff: &mut Handoff,
    ) -> Result<CudaSlice<f32>, GpuError> {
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
        assert_eq!(handoff.picks.len(), tokens, "a handoff per token");
        let rotations = gpu.upload(&self.rope.table(start, tokens))?;

        let mut low_rank = self.weights.q_a.apply_on_gpu(gpu, x)?;
        kernels.norm_rows(&mut low_rank, &vectors.q_norm, self.norm_eps)?;
        let mut queries = self.weights.q_b.apply_on_gpu(gpu, &low_rank)?;
        kernels.rope_rows(&mut queries, &rotations, head_dim, rope_dim, Turn::Forward)?;
        let mut keys = self.weights.kv.apply_on_gpu(gpu, x)?;
        kernels.norm_rows(&mut keys, &vectors.kv_norm, self.norm_eps)?;
        kernels.rope_rows(&mut keys, &rotations, head_dim, rope_dim, Turn::Forward)?;
        kernels.fp8_rows(&mut keys)?;

        let reaching = self.reach.as_ref();
        if let Some(reach) = reaching.filter(|r| r.compressor.is_some() || r.indexer.is_some()) {
            let low_rank = match reach.indexer {
                Some(_) => gpu.download(&low_rank)?,
                None => Vec::new(),
            };
            self.reach_back(&gpu.download(x)?, &low_rank, start, memory, handoff);
        }
        if memory.gpu.is_none() {
            memory.gpu = Some(GpuKeys::new(gpu, &memory.windows, &memory.compressed)?);
        }
        let on_gpu = memory.gpu.as_mut().expect("keys on the GPU");
        if let Some(cache) = &memory.compressed[self.layer] {
            let rows = on_gpu.compressed[self.layer].as_mut();
            rows.expect("the GPU mirrors the host's caches")
                .mirror(gpu, &cache.keys)?;
        }

        let picks = reaching.map(|_| handoff.picks.as_slice());
        let (lists, counts, stride) = key_lists(start, tokens, window, picks);
        let (lists, counts) = (gpu.upload(&lists)?, gpu.upload(&counts)?);
        let compressed = reaching.and_then(|r| on_gpu.compressed[r.source].as_ref());
        let rows = KeyRows {
            ring: &on_gpu.rings[self.layer],
            window,
            chunk: &keys,
            compressed: compressed.map(|rows| &rows.rows),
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
        let heads_out = kernels.attend(&queries, &rows, &vectors.sinks, &rotations, shape, true)?;
        kernels.store_window(&mut on_gpu.rings[self.layer], &keys, start, window)?;
        self.project_out_on_gpu(kernels, &heads_out)
    }

    /// [`Attention::project_out`] on the GPU of `kernels`.
    fn project_out_on_gpu(
        &self,
        kernels: &Kernels,
        heads_out: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>, GpuError> {
        let gpu = kernels.gpu;
        let AttentionSizes {
            heads,
            head_dim,
            out_groups,
            out_rank,
            ..
        } = self.sizes;
        let tokens = heads_out.len() / (heads * head_dim);
        let width = heads * head_dim / out_groups;
        let mut grouped = gpu.zeros(tokens * out_groups * out_rank)?;
        let mut part = gpu.zeros(tokens * width)?;
        for (g, matrix) in self.weights.out_a.iter().enumerate() {
            let heads_at = Columns {
                width: heads * head_dim,
                offset: g * width,
            };
            let whole = |width| Columns { width, offset: 0 };
            kernels.copy_columns(heads_out, heads_at, &mut part, whole(width), width)?;
            let low_rank = matrix.apply_on_gpu(gpu, &part)?;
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
