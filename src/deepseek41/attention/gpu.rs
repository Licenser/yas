//! Attention for a chunk's tokens on a GPU: the matrices, the rope, the rounding, the compressor,
//! the indexer and the attending there.

#[cfg(test)]
mod tests;

use super::{Attention, Keys, Memory};
use crate::deepseek41::config::{self, AttentionSizes, Config};
use crate::deepseek41::indexer::GpuLists;
use crate::deepseek41::kernels::{Columns, CompressedRows, Heads, Kernels, KeyRows, Turn};
use crate::deepseek41::rope::GpuTables;
use crate::gpu::{Buffer, Bytes, Gpu, GpuError, GpuMatrix, TokenFloats, Tokens, int8_row_bytes};
use crate::products::{self, Written};
use crate::rows::{Norm, RowKernels};
use crate::sequence::room_for;
use crate::tokens::Position;
use crate::weights::Weights;
use cudarc::driver::CudaSlice;

/// A layer's norms and sinks, copied to the GPU that runs it.
#[derive(Debug)]
pub struct Vectors {
    q_norm: Buffer<f32>,
    kv_norm: Buffer<f32>,
    sinks: Buffer<f32>,
}

/// The keys of a chunk's tokens on a GPU, and where attention reads f16 the window's rows with the
/// chunk's after them.
struct ChunkKeys {
    floats: Buffer<f32>,
    halves: Option<Buffer<u16>>,
}

/// What the stages of a draft on a GPU share: where its block starts, the rotations there, and the
/// rows of the keys each of its tokens reads, as [`KeyRows`] numbers them.
#[derive(Debug)]
pub struct DraftBlock {
    start: Position,
    rotations: GpuTables,
    lists: Buffer<u32>,
    counts: Buffer<i32>,
    stride: usize,
}

impl DraftBlock {
    /// A block of `tokens` tokens after `last`, each reading the `window` keys up to `last`, oldest
    /// first, then every key of the block.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the lists.
    ///
    /// # Panics
    ///
    /// When the sizes pass `i32`.
    pub fn new(gpu: &Gpu, last: Position, tokens: usize, window: usize) -> Result<Self, GpuError> {
        let end = last.0 as usize + 1;
        let held = (end.saturating_sub(window)..end).map(|position| position % window);
        let rows: Vec<u32> = (held.chain(window..window + tokens))
            .map(|row| u32::try_from(row).expect("rows fit in u32"))
            .collect();
        let count = i32::try_from(rows.len()).expect("rows fit in i32");
        Ok(Self {
            start: Position(last.0 + 1),
            rotations: GpuTables::default(),
            lists: gpu.upload(&rows.repeat(tokens))?,
            counts: gpu.upload(&vec![count; tokens])?,
            stride: rows.len(),
        })
    }
}

/// The most GPU memory a sequence's compressed keys take until it holds `tokens` of at most
/// `config.context`: each compressing layer's keys and index keys, all in f32, the wider form keys
/// take, with their room, and while that grows, the rows it grows from.
#[must_use]
pub fn key_bytes(config: &Config, tokens: usize) -> Bytes {
    let width = config.attention.head_dim + config.indexer.head_dim;
    let positions = [tokens, room_for(tokens, config.context)];
    let rows = config.layers.iter().map(|layer| match layer.attention {
        config::Attention::Compressed {
            ratio,
            compresses: true,
            ..
        } => positions
            .map(|positions| positions.div_ceil(ratio))
            .iter()
            .sum(),
        _ => 0,
    });
    Bytes(rows.sum::<usize>() * width * size_of::<f32>())
}

impl Keys {
    /// Writes `new` from row `first` on, in the keys' form, on the GPU of `kernels`.
    fn put(
        &mut self,
        kernels: &Kernels,
        first: usize,
        new: &CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        match self {
            Self::Floats(keys) => keys.put(kernels.gpu, first, new),
            Self::Halves(keys) => {
                let span = keys.span(first, new.len());
                kernels.halves(&new.slice(..), &mut keys.on_gpu_mut().slice_mut(span))
            }
        }
    }

    /// The keys as the kernels read them.
    fn rows(&self) -> CompressedRows<'_> {
        match self {
            Self::Floats(keys) => CompressedRows::Floats(keys.on_gpu()),
            Self::Halves(keys) => CompressedRows::Halves(keys.on_gpu()),
        }
    }
}

impl Memory {
    /// The keys a draft reads at `layer` after `last`, from the GPU of `kernels`: the window's up to
    /// `last`, oldest first, then the rows of layer `source`'s compressed keys at `picks`.
    pub(super) fn context_on_gpu(
        &self,
        kernels: &RowKernels,
        layer: usize,
        source: Option<usize>,
        last: Position,
        picks: &[usize],
    ) -> Result<Vec<f32>, GpuError> {
        let gpu = kernels.gpu;
        let window = &self.windows[layer];
        let keys = gpu.download(window.on_gpu())?;
        let mut context: Vec<f32> = (window.held_slots(last.0 as usize))
            .flat_map(|slot| keys[slot].to_vec())
            .collect();
        let Some(compressed) = source.and_then(|source| self.compressed[source].as_ref()) else {
            return Ok(context);
        };
        let width = window.slot(0).len();
        let picks: Vec<u32> = (picks.iter())
            .map(|&pick| u32::try_from(pick).expect("keys fit in u32"))
            .collect();
        let picks = gpu.upload(&picks)?;
        let picks = picks.slice(..);
        match &compressed.keys {
            Keys::Floats(keys) => {
                let picked = kernels.gather_rows(keys.on_gpu(), &picks, width)?;
                context.extend(gpu.download(&picked)?);
            }
            Keys::Halves(keys) => {
                let picked =
                    gpu.download(&*kernels.gather_rows(keys.on_gpu(), &picks, width)?)?;
                context
                    .extend((picked.into_iter()).map(|bits| half::f16::from_bits(bits).to_f32()));
            }
        }
        Ok(context)
    }
}

/// What a pass's tokens hand on a GPU from a layer to the layers after it.
#[derive(Debug)]
pub struct GpuHandoff {
    tokens: usize,
    /// The rotations at the pass's positions.
    rotations: GpuTables,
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
            rotations: GpuTables::default(),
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

    /// Each token's compressed positions, as the last indexer picked them, on the host.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hand them over.
    pub fn picks(&self, gpu: &Gpu) -> Result<Vec<Vec<usize>>, GpuError> {
        (self.picks.as_ref()).map_or_else(|| Ok(vec![Vec::new(); self.tokens]), |l| l.download(gpu))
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
    pub fn forward_on_gpu<'t>(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: impl Into<Tokens<'t>>,
        start: Position,
        memory: &mut Memory,
        handoff: &mut GpuHandoff,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, x) = (kernels.gpu, x.into());
        let window = self.sizes.window;
        let dim = self.weights.q_a.cols();
        let tokens = x.len() / dim;
        assert_eq!(x.len(), tokens * dim, "whole tokens");
        assert_eq!(handoff.tokens, tokens, "a handoff per token");
        let tables = &mut handoff.rotations;
        let rotations = &*tables.of(gpu, &self.rope, start, tokens)?;
        let shape = self.heads();
        let reach = self.reach.as_ref();
        // The keys, and what each token reads of them, come beside the queries; a token's picks
        // wait for its low-rank query and the keys.
        let indexes = reach.is_some_and(|reach| reach.indexer.is_some());
        let lists = |picks: Option<&GpuLists>| {
            let picked = reach.and(picks).map(GpuLists::picked);
            kernels.key_lists(picked, start, tokens, window)
        };
        // The low-rank queries start first: the pass waits for the queries the longest.
        let low_rank = gpu.fork(|| self.low_rank_on_gpu(kernels, vectors, x))?;
        let keys = gpu.fork(|| {
            let ahead = || {
                if indexes {
                    return Ok(None);
                }
                lists(handoff.picks.as_ref()).map(Some)
            };
            let ring = memory.windows[self.layer].on_gpu();
            let (keys, lists) = self.keys_on_gpu(kernels, vectors, x, rotations, ring, ahead)?;
            self.compress_on_gpu(kernels, x, (start, tables), memory)?;
            Ok((keys, lists))
        })?;
        let low_rank = low_rank.join()?;
        let queries = gpu.fork(|| self.queries_on_gpu(kernels, &low_rank, rotations))?;
        let (keys, lists_ahead) = keys.join()?;
        let (low, candidates) = (low_rank.floats(), handoff.candidates.as_ref());
        let picked = self.pick_on_gpu(kernels, low, x, (rotations, start), memory, candidates)?;
        if let Some((picks, kept)) = picked {
            handoff.picks = Some(picks);
            if kept.is_some() {
                handoff.candidates = kept;
            }
        }
        let (lists, counts, stride) = match lists_ahead {
            Some(lists) => lists,
            None => lists(handoff.picks.as_ref())?,
        };
        let queries = queries.join()?;

        let compressed = reach.and_then(|r| memory.compressed[r.source].as_ref());
        let rows = KeyRows {
            ring: memory.windows[self.layer].on_gpu(),
            window,
            chunk: &keys.floats,
            halves: keys.halves.as_deref(),
            compressed: compressed.map(|c| c.keys.rows()),
            lists: &lists,
            counts: &counts,
            stride,
        };
        // The heads go out as one part where one launch multiplies their groups.
        let together = self.groups_together(gpu, tokens).is_some();
        let groups = if together { 1 } else { self.sizes.out_groups };
        // Attention writes its groups in f16 where each group's product reads them so.
        let in_halves = (self.weights.out_a.iter()).all(|w| w.takes_halves(gpu, tokens));
        let parts = kernels.attend_grouped(
            &queries,
            &rows,
            &vectors.sinks,
            rotations,
            shape,
            true,
            groups,
            in_halves,
        )?;
        let ring = memory.windows[self.layer].on_gpu_mut();
        let stored = gpu.fork(|| kernels.store_window(ring, &keys.floats, start, window))?;
        let out = self.project_out_on_gpu(kernels, &parts)?;
        stored.join()?;
        Ok(out)
    }

    /// What the layer's indexer, where it has one, picks of `memory` for the tokens of `x`, their
    /// `low_rank` queries rotated from a position on, out of `candidates`; and the candidates it
    /// keeps, as [`Indexer::pick_on_gpu`] gives both.
    fn pick_on_gpu(
        &self,
        kernels: &Kernels,
        low_rank: &CudaSlice<f32>,
        x: Tokens,
        (rotations, start): (&CudaSlice<f32>, Position),
        memory: &Memory,
        candidates: Option<&GpuLists>,
    ) -> Result<Option<(GpuLists, Option<GpuLists>)>, GpuError> {
        let reach = self.reach.as_ref();
        let Some((reach, indexer)) = reach.and_then(|r| Some((r, r.indexer.as_ref()?))) else {
            return Ok(None);
        };
        let source = memory.compressed[reach.source].as_ref();
        let source = source.expect("the source compresses first");
        let picks = indexer.pick_on_gpu(
            kernels,
            low_rank,
            x.floats().expect("the tokens in f32"),
            rotations,
            source.index_keys.on_gpu(),
            (start.0 as usize + x.len() / self.weights.q_a.cols()) / reach.ratio,
            start,
            candidates,
        )?;
        Ok(Some(picks))
    }

    /// The normalized low-rank queries of the tokens of `x`.
    fn low_rank_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: Tokens,
    ) -> Result<TokenFloats, GpuError> {
        let gpu = kernels.gpu;
        let low_rank = self.weights.q_a.apply_on_gpu(gpu, x)?;
        let tokens = low_rank.len() / vectors.q_norm.len();
        let rounded = self.weights.q_b.takes_int8(gpu, tokens);
        let norm = Norm::as_host(&vectors.q_norm, self.norm_eps);
        (kernels.rows).normed_rows(&low_rank, &norm, rounded)
    }

    /// The queries `low_rank` gives, rotated by `rotations`.
    fn queries_on_gpu(
        &self,
        kernels: &Kernels,
        low_rank: &TokenFloats,
        rotations: &CudaSlice<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (head_dim, rope_dim) = (self.sizes.head_dim, self.sizes.rope_dim);
        let mut queries = (self.weights.q_b).apply_on_gpu(kernels.gpu, low_rank.tokens())?;
        kernels.rope_rows(&mut queries, rotations, head_dim, rope_dim, Turn::Forward)?;
        Ok(queries)
    }

    /// Adds the groups the tokens of `x` from `start` complete to the layer's keys in `memory`,
    /// where the layer compresses; the groups turn by `tables`.
    fn compress_on_gpu(
        &self,
        kernels: &Kernels,
        x: Tokens,
        (start, tables): (Position, &mut GpuTables),
        memory: &mut Memory,
    ) -> Result<(), GpuError> {
        let Some(reach) = &self.reach else {
            return Ok(());
        };
        let Some(compressor) = &reach.compressor else {
            return Ok(());
        };
        let held = memory.compressed[self.layer].as_mut();
        let held = held.expect("memory for this model");
        let pending = held.pending.as_mut();
        let groups = compressor.compress_on_gpu(kernels, x, start, pending, tables)?;
        if let Some(groups) = groups {
            held.keys.put(kernels, groups.first, &groups.keys)?;
            let indexer = reach.indexer.as_ref().expect("layers that compress index");
            let index_keys = indexer.keys_on_gpu(kernels, &groups.latents, groups.first, tables)?;
            (held.index_keys).put(kernels.gpu, groups.first, &index_keys)?;
        }
        Ok(())
    }

    /// The keys of the tokens of `x`, rotated by `rotations`, as a window holds them, with what
    /// attention reads of them and `ring`; what `ahead` gives, its work beside the keys' product.
    fn keys_on_gpu<T>(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: Tokens,
        rotations: &CudaSlice<f32>,
        ring: &CudaSlice<f32>,
        ahead: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<(ChunkKeys, T), GpuError> {
        let (gpu, kv) = (kernels.gpu, &self.weights.kv);
        let tokens = x.len() / kv.cols();
        let beside = gpu.fork(|| {
            // SAFETY: `finish_keys` below writes the chunk's rows, which attention reads after it.
            let halves =
                unsafe { kernels.ring_halves(ring, self.sizes.window, tokens, self.heads()) }?;
            Ok((halves, ahead()?))
        })?;
        let mut floats = kv.apply_on_gpu(gpu, x)?;
        let (mut halves, ahead) = beside.join()?;
        self.finish_keys(kernels, vectors, &mut floats, rotations, halves.as_mut())?;
        Ok((ChunkKeys { floats, halves }, ahead))
    }

    /// Turns the products `keys` of tokens into their keys, rotated by `rotations`, as a window
    /// holds them; their f16 after the window's rows in `halves`, when given.
    fn finish_keys(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        keys: &mut CudaSlice<f32>,
        rotations: &CudaSlice<f32>,
        halves: Option<&mut Buffer<u16>>,
    ) -> Result<(), GpuError> {
        let rotations = (rotations, self.sizes.rope_dim);
        kernels.finish_keys(keys, &vectors.kv_norm, self.norm_eps, rotations, halves)
    }

    /// The heads as the kernels take them.
    pub(crate) fn heads(&self) -> Heads {
        Heads {
            count: self.sizes.heads,
            dim: self.sizes.head_dim,
            rope: self.sizes.rope_dim,
            scale: self.scale,
        }
    }

    /// [`Attention::remember`] on the GPU of `kernels`, the layer's `vectors` and `memory` there;
    /// `rotations` are those of the tokens' positions.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `memory` is not for this layer's stages.
    pub fn remember_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: &CudaSlice<f32>,
        start: Position,
        rotations: &mut GpuTables,
        memory: &mut Memory,
    ) -> Result<(), GpuError> {
        let tokens = x.len() / self.weights.kv.cols();
        let rotations = rotations.of(kernels.gpu, &self.rope, start, tokens)?;
        let mut keys = self.weights.kv.apply_on_gpu(kernels.gpu, x)?;
        self.finish_keys(kernels, vectors, &mut keys, &rotations, None)?;
        let ring = memory.windows[self.layer].on_gpu_mut();
        kernels.store_window(ring, &keys, start, self.sizes.window)
    }

    /// [`Attention::draft`] of the tokens `x` of `block` on the GPU of `kernels`, the layer's
    /// `vectors` and `memory` there; gives their outputs there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not the block's tokens or `memory` is not for this layer's stages.
    pub fn draft_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: Tokens,
        block: &mut DraftBlock,
        memory: &Memory,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let shape = self.heads();
        let tokens = x.len() / self.weights.q_a.cols();
        let rotations = &*(block.rotations).of(gpu, &self.rope, block.start, tokens)?;
        let ring = memory.windows[self.layer].on_gpu();
        let ((keys, ()), queries) = gpu.beside(
            || self.keys_on_gpu(kernels, vectors, x, rotations, ring, || Ok(())),
            || {
                let low_rank = self.low_rank_on_gpu(kernels, vectors, x)?;
                self.queries_on_gpu(kernels, &low_rank, rotations)
            },
        )?;
        let rows = KeyRows {
            ring,
            window: self.sizes.window,
            chunk: &keys.floats,
            halves: keys.halves.as_deref(),
            compressed: None,
            lists: &block.lists,
            counts: &block.counts,
            stride: block.stride,
        };
        // The heads go out as one part where one launch multiplies their groups.
        let together = self.groups_together(gpu, tokens).is_some();
        let groups = if together { 1 } else { self.sizes.out_groups };
        let halves = (self.weights.out_a.iter()).all(|w| w.takes_halves(gpu, tokens));
        let parts = kernels.attend_grouped(
            &queries,
            &rows,
            &vectors.sinks,
            rotations,
            shape,
            true,
            groups,
            halves,
        )?;
        self.project_out_on_gpu(kernels, &parts)
    }

    /// Whether products of `tokens` tokens read their int8 rows on `gpu`.
    #[must_use]
    pub fn reads_int8(&self, gpu: &Gpu, tokens: usize) -> bool {
        let reads = |weights: &Weights| weights.takes_int8(gpu, tokens);
        reads(&self.weights.q_a) || reads(&self.weights.kv)
    }

    /// Whether a draft's products run on `gpu`: its projections are there.
    pub fn drafts_on(&self, gpu: &Gpu) -> bool {
        let weights = &self.weights;
        let ins = [&weights.q_a, &weights.q_b, &weights.kv];
        let ins = ins.iter().all(|w| w.is_on(gpu));
        ins && weights.out_b.is_on(gpu) && weights.out_a.iter().all(|w| w.is_on(gpu))
    }

    /// The low-rank queries and the keys of the tokens of `x`, before their norms, projected in
    /// one queue on the GPU of `kernels`.
    pub(super) fn projected_on_gpu(
        &self,
        kernels: &Kernels,
        x: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let gpu = kernels.gpu;
        let x = gpu.upload(x)?;
        let both = [&self.weights.q_a, &self.weights.kv];
        let [low_rank, keys] = products::of_each(gpu, both, Tokens::Floats(&x))?;
        Ok((gpu.download(&low_rank)?, gpu.download(&keys)?))
    }

    /// [`Attention::project_out`] of the heads' outputs `heads_out`, rounded to fp8 first, in one
    /// queue on the GPU of `kernels`.
    pub(super) fn project_out_from(
        &self,
        kernels: &Kernels,
        heads_out: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let gpu = kernels.gpu;
        let AttentionSizes {
            heads,
            head_dim,
            out_groups,
            ..
        } = self.sizes;
        let (all, width) = (heads * head_dim, heads * head_dim / out_groups);
        let tokens = heads_out.len() / all;
        let mut heads_out = gpu.upload(heads_out)?;
        kernels.fp8_rows(&mut heads_out)?;
        if self.groups_together(gpu, tokens).is_some() {
            let out = self.project_out_on_gpu(kernels, &[Written::Floats(heads_out)])?;
            return gpu.download(&out);
        }
        let part = |g: usize| {
            // SAFETY: the copy writes every column of the part.
            let mut part = unsafe { gpu.unwritten(tokens * width) }?;
            let from = Columns {
                width: all,
                offset: g * width,
            };
            let to = Columns { width, offset: 0 };
            kernels.copy_columns(&heads_out, from, &mut part, to, width)?;
            Ok(Written::Floats(part))
        };
        let parts = (0..out_groups)
            .map(part)
            .collect::<Result<Vec<_>, GpuError>>()?;
        let out = self.project_out_on_gpu(kernels, &parts)?;
        gpu.download(&out)
    }

    /// The groups' matrices on `gpu`, where one launch multiplies the groups of `tokens` tokens.
    fn groups_together(&self, gpu: &Gpu, tokens: usize) -> Option<Vec<&GpuMatrix>> {
        let matrices = self.weights.out_a.iter().map(|w| w.matrix_on(gpu));
        let matrices = matrices.collect::<Option<Vec<&GpuMatrix>>>()?;
        (gpu.multiplies_few(&matrices, tokens)).then_some(matrices)
    }

    /// [`Attention::project_out`] on the GPU of `kernels`, of the heads' outputs a group a part,
    /// or in one part where [`Attention::groups_together`] gives the groups' matrices.
    fn project_out_on_gpu(
        &self,
        kernels: &Kernels,
        parts: &[Written],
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
        let values = parts.iter().map(|part| part.tokens().len()).sum::<usize>();
        let tokens = values / (out_groups * width);
        // SAFETY: each group's products or copies write its columns of `grouped`, and together all
        // of them.
        let mut grouped = unsafe { gpu.unwritten(tokens * out_groups * out_rank) }?;
        // A few tokens' groups multiply in one launch, each into its columns of `grouped`, with
        // the int8 rows one rounding makes of their heads.
        if let Some(matrices) = self.groups_together(gpu, tokens) {
            let [Written::Floats(heads)] = parts else {
                panic!("a few tokens' heads in one part, in f32");
            };
            let (rounded, row) = (gpu.rounded_to_int8(heads, width)?, int8_row_bytes(width));
            let out = &mut grouped.slice_mut(..);
            gpu.few_int8_products(&matrices, &rounded, row, tokens, out)?;
        } else {
            for (g, (matrix, part)) in self.weights.out_a.iter().zip(parts).enumerate() {
                let whole = |width| Columns { width, offset: 0 };
                let low_rank = matrix.apply_on_gpu(gpu, part.tokens())?;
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
        }
        self.weights.out_b.apply_on_gpu(gpu, &grouped)
    }
}
