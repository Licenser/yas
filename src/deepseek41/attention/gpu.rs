//! Attention for a chunk's tokens on a GPU: the matrices, the rope, the rounding, the compressor,
//! the indexer and the attending there.

#[cfg(test)]
mod tests;

use super::{Attention, Memory};
use crate::attention::fours;
use crate::attention::kept::KeepsRows;
use crate::deepseek41::config::{AttentionSizes, Config};
use crate::deepseek41::indexer::{GpuLists, GpuQueries, Indexer};
use crate::deepseek41::kernels::{Columns, HeadRows, Heads, HeadsTo, Kernels, KeyRows, Ring};
use crate::deepseek41::rope::GpuTables;
use crate::gpu::{
    Buffer, Bytes, Gpu, GpuError, GpuMatrix, Roundings, Slice, TokenFloats, Tokens, View,
    int8_row_bytes, one_row_takes,
};
use crate::products::{self, Written};
use crate::quant::Rounding;
use crate::rows::{Norm, RowKernels};
use crate::sequence::room_for;
use crate::tokens::{Position, TokenCount};
use crate::weights::Weights;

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
    /// A block of `tokens` tokens after `last`, each reading the keys of `ring` that `last` reaches,
    /// oldest first, then every key of the block.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the lists.
    ///
    /// # Panics
    ///
    /// When the sizes pass `i32`.
    pub fn new(gpu: &Gpu, last: Position, tokens: usize, ring: Ring) -> Result<Self, GpuError> {
        let end = last.0 as usize + 1;
        let [slots, reach] = [ring.slots, ring.reach].map(|count| count.0 as usize);
        let held = (end.saturating_sub(reach)..end).map(|position| position % slots);
        let rows: Vec<u32> = (held.chain(slots..slots + tokens))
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
/// `config.context`: each compressing layer's keys and index keys, with their room, and while that
/// grows, the rows it grows from.
#[must_use]
pub fn key_bytes(config: &Config, tokens: usize) -> Bytes {
    let positions = [tokens, room_for(tokens, config.context)];
    Bytes(
        positions
            .map(|held| config.kept_bytes(false, held).0)
            .iter()
            .sum(),
    )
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
        let bytes = fours::row_bytes(width);
        let picked = kernels.gather_rows(compressed.keys.on_gpu(), &picks, bytes)?;
        for row in gpu.download(&picked)?.chunks_exact(bytes) {
            let mut key = vec![0.0; width];
            fours::read(row, &mut key);
            context.extend(key);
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
        let ring = self.ring();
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
            kernels.key_lists(picked, start, tokens, ring)
        };
        // TODO: for yas to time by whole passes in graphs: `kv` after `q_a`, 0.06 ms a token less at one (A40), 0.04 (RTX 2080 Ti), and one launch for both, 0.1 ms less at two (RTX 2080 Ti); this block's own time shows neither.
        let first = [&self.weights.q_a, &self.weights.kv];
        let halves = || (first.iter()).all(|weights| weights.takes_halves(gpu, tokens));
        // One launch for both is quicker where work runs in turn; in a graph each holds up only the work that reads it.
        let joined = !gpu.is_capturing() && (one_row_takes(first.len(), tokens) || halves());
        let [low_rank, new_keys] = if joined {
            products::of_each(gpu, first, x)?.map(Some)
        } else {
            [None, None]
        };
        // The low-rank queries start first: the pass waits for the queries the longest.
        let low_rank = gpu.fork(|| self.low_rank_on_gpu(kernels, vectors, x, low_rank))?;
        let keys = gpu.fork(|| {
            let ahead = || {
                if indexes {
                    return Ok(None);
                }
                lists(handoff.picks.as_ref()).map(Some)
            };
            let held = memory.windows[self.layer].on_gpu();
            let new = (x, new_keys);
            let (keys, lists) = self.keys_on_gpu(kernels, vectors, new, rotations, held, ahead)?;
            self.compress_on_gpu(kernels, x, (start, tables), memory)?;
            Ok((keys, lists))
        })?;
        let low_rank = low_rank.join()?;
        // The index queries wait for no keys, so they run beside those.
        let index =
            gpu.fork(|| self.index_queries_on_gpu(kernels, low_rank.floats(), x, rotations))?;
        let queries = gpu.fork(|| self.weights.q_b.apply_on_gpu(gpu, low_rank.tokens()))?;
        let (keys, lists_ahead) = keys.join()?;
        let (index, candidates) = (index.join()?, handoff.candidates.as_ref());
        let index = index.as_ref();
        let picked = self.pick_on_gpu(kernels, index, (start, tokens), memory, candidates)?;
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
        let mut queries = queries.join()?;

        let compressed = reach.and_then(|r| memory.compressed[r.source].as_ref());
        let rows = KeyRows {
            ring: memory.windows[self.layer].on_gpu(),
            slots: self.slots(),
            chunk: &keys.floats,
            halves: keys.halves.as_deref(),
            compressed: compressed.map(|c| &**c.keys.on_gpu()),
            lists: &lists,
            counts: &counts,
            stride,
        };
        let to = self.heads_to(gpu, tokens);
        let heads = kernels.attend_to(
            &mut queries,
            &rows,
            &vectors.sinks,
            rotations,
            shape,
            true,
            to,
        )?;
        let (held, stored) = (
            memory.windows[self.layer].on_gpu_mut(),
            keys.floats.slice(..),
        );
        let stored = gpu.fork(|| kernels.store_window(held, &stored, start, self.slots()))?;
        let out = self.project_out_on_gpu(kernels, &heads)?;
        stored.join()?;
        Ok(out)
    }

    /// What the layer's indexer, where it has one, scores index keys by for the tokens of `x`, from their
    /// `low_rank` queries and `rotations`.
    fn index_queries_on_gpu(
        &self,
        kernels: &Kernels,
        low_rank: &Slice<f32>,
        x: Tokens,
        rotations: &Slice<f32>,
    ) -> Result<Option<GpuQueries>, GpuError> {
        let indexer = self.reach.as_ref().and_then(|reach| reach.indexer.as_ref());
        let queries = |indexer: &Indexer<'_>| {
            let x = x.floats().expect("the tokens in f32");
            indexer.queries_on_gpu(kernels, low_rank, x, rotations)
        };
        indexer.map(queries).transpose()
    }

    /// What the layer's indexer picks of `memory` by the `queries` of a pass's `tokens` from `start` on, out
    /// of `candidates`, and the candidates it keeps, as [`Indexer::pick_on_gpu`] gives both; none without
    /// queries.
    fn pick_on_gpu(
        &self,
        kernels: &Kernels,
        queries: Option<&GpuQueries>,
        (start, tokens): (Position, usize),
        memory: &Memory,
        candidates: Option<&GpuLists>,
    ) -> Result<Option<(GpuLists, Option<GpuLists>)>, GpuError> {
        let reach = self.reach.as_ref();
        let own = reach.and_then(|reach| Some((reach, reach.indexer.as_ref()?)));
        let Some(((reach, indexer), queries)) = own.zip(queries) else {
            return Ok(None);
        };
        let source = memory.compressed[reach.source].as_ref();
        let source = source.expect("the source compresses first");
        let picks = indexer.pick_on_gpu(
            kernels,
            queries,
            source.index_keys.on_gpu(),
            (start.0 as usize + tokens) / reach.ratio,
            start,
            candidates,
        )?;
        Ok(Some(picks))
    }

    /// The normalized low-rank queries of the tokens of `x`, from their `product` where it is made.
    fn low_rank_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: Tokens,
        product: Option<Buffer<f32>>,
    ) -> Result<TokenFloats, GpuError> {
        let gpu = kernels.gpu;
        let low_rank = product.map_or_else(|| self.weights.q_a.apply_on_gpu(gpu, x), Ok)?;
        let tokens = low_rank.len() / vectors.q_norm.len();
        let rounded = self.weights.q_b.takes_int8(gpu, tokens);
        let norm = Norm::as_host(&vectors.q_norm, self.norm_eps);
        (kernels.rows).normed_rows(&low_rank, &norm, rounded)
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
            let width = self.sizes.head_dim;
            let rows = groups.keys.len() / width;
            let span = (held.keys).span(groups.first, rows * fours::row_bytes(width));
            let mut to = held.keys.on_gpu_mut().slice_mut(span);
            kernels.write_fours(&groups.keys, &mut to, width)?;
            let indexer = reach.indexer.as_ref().expect("layers that compress index");
            let index_keys = indexer.keys_on_gpu(kernels, &groups.latents, groups.first, tables)?;
            (held.index_keys).put(kernels.gpu, groups.first, &index_keys)?;
        }
        Ok(())
    }

    /// The keys of the tokens of `x`, rotated by `rotations`, as a window holds them, with what
    /// attention reads of them and `ring`; what `ahead` gives, its work beside the keys' product, which
    /// is `product` where it is made.
    fn keys_on_gpu<T>(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        (x, product): (Tokens, Option<Buffer<f32>>),
        rotations: &Slice<f32>,
        ring: &Slice<f32>,
        ahead: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<(ChunkKeys, T), GpuError> {
        let (gpu, kv) = (kernels.gpu, &self.weights.kv);
        let tokens = x.len() / kv.cols();
        let beside = gpu.fork(|| {
            // SAFETY: `finish_keys` below writes the chunk's rows, which attention reads after it.
            let halves = unsafe { kernels.ring_halves(ring, self.slots(), tokens, self.heads()) }?;
            Ok((halves, ahead()?))
        })?;
        let mut floats = product.map_or_else(|| kv.apply_on_gpu(gpu, x), Ok)?;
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
        keys: &mut Slice<f32>,
        rotations: &Slice<f32>,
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

    /// The ring of keys the layer's tokens attend over.
    fn ring(&self) -> Ring {
        Ring::reaching(TokenCount::of(self.sizes.window))
    }

    /// The slots of [`Self::ring`].
    fn slots(&self) -> usize {
        self.ring().slots.0 as usize
    }

    /// The keys [`Attention::remember`] stores of the tokens `x` from `start` on, on the GPU of
    /// `kernels` with the layer's `vectors`; `rotations` are those of the tokens' positions.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    pub fn main_keys_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: &Slice<f32>,
        start: Position,
        rotations: &mut GpuTables,
    ) -> Result<Buffer<f32>, GpuError> {
        let tokens = x.len() / self.weights.kv.cols();
        let rotations = rotations.of(kernels.gpu, &self.rope, start, tokens)?;
        let mut keys = self.weights.kv.apply_on_gpu(kernels.gpu, x)?;
        self.finish_keys(kernels, vectors, &mut keys, &rotations, None)?;
        Ok(keys)
    }

    /// Stores the `keys` of the tokens from `start` on in the layer's window of `memory`, on the
    /// GPU of `kernels`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `keys` is not whole keys or `memory` is not for this layer's stages.
    pub fn store_on_gpu(
        &self,
        kernels: &Kernels,
        keys: &View<f32>,
        start: Position,
        memory: &mut Memory,
    ) -> Result<(), GpuError> {
        let ring = memory.windows[self.layer].on_gpu_mut();
        kernels.store_window(ring, keys, start, self.slots())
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
        let ((keys, ()), mut queries) = gpu.beside(
            || self.keys_on_gpu(kernels, vectors, (x, None), rotations, ring, || Ok(())),
            || {
                let low_rank = self.low_rank_on_gpu(kernels, vectors, x, None)?;
                self.weights.q_b.apply_on_gpu(gpu, low_rank.tokens())
            },
        )?;
        let rows = KeyRows {
            ring,
            slots: self.slots(),
            chunk: &keys.floats,
            halves: keys.halves.as_deref(),
            compressed: None,
            lists: &block.lists,
            counts: &block.counts,
            stride: block.stride,
        };
        let to = self.heads_to(gpu, tokens);
        let heads = kernels.attend_to(
            &mut queries,
            &rows,
            &vectors.sinks,
            rotations,
            shape,
            true,
            to,
        )?;
        self.project_out_on_gpu(kernels, &heads)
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
            let whole = HeadRows::Groups(vec![Written::Floats(heads_out)]);
            let out = self.project_out_on_gpu(kernels, &whole)?;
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
        let out = self.project_out_on_gpu(kernels, &HeadRows::Groups(parts))?;
        gpu.download(&out)
    }

    /// The groups' matrices on `gpu`, where one launch multiplies the groups of `tokens` tokens.
    fn groups_together(&self, gpu: &Gpu, tokens: usize) -> Option<Vec<&GpuMatrix>> {
        let matrices = self.weights.out_a.iter().map(|w| w.matrix_on(gpu));
        let matrices = matrices.collect::<Option<Vec<&GpuMatrix>>>()?;
        let together = gpu.multiplies_few(&matrices, tokens)
            || gpu.multiplies_grouped_floats(&matrices, tokens);
        together.then_some(matrices)
    }

    /// How the groups' products on `gpu` read the heads of `tokens` tokens: as int8 rows or as
    /// floats in one part where one launch multiplies all groups, else a part a group.
    fn heads_to(&self, gpu: &Gpu, tokens: usize) -> HeadsTo {
        let Some(matrices) = self.groups_together(gpu, tokens) else {
            let halves = (self.weights.out_a.iter()).all(|w| w.takes_halves(gpu, tokens));
            let count = self.sizes.out_groups;
            return HeadsTo::Groups { count, halves };
        };
        let floats = gpu.multiplies_grouped_floats(&matrices, tokens);
        if !floats && Roundings::taken_by(matrices) == Roundings::among([Rounding::Plain]) {
            let width = self.sizes.heads * self.sizes.head_dim / self.sizes.out_groups;
            HeadsTo::Int8 { width }
        } else {
            HeadsTo::Groups {
                count: 1,
                halves: false,
            }
        }
    }

    /// [`Attention::project_out`] on the GPU of `kernels`, of the heads' outputs as
    /// [`Attention::heads_to`] asks for them.
    fn project_out_on_gpu(
        &self,
        kernels: &Kernels,
        heads_out: &HeadRows,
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
        let row = int8_row_bytes(width);
        let rows = match heads_out {
            HeadRows::Groups(parts) => {
                parts.iter().map(|part| part.tokens().len()).sum::<usize>() / width
            }
            HeadRows::Int8 { rows, .. } => rows.len() / row,
        };
        let tokens = rows / out_groups;
        // SAFETY: each group's products or copies write its columns of `grouped`, and together all
        // of them.
        let mut grouped = unsafe { gpu.unwritten(tokens * out_groups * out_rank) }?;
        // A few tokens' groups multiply in one launch, each into its columns of `grouped`, with
        // the heads as they are or the int8 rows one rounding makes of them.
        if let Some(matrices) = self.groups_together(gpu, tokens) {
            let roundings = Roundings::taken_by(matrices.iter().copied());
            let out = &mut grouped.slice_mut(..);
            match heads_out {
                HeadRows::Int8 { rows, .. } => {
                    let rounded = roundings.each(|_| Ok::<&Slice<u8>, GpuError>(rows))?;
                    gpu.few_int8_products(&matrices, &rounded, row, tokens, out)?;
                }
                HeadRows::Groups(parts) => {
                    let [Written::Floats(heads)] = &parts[..] else {
                        panic!("a few tokens' heads in one part, in f32");
                    };
                    if gpu.multiplies_grouped_floats(&matrices, tokens) {
                        gpu.grouped_float_products(&matrices, heads, out)?;
                    } else {
                        let round = |rounding| gpu.rounded(rounding, heads, width);
                        let rounded = roundings.each(round)?;
                        gpu.few_int8_products(&matrices, &rounded, row, tokens, out)?;
                    }
                }
            }
        } else {
            let HeadRows::Groups(parts) = heads_out else {
                panic!("a part a group");
            };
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
