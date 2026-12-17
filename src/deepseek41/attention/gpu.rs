//! Attention for a chunk's tokens on a GPU: the matrices, the rope, the rounding, the compressor,
//! the indexer and the attending there.

#[cfg(test)]
mod tests;

use super::{Attention, Memory, Window};
use crate::deepseek41::compressor::{Compressor, GpuPending, GpuRecent, SavedPending};
use crate::deepseek41::config::{self, AttentionSizes, Config};
use crate::deepseek41::indexer::GpuLists;
use crate::deepseek41::kernels::{Columns, CompressedRows, Heads, Kernels, KeyRows, Turn};
use crate::deepseek41::rope::GpuTables;
use crate::gpu::{Buffer, Bytes, Gpu, GpuError, GpuMatrix, TokenFloats, Tokens, int8_row_bytes};
use crate::products::{self, Written};
use crate::rows::{Norm, RowKernels};
use crate::tokens::Position;
use crate::weights::Weights;
use cudarc::driver::{CudaSlice, CudaViewMut, DeviceRepr, ValidAsZeroBits};
use std::sync::Arc;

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

/// The keys of a chunk's tokens on a GPU, and where attention reads f16 the window's rows with the
/// chunk's after them.
struct ChunkKeys {
    floats: Buffer<f32>,
    halves: Option<Buffer<u16>>,
}

/// The windows of main keys a drafter's stages on a GPU read, a ring a stage: on the GPU once it
/// wrote them, in host memory before. A clone holds them in host memory.
#[derive(Debug)]
pub struct DraftRings(Rings);

/// The floats of each ring, shared by the windows taken from one another until one is written.
#[derive(Debug)]
enum Rings {
    Host(Arc<Vec<Vec<f32>>>),
    Gpu(Arc<Vec<Buffer<f32>>>),
}

impl Clone for DraftRings {
    /// # Panics
    ///
    /// When the GPU that holds the keys cannot give them.
    fn clone(&self) -> Self {
        Self(Rings::Host(match &self.0 {
            Rings::Host(rings) => Arc::clone(rings),
            Rings::Gpu(rings) => {
                let copy = |ring: &Buffer<f32>| ring.stream().clone_dtoh(&**ring);
                let rings: Result<_, _> = rings.iter().map(copy).collect();
                Arc::new(rings.expect("the GPU gives the windows"))
            }
        }))
    }
}

impl DraftRings {
    /// The windows of `stages` stages that hold no keys yet.
    #[must_use]
    pub fn new(stages: usize, sizes: &AttentionSizes) -> Self {
        let ring = vec![0.0; sizes.window * sizes.head_dim];
        Self(Rings::Host(Arc::new(vec![ring; stages])))
    }

    /// The same windows, sharing their memory until either is written.
    #[must_use]
    pub fn shared(&self) -> Self {
        Self(match &self.0 {
            Rings::Host(rings) => Rings::Host(Arc::clone(rings)),
            Rings::Gpu(rings) => Rings::Gpu(Arc::clone(rings)),
        })
    }

    /// Host memory a clone takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let floats: usize = match &self.0 {
            Rings::Host(rings) => rings.iter().map(Vec::len).sum(),
            Rings::Gpu(rings) => rings.iter().map(|ring| ring.len()).sum(),
        };
        floats * size_of::<f32>()
    }

    /// Whether the windows are on a GPU.
    #[cfg(test)]
    pub(crate) fn on_gpu(&self) -> bool {
        matches!(self.0, Rings::Gpu(_))
    }

    /// Each stage's ring on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take them.
    pub fn read(&self, gpu: &Gpu) -> Result<Arc<Vec<Buffer<f32>>>, GpuError> {
        let rings = match &self.0 {
            Rings::Gpu(rings) => return Ok(Arc::clone(rings)),
            Rings::Host(rings) => rings,
        };
        let copies = rings
            .iter()
            .map(|ring| gpu.lasting_upload(ring, ring.len()));
        Ok(Arc::new(copies.collect::<Result<_, _>>()?))
    }

    /// Each stage's ring on `gpu` to write, shared with no other windows.
    ///
    /// # Errors
    ///
    /// As [`DraftRings::read`].
    ///
    /// # Panics
    ///
    /// Never, as the rings it gives have one owner.
    pub fn write(&mut self, gpu: &Gpu) -> Result<&mut [Buffer<f32>], GpuError> {
        let own = match &self.0 {
            Rings::Gpu(rings) if Arc::strong_count(rings) == 1 => None,
            Rings::Gpu(rings) => {
                let copy = |ring: &Buffer<f32>| {
                    let mut copy = gpu.lasting_zeros(ring.len())?;
                    gpu.copy_into(&ring.slice(..), &mut copy.slice_mut(..))?;
                    Ok(copy)
                };
                let copies: Result<Vec<_>, GpuError> = rings.iter().map(copy).collect();
                Some(Arc::new(copies?))
            }
            Rings::Host(_) => Some(self.read(gpu)?),
        };
        if let Some(own) = own {
            self.0 = Rings::Gpu(own);
        }
        let Rings::Gpu(rings) = &mut self.0 else {
            unreachable!("rings put on the GPU above")
        };
        Ok(Arc::get_mut(rings).expect("rings of one owner"))
    }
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

/// What a compressing layer has written for a sequence on a GPU, a row per group, and the group it
/// is filling.
#[derive(Clone, Debug)]
struct Compressed {
    /// What attention reads.
    keys: Keys,
    /// What indexers read.
    index_keys: Rows<f32>,
    pending: GpuPending,
    /// The rows the last pass joined to the unfinished group, when it kept them.
    recent: Option<GpuRecent>,
}

impl Compressed {
    /// Empty rows in the forms the kernels of `kernels` read for heads of `heads`, and an empty
    /// group for `compressor`.
    fn new(kernels: &Kernels, heads: Heads, compressor: &Compressor) -> Result<Self, GpuError> {
        Ok(Self {
            keys: Keys::new(kernels, heads)?,
            index_keys: Rows::new(kernels.gpu)?,
            pending: compressor.pending_on(kernels.gpu)?,
            recent: None,
        })
    }
}

/// What a sequence's keys on a GPU held between two chunks, in memory that outlasts passes: the
/// layers' rings, one after the other, and each compressing layer's rows.
#[derive(Clone, Debug)]
pub(super) struct GpuMark {
    rings: Buffer<f32>,
    compressed: Vec<Option<MarkedRows>>,
}

/// A compressing layer's part of a mark: how many values its rows held, and its unfinished group.
#[derive(Clone, Debug)]
struct MarkedRows {
    keys: usize,
    index_keys: usize,
    pending: GpuPending,
}

/// A sequence's keys on a GPU, copied to host memory: each layer's ring, and what each compressing
/// layer has written.
#[derive(Clone, Debug, Default)]
pub(super) struct SavedKeys {
    rings: Vec<Vec<f32>>,
    compressed: Vec<Option<SavedCompressed>>,
}

/// A compressing layer's rows, copied to host memory.
#[derive(Clone, Debug)]
struct SavedCompressed {
    keys: SavedRows,
    index_keys: Vec<f32>,
    pending: SavedPending,
}

/// Keys attention reads, copied to host memory in their form.
#[derive(Clone, Debug)]
enum SavedRows {
    Floats(Vec<f32>),
    Halves(Vec<u16>),
}

/// A mark of keys on a GPU, copied to host memory.
#[derive(Clone, Debug)]
pub(super) struct SavedGpuMark {
    rings: Vec<f32>,
    compressed: Vec<Option<(usize, usize, SavedPending)>>,
}

impl SavedKeys {
    /// Host memory they take.
    pub(super) fn bytes(&self) -> usize {
        let rings: usize = self.rings.iter().map(Vec::len).sum();
        let layer = |layer: &SavedCompressed| {
            let keys = match &layer.keys {
                SavedRows::Floats(keys) => keys.len() * size_of::<f32>(),
                SavedRows::Halves(keys) => keys.len() * size_of::<u16>(),
            };
            keys + layer.index_keys.len() * size_of::<f32>() + layer.pending.bytes()
        };
        let compressed: usize = self.compressed.iter().flatten().map(layer).sum();
        rings * size_of::<f32>() + compressed
    }
}

impl SavedGpuMark {
    /// Host memory it takes.
    pub(super) fn bytes(&self) -> usize {
        let pending = self.compressed.iter().flatten().map(|(_, _, p)| p.bytes());
        self.rings.len() * size_of::<f32>() + pending.sum::<usize>()
    }
}

/// Values a row buffer grows by at the least.
const LEAST_GROWTH: usize = 1 << 12;

/// The values a row buffer grows to when it must hold `len`: a quarter more, so a sequence's keys
/// stay within a bound of their length however its passes fall.
pub(super) fn room_for(len: usize) -> usize {
    len + (len / 4).max(LEAST_GROWTH)
}

/// The values each compressing layer of `config` keeps on a GPU for a sequence of `tokens`: its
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

/// The most bytes a row buffer of `len` values takes, each counted as an f32, the wider form of
/// keys: its room, and while it grows, the values it grows from.
pub(super) fn row_bytes(len: usize) -> usize {
    (len + room_for(len)) * size_of::<f32>()
}

/// The most GPU memory a sequence's compressed keys take until it holds `tokens`: each row
/// buffer's [`row_bytes`], its values counted as f32, the wider form keys take.
#[must_use]
pub fn key_bytes(config: &Config, tokens: usize) -> Bytes {
    Bytes(compressed_floats(config, tokens).map(row_bytes).sum())
}

/// Rows on a GPU that a sequence adds to, with room for more.
#[derive(Clone, Debug)]
struct Rows<T: DeviceRepr> {
    rows: Buffer<T>,
    /// How many values of `rows` hold rows.
    len: usize,
}

impl<T: DeviceRepr + ValidAsZeroBits> Rows<T> {
    fn new(gpu: &Gpu) -> Result<Self, GpuError> {
        Ok(Self {
            rows: gpu.lasting_zeros(1)?,
            len: 0,
        })
    }

    /// The next `count` values after the rows, to be written, growing them on `gpu` when they are
    /// full.
    fn extend(&mut self, gpu: &Gpu, count: usize) -> Result<CudaViewMut<'_, T>, GpuError> {
        let len = self.len + count;
        if len > self.rows.len() {
            let mut grown = gpu.lasting_zeros(room_for(len))?;
            gpu.copy_into(
                &self.rows.slice(..self.len),
                &mut grown.slice_mut(..self.len),
            )?;
            self.rows = grown;
        }
        let end = self.len;
        self.len = len;
        Ok(self.rows.slice_mut(end..len))
    }

    /// How many values the rows hold, their room and the bytes of a value.
    #[cfg(test)]
    fn held(&self) -> (usize, usize, usize) {
        (self.len, self.rows.len(), size_of::<T>())
    }

    /// A copy of the values the rows hold, in host memory.
    fn save(&self, gpu: &Gpu) -> Result<Vec<T>, GpuError> {
        gpu.download_first(&self.rows, self.len)
    }

    /// Rows on `gpu` that hold `values`, with room for more as rows grown to them have.
    fn restore(gpu: &Gpu, values: &[T]) -> Result<Self, GpuError> {
        Ok(Self {
            rows: gpu.lasting_upload(values, room_for(values.len()))?,
            len: values.len(),
        })
    }
}

impl Rows<f32> {
    /// Adds `new` after the rows, growing them on `gpu` when they are full.
    fn append(&mut self, gpu: &Gpu, new: &CudaSlice<f32>) -> Result<(), GpuError> {
        gpu.copy_into(&new.slice(..), &mut self.extend(gpu, new.len())?)
    }
}

/// The keys attention reads of a compressing layer, in the one form its kernels read: f16 for the
/// tensor cores, converted once as they are added, or f32.
#[derive(Clone, Debug)]
enum Keys {
    Floats(Rows<f32>),
    Halves(Rows<u16>),
}

impl Keys {
    /// Keys in the form the kernels of `kernels` read for heads of `heads`.
    fn new(kernels: &Kernels, heads: Heads) -> Result<Self, GpuError> {
        let gpu = kernels.gpu;
        Ok(if kernels.in_tiles(heads) {
            Self::Halves(Rows::new(gpu)?)
        } else {
            Self::Floats(Rows::new(gpu)?)
        })
    }

    /// Adds `new` after the keys, growing them on the GPU of `kernels` when they are full.
    fn append(&mut self, kernels: &Kernels, new: &CudaSlice<f32>) -> Result<(), GpuError> {
        match self {
            Self::Floats(rows) => rows.append(kernels.gpu, new),
            Self::Halves(rows) => {
                let mut halves = rows.extend(kernels.gpu, new.len())?;
                kernels.halves(&new.slice(..), &mut halves)
            }
        }
    }

    /// How many values the keys hold.
    fn len(&self) -> usize {
        match self {
            Self::Floats(rows) => rows.len,
            Self::Halves(rows) => rows.len,
        }
    }

    /// Keeps the first `len` values the keys hold.
    fn truncate(&mut self, len: usize) {
        match self {
            Self::Floats(rows) => rows.len = len,
            Self::Halves(rows) => rows.len = len,
        }
    }

    /// The keys as the kernels read them.
    fn rows(&self) -> CompressedRows<'_> {
        match self {
            Self::Floats(rows) => CompressedRows::Floats(&rows.rows),
            Self::Halves(rows) => CompressedRows::Halves(&rows.rows),
        }
    }

    /// How many values the keys hold, their room and the bytes of a value.
    #[cfg(test)]
    fn held(&self) -> (usize, usize, usize) {
        match self {
            Self::Floats(rows) => rows.held(),
            Self::Halves(rows) => rows.held(),
        }
    }
}

impl GpuKeys {
    /// Each compressing layer's rows, keys then index keys: the values they hold, their room and
    /// the bytes of a value.
    #[cfg(test)]
    pub(super) fn held(&self) -> Vec<(usize, usize, usize)> {
        let rows = self.compressed.iter().flatten();
        rows.flat_map(|c| [c.keys.held(), c.index_keys.held()])
            .collect()
    }

    /// The keys of `windows` on `gpu`, and room for each layer's compressed rows.
    fn new(gpu: &Gpu, windows: &[Window]) -> Result<Self, GpuError> {
        let rings = windows.iter().map(|w| gpu.upload(&w.keys));
        Ok(Self {
            rings: rings.collect::<Result<_, _>>()?,
            compressed: vec![None; windows.len()],
        })
    }

    /// The keys a draft reads at `layer` after `last`, from the GPU of `kernels`: the window's up to
    /// `last`, oldest first, then the rows of layer `source`'s compressed keys at `picks`.
    pub(super) fn context(
        &self,
        kernels: &RowKernels,
        layer: usize,
        source: Option<usize>,
        last: Position,
        picks: &[usize],
        head_dim: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let gpu = kernels.gpu;
        let ring = gpu.download(&self.rings[layer])?;
        let (slots, last) = (ring.len() / head_dim, last.0 as usize);
        let window = ((last + 1).saturating_sub(slots)..=last).map(|p| p % slots * head_dim);
        let mut context: Vec<f32> = window
            .flat_map(|at| ring[at..at + head_dim].to_vec())
            .collect();
        let Some(compressed) = source.and_then(|source| self.compressed[source].as_ref()) else {
            return Ok(context);
        };
        let held = compressed.keys.len() / head_dim;
        assert!(picks.iter().all(|&pick| pick < held), "picks of keys held");
        let picks: Vec<u32> = (picks.iter())
            .map(|&pick| u32::try_from(pick).expect("keys fit in u32"))
            .collect();
        let picks = gpu.upload(&picks)?;
        let picks = picks.slice(..);
        match &compressed.keys {
            Keys::Floats(rows) => {
                let picked = kernels.gather_rows(&rows.rows, &picks, head_dim)?;
                context.extend(gpu.download(&picked)?);
            }
            Keys::Halves(rows) => {
                let picked = gpu.download(&*kernels.gather_rows(&rows.rows, &picks, head_dim)?)?;
                context
                    .extend((picked.into_iter()).map(|bits| half::f16::from_bits(bits).to_f32()));
            }
        }
        Ok(context)
    }

    /// What the keys hold, in memory of `gpu` that outlasts passes, to take them back to.
    pub(super) fn mark(&self, gpu: &Gpu) -> Result<GpuMark, GpuError> {
        let mut rings = gpu.lasting_zeros(self.rings.iter().map(|ring| ring.len()).sum())?;
        let mut start = 0;
        for ring in &self.rings {
            let end = start + ring.len();
            gpu.copy_into(&ring.slice(..), &mut rings.slice_mut(start..end))?;
            start = end;
        }
        let compressed = self.compressed.iter().map(|layer| {
            let Some(layer) = layer else {
                return Ok(None);
            };
            Ok(Some(MarkedRows {
                keys: layer.keys.len(),
                index_keys: layer.index_keys.len,
                pending: layer.pending.copy(gpu)?,
            }))
        });
        Ok(GpuMark {
            rings,
            compressed: compressed.collect::<Result<_, GpuError>>()?,
        })
    }

    /// Takes the keys back from `next` to `to`, both after `mark`: the window's slots of the
    /// positions from `to` on as the mark holds them, and each compressing layer, its groups of
    /// `ratios[layer]` keys `head_dim` wide, to the groups before `to` and the unfinished group
    /// from the rows its last pass kept. Gives whether every layer kept them, the keys left as
    /// they are when one did not.
    pub(super) fn cut(
        &mut self,
        gpu: &Gpu,
        mark: &GpuMark,
        (to, next): (Position, Position),
        ratios: &[Option<usize>],
        head_dim: usize,
    ) -> Result<bool, GpuError> {
        let layers = || self.compressed.iter().zip(ratios);
        let kept = layers().all(|(layer, ratio)| match (layer, ratio) {
            (Some(layer), Some(ratio)) => {
                (layer.pending).can_take_back(layer.recent.as_ref(), to, *ratio)
            }
            _ => true,
        });
        if !kept {
            return Ok(false);
        }
        let (count, mut start) = ((next.0 - to.0) as usize, 0);
        for ring in &mut self.rings {
            let slots = ring.len() / head_dim;
            assert!(count <= slots, "a cut within the window");
            // The slots of the cut positions, a run to the ring's end and one from its start.
            let first = to.0 as usize % slots;
            let runs = [
                (first, count.min(slots - first)),
                (0, count.saturating_sub(slots - first)),
            ];
            for (slot, slots) in runs.into_iter().filter(|run| run.1 > 0) {
                let values = (slot * head_dim)..((slot + slots) * head_dim);
                let marked = (start + values.start)..(start + values.end);
                gpu.copy_into(&mark.rings.slice(marked), &mut ring.slice_mut(values))?;
            }
            start += ring.len();
        }
        for (layer, ratio) in self.compressed.iter_mut().zip(ratios) {
            if let (Some(layer), Some(ratio)) = (layer, ratio) {
                let (groups, rows) = (to.0 as usize / ratio, layer.keys.len() / head_dim);
                let index_width = layer.index_keys.len.checked_div(rows).unwrap_or(0);
                layer.keys.truncate(groups * head_dim);
                layer.index_keys.len = groups * index_width;
                let taken = (layer.pending).take_back(gpu, layer.recent.as_ref(), to, *ratio)?;
                assert!(taken, "the rows checked above");
            }
        }
        Ok(true)
    }

    /// Copies the first layer's keys that `saved` lacks to it, and gives whether it lacked one.
    pub(super) fn save_layer(&self, gpu: &Gpu, saved: &mut SavedKeys) -> Result<bool, GpuError> {
        let layer = saved.rings.len();
        let (Some(ring), Some(compressed)) = (self.rings.get(layer), self.compressed.get(layer))
        else {
            return Ok(false);
        };
        let rows = |layer: &Compressed| {
            Ok::<_, GpuError>(SavedCompressed {
                keys: match &layer.keys {
                    Keys::Floats(rows) => SavedRows::Floats(rows.save(gpu)?),
                    Keys::Halves(rows) => SavedRows::Halves(rows.save(gpu)?),
                },
                index_keys: layer.index_keys.save(gpu)?,
                pending: layer.pending.save(gpu)?,
            })
        };
        let compressed = compressed.as_ref().map(rows).transpose()?;
        saved.rings.push(gpu.download(ring)?);
        saved.compressed.push(compressed);
        Ok(true)
    }

    /// The keys `saved` holds, on `gpu`.
    pub(super) fn restore(gpu: &Gpu, saved: &SavedKeys) -> Result<Self, GpuError> {
        let layer = |layer: &SavedCompressed| {
            Ok(Compressed {
                keys: match &layer.keys {
                    SavedRows::Floats(keys) => Keys::Floats(Rows::restore(gpu, keys)?),
                    SavedRows::Halves(keys) => Keys::Halves(Rows::restore(gpu, keys)?),
                },
                index_keys: Rows::restore(gpu, &layer.index_keys)?,
                pending: GpuPending::restore(gpu, &layer.pending)?,
                recent: None,
            })
        };
        let ring = |ring: &Vec<f32>| gpu.lasting_upload(ring, ring.len());
        Ok(Self {
            rings: saved.rings.iter().map(ring).collect::<Result<_, _>>()?,
            compressed: (saved.compressed.iter())
                .map(|held| held.as_ref().map(layer).transpose())
                .collect::<Result<_, GpuError>>()?,
        })
    }

    /// Takes the keys back to `mark`, which they have grown from.
    pub(super) fn rewind(&mut self, gpu: &Gpu, mark: &GpuMark) -> Result<(), GpuError> {
        let mut start = 0;
        for ring in &mut self.rings {
            let end = start + ring.len();
            gpu.copy_into(&mark.rings.slice(start..end), &mut ring.slice_mut(..))?;
            start = end;
        }
        for (layer, marked) in self.compressed.iter_mut().zip(&mark.compressed) {
            match (layer.as_mut(), marked) {
                (Some(layer), Some(marked)) => {
                    layer.keys.truncate(marked.keys);
                    layer.index_keys.len = marked.index_keys;
                    layer.pending.copy_from(gpu, &marked.pending)?;
                }
                _ => *layer = None,
            }
        }
        Ok(())
    }
}

impl GpuMark {
    /// A copy of the mark in host memory.
    pub(super) fn save(&self, gpu: &Gpu) -> Result<SavedGpuMark, GpuError> {
        let layer =
            |layer: &MarkedRows| Ok((layer.keys, layer.index_keys, layer.pending.save(gpu)?));
        Ok(SavedGpuMark {
            rings: gpu.download(&self.rings)?,
            compressed: (self.compressed.iter())
                .map(|held| held.as_ref().map(layer).transpose())
                .collect::<Result<_, GpuError>>()?,
        })
    }

    /// The mark `saved` holds, on `gpu`.
    pub(super) fn restore(gpu: &Gpu, saved: &SavedGpuMark) -> Result<Self, GpuError> {
        let layer = |(keys, index_keys, pending): &(usize, usize, SavedPending)| {
            Ok(MarkedRows {
                keys: *keys,
                index_keys: *index_keys,
                pending: GpuPending::restore(gpu, pending)?,
            })
        };
        Ok(Self {
            rings: gpu.lasting_upload(&saved.rings, saved.rings.len())?,
            compressed: (saved.compressed.iter())
                .map(|held| held.as_ref().map(layer).transpose())
                .collect::<Result<_, GpuError>>()?,
        })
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
        let keep = memory.keep;
        if memory.gpu.is_none() {
            memory.gpu = Some(GpuKeys::new(gpu, &memory.windows)?);
        }
        let on_gpu = memory.gpu.as_mut().expect("keys on the GPU");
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
            let ring = &on_gpu.rings[self.layer];
            let (keys, lists) = self.keys_on_gpu(kernels, vectors, x, rotations, ring, ahead)?;
            self.compress_on_gpu(kernels, x, (start, tables), keep, on_gpu)?;
            Ok((keys, lists))
        })?;
        let low_rank = low_rank.join()?;
        let queries = gpu.fork(|| self.queries_on_gpu(kernels, &low_rank, rotations))?;
        let (keys, lists_ahead) = keys.join()?;
        let (low, candidates) = (low_rank.floats(), handoff.candidates.as_ref());
        let picked = self.pick_on_gpu(kernels, low, x, (rotations, start), on_gpu, candidates)?;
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

        let compressed = reach.and_then(|r| on_gpu.compressed[r.source].as_ref());
        let rows = KeyRows {
            ring: &on_gpu.rings[self.layer],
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
        let ring = &mut on_gpu.rings[self.layer];
        let stored = gpu.fork(|| kernels.store_window(ring, &keys.floats, start, window))?;
        let out = self.project_out_on_gpu(kernels, &parts)?;
        stored.join()?;
        Ok(out)
    }

    /// What the layer's indexer, where it has one, picks of `on_gpu` for the tokens of `x`, their
    /// `low_rank` queries rotated from a position on, out of `candidates`; and the candidates it
    /// keeps, as [`Indexer::pick_on_gpu`] gives both.
    fn pick_on_gpu(
        &self,
        kernels: &Kernels,
        low_rank: &CudaSlice<f32>,
        x: Tokens,
        (rotations, start): (&CudaSlice<f32>, Position),
        on_gpu: &GpuKeys,
        candidates: Option<&GpuLists>,
    ) -> Result<Option<(GpuLists, Option<GpuLists>)>, GpuError> {
        let reach = self.reach.as_ref();
        let Some((reach, indexer)) = reach.and_then(|r| Some((r, r.indexer.as_ref()?))) else {
            return Ok(None);
        };
        let source = on_gpu.compressed[reach.source].as_ref();
        let source = source.expect("the source compresses first");
        let picks = indexer.pick_on_gpu(
            kernels,
            low_rank,
            x.floats().expect("the tokens in f32"),
            rotations,
            &source.index_keys.rows,
            source.keys.len() / self.sizes.head_dim,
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

    /// Adds the groups the tokens of `x` from `start` complete to the layer's keys in `on_gpu`,
    /// where the layer compresses; `tables` and `keep` as [`Compressor::compress_on_gpu`] takes
    /// them.
    fn compress_on_gpu(
        &self,
        kernels: &Kernels,
        x: Tokens,
        (start, tables): (Position, &mut GpuTables),
        keep: bool,
        on_gpu: &mut GpuKeys,
    ) -> Result<(), GpuError> {
        let Some(reach) = &self.reach else {
            return Ok(());
        };
        let Some(compressor) = &reach.compressor else {
            return Ok(());
        };
        let cache = match &mut on_gpu.compressed[self.layer] {
            Some(cache) => cache,
            empty => empty.insert(Compressed::new(kernels, self.heads(), compressor)?),
        };
        let pending = &mut cache.pending;
        let (groups, recent) =
            compressor.compress_on_gpu(kernels, x, start, pending, tables, keep)?;
        cache.recent = recent;
        if let Some(groups) = groups {
            cache.keys.append(kernels, &groups.keys)?;
            let indexer = reach.indexer.as_ref().expect("layers that compress index");
            let index_keys = indexer.keys_on_gpu(kernels, &groups.latents, groups.first, tables)?;
            cache.index_keys.append(kernels.gpu, &index_keys)?;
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
    fn heads(&self) -> Heads {
        Heads {
            count: self.sizes.heads,
            dim: self.sizes.head_dim,
            rope: self.sizes.rope_dim,
            scale: self.scale,
        }
    }

    /// [`Attention::remember`] on the GPU of `kernels`, the layer's `vectors` and its ring of
    /// `rings` there; `rotations` are those of the tokens' positions.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `rings` are not for this layer's stages.
    pub fn remember_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: &CudaSlice<f32>,
        start: Position,
        rotations: &mut GpuTables,
        rings: &mut [Buffer<f32>],
    ) -> Result<(), GpuError> {
        let tokens = x.len() / self.weights.kv.cols();
        let rotations = rotations.of(kernels.gpu, &self.rope, start, tokens)?;
        let mut keys = self.weights.kv.apply_on_gpu(kernels.gpu, x)?;
        self.finish_keys(kernels, vectors, &mut keys, &rotations, None)?;
        kernels.store_window(&mut rings[self.layer], &keys, start, self.sizes.window)
    }

    /// [`Attention::draft`] of the tokens `x` of `block` on the GPU of `kernels`, the layer's
    /// `vectors` and its ring of `rings` there; gives their outputs there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not the block's tokens or `rings` are not for this layer's stages.
    pub fn draft_on_gpu(
        &self,
        kernels: &Kernels,
        vectors: &Vectors,
        x: Tokens,
        block: &mut DraftBlock,
        rings: &[Buffer<f32>],
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let shape = self.heads();
        let tokens = x.len() / self.weights.q_a.cols();
        let rotations = &*(block.rotations).of(gpu, &self.rope, block.start, tokens)?;
        let ring = &rings[self.layer];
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
