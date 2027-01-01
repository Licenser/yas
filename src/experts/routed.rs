//! A layer's routed experts in memory, the last of the places they lie in.

use crate::experts::activation::Activation;
use crate::experts::matrices::Matrices;
use crate::experts::placement::into_first;
use crate::experts::{Copies, DECODED, Expert, ExpertId, PickedIn, Picks};
use crate::gpu::{Arriving, Bytes, CopyMemory, Gpu, GpuError, GpuMatrix, Marker, SPAN_ALIGN};
use crate::matrix::{Matrix, Space};
use crate::quant::WeightType;
use crate::weights::Weights;
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// The home of an expert that memory does not hold.
const NOWHERE: usize = usize::MAX;

/// An expert's place in memory, by its index among those of every layer's experts, which any other
/// expert that it holds may take over.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Home(pub(super) usize);

/// A layer's routed experts: the memory that holds them, and how often each was picked.
#[derive(Debug)]
pub struct Routed<'a> {
    /// Each expert's matrices in the model's file.
    file: Vec<Matrices<Matrix<'a>>>,
    /// The types and columns that their inner matrices have there, each once.
    inner: Vec<(WeightType, usize)>,
    /// What each expert's activations are clamped to, when positive.
    activations: Vec<Activation>,
    /// The places in memory of every layer's experts, once they are read.
    spaces: OnceLock<Arc<[Space]>>,
    /// Which of `spaces` holds each expert, or [`NOWHERE`].
    homes: Vec<AtomicUsize>,
    /// The experts that copies ahead of the layer read in memory, and the ends of those copies.
    read: Mutex<Vec<(ExpertId, Arc<Marker>)>>,
    /// Each expert's picks since they were last taken, in steps and in longer passes.
    picked: [Vec<AtomicU32>; 2],
    /// Each expert's picks taken so far, in steps and in longer passes.
    taken: [Vec<AtomicU64>; 2],
}

/// Picks counted of each expert, in steps and then in longer passes: those since they were last taken, and those taken.
#[derive(Clone, Debug)]
pub(super) struct Counts {
    picked: Vec<u32>,
    taken: Vec<u64>,
}

impl<'a> Routed<'a> {
    /// `experts`, none of them in memory yet.
    ///
    /// # Panics
    ///
    /// When one of them is not in the model's file.
    pub(super) fn new(experts: &[Expert<'a>]) -> Self {
        let matrices = |expert: &Expert<'a>| {
            (expert.matrices.each_ref())
                .map(|weights| weights.mapped().expect("an expert in the model's file"))
        };
        let file: Vec<_> = experts.iter().map(matrices).collect();
        let mut inner: Vec<(WeightType, usize)> = (file.iter().flat_map(Matrices::inner))
            .filter_map(|matrix| Some((WeightType::of(matrix.kind())?, matrix.cols())))
            .collect();
        inner.sort_unstable_by_key(|&(kind, cols)| (kind as usize, cols));
        inner.dedup();
        Self {
            file,
            inner,
            activations: experts.iter().map(|expert| expert.activation).collect(),
            spaces: OnceLock::new(),
            homes: experts.iter().map(|_| AtomicUsize::new(NOWHERE)).collect(),
            read: Mutex::default(),
            picked: [(); 2].map(|()| experts.iter().map(|_| AtomicU32::new(0)).collect()),
            taken: [(); 2].map(|()| experts.iter().map(|_| AtomicU64::new(0)).collect()),
        }
    }

    /// How many experts it has.
    pub(crate) fn count(&self) -> usize {
        self.file.len()
    }

    /// The width of the rows its experts run.
    pub(super) fn width(&self) -> usize {
        self.file[0].down.rows()
    }

    /// How many activations a token has in one of its experts.
    pub(super) fn hidden(&self) -> usize {
        self.file[0].down.cols()
    }

    /// Expert `id`'s matrices in the model's file.
    pub(crate) fn file(&self, id: ExpertId) -> &Matrices<Matrix<'a>> {
        &self.file[id.0]
    }

    /// The types and columns of the experts' inner matrices, each once.
    pub(super) fn inner(&self) -> &[(WeightType, usize)] {
        &self.inner
    }

    /// The bytes of each of expert `id`'s matrices.
    pub(super) fn sizes(&self, id: ExpertId) -> Matrices<Bytes> {
        (self.file[id.0].each_ref()).map(Matrix::size)
    }

    /// The bytes expert `id` takes at most of a memory that [`copy_layers`] fills, whose matrices
    /// may lie in runs of their own.
    pub(super) fn apart(&self, id: ExpertId) -> Bytes {
        let sizes = self.sizes(id).each();
        Bytes(sizes.map(|size| size.0.next_multiple_of(SPAN_ALIGN)).sum())
    }

    /// What expert `id`'s activations are clamped to, when positive.
    pub(super) fn activation(&self, id: ExpertId) -> Activation {
        self.activations[id.0]
    }

    /// Has the experts lie in `spaces`, which hold those of every layer.
    ///
    /// # Panics
    ///
    /// When they lie in others already.
    pub(super) fn lie_in(&self, spaces: Arc<[Space]>) {
        let set = self.spaces.set(spaces);
        assert!(set.is_ok(), "experts read into memory once");
    }

    /// The bytes of each place in memory, of every layer's experts.
    pub(super) fn rooms(&self) -> impl Iterator<Item = Bytes> {
        let spaces = self.spaces.get().into_iter();
        spaces.flat_map(|spaces| spaces.iter().map(Space::size))
    }

    /// Expert `id`'s place in memory, when memory holds it.
    pub(super) fn space(&self, id: ExpertId) -> Option<&Space> {
        (self.spaces.get()?).get(self.homes[id.0].load(Ordering::Acquire))
    }

    /// Expert `id`'s matrices in memory, when it holds them.
    pub(super) fn in_memory(&self, id: ExpertId) -> Option<Matrices<Matrix<'_>>> {
        let file = &self.file[id.0];
        Some(file.with(self.space(id)?.matrices(file.iter())))
    }

    /// The expert of the GPU's `matrices`, the down one last: a copy of expert `id`.
    ///
    /// # Panics
    ///
    /// When there are fewer than the expert has.
    pub(super) fn copy<'g>(
        &self,
        gpu: &'g Gpu,
        id: ExpertId,
        matrices: impl IntoIterator<Item = GpuMatrix>,
    ) -> Expert<'g> {
        let matrices = self.file[id.0].with(matrices);
        let matrices = matrices.map(|matrix| Weights::Gpu(gpu, matrix));
        Expert::new(matrices, self.activations[id.0])
    }

    /// Copies on `gpu` of the experts `ids`, those that memory holds, queued on the GPU's copies into the first of
    /// `memories` until one has no room there, and the others into the second.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or queue them.
    pub(super) fn copy_into<'g>(
        &self,
        gpu: &'g Gpu,
        mut ids: Vec<ExpertId>,
        [first, second]: &mut [CopyMemory; 2],
    ) -> Result<Copies<'g>, GpuError> {
        let sizes = ids.iter().map(|&id| self.apart(id));
        let rest = ids.split_off(into_first(sizes, first.size()));
        let mut copies = copy_layers(gpu, &[(self, ids)], first)?.remove(0);
        copies.join(copy_layers(gpu, &[(self, rest)], second)?.remove(0));
        Ok(copies)
    }

    /// A copy of expert `id` on `gpu` in GPU memory of its own, queued on the GPU's copies.
    ///
    /// # Safety
    ///
    /// The expert's place in memory stays as it is until the GPU has done the copies.
    ///
    /// # Panics
    ///
    /// When memory does not hold the expert.
    pub(super) unsafe fn copied<'g>(
        &self,
        gpu: &'g Gpu,
        id: ExpertId,
    ) -> Result<Expert<'g>, GpuError> {
        debug_assert!(gpu.tracks(), "an untracked pass copies only into slots");
        let matrices = self.in_memory(id).expect("an expert in memory");
        // SAFETY: the caller keeps the memory until the GPU has done the copies.
        let matrices = matrices.map(|matrix| unsafe { gpu.copy_matrix(&matrix) });
        Ok(self.copy(gpu, id, matrices.all()?.each()))
    }

    /// Where in `home` expert `id`'s matrices lie once they are there.
    ///
    /// # Panics
    ///
    /// When `home` is no place or holds fewer bytes than the expert takes.
    fn matrices_in(&self, home: &Home, id: ExpertId) -> Matrices<Matrix<'_>> {
        let file = &self.file[id.0];
        file.with(self.at(home).matrices(file.iter()))
    }

    /// The memory of `home`.
    ///
    /// # Panics
    ///
    /// When `home` is no place.
    pub(super) fn at(&self, home: &Home) -> &Space {
        let space = self.spaces.get().and_then(|spaces| spaces.get(home.0));
        space.expect("a place in memory")
    }

    /// Has expert `id` lie in `home`, where its bytes lie, and gives the place it lay in before.
    pub(super) fn rehome(&self, id: ExpertId, Home(home): Home) -> Home {
        self.wait_for_reads(id);
        Home(self.homes[id.0].swap(home, Ordering::AcqRel))
    }

    /// Notes that a copy of expert `id` reads its place in memory until `end`.
    pub(super) fn read_until(&self, id: ExpertId, end: Arc<Marker>) {
        let mut read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        read.retain(|(_, end)| !end.reached().unwrap_or(true));
        read.push((id, end));
    }

    /// Waits until no copy noted reads the place of expert `id` in memory.
    fn wait_for_reads(&self, id: ExpertId) {
        let read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        for (_, end) in read.iter().filter(|(of, _)| *of == id) {
            // A copy that failed reads no more either.
            end.wait().ok();
        }
    }

    /// Gives up expert `id`'s place in memory, which holds the expert no longer, once no copy noted reads it.
    pub(super) fn leave(&self, id: ExpertId) -> Home {
        self.wait_for_reads(id);
        Home(self.homes[id.0].swap(NOWHERE, Ordering::AcqRel))
    }

    /// Queues `copy`, expert `id` on `gpu`, over what lies in `home`, for [`Routed::settle`] once the
    /// copy is done.
    ///
    /// # Safety
    ///
    /// Nothing reads what lies in `home` any more, and `copy` stays as it is until the GPU is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the copies.
    ///
    /// # Panics
    ///
    /// When `home` is no place or holds fewer bytes than the expert takes, or `copy` is not on `gpu`.
    pub(super) unsafe fn copy_home(
        &self,
        gpu: &Gpu,
        copy: &Expert,
        id: ExpertId,
        home: &Home,
    ) -> Result<(), GpuError> {
        let places = self.matrices_in(home, id);
        let matrices = copy.matrices_on(gpu).expect("a copy on the GPU");
        for (matrix, place) in matrices.each().zip(places.each()) {
            // SAFETY: the place is no expert's until it is settled, and the caller keeps the rest.
            unsafe { gpu.copy_back(matrix, place.bytes()) }?;
        }
        Ok(())
    }

    /// Makes `home`, which holds expert `id`'s matrices by now, its place in memory.
    pub(super) fn settle(&self, id: ExpertId, Home(home): Home) {
        self.homes[id.0].store(home, Ordering::Release);
    }

    /// Counts `picks` more picks of expert `id` in `pass`.
    pub(super) fn count_picks(&self, id: ExpertId, picks: Picks, pass: PickedIn) {
        self.picked[pass as usize][id.0].fetch_add(picks.0, Ordering::Relaxed);
    }

    /// How often each expert was picked since the last call, a pick in a step as [`DECODED`].
    pub(super) fn take_picks(&self) -> Vec<Picks> {
        let take = |(picked, taken): (&AtomicU32, &AtomicU64)| {
            let picks = picked.swap(0, Ordering::Relaxed);
            taken.fetch_add(u64::from(picks), Ordering::Relaxed);
            picks
        };
        let [steps, passes] = [PickedIn::Steps, PickedIn::Passes].map(|pass| {
            let (picked, taken) = (&self.picked[pass as usize], &self.taken[pass as usize]);
            picked.iter().zip(taken).map(take).collect::<Vec<u32>>()
        });
        let weighed = |(steps, passes): (u32, u32)| {
            Picks(steps.saturating_mul(DECODED.0).saturating_add(passes))
        };
        steps.into_iter().zip(passes).map(weighed).collect()
    }

    /// What is counted of each expert's picks, for [`Routed::count_as`].
    pub(super) fn counts(&self) -> Counts {
        let picked = self.picked.iter().flatten();
        let taken = self.taken.iter().flatten();
        Counts {
            picked: picked.map(|picks| picks.load(Ordering::Relaxed)).collect(),
            taken: taken.map(|picks| picks.load(Ordering::Relaxed)).collect(),
        }
    }

    /// Counts as many picks of each expert as `counts` holds, and no others.
    pub(super) fn count_as(&self, counts: &Counts) {
        for (picked, &count) in self.picked.iter().flatten().zip(&counts.picked) {
            picked.store(count, Ordering::Relaxed);
        }
        for (taken, &count) in self.taken.iter().flatten().zip(&counts.taken) {
            taken.store(count, Ordering::Relaxed);
        }
    }

    /// Forgets every pick counted so far.
    pub(super) fn forget_picks(&self) {
        for picked in self.picked.iter().flatten() {
            picked.store(0, Ordering::Relaxed);
        }
        for taken in self.taken.iter().flatten() {
            taken.store(0, Ordering::Relaxed);
        }
    }

    /// Each expert's picks in `pass` since the layer was loaded.
    fn picks_in(&self, pass: PickedIn) -> impl Iterator<Item = u64> {
        let (picked, taken) = (&self.picked[pass as usize], &self.taken[pass as usize]);
        let picks = |(picked, taken): (&AtomicU32, &AtomicU64)| {
            taken.load(Ordering::Relaxed) + u64::from(picked.load(Ordering::Relaxed))
        };
        picked.iter().zip(taken).map(picks)
    }

    /// Each expert's share of the layer's picks since the layer was loaded, a pick in a step as
    /// [`DECODED`]; none in a layer without picks.
    pub(super) fn picked(&self) -> Vec<f64> {
        let steps = self.picks_in(PickedIn::Steps);
        let weighed = steps.zip(self.picks_in(PickedIn::Passes));
        shares(weighed.map(|(steps, passes)| steps * u64::from(DECODED.0) + passes))
    }

    /// Each expert's share of the layer's picks in `pass` since the layer was loaded; none in a
    /// layer without such picks.
    pub(super) fn picked_in(&self, pass: PickedIn) -> Vec<f64> {
        shares(self.picks_in(pass))
    }
}

/// The share of all of `picks` that each takes; none where there are none.
#[expect(
    clippy::cast_precision_loss,
    reason = "a layer's picks stay far below 2^53"
)]
pub(super) fn shares(picks: impl Iterator<Item = u64>) -> Vec<f64> {
    let picks: Vec<u64> = picks.collect();
    let total: u64 = picks.iter().sum();
    let share = |picks: &u64| match total {
        0 => 0.0,
        total => *picks as f64 / total as f64,
    };
    picks.iter().map(share).collect()
}

/// Copies on `gpu` of each of `layers`' experts named beside it, those that memory holds, queued on
/// the GPU's copies into `memory` one after another.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot hold or queue them.
pub(super) fn copy_layers<'g>(
    gpu: &'g Gpu,
    layers: &[(&Routed, Vec<ExpertId>)],
    memory: &mut CopyMemory,
) -> Result<Vec<Copies<'g>>, GpuError> {
    let mut coming = Coming::laid(gpu, layers, memory)?;
    coming.queue(gpu, memory, Bytes(usize::MAX))?;
    let layers: Vec<&Routed> = layers.iter().map(|&(routed, _)| routed).collect();
    Ok(coming.copies(gpu, &layers, memory))
}

/// Copies of layers' experts laid out in a GPU's memory, which are queued piece by piece.
#[derive(Debug)]
pub(super) struct Coming {
    arriving: Arriving,
    /// Which of the layers each matrix arriving is of, and which of its expert's it is.
    of: Vec<((usize, ExpertId), usize)>,
}

impl Coming {
    /// Those of each of `layers`' experts named beside it that memory holds, laid out in `memory` of
    /// `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub(super) fn laid(
        gpu: &Gpu,
        layers: &[(&Routed, Vec<ExpertId>)],
        memory: &mut CopyMemory,
    ) -> Result<Self, GpuError> {
        let mut held: Vec<Part> = Vec::new();
        for (layer, (routed, ids)) in layers.iter().enumerate() {
            for &id in ids {
                let (Some(space), Some(matrices)) = (routed.space(id), routed.in_memory(id)) else {
                    continue;
                };
                let (region, mut end) = space.in_region();
                held.extend(matrices.each().enumerate().map(|(m, matrix)| {
                    let start = end;
                    end += matrix.size().0;
                    Part {
                        of: ((layer, id), m),
                        matrix,
                        region,
                        at: start..end,
                    }
                }));
            }
        }
        held.sort_by_key(|held| (held.region.as_ptr(), held.at.start));
        let arriving = if held.is_empty() {
            Arriving::default()
        } else {
            let matrices: Vec<Matrix> = held.iter().map(|held| held.matrix).collect();
            // SAFETY: the experts' memory is the model's, which outlives the copies, and stays
            // theirs while they are on their way.
            unsafe { gpu.lay_within(&runs(&held), &matrices, memory) }?
        };
        let of = held.iter().map(|part| part.of).collect();
        Ok(Self { arriving, of })
    }

    /// Whether every copy is queued.
    pub(super) fn is_queued(&self) -> bool {
        self.arriving.is_queued()
    }

    /// Queues the copies of the next `most` bytes into `memory`, where they are laid out, on the
    /// copies of `gpu`; gives how many there were.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue them.
    pub(super) fn queue(
        &mut self,
        gpu: &Gpu,
        memory: &mut CopyMemory,
        most: Bytes,
    ) -> Result<Bytes, GpuError> {
        if self.arriving.is_queued() {
            return Ok(Bytes(0));
        }
        gpu.queue_piece(&mut self.arriving, memory, most)
    }

    /// The copies in `memory` of `gpu`, once all are queued, by the `layers` they are of.
    pub(super) fn copies<'g>(
        self,
        gpu: &'g Gpu,
        layers: &[&Routed],
        memory: &CopyMemory,
    ) -> Vec<Copies<'g>> {
        let on_card = self.arriving.matrices(memory);
        let mut copies: Vec<Copies> = (layers.iter())
            .map(|routed| Copies::none(routed.count()))
            .collect();
        let mut parts: Vec<_> = self.of.into_iter().zip(on_card).collect();
        parts.sort_by_key(|&(of, _)| of);
        let mut parts = parts.into_iter().peekable();
        while let Some(&(((layer, id), _), _)) = parts.peek() {
            let matrices = parts.by_ref().map(|(_, matrix)| matrix);
            copies[layer].put(id, layers[layer].copy(gpu, id, matrices));
        }
        copies
    }
}

/// One of the matrices of an expert of a layer, by its index among them, and where in memory it lies.
struct Part<'r> {
    of: ((usize, ExpertId), usize),
    matrix: Matrix<'r>,
    region: &'r [u8],
    at: Range<usize>,
}

/// The runs of memory the matrices of `held`, in their order there, lie back to back in: each goes
/// over in one copy.
fn runs<'r>(held: &[Part<'r>]) -> Vec<&'r [u8]> {
    let mut runs: Vec<(&[u8], Range<usize>)> = Vec::new();
    for Part { region, at, .. } in held {
        match runs.last_mut() {
            Some((last, run)) if ptr::eq(*last, *region) && run.end == at.start => run.end = at.end,
            _ => runs.push((region, at.clone())),
        }
    }
    (runs.into_iter())
        .map(|(region, run)| &region[run])
        .collect()
}
