//! A layer's routed experts in memory, the last of the places they lie in.

use crate::experts::{Copies, Expert, ExpertId, Picks};
use crate::gpu::{Bytes, CopyMemory, Gpu, GpuError, GpuMatrix, SPAN_ALIGN};
use crate::matrix::{Matrix, Resident};
use crate::weights::Weights;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// The home of an expert that memory does not hold.
const NOWHERE: usize = usize::MAX;

/// An expert's place in memory, which another expert of the layer may take over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Home(usize);

/// A layer's routed experts: the memory that holds them, and how often each was picked.
#[derive(Debug)]
pub struct Routed<'a> {
    /// Each expert's gate, up and down matrices in the model's file.
    file: Vec<[Matrix<'a>; 3]>,
    /// What each expert's activations are clamped to, when positive.
    limits: Vec<f32>,
    /// The places the load read experts into, each at the index of the expert it read there.
    places: Vec<OnceLock<[Resident; 3]>>,
    /// Which of `places` holds each expert, or [`NOWHERE`].
    homes: Vec<AtomicUsize>,
    /// Each expert's picks since they were last taken.
    picked: Vec<AtomicU32>,
    /// Each expert's picks taken so far.
    taken: Vec<AtomicU64>,
}

impl<'a> Routed<'a> {
    /// `experts`, none of them in memory yet.
    ///
    /// # Panics
    ///
    /// When one of them is not in the model's file.
    pub(super) fn new(experts: &[Expert<'a>]) -> Self {
        let matrices = |expert: &Expert<'a>| {
            [&expert.gate, &expert.up, &expert.down]
                .map(|weights| weights.mapped().expect("an expert in the model's file"))
        };
        Self {
            file: experts.iter().map(matrices).collect(),
            limits: experts.iter().map(|expert| expert.limit).collect(),
            places: experts.iter().map(|_| OnceLock::new()).collect(),
            homes: experts.iter().map(|_| AtomicUsize::new(NOWHERE)).collect(),
            picked: experts.iter().map(|_| AtomicU32::new(0)).collect(),
            taken: experts.iter().map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// How many experts it has.
    pub(crate) fn count(&self) -> usize {
        self.file.len()
    }

    /// Expert `id`'s gate, up and down matrices in the model's file.
    pub(crate) fn file(&self, id: ExpertId) -> &[Matrix<'a>; 3] {
        &self.file[id.0]
    }

    /// The bytes of each of expert `id`'s matrices.
    pub(super) fn sizes(&self, id: ExpertId) -> [Bytes; 3] {
        (self.file[id.0].each_ref()).map(|matrix| Bytes(matrix.bytes().len()))
    }

    /// The bytes expert `id` takes at most of a memory that [`copy_layers`] fills, whose matrices
    /// may lie in runs of their own.
    pub(super) fn apart(&self, id: ExpertId) -> Bytes {
        let sizes = self
            .sizes(id)
            .map(|size| size.0.next_multiple_of(SPAN_ALIGN));
        Bytes(sizes.iter().sum())
    }

    /// What expert `id`'s activations are clamped to, when positive.
    pub(super) fn limit(&self, id: ExpertId) -> f32 {
        self.limits[id.0]
    }

    /// Holds expert `id`, read into `place`, in memory.
    ///
    /// # Panics
    ///
    /// When it was read into memory before.
    pub(super) fn hold(&self, id: ExpertId, place: [Resident; 3]) {
        let set = self.places[id.0].set(place);
        assert!(set.is_ok(), "an expert read into memory once");
        self.settle(id, Home(id.0));
    }

    /// Expert `id`'s place in memory, when memory holds it.
    pub(super) fn residents(&self, id: ExpertId) -> Option<&[Resident; 3]> {
        (self.places.get(self.homes[id.0].load(Ordering::Acquire)))?.get()
    }

    /// Expert `id`'s gate, up and down matrices in memory, when it holds them.
    pub(super) fn in_memory(&self, id: ExpertId) -> Option<[Matrix<'_>; 3]> {
        (self.residents(id)).map(|place| place.each_ref().map(Resident::matrix))
    }

    /// The expert of the GPU's `matrices`, a copy of expert `id`.
    pub(super) fn copy<'g>(
        &self,
        gpu: &'g Gpu,
        id: ExpertId,
        matrices: [GpuMatrix; 3],
    ) -> Expert<'g> {
        let [gate, up, down] = matrices.map(|matrix| Weights::Gpu(gpu, matrix));
        Expert::new(gate, up, down, self.limits[id.0])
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
        let [gate, up, down] = matrices.map(|matrix| unsafe { gpu.copy_matrix(&matrix) });
        Ok(self.copy(gpu, id, [gate?, up?, down?]))
    }

    /// Queues `copy`, of another expert of the layer on `gpu`, over the place of expert `from`,
    /// which memory holds no longer; gives that place, for [`Routed::settle`] once the copy is done.
    ///
    /// # Safety
    ///
    /// Nothing reads `from`'s place any more, and `copy` stays as it is until the GPU is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the copies.
    ///
    /// # Panics
    ///
    /// When memory does not hold `from`, `copy` is not on `gpu`, or their matrices differ in size.
    pub(super) unsafe fn copy_home(
        &self,
        gpu: &Gpu,
        copy: &Expert,
        from: ExpertId,
    ) -> Result<Home, GpuError> {
        let home = self.homes[from.0].swap(NOWHERE, Ordering::AcqRel);
        let place = self.places.get(home).and_then(OnceLock::get);
        let place = place.expect("an expert in memory");
        let matrices = copy.matrices_on(gpu).expect("a copy on the GPU");
        for (matrix, place) in matrices.into_iter().zip(place) {
            // SAFETY: the place is no expert's until it is settled, and the caller keeps the rest.
            unsafe { gpu.copy_back(matrix, place.matrix().bytes()) }?;
        }
        Ok(Home(home))
    }

    /// Makes `home`, which holds expert `id`'s matrices by now, its place in memory.
    pub(super) fn settle(&self, id: ExpertId, home: Home) {
        self.homes[id.0].store(home.0, Ordering::Release);
    }

    /// Counts `picks` more picks of expert `id`.
    pub(super) fn count_picks(&self, id: ExpertId, picks: Picks) {
        self.picked[id.0].fetch_add(picks.0, Ordering::Relaxed);
    }

    /// How often each expert was picked since the last call.
    pub(super) fn take_picks(&self) -> Vec<Picks> {
        let taken = |(picked, taken): (&AtomicU32, &AtomicU64)| {
            let picks = picked.swap(0, Ordering::Relaxed);
            taken.fetch_add(u64::from(picks), Ordering::Relaxed);
            Picks(picks)
        };
        self.picked.iter().zip(&self.taken).map(taken).collect()
    }

    /// Each expert's share of the layer's picks since the layer was loaded, none in a layer
    /// without picks.
    #[expect(
        clippy::cast_precision_loss,
        reason = "a layer's picks stay far below 2^53"
    )]
    pub(super) fn picked(&self) -> Vec<f64> {
        let picks = |(picked, taken): (&AtomicU32, &AtomicU64)| {
            taken.load(Ordering::Relaxed) + u64::from(picked.load(Ordering::Relaxed))
        };
        let picks: Vec<u64> = self.picked.iter().zip(&self.taken).map(picks).collect();
        let total: u64 = picks.iter().sum();
        let share = |picks: &u64| match total {
            0 => 0.0,
            total => *picks as f64 / total as f64,
        };
        picks.iter().map(share).collect()
    }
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
    let mut residents: Vec<(usize, ExpertId, usize, &Resident)> = Vec::new();
    for (layer, (routed, ids)) in layers.iter().enumerate() {
        for &id in ids {
            let place = routed.residents(id).into_iter().flatten().enumerate();
            residents.extend(place.map(|(m, resident)| (layer, id, m, resident)));
        }
    }
    let region = |r: &Resident| r.in_region().0.as_ptr();
    residents.sort_by_key(|(.., r)| (region(r), r.in_region().1));
    let mut copies: Vec<Copies> = (layers.iter())
        .map(|(routed, _)| Copies::none(routed.count()))
        .collect();
    if residents.is_empty() {
        return Ok(copies);
    }
    let matrices: Vec<Matrix> = residents.iter().map(|(.., r)| r.matrix()).collect();
    // SAFETY: the experts' memory is the model's, which outlives the copies, and stays theirs while
    // they are on their way.
    let on_card = unsafe { gpu.copy_within(&runs(&residents), &matrices, memory) }?;
    let mut parts: Vec<_> = (residents.iter().zip(on_card))
        .map(|(&(layer, id, m, _), copy)| ((layer, id), m, copy))
        .collect();
    parts.sort_by_key(|&(expert, m, _)| (expert, m));
    let mut parts = parts.into_iter();
    while let (Some((expert, _, gate)), Some((.., up)), Some((.., down))) =
        (parts.next(), parts.next(), parts.next())
    {
        let (layer, id) = expert;
        let copy = layers[layer].0.copy(gpu, id, [gate, up, down]);
        copies[layer].put(id, copy);
    }
    Ok(copies)
}

/// The runs of memory the matrices of `residents`, in their order there, lie back to back in: each
/// goes over in one copy.
fn runs<'r>(residents: &[(usize, ExpertId, usize, &'r Resident)]) -> Vec<&'r [u8]> {
    let mut runs: Vec<(&[u8], usize, usize)> = Vec::new();
    for (.., resident) in residents {
        let (bytes, at) = resident.in_region();
        let end = at + resident.matrix().bytes().len();
        match runs.last_mut() {
            Some((region, _, last)) if ptr::eq(*region, bytes) && *last == at => *last = end,
            _ => runs.push((bytes, at, end)),
        }
    }
    (runs.into_iter())
        .map(|(region, start, end)| &region[start..end])
        .collect()
}
