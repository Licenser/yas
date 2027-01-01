//! The GPUs the tests run on: one of each architecture the machine has, as each runs kernels of its
//! own.

#[cfg(feature = "cuda")]
use super::OwnKernels;
use super::{Architecture, Bytes, Formed, Forms, Gpu, GpuError, Ordinal, Slice};
use crate::backend::Few;
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use proptest::prelude::*;
use proptest::sample::select;
use std::cell::Cell;
use std::fmt::Debug;
use std::ops::Deref;
use std::sync::{Condvar, LazyLock, Mutex, PoisonError};
use std::thread;

/// The allocations of a thread while a test fills the GPUs.
#[derive(Clone, Copy)]
struct Filling {
    /// How many more find memory.
    left: usize,
    /// Whether one found none.
    full: bool,
}

thread_local! {
    static FILLING: Cell<Option<Filling>> = const { Cell::new(None) };
}

/// What `run` gives where the GPUs have no memory for this thread's allocations after the first `allocations`, and
/// whether it asked for more.
pub(crate) fn full_after<T>(allocations: usize, run: impl FnOnce() -> T) -> (T, bool) {
    FILLING.set(Some(Filling {
        left: allocations,
        full: false,
    }));
    let got = run();
    (got, FILLING.take().is_some_and(|filling| filling.full))
}

/// That a GPU has no memory left.
pub(crate) fn full() -> GpuError {
    #[cfg(feature = "cuda")]
    let error = super::cuda::full();
    #[cfg(all(feature = "amd", not(feature = "cuda")))]
    let error = super::hip::full();
    #[cfg(not(feature = "warps"))]
    let error = super::opencl::ClError::Call {
        call: "clCreateBuffer",
        code: super::opencl::Code(-4),
    };
    error.into()
}

/// Takes one of the allocations that [`full_after`] leaves.
///
/// # Errors
///
/// That the GPU is full once none is left.
pub(super) fn fill() -> Result<(), GpuError> {
    let Some(Filling { left, full: before }) = FILLING.get() else {
        return Ok(());
    };
    FILLING.set(Some(Filling {
        left: left.saturating_sub(1),
        full: before || left == 0,
    }));
    if left == 0 { Err(full()) } else { Ok(()) }
}

/// The roomiest GPU of each architecture the machine has, the roomiest of all first, shared by the
/// tests of this process.
pub(crate) fn each_architecture() -> &'static [Gpu] {
    static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(opened);
    &GPUS
}

/// A card that runs the kernels of Ada's own module and may multiply in FP8, shared by the tests of this process: an
/// Ada card where the machine has one, else one that stands in for it, if any.
pub(crate) fn own_ada() -> Option<&'static Gpu> {
    #[cfg(feature = "cuda")]
    {
        static ADA: LazyLock<Option<Gpu>> = LazyLock::new(|| in_fp8(Architecture::Ada));
        ADA.as_ref()
    }
    #[cfg(not(feature = "cuda"))]
    None
}

/// As [`own_ada`], of Blackwell's own modules.
pub(crate) fn own_blackwell() -> Option<&'static Gpu> {
    #[cfg(feature = "cuda")]
    {
        static BLACKWELL: LazyLock<Option<Gpu>> = LazyLock::new(|| in_fp8(Architecture::Blackwell));
        BLACKWELL.as_ref()
    }
    #[cfg(not(feature = "cuda"))]
    None
}

/// As [`own_ada`], of RDNA 4's own modules.
fn own_rdna4() -> Option<&'static Gpu> {
    #[cfg(feature = "amd")]
    {
        static RDNA4: LazyLock<Option<Gpu>> = LazyLock::new(|| {
            let mut ordinals = Gpu::roomiest_of_each_architecture().unwrap().into_iter();
            let gpu = ordinals.find_map(|ordinal| {
                let gpu = Gpu::new(ordinal).unwrap();
                (gpu.architecture() == Architecture::Rdna4).then_some(gpu)
            });
            gpu.map(|gpu| gpu.with_fp8_products(true))
        });
        RDNA4.as_ref()
    }
    #[cfg(not(feature = "amd"))]
    None
}

/// The cards whose own kernels multiply in FP8, for all that are in the machine or stood in for.
pub(crate) fn own_in_fp8() -> impl Iterator<Item = &'static Gpu> {
    (own_ada().into_iter())
        .chain(own_blackwell())
        .chain(own_rdna4())
}

/// A card with the own kernels of `architecture` that may multiply in FP8, if the machine has one to run them.
#[cfg(feature = "cuda")]
fn in_fp8(architecture: Architecture) -> Option<Gpu> {
    let (ordinal, opened) = super::cuda::opened_as(architecture).unwrap()?;
    let own = OwnKernels::default();
    let backend = opened.architecture.backend(own);
    let gpu = Gpu::of(ordinal, opened, own, backend).unwrap();
    Some(gpu.with_fp8_products(true))
}

/// The GPUs of [`each_architecture`], opened anew.
pub(crate) fn opened() -> Vec<Gpu> {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap().into_iter();
    ordinals.map(|ordinal| Gpu::new(ordinal).unwrap()).collect()
}

impl Gpu {
    /// How many downloads of `bytes` bytes at once find memory locked.
    pub(crate) fn locked_for(&self, bytes: Bytes) -> usize {
        let landings = self.landings.lock().unwrap_or_else(PoisonError::into_inner);
        let fit = landings.iter().filter(|l| l.memory.len() >= bytes.0);
        fit.count()
    }
}

impl Formed {
    /// The tokens of `x`, `cols` values each, in `forms` alone.
    pub(crate) fn of(gpu: &Gpu, x: &Slice<f32>, cols: usize, forms: Forms) -> Self {
        let tokens = x.len() / cols;
        // SAFETY: what holds rows is replaced by rows below.
        let mut formed = unsafe { Self::unwritten(gpu, tokens, cols, forms) }.unwrap();
        if forms.floats {
            formed.floats = Some(gpu.upload(&gpu.download(x).unwrap()).unwrap());
        }
        if forms.halves {
            formed.halves = Some(gpu.halved(&x.slice(..), x.len()).unwrap());
        }
        formed.int8 = (forms.int8)
            .each(|rounding| gpu.rounded(rounding, x, cols))
            .unwrap();
        formed
    }
}

/// The ordinals of [`Gpu::roomiest_of_each_architecture`] that models run on: a GPU that stands in
/// for another card's architecture runs the tests of kernels and queues, as models run alike on each.
fn for_models() -> impl Iterator<Item = Ordinal> {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap().into_iter();
    ordinals.filter(|&ordinal| !super::stands_in(ordinal).unwrap())
}

/// The GPUs of [`for_models`], opened anew.
pub(crate) fn opened_for_models() -> Vec<Gpu> {
    for_models()
        .map(|ordinal| Gpu::new(ordinal).unwrap())
        .collect()
}

/// The GPUs of [`each_architecture`] that models run on one after another, each for the caller alone
/// while it holds it, as a model takes a GPU's memory and queues for itself while it runs a pass.
pub(crate) fn own_of_each_architecture() -> impl Iterator<Item = Own> {
    several_of_each_architecture().map(|[own]| own)
}

/// As [`own_of_each_architecture`], also on the GPUs that stand in for another card's architecture,
/// for the tests of each API's queues and memory.
pub(crate) fn own_with_stand_ins() -> impl Iterator<Item = Own> {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap().into_iter();
    ordinals.map(Own::several).map(|[own]| own)
}

/// [`own_with_stand_ins`] of the GPUs whose work is captured into graphs.
pub(crate) fn own_that_capture() -> impl Iterator<Item = Own> {
    own_with_stand_ins().filter(|gpu| gpu.stream.captures())
}

/// [`own_of_each_architecture`] of the architectures CUDA runs, for what only CUDA has: waits in a stream for a word in
/// memory.
#[cfg(feature = "cuda")]
pub(crate) fn own_of_each_cuda_architecture() -> impl Iterator<Item = Own> {
    let cuda = super::cuda::count().unwrap();
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap().into_iter();
    let owned = ordinals
        .filter(move |ordinal| ordinal.0 < cuda)
        .map(Own::several);
    owned.map(|[own]| own)
}

/// As [`own_of_each_architecture`], `N` GPUs of each architecture at once: one GPU opened `N` times,
/// each with memory and queues apart from the others'.
pub(crate) fn several_of_each_architecture<const N: usize>() -> impl Iterator<Item = [Own; N]> {
    let owned = for_models().map(Own::several);
    owned.inspect(|gpus| println!("on {:?}", gpus.first().map(|gpu| gpu.architecture())))
}

/// How many times a GPU is open at once for tests that have it for themselves, unless one test alone
/// asks for more: opening one takes longer than most of them, and the driver opens one after another.
const OWNED: usize = 2;

/// A GPU that one test has for itself, and the next one after it.
pub(crate) struct Own {
    ordinal: Ordinal,
    /// The GPU, once it is open.
    gpu: Option<Gpu>,
}

/// The GPUs opened for [`Own`].
#[derive(Default)]
struct Rack {
    idle: Vec<Gpu>,
    /// The ordinal of each that a test has.
    used: Vec<Ordinal>,
}

static RACK: LazyLock<Mutex<Rack>> = LazyLock::new(Mutex::default);
static CHANGED: Condvar = Condvar::new();

impl Own {
    /// The GPU `ordinal` `N` times, once the other tests leave enough of [`OWNED`].
    fn several<const N: usize>(ordinal: Ordinal) -> [Self; N] {
        let full = |rack: &mut Rack| {
            let used = rack.used.iter().filter(|used| **used == ordinal).count();
            used > 0 && used + N > OWNED
        };
        let rack = RACK.lock().unwrap_or_else(PoisonError::into_inner);
        let rack = CHANGED.wait_while(rack, full);
        let mut rack = rack.unwrap_or_else(PoisonError::into_inner);
        let mut owned = [(); N].map(|()| {
            rack.used.push(ordinal);
            let idle = rack.idle.iter().position(|gpu| gpu.ordinal() == ordinal);
            let gpu = idle.map(|at| rack.idle.swap_remove(at));
            Self { ordinal, gpu }
        });
        drop(rack);
        for own in &mut owned {
            own.gpu.get_or_insert_with(|| Gpu::new(ordinal).unwrap());
        }
        owned
    }

    /// The GPU, [which may multiply in f16](Gpu::with_f16_products) from fewer tokens if `allowed` until the test ends.
    pub(crate) fn with_f16_products(mut self, allowed: bool) -> Self {
        self.gpu = self.gpu.take().map(|gpu| gpu.with_f16_products(allowed));
        self
    }
}

impl Deref for Own {
    type Target = Gpu;

    fn deref(&self) -> &Gpu {
        self.gpu.as_ref().expect("held until it is dropped")
    }
}

impl Drop for Own {
    /// Leaves the GPU as it was opened to the next test, unless this one failed halfway through
    /// something.
    fn drop(&mut self) {
        let idle = self.gpu.take().filter(|_| !thread::panicking());
        let idle = idle.map(|gpu| gpu.with_f16_products(false));
        if let Some(gpu) = &idle {
            gpu.set_captures(true);
            // A test may capture work and leave some without the launch that gives its memory back.
            let mut spare = gpu.spare.lock().unwrap_or_else(PoisonError::into_inner);
            spare.kept.end();
            drop(spare);
            gpu.free_spare();
            let mut landings = gpu.landings.lock().unwrap_or_else(PoisonError::into_inner);
            landings.clear();
        }
        let mut rack = RACK.lock().unwrap_or_else(PoisonError::into_inner);
        let at = rack.used.iter().position(|used| *used == self.ordinal);
        rack.used.swap_remove(at.expect("used until it is dropped"));
        rack.idle.extend(idle);
        drop(rack);
        CHANGED.notify_all();
    }
}

/// [`each_architecture`] one after another, each named in the output of a test that fails on it.
pub(crate) fn in_turn() -> impl Iterator<Item = &'static Gpu> {
    (each_architecture().iter()).inspect(|gpu| println!("on {:?}", gpu.architecture()))
}

/// [`in_turn`] of the GPUs whose work is captured into graphs.
pub(crate) fn capturing_in_turn() -> impl Iterator<Item = &'static Gpu> {
    in_turn().filter(|gpu| gpu.stream.captures())
}

/// [`in_turn`] of the architectures CUDA runs, for what only CUDA has.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_in_turn() -> impl Iterator<Item = &'static Gpu> {
    in_turn().filter(|gpu| matches!(gpu.api, super::Api::Cuda(_)))
}

/// The architecture of one of [`each_architecture`], each as likely.
pub(crate) fn architecture() -> impl Strategy<Value = Architecture> {
    let gpus = each_architecture().iter();
    select(gpus.map(Gpu::architecture).collect::<Vec<_>>())
}

/// The architecture of one of [`each_architecture`] whose kernels spread a few tokens' products
/// of matrices of each of `kinds`, each as likely; none where none does.
pub(crate) fn spreading(
    kinds: &[NumberFormat],
) -> impl Strategy<Value = Option<Architecture>> + use<> {
    let gpus = each_architecture()
        .iter()
        .filter(|gpu| spreads_all(gpu, kinds));
    some_of(gpus.map(Gpu::architecture).collect())
}

/// One of `all`, each as likely; none where they are none.
pub(crate) fn some_of<T: Clone + Debug + 'static>(all: Vec<T>) -> impl Strategy<Value = Option<T>> {
    let some: Vec<Option<T>> = all.into_iter().map(Some).collect();
    select(if some.is_empty() { vec![None] } else { some })
}

/// Whether `gpu`'s kernels spread a few tokens' products of matrices of each of `kinds` over its
/// multiprocessors.
pub(crate) fn spreads_all(gpu: &Gpu, kinds: &[NumberFormat]) -> bool {
    let spreads = |kind| (WeightType::of(kind)).and_then(|kind| gpu.levels_of(kind));
    (kinds.iter())
        .all(|&kind| spreads(kind).is_some_and(|levels| !matches!(levels.few, Few::Apart)))
}

/// The one of [`each_architecture`] of `architecture`.
pub(crate) fn gpu_of(architecture: Architecture) -> &'static Gpu {
    (each_architecture().iter())
        .find(|gpu| gpu.architecture() == architecture)
        .unwrap()
}

/// What tests open once on each of [`each_architecture`].
pub(crate) struct Each<T>(Vec<(Architecture, T)>);

impl<T> Each<T> {
    pub(crate) fn new(open: impl Fn(&'static Gpu) -> T) -> Self {
        let gpus = each_architecture().iter();
        Self(gpus.map(|gpu| (gpu.architecture(), open(gpu))).collect())
    }

    /// Each one after another, its architecture named in the output of a test that fails on it.
    pub(crate) fn each(&self) -> impl Iterator<Item = &T> {
        (self.0.iter()).map(|(architecture, opened)| {
            println!("on {architecture:?}");
            opened
        })
    }

    /// The one on the GPU of `architecture`.
    pub(crate) fn of(&self, architecture: Architecture) -> &T {
        let mut opened = self.0.iter();
        &opened.find(|(of, _)| *of == architecture).unwrap().1
    }
}

/// The bytes that a GPU's buffers hold, and the most they held at once.
#[derive(Debug, Default)]
pub(super) struct Tally {
    now: usize,
    most: usize,
}

impl Tally {
    pub(super) fn add(&mut self, bytes: usize) {
        self.now += bytes;
        self.most = self.most.max(self.now);
    }

    pub(super) fn take(&mut self, bytes: usize) {
        self.now -= bytes;
    }
}

impl Gpu {
    /// What `work` gives, and the most bytes of buffers it held at once beside those there before.
    pub(crate) fn held_by<R>(&self, work: impl FnOnce() -> R) -> (R, Bytes) {
        let tally = || self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        let before = tally().tally.now;
        tally().tally.most = before;
        let given = work();
        let most = tally().tally.most;
        (given, Bytes(most - before))
    }
}
