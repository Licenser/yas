//! The GPUs the tests run on: one of each architecture the machine has, as each runs kernels of its
//! own.

use super::{Architecture, Gpu};
use proptest::prelude::*;
use proptest::sample::select;
use std::sync::LazyLock;

/// The roomiest GPU of each architecture the machine has, the roomiest of all first, shared by the
/// tests of this process.
pub(crate) fn each_architecture() -> &'static [Gpu] {
    static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(|| own_of_each_architecture().collect());
    &GPUS
}

/// The GPUs of [`each_architecture`] one after another, each opened for the caller alone, as a
/// model takes a GPU's memory and queues for itself while it runs a pass.
pub(crate) fn own_of_each_architecture() -> impl Iterator<Item = Gpu> {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap().into_iter();
    let opened = ordinals.map(|ordinal| Gpu::new(ordinal).unwrap());
    opened.inspect(|gpu| println!("on {:?}", gpu.architecture()))
}

/// [`each_architecture`] one after another, each named in the output of a test that fails on it.
pub(crate) fn in_turn() -> impl Iterator<Item = &'static Gpu> {
    (each_architecture().iter()).inspect(|gpu| println!("on {:?}", gpu.architecture()))
}

/// The architecture of one of [`each_architecture`], each as likely.
pub(crate) fn architecture() -> impl Strategy<Value = Architecture> {
    let gpus = each_architecture().iter();
    select(gpus.map(Gpu::architecture).collect::<Vec<_>>())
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
