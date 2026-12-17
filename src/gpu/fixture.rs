//! The GPUs the tests run on: one of each architecture the machine has, as each runs kernels of its
//! own.

use super::{Architecture, Gpu};
use proptest::prelude::*;
use proptest::sample::select;
use std::sync::LazyLock;

/// The roomiest GPU of each architecture the machine has, the roomiest of all first, shared by the
/// tests of this process.
pub(crate) fn each_architecture() -> &'static [Gpu] {
    static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(own_of_each_architecture);
    &GPUS
}

/// The GPUs of [`each_architecture`], opened for the caller alone, as a model takes a GPU's memory
/// and queues for itself while it runs a pass.
pub(crate) fn own_of_each_architecture() -> Vec<Gpu> {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap().into_iter();
    ordinals.map(|ordinal| Gpu::new(ordinal).unwrap()).collect()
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
