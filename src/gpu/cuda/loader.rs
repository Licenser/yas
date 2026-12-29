//! Loads the fat binaries of `kernels/<architecture>/` onto a CUDA GPU.

use super::{Function, Queue};
#[cfg(feature = "blackwell-profile")]
use crate::backend::Sizes;
use crate::gpu::{GpuError, on_api};
#[cfg(feature = "blackwell-profile")]
use crate::kernels::RESIZED;
use crate::kernels::{Entry, Kernel, Module};
use crate::quant::grids;
use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, DriverError};
use cudarc::nvrtc::Ptx;
use std::collections::{BTreeMap, BTreeSet};
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

/// Loads kernels onto a GPU, a module once, with the first of its kernels.
pub(crate) struct Loader {
    context: Arc<CudaContext>,
    loaded: Mutex<Vec<(&'static Module, Arc<CudaModule>)>>,
    /// The build whose modules take the place of those with yas's own sizes.
    #[cfg(feature = "blackwell-profile")]
    sizes: Option<Sizes>,
}

impl Loader {
    /// Onto the GPU of `context`.
    pub(super) fn new(context: Arc<CudaContext>) -> Self {
        Self {
            context,
            loaded: Mutex::default(),
            #[cfg(feature = "blackwell-profile")]
            sizes: None,
        }
    }

    /// The loader, for the kernels of the build with `sizes`.
    #[cfg(feature = "blackwell-profile")]
    pub(crate) fn with_sizes(mut self, sizes: Sizes) -> Self {
        self.sizes = Some(sizes);
        self
    }

    /// What loads in the place of `module`.
    #[cfg(feature = "blackwell-profile")]
    fn sized(&self, module: &'static Module) -> &'static Module {
        let resized = RESIZED.iter().find(|resized| {
            self.sizes == Some(Sizes(resized.sizes)) && ptr::eq(resized.of, module)
        });
        resized.map_or(module, |resized| &resized.module)
    }

    /// The kernel of `entry`, its module loaded where it is not yet.
    fn loaded(&self, entry: Entry) -> Result<CudaFunction, GpuError> {
        let mut loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let held = (loaded.iter()).find(|(module, _)| ptr::eq(*module, entry.module));
        let module = if let Some((_, module)) = held {
            Arc::clone(module)
        } else {
            #[cfg(feature = "blackwell-profile")]
            let code = self.sized(entry.module);
            #[cfg(not(feature = "blackwell-profile"))]
            let code = entry.module;
            let binary = on_api!(Module = code =>
                Cuda(made) { Ptx::from_binary(made.code.to_vec()) }
                OpenCl(_) { unreachable!("a CUDA GPU's architecture names CUDA's kernels") }
            );
            let module = self.context.load_module(binary)?;
            loaded.push((entry.module, Arc::clone(&module)));
            module
        };
        Ok(module.load_function(&entry.name.to_string_lossy())?)
    }

    /// The kernel of `entry`, loaded onto the GPU.
    pub(crate) fn function(&self, entry: Entry) -> Result<Function, GpuError> {
        self.loaded(entry).map(Function)
    }

    /// [`Loader::function`] with its name.
    pub(crate) fn kernel(&self, entry: Entry) -> Result<Kernel, GpuError> {
        Self::named(entry, self.loaded(entry)?)
    }

    /// [`Loader::kernel`] of a kernel launched with up to `bytes` of shared memory a block.
    // TODO: time a preferred carveout too, `matrix_bf16_few` at 16 KB first: a one-token pass of Mistral 5 Nano 32 us less of 9,076 (A40).
    // TODO: then one token's picks at 100 KB: 50 us less with it at one token, 293 more at 3 (Mistral 5 Nano, A40).
    pub(crate) fn kernel_sharing(&self, entry: Entry, bytes: u32) -> Result<Kernel, GpuError> {
        let function = self.loaded(entry)?;
        function.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes.cast_signed(),
        )?;
        Self::named(entry, function)
    }

    fn named(entry: Entry, function: CudaFunction) -> Result<Kernel, GpuError> {
        let threads = function.max_threads_per_block()?.unsigned_abs();
        Ok(Kernel {
            name: entry.name,
            function: Function(function).into(),
            threads,
        })
    }

    /// Copies the tables the IQ kernels decode with into the modules loaded so far, those of the
    /// matrix kernels, on `queue`.
    pub(crate) fn upload_grids(&self, queue: &Queue) -> Result<(), DriverError> {
        let loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        (loaded.iter()).try_for_each(|(_, module)| upload_grids(module, &queue.0))
    }
}

/// Copies the tables the IQ kernels decode with into `matrix`'s globals.
fn upload_grids(matrix: &Arc<CudaModule>, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
    let grids: [(&str, Vec<u8>); 17] = [
        ("ksigns_iq2xs", grids::KSIGNS_IQ2XS.to_vec()),
        ("iq2xxs_grid", le_bytes(&grids::IQ2XXS_GRID)),
        ("e8p_nibbles", nibbles(&le_bytes(&grids::E8P_GRID), 8)),
        ("iq2xs_grid", le_bytes(&grids::IQ2XS_GRID)),
        ("iq1s_grid", le_bytes(&grids::IQ1S_GRID)),
        (
            "iq3xxs_grid",
            grids::IQ3XXS_GRID
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        ),
        (
            "iq3s_grid",
            (grids::IQ3S_GRID.iter())
                .flat_map(|word| word.to_le_bytes())
                .collect(),
        ),
        ("iq2s_grid", le_bytes(&grids::IQ2S_GRID)),
        ("iq2xxs_ranks", ranks(&grids::IQ2XXS_GRID)),
        ("iq2xs_ranks", ranks(&grids::IQ2XS_GRID)),
        ("iq1s_ranks", ranks(&grids::IQ1S_GRID)),
        (
            "iq2xxs_nibbles",
            rank_nibbles(&le_bytes(&grids::IQ2XXS_GRID)),
        ),
        ("iq2xs_nibbles", rank_nibbles(&le_bytes(&grids::IQ2XS_GRID))),
        ("iq2s_nibbles", rank_nibbles(&le_bytes(&grids::IQ2S_GRID))),
        (
            "iq1s_nibbles",
            nibbles(&le_bytes(&grids::IQ1S_GRID.map(iq1_ranks)), 8),
        ),
        (
            "iq3xxs_nibbles",
            rank_nibbles(grids::IQ3XXS_GRID.map(u32::to_le_bytes).as_flattened()),
        ),
        (
            "iq3s_nibbles",
            nibbles(grids::IQ3S_GRID.map(u32::to_le_bytes).as_flattened(), 4),
        ),
    ];
    for (name, bytes) in grids {
        let mut global = matrix.get_global(name, stream)?;
        stream.memcpy_htod(&bytes, &mut global)?;
    }
    Ok(())
}

/// `words` as the GPU reads them: each one's bytes, least significant first.
fn le_bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// A grid's `values`, all below 16, as 4 bits each: the first half of an entry's `each` values are the low nibbles of
/// its bytes, the other half the high ones.
fn nibbles(values: &[u8], each: usize) -> Vec<u8> {
    let entry = |entry: &[u8]| {
        let (low, high) = entry.split_at(each / 2);
        let bytes = low.iter().zip(high).map(|(low, high)| low | high << 4);
        bytes.collect::<Vec<_>>()
    };
    values.chunks_exact(each).flat_map(entry).collect()
}

/// The ranks of an entry of `IQ1S_GRID`: its values of -1, 0 and 1 plus one.
fn iq1_ranks(entry: u64) -> u64 {
    u64::from_le_bytes(entry.to_le_bytes().map(|value| value.wrapping_add(1)))
}

/// A grid's `values` as 4 bits each, the first of two the low ones: its rank among them, the lowest 0.
fn rank_nibbles(values: &[u8]) -> Vec<u8> {
    let distinct: BTreeSet<u8> = values.iter().copied().collect();
    let ranks: BTreeMap<u8, u8> = distinct.into_iter().zip(0..).collect();
    let (pairs, _) = values.as_chunks();
    (pairs.iter())
        .map(|[first, second]| ranks[first] | ranks[second] << 4)
        .collect()
}

/// The entries of `grid`, eight of three ascending values each, as two bits a value: its rank.
fn ranks(grid: &[u64]) -> Vec<u8> {
    let values = || {
        grid.iter()
            .flat_map(|entry| entry.to_le_bytes())
            .map(u8::cast_signed)
    };
    let least = values().min();
    let most = values().max();
    let rank = |value: u8| match Some(value.cast_signed()) {
        value if value == least => 0,
        value if value == most => 2,
        _ => 1,
    };
    let entry = |entry: &u64| {
        let values = entry.to_le_bytes().into_iter().enumerate();
        values.fold(0_u16, |ranks, (i, value)| ranks | rank(value) << (2 * i))
    };
    grid.iter().flat_map(|e| entry(e).to_le_bytes()).collect()
}
