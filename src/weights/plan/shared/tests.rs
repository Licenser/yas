use crate::gpu::{Bytes, Gpu, capturing_in_turn};
use crate::host;
use crate::matrix::{Matrix, Space};
use crate::model_files::fixture::{gguf, spec};
use crate::model_files::{ModelFiles, NumberFormat, Order};
use crate::progress::LoadProgress;
use crate::quant::fixture::drawn_packed;
use crate::quant::packed::{Packed, Side};
use crate::quant::stq::{Code, Rate};
use crate::shared::{Shared, share};
use crate::weights::Weights;
use crate::weights::plan::Plan;
use crate::weights::plan::cursor::Sizes;
use crate::weights::plan::stream::Readers;
use crate::weights::plan::tests::products;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;
use std::{iter, mem};

/// The tensors of the tiny model that the tests of shared memory place.
const SHARED: [&str; 4] = [
    "blk.0.attn_q_a.weight",
    "blk.1.ffn_down_shexp.weight",
    "output.weight",
    "blk.2.attn_kv.weight",
];

/// Reads [`SHARED`] of the file at `path` by way of `memory`, the first three joined in memory and all
/// but the second on `gpu` too, where there is one; checks each against the file, writes over the first
/// if `writes`, and gives how many bytes came from disk.
fn read_shared(path: &Path, memory: &File, gpu: Option<&'static Gpu>, writes: bool) -> Bytes {
    let progress = Arc::new(LoadProgress::default());
    let mut gguf = ModelFiles::open(path)
        .unwrap()
        .telling(Arc::clone(&progress));
    gguf.lie_in(&Shared::open(&crate::shared::tests::path(memory)).unwrap())
        .unwrap();
    let matrices = SHARED.map(|name| {
        let tensor = gguf.tensor(name).unwrap();
        Matrix::new(tensor.kind, tensor.shape.dims(), tensor.mapped().unwrap()).unwrap()
    });
    let mut plan = Plan::new(&gguf);
    let on_gpu: Vec<_> = (gpu.into_iter())
        .flat_map(|gpu| [0, 2, 3].map(|m| (m, gpu)))
        .map(|(m, gpu)| (m, gpu, plan.gpu(gpu, matrices[m]).unwrap()))
        .collect();
    plan.join(&matrices[..3]);
    let joined = [0, 1, 2].map(|m| plan.memory(matrices[m]));
    let mut placed = plan.read().unwrap();
    for (m, gpu, planned) in on_gpu {
        let (cols, rows) = (matrices[m].cols(), matrices[m].rows());
        let want = Weights::Gpu(gpu, gpu.matrix(&matrices[m]).unwrap());
        let got = products(&placed.take(planned), cols, rows);
        assert_eq!(got, products(&want, cols, rows), "{}", SHARED[m]);
    }
    let residents = joined.map(|planned| match placed.take(planned) {
        Weights::Host(resident) => resident,
        _ => panic!("weights in memory"),
    });
    for (resident, matrix) in residents.iter().zip(matrices) {
        assert_eq!(resident.matrix().bytes(), matrix.bytes());
        if let Some(gpu) = gpu {
            assert!(gpu.is_locked(resident.matrix().bytes()));
        }
    }
    if writes {
        let space = Space::of(&residents);
        let (region, start) = space.in_region();
        let first = &region[start..start + matrices[0].bytes().len()];
        host::make_writable(first).unwrap();
        let other = File::open("/dev/zero").unwrap();
        // SAFETY: nothing else uses the bytes, which were made writable.
        unsafe { host::read_into(&other, 0, first) }.unwrap();
        assert!(first.iter().all(|&byte| byte == 0));
    }
    progress.snapshot().memory.total
}

/// Runs that follow one another read the weights from disk once, and again those that a run wrote over,
/// and each has them as they are in the file: also after the file changed.
#[test]
fn runs_share_weights() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf");
    let dir = tempfile::tempdir().unwrap();
    for gpu in iter::once(None).chain(capturing_in_turn().map(Some)) {
        let path = dir.path().join("model.gguf");
        fs::copy(&tiny, &path).unwrap();
        let sizes = {
            let gguf = ModelFiles::open(&path).unwrap();
            SHARED.map(|name| gguf.tensor(name).unwrap().mapped().unwrap().len())
        };
        let joined = Bytes(sizes[..3].iter().sum());
        // On a GPU, each matrix is an extent of its own beside the three joined.
        let alone = gpu.map_or(0, |_| sizes[0] + sizes[2] + sizes[3]);
        let memory = share().unwrap();
        let all = Bytes(joined.0 + alone);
        assert_eq!(read_shared(&path, &memory, gpu, false), all);
        assert_eq!(read_shared(&path, &memory, gpu, true), Bytes(0));
        assert_eq!(read_shared(&path, &memory, gpu, false), joined);
        assert_eq!(read_shared(&path, &memory, gpu, false), Bytes(0));
        let (at, mut bytes) = {
            let gguf = ModelFiles::open(&path).unwrap();
            let tensor = gguf.tensor(SHARED[0]).unwrap();
            let at = gguf.locate(tensor.mapped().unwrap()).unwrap().at;
            (usize::try_from(at).unwrap(), fs::read(&path).unwrap())
        };
        bytes[at] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert_eq!(read_shared(&path, &memory, gpu, false), all);
    }
}

/// A load that reads all weights from disk tells how fast it reads; copies to a GPU out of shared memory and
/// the few reads of what was written over tell nothing of it.
#[test]
fn only_loads_from_disk_tell_its_speed() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf");
    // Many short reads, so that their speeds are told.
    let sizes = Sizes {
        chunk: host::block(&path),
        gap: 0,
    };
    for gpu in capturing_in_turn() {
        let memory = share().unwrap();
        let tells = [false, true, false].map(|writes| {
            let progress = Arc::new(LoadProgress::default());
            let mut gguf = ModelFiles::open(&path)
                .unwrap()
                .telling(Arc::clone(&progress));
            gguf.lie_in(&Shared::open(&crate::shared::tests::path(&memory)).unwrap())
                .unwrap();
            let mut plan = Plan::new(&gguf);
            for (_, tensor) in gguf.tensors() {
                if let Ok(matrix) =
                    Matrix::new(tensor.kind, tensor.shape.dims(), tensor.mapped().unwrap())
                {
                    plan.gpu(gpu, matrix).unwrap();
                }
            }
            let last = plan.pieces().unwrap().len() / 2;
            plan.read_with(sizes, Readers::FIRST).unwrap();
            if writes {
                let share = gguf.share().unwrap();
                let map = share.map().unwrap();
                crate::shared::changes(&map[..map.len().min(last * host::page())]);
            }
            !progress.reads().is_empty()
        });
        assert_eq!(tells, [true, false, false]);
    }
}

/// An expert in STQ, whose matrices lie in two parts of the file each, is whole in shared memory: the first run
/// reads it from disk, the next finds it there.
#[test]
fn runs_share_experts_in_stq() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf");
    let rate = Code::from(Rate::new(24).unwrap());
    let [tiles, scales] = rate.matrix_bytes([128, 128]);
    let memory = share().unwrap();
    let from_disk = [(); 2].map(|()| {
        let progress = Arc::new(LoadProgress::default());
        let mut gguf = ModelFiles::open(&path)
            .unwrap()
            .telling(Arc::clone(&progress));
        gguf.lie_in(&Shared::open(&crate::shared::tests::path(&memory)).unwrap())
            .unwrap();
        let bytes = gguf.tensor("output.weight").unwrap().mapped().unwrap();
        let expert = [0, 1, 2].map(|m| {
            let (tiles, scales) = (
                &bytes[m * tiles..][..tiles],
                &bytes[3 * tiles + m * scales..][..scales],
            );
            Matrix::stq(rate, [128, 128], tiles, scales).unwrap()
        });
        let mut plan = Plan::new(&gguf);
        plan.join(&expert);
        let planned = expert.map(|matrix| plan.memory(matrix));
        let mut placed = plan.read().unwrap();
        let there = planned.map(|planned| placed.take(planned));
        for (matrix, there) in expert.iter().zip(&there) {
            let there = there.in_memory().unwrap().bytes();
            assert_eq!(there, matrix.parts().collect::<Vec<_>>().concat());
        }
        // Stays mapped, so that what other tests write at its address is not taken for a change to it.
        mem::forget(there);
        progress.snapshot().memory.total
    });
    assert_eq!(from_disk, [Bytes(3 * (tiles + scales)), Bytes(0)]);
}

/// A packed expert lies in shared memory as the blocks of its matrices, which the next run finds there; the reads tell
/// the bytes of its file.
#[test]
fn runs_share_packed_experts() {
    let shape = [512, 256];
    let expert = drawn_packed(shape, &mut StdRng::seed_from_u64(32));
    let tensor = spec(
        "expert",
        NumberFormat::I8,
        &[expert.len() as u64],
        expert.clone(),
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("experts.gguf");
    fs::write(&path, gguf(&[], &[tensor])).unwrap();
    let packed = [Side::Up, Side::Down].map(|side| Packed::new(side, shape).unwrap());
    let memory = share().unwrap();
    let from_disk = [(); 2].map(|()| {
        let progress = Arc::new(LoadProgress::default());
        let mut file = ModelFiles::open(&path)
            .unwrap()
            .telling(Arc::clone(&progress));
        file.lie_in(&Shared::open(&crate::shared::tests::path(&memory)).unwrap())
            .unwrap();
        let bytes = file.tensor("expert").unwrap().mapped().unwrap();
        let matrices =
            packed.map(|packed| Matrix::of_expert(Order::Packed(packed), bytes).unwrap());
        let mut plan = Plan::new(&file);
        plan.join(&matrices);
        let planned = matrices.map(|matrix| plan.memory(matrix));
        let mut placed = plan.read().unwrap();
        let there = planned.map(|planned| placed.take(planned));
        for (packed, there) in packed.into_iter().zip(&there) {
            let mut blocks = vec![0; packed.unpacked()];
            packed.unpack(&expert, &mut blocks).unwrap();
            assert!(there.in_memory().unwrap().bytes() == blocks);
        }
        // Stays mapped, so that what other tests write at its address is not taken for a change to it.
        mem::forget(there);
        let told = progress.snapshot();
        assert_eq!(told.read.done, told.read.total);
        [told.read.total, told.memory.total]
    });
    let blocks = packed.map(Packed::unpacked).iter().sum();
    assert_eq!(
        from_disk,
        [[Bytes(expert.len()), Bytes(blocks)], [Bytes(0); 2]]
    );
}
