use super::cursor::Sizes;
use super::{CopyTime, Plan, ReadError, Readers, buffers, fits};
use crate::deepseek41::fixture::Reference;
use crate::gpu::{Bytes, Gpu, architecture, capturing_in_turn, gpu_of, in_turn};
use crate::host;
use crate::matrix::Matrix;
use crate::model_files::{ModelFiles, NumberFormat};
use crate::progress::{LoadProgress, Phase, Tally};
use crate::weights::Weights;
use proptest::prelude::*;
use std::path::Path;
use std::sync::Arc;

/// What reads of the tiny model's file align to.
fn unit() -> usize {
    host::block(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf"))
}

/// Small integers, whose products and sums f32 holds exactly in any order.
fn integers(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| [-3.0, 1.0, 4.0, -1.0, 5.0][i % 5])
        .collect()
}

/// `weights`' products with two tokens of small integers.
pub(super) fn products(weights: &Weights, cols: usize, rows: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; 2 * rows];
    weights.apply(&integers(2 * cols), &mut out);
    out
}

/// A model reads those tensors in its files that no plan read, whether one read others to one place
/// or to two.
#[test]
fn tensors_no_plan_reads_stay_in_the_files() {
    for gpu in in_turn() {
        let tiny = Reference::open("tiny.gguf");
        let gguf = tiny.gguf();
        let names = ["blk.0.attn_q_a.weight", "output.weight"];
        let [twice, once] = names.map(|name| tiny.matrix(name));
        let all = gguf.read_in_place();
        let mut plan = Plan::new(gguf);
        plan.memory(twice);
        plan.gpu(gpu, twice).unwrap();
        plan.memory(once);
        plan.read().unwrap();
        let copied = twice.bytes().len() + once.bytes().len();
        assert_eq!(gguf.read_in_place(), Bytes(all.0 - copied));
    }
}

/// The weights of files that stay unread have their places, each of its matrix's shape and all zeros, and count as
/// read in place still.
#[test]
fn weights_that_stay_unread_have_their_places() {
    let tiny = Reference::open("tiny.gguf");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf");
    let mut gguf = ModelFiles::open(&path).unwrap();
    gguf.leave_unread();
    let matrix = tiny.matrix("output.weight");
    let all = gguf.read_in_place();
    let mut plan = Plan::new(&gguf);
    let planned = plan.memory(matrix);
    let weights = plan.read().unwrap().take(planned);
    assert_eq!(
        [weights.rows(), weights.cols()],
        [matrix.rows(), matrix.cols()]
    );
    assert!(
        products(&weights, matrix.cols(), matrix.rows())
            .iter()
            .all(|&x| x == 0.0)
    );
    assert_eq!(gguf.read_in_place(), all);
}

/// Each planned matrix is read to its place and taken back by its ticket, whatever the order of
/// either, however many reads a matrix spans and however many readers share them: in memory the
/// products are the matrix's own, on the GPU those of a copy made from memory.
#[test]
fn planned_weights_are_read_to_their_places() {
    for gpu in in_turn() {
        let small = Sizes {
            chunk: unit(),
            gap: 0,
        };
        for (sizes, readers) in [(Sizes::FIRST, 1), (Sizes::FIRST, 2), (small, 1), (small, 3)] {
            read_to_their_places(gpu, sizes, Readers(readers.try_into().unwrap()));
        }
    }
}

fn read_to_their_places(gpu: &'static Gpu, sizes: Sizes, readers: Readers) {
    let tiny = Reference::open("tiny.gguf");
    let names = [
        "blk.0.attn_q_a.weight",
        "blk.1.ffn_down_shexp.weight",
        "output.weight",
        "blk.2.attn_kv.weight",
    ];
    let matrices = names.map(|name| tiny.matrix(name));
    let mut plan = Plan::new(tiny.gguf());
    let planned: Vec<_> = (matrices.iter().enumerate())
        .map(|(i, m)| match i % 2 {
            0 => plan.memory(*m),
            _ => plan.gpu(gpu, *m).unwrap(),
        })
        .collect();
    let mut placed = plan.read_with(sizes, readers).unwrap();
    if sizes == Sizes::FIRST {
        // Reads as long as these bring whole matrices, whose copies to the GPU are timed.
        let on_gpu = [1, 3].map(|i| Bytes(matrices[i].bytes().len()));
        let timed = |copy: &CopyTime| {
            copy.gpu == gpu.ordinal() && on_gpu.contains(&copy.bytes) && !copy.took.is_zero()
        };
        assert!(!placed.copies().is_empty() && placed.copies().iter().all(timed));
    }
    for (i, (m, name)) in matrices.iter().zip(names).enumerate().rev() {
        let weights = placed.take(planned[i]);
        let (cols, rows) = (m.cols(), m.rows());
        let want = match &weights {
            Weights::Host(_) => {
                let mut out = vec![0.0; 2 * rows];
                m.apply(&integers(2 * cols), &mut out);
                out
            }
            Weights::Gpu(..) => products(&Weights::Gpu(gpu, gpu.matrix(m).unwrap()), cols, rows),
            Weights::Mapped(_) => panic!("{name} still in the file"),
            Weights::Made(_) => panic!("{name} yet to be made"),
            Weights::Changed(_) => panic!("{name} changed"),
        };
        let on_gpu = matches!(weights, Weights::Gpu(..));
        assert_eq!(on_gpu, i % 2 == 1, "{name}");
        assert_eq!(products(&weights, cols, rows), want, "{name}");
    }
}

#[test]
fn matrices_outside_the_models_files_do_not_read() {
    for gpu in in_turn() {
        let tiny = Reference::open("tiny.gguf");
        let bytes = vec![0; 34];
        let elsewhere = Matrix::new(NumberFormat::Q8_0, &[32, 1], &bytes).unwrap();
        let mut plan = Plan::new(tiny.gguf());
        plan.memory(elsewhere);
        let error = plan.read().err().unwrap();
        assert!(matches!(error, ReadError::Outside), "{error}");
        let mut plan = Plan::new(tiny.gguf());
        plan.gpu(gpu, elsewhere).unwrap();
        let error = plan.read().err().unwrap();
        assert!(matches!(error, ReadError::Outside), "{error}");
    }
}

/// The weights read into memory are page-locked when a GPU of CUDA's or HIP's takes part in the plan or the plan
/// locks them for one, so it copies straight from them; without one they are left as they are.
#[test]
fn weights_in_memory_are_locked_when_a_gpu_takes_part() {
    for gpu in capturing_in_turn() {
        let tiny = Reference::open("tiny.gguf");
        let [memory, on_gpu] =
            ["output.weight", "blk.0.attn_q_a.weight"].map(|name| tiny.matrix(name));
        for (takes_part, locks) in [(false, false), (true, false), (false, true)] {
            let mut plan = Plan::new(tiny.gguf());
            let planned = plan.memory(memory);
            if takes_part {
                plan.gpu(gpu, on_gpu).unwrap();
            }
            if locks {
                plan.lock_for(gpu);
            }
            let weights = plan.read().unwrap().take(planned);
            let bytes = weights.in_memory().unwrap().bytes();
            assert_eq!(gpu.is_locked(bytes), takes_part || locks);
        }
    }
}

/// Weights that fit in what is free are read, and those that do not are refused with both amounts;
/// the buffers never take more than is left beside the weights.
#[test]
fn weights_that_do_not_fit_in_memory_are_refused() {
    let gib = |gib: usize| Bytes(gib << 30);
    assert!(fits(gib(6), Some(gib(6))).is_ok());
    assert!(fits(gib(6), None).is_ok());
    let error = fits(gib(7), Some(gib(6))).unwrap_err().to_string();
    assert!(
        error.contains("7.0 GiB") && error.contains("6.0 GiB"),
        "{error}"
    );
    assert_eq!(buffers(gib(64), gib(6), Some(gib(6))), Bytes(0));
    assert_eq!(buffers(gib(64), gib(6), Some(gib(14))), gib(1));
    assert_eq!(buffers(gib(32), gib(6), Some(gib(100))), gib(1));
}

#[test]
#[should_panic(expected = "once")]
fn planned_weights_are_taken_once() {
    let tiny = Reference::open("tiny.gguf");
    let mut plan = Plan::new(tiny.gguf());
    let planned = plan.memory(tiny.matrix("output.weight"));
    let mut placed = plan.read().unwrap();
    placed.take(planned);
    placed.take(planned);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// However the reads split the matrices and whichever go where, the reads of a load tell its
    /// progress each byte once it is in place, those in memory and those on the GPU apart, and that
    /// they lock the memory for the GPU last. Told ahead or not, what a read is to bring is told once.
    #[test]
    fn a_read_tells_each_byte_it_places(
        architecture in architecture(),
        chunks in 1..=4usize,
        gap in 0..=1usize,
        readers in 1..=3usize,
        on_gpu in proptest::array::uniform4(any::<bool>()),
        reads in 1..=2usize,
        ahead: bool,
    ) {
        let gpu = gpu_of(architecture);
        let progress = Arc::new(LoadProgress::default());
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf");
        let files: Vec<ModelFiles> = (0..reads)
            .map(|_| ModelFiles::open(&path).unwrap().telling(Arc::clone(&progress)))
            .collect();
        let names = [
            "blk.0.attn_q_a.weight",
            "blk.1.ffn_down_shexp.weight",
            "output.weight",
            "blk.2.attn_kv.weight",
        ];
        let matrices = |gguf| {
            names.map(|name| {
                let tensor = ModelFiles::tensor(gguf, name).unwrap();
                Matrix::new(tensor.kind, tensor.shape.dims(), tensor.mapped().unwrap()).unwrap()
            })
        };
        let sizes = Sizes {
            chunk: chunks * unit(),
            gap: gap * unit(),
        };
        let readers = Readers(readers.try_into().unwrap());
        for gguf in &files {
            let mut plan = Plan::new(gguf);
            let before = progress.snapshot().read.total;
            for (m, &on) in matrices(gguf).iter().zip(&on_gpu) {
                if on {
                    plan.gpu(gpu, *m).unwrap();
                } else {
                    plan.memory(*m);
                }
            }
            if ahead {
                plan.expect();
                prop_assert!(progress.snapshot().read.total > before);
            }
            plan.read_with(sizes, readers).unwrap();
        }
        let placed = |gpu: bool| {
            let bytes = (matrices(&files[0]).into_iter().zip(&on_gpu))
                .filter(|(_, on)| **on == gpu)
                .map(|(m, _)| m.bytes().len());
            let bytes = Bytes(reads * bytes.sum::<usize>());
            Tally {
                done: bytes,
                total: bytes,
            }
        };
        let both = |one: Tally, other: Tally| Tally {
            done: Bytes(one.done.0 + other.done.0),
            total: Bytes(one.total.0 + other.total.0),
        };
        let told = progress.snapshot();
        prop_assert_eq!(told.memory, placed(false));
        prop_assert_eq!(told.read, both(placed(false), placed(true)));
        prop_assert_eq!(told.on_gpus(), placed(true));
        prop_assert!(told.gpus.keys().all(|&to| to == gpu.ordinal()));
        let locks = on_gpu.contains(&true) && on_gpu.contains(&false);
        let last = if locks { Phase::Locking } else { Phase::Reading };
        prop_assert_eq!(told.phase, last);
    }
}
