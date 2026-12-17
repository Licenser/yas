use super::{
    Choice, DECODED, Expert, ExpertBonus, ExpertId, KEPT_PICKS, Moe, MoveError, Pick, Picked,
    Picking, Picks, Prefetched, Router, Routes, STEP_TOKENS, Spare, Steps, Streamed, picks,
    prefetch_layers, sqrt_softplus, together_on,
};
use crate::deepseek41::config::Config;
use crate::deepseek41::fixture::{Reference, assert_close, onto};
use crate::deepseek41::load::Loader;
use crate::gguf::GgmlType;
use crate::gpu::{Arena, Bytes, CopyMemory, Gpu, SPAN_ALIGN, Tokens};
use crate::matrix::{Matrix, Resident};
use crate::quant::WeightType;
use crate::rows::{RowKernels, Score};
use crate::threads::crew;
use crate::weights::plan::{Plan, Planned, Readers};
use crate::weights::{Weights, read_in};
use cudarc::driver::CudaSlice;
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::subsequence;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, LazyLock, OnceLock};
use std::thread;

/// The GPU with the most memory, shared by the tests of this process.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

/// The kernels on [`GPU`].
static KERNELS: LazyLock<RowKernels<'static>> = LazyLock::new(|| RowKernels::new(&GPU).unwrap());

/// The shared expert of `moe`.
fn shared_of<'m, 'a>(moe: &'m Moe<'a>) -> &'m Expert<'a> {
    moe.shared.as_ref().expect("a shared expert")
}

/// Layer `layer` of the tiny model, its routed experts still in the model's file.
fn mapped<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Moe<'a> {
    Loader::new(tiny.gguf(), config.clone()).moe(layer).unwrap()
}

/// Layer `layer` of the tiny model, its weights read into memory.
fn layer<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Moe<'a> {
    let mut moe = mapped(tiny, config, layer);
    let (always, routed) = moe.weights_mut();
    read_in(tiny.gguf(), always.chain(routed.flatten())).unwrap();
    moe
}

#[test]
fn the_loader_limits_routed_and_shared_experts_apart() {
    let tiny = Reference::open("tiny.gguf");
    let mut config = tiny.config();
    let routed = config.layers[0].swiglu_limit;
    config.layers[0].shared_swiglu_limit = routed + 1.0;
    let moe = Loader::new(tiny.gguf(), config).moe(0).unwrap();
    let limits: Vec<u32> = moe.experts.iter().map(|e| e.limit.to_bits()).collect();
    assert_eq!(limits, vec![routed.to_bits(); moe.experts.len()]);
    assert_eq!(shared_of(&moe).limit.to_bits(), (routed + 1.0).to_bits());
}

#[test]
fn routes_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = Reference::open("moe.gguf");
    for i in 0..config.layers.len() {
        let routes = layer(&tiny, &config, i)
            .router
            .route(&reference.floats(&format!("moe.{i}.input")));
        let experts: Vec<ExpertId> = routes.iter().flatten().map(|c| c.expert).collect();
        let want: Vec<ExpertId> = reference
            .ints(&format!("moe.{i}.experts"))
            .into_iter()
            .map(|e| ExpertId(usize::try_from(e).unwrap()))
            .collect();
        assert_eq!(experts, want, "layer {i} experts");
        let weights: Vec<f32> = routes.iter().flatten().map(|c| c.weight).collect();
        assert_close(
            &weights,
            &reference.floats(&format!("moe.{i}.weights")),
            1e-6,
            "weights",
        );
    }
}

#[test]
fn outputs_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = Reference::open("moe.gguf");
    for i in 0..config.layers.len() {
        let input = reference.floats(&format!("moe.{i}.input"));
        let mut out = vec![0.0; input.len()];
        layer(&tiny, &config, i).apply(&input, &mut out);
        assert_close(
            &out,
            &reference.floats(&format!("moe.{i}.output")),
            2e-6,
            &format!("layer {i}"),
        );
    }
}

#[test]
fn experts_on_the_gpu_give_the_references_outputs() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = Reference::open("moe.gguf");
    for i in 0..config.layers.len() {
        let mut moe = mapped(&tiny, &config, i);
        let (always, routed) = moe.weights_mut();
        let mut weights: Vec<&mut Weights> = always.chain(routed.flatten()).collect();
        let mut plan = Plan::new(tiny.gguf());
        let planned: Vec<Planned> = (weights.iter())
            .map(|weights| plan.gpu(&GPU, weights.mapped().unwrap()).unwrap())
            .collect();
        let mut placed = plan.read(Readers::default()).unwrap();
        for (weights, planned) in weights.iter_mut().zip(planned) {
            **weights = placed.take(planned);
        }
        let input = reference.floats(&format!("moe.{i}.input"));
        let mut out = vec![0.0; input.len()];
        moe.apply(&input, &mut out);
        assert_close(
            &out,
            &reference.floats(&format!("moe.{i}.output")),
            2e-6,
            &format!("layer {i}"),
        );
    }
}

/// The GPU's feed-forward layer gives the reference's outputs wherever the routed experts are:
/// layer 0 keeps them all in memory, layer 1 has them all on the GPU, the others some of each. A
/// chunk's experts in memory pass through the GPU, and a single token's run on the host.
#[test]
fn layers_on_the_gpu_give_the_references_outputs() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let kernels = RowKernels::new(&GPU).unwrap();
    let reference = Reference::open("moe.gguf");
    for i in 0..config.layers.len() {
        let mut moe = layer(&tiny, &config, i);
        let (always, routed) = moe.weights_mut();
        for weights in always {
            onto(weights, &GPU);
        }
        for (e, expert) in routed.enumerate() {
            if i == 1 || (i > 1 && (e + i) % 3 != 0) {
                for weights in expert {
                    onto(weights, &GPU);
                }
            }
        }
        let input = reference.floats(&format!("moe.{i}.input"));
        let want = reference.floats(&format!("moe.{i}.output"));
        let run = |x: &[f32]| {
            let got = moe.apply_on_gpu(&kernels, &GPU.upload(x).unwrap(), None);
            GPU.download(&got.unwrap().0).unwrap()
        };
        assert_close(&run(&input), &want, 2e-6, &format!("layer {i}"));
        // Three copies of the tokens are a chunk, whose rows the host fetches by token.
        let chunk = |x: &[f32]| x.repeat(3);
        let (thrice, wanted) = (chunk(&input), chunk(&want));
        assert_close(&run(&thrice), &wanted, 2e-6, &format!("layer {i}, a chunk"));
        let tokens = input
            .chunks_exact(config.dim)
            .zip(want.chunks_exact(config.dim));
        for (t, (input, want)) in tokens.enumerate() {
            assert_close(&run(input), want, 2e-6, &format!("layer {i}, token {t}"));
        }
    }
}

/// Layer `layer` of the tiny model as a model places it: the weights every token needs and the
/// experts `on_gpu` picks on the GPU, those back to back in an arena of their size, which it
/// gives; the other experts in memory page-locked for it.
fn placed<'a>(
    tiny: &'a Reference,
    config: &Config,
    layer: usize,
    on_gpu: impl Fn(usize) -> bool,
) -> (Moe<'a>, Arena) {
    let mut moe = mapped(tiny, config, layer);
    let (always, routed) = moe.weights_mut();
    let mut plan = Plan::new(tiny.gguf());
    let mut weights: Vec<(&mut Weights, Planned)> = (always)
        .map(|weights| {
            let planned = plan.gpu(&GPU, weights.mapped().unwrap()).unwrap();
            (weights, planned)
        })
        .collect();
    let routed: Vec<[&mut Weights; 3]> = routed.collect();
    let sizes = |expert: &[&mut Weights; 3]| {
        expert
            .each_ref()
            .map(|w| Bytes(w.mapped().unwrap().bytes().len()))
    };
    let span = (routed.iter().enumerate())
        .filter(|(e, _)| on_gpu(*e))
        .map(|(_, expert)| Arena::span(sizes(expert)).0)
        .sum();
    let mut arena = GPU.arena(Bytes(span)).unwrap();
    for (e, expert) in routed.into_iter().enumerate() {
        let matrices = expert.each_ref().map(|w| w.mapped().unwrap());
        let places = if on_gpu(e) {
            let copies = arena.place(&matrices).unwrap().unwrap();
            let mut copies = copies.into_iter();
            matrices.map(|matrix| plan.gpu_in(&GPU, matrix, copies.next().unwrap()))
        } else {
            matrices.map(|matrix| plan.memory(matrix))
        };
        weights.extend(expert.into_iter().zip(places));
    }
    let mut read = plan.read(Readers::default()).unwrap();
    for (weights, planned) in weights {
        *weights = read.take(planned);
    }
    (moe, arena)
}

/// Experts that leave the GPU for memory, and others that come onto it in their stead, give the
/// reference's outputs, a chunk's and each token's.
#[test]
fn experts_moved_off_and_onto_the_gpu_give_the_references_outputs() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = Reference::open("moe.gguf");
    let mut spare = Spare::default();
    for i in 0..config.layers.len() {
        let (mut moe, mut arena) = placed(&tiny, &config, i, |e| e % 2 == 0);
        for p in 0..config.moe.experts / 2 {
            moe.evict(&GPU, ExpertId(2 * p), &mut spare, &mut arena)
                .unwrap();
            moe.admit(&GPU, ExpertId(2 * p + 1), &mut spare, &mut arena)
                .unwrap();
        }
        let on: Vec<ExpertId> = moe.on(&GPU).collect();
        let odd: Vec<ExpertId> = (0..config.moe.experts / 2)
            .map(|p| ExpertId(2 * p + 1))
            .collect();
        assert_eq!(on, odd, "layer {i}");
        let input = reference.floats(&format!("moe.{i}.input"));
        let want = reference.floats(&format!("moe.{i}.output"));
        let run = |x: &[f32]| {
            let got = moe.apply_on_gpu(&KERNELS, &GPU.upload(x).unwrap(), None);
            GPU.download(&got.unwrap().0).unwrap()
        };
        assert_close(&run(&input), &want, 2e-6, &format!("layer {i}"));
        let tokens = input
            .chunks_exact(config.dim)
            .zip(want.chunks_exact(config.dim));
        for (t, (input, want)) in tokens.enumerate() {
            assert_close(&run(input), want, 2e-6, &format!("layer {i}, token {t}"));
        }
    }
}

/// Experts of large and small matrices, alternating, in memory that is not page-locked.
fn two_sizes(seed: u64) -> Moe<'static> {
    let kinds = |e: usize| [[GgmlType::Q8_0, GgmlType::IQ1_M][e % 2]; 3];
    layer_of(seed, 256, kinds, |weights| weights)
}

/// A router that scores by softmax picks on the host the experts it picks on the GPU, each weighed
/// by its share of all the experts' scores.
#[test]
fn softmax_routes_are_the_gpus() {
    let mut rng = StdRng::seed_from_u64(17);
    let (experts, used) = (256, 8);
    let project = Matrix::new(GgmlType::F32, &[1, 256], &[0; 4 * 256]).unwrap();
    let picking = Picking {
        score: Score::Softmax,
        used,
        scale: 1.0,
        normalize: false,
    };
    let project = Weights::Host(Resident::copy(project));
    let router = Router::new(project, vec![0.0; experts], picking);
    let logits: Vec<f32> = (0..3 * experts)
        .map(|_| rng.random_range(-12.0..12.0))
        .collect();
    let want = router.routes(&logits);
    let got = (router.routes_on_gpu(&KERNELS, &GPU.upload(&logits).unwrap()))
        .and_then(Routes::choices)
        .unwrap();
    for ((got, want), logits) in got.iter().zip(&want).zip(logits.chunks_exact(experts)) {
        assert_eq!(ids(got), ids(want));
        let total: f64 = logits.iter().map(|l| f64::from(*l).exp()).sum();
        for (got, want) in got.iter().zip(want) {
            let share = f64::from(logits[want.expert.0]).exp() / total;
            assert!((f64::from(got.weight) - share).abs() < 1e-6);
            assert!((f64::from(want.weight) - share).abs() < 1e-6);
        }
    }
}

/// Experts without a shared one add their outputs to the output they are given, a token's, a few
/// tokens' and a chunk's, whether they run on the GPU or on the host.
#[test]
fn experts_add_to_the_output_they_are_given() {
    let mut rng = StdRng::seed_from_u64(23);
    let drawn = |off: fn(usize) -> bool| on_gpu_but(grouped_layer(5, GgmlType::Q8_0), off);
    for off in [|_| false, |e| e % 2 == 0, |_| true] {
        let (with, mut without) = (drawn(off), drawn(off));
        let shared = without.shared.take().unwrap();
        let dim = with.router.project.cols();
        for tokens in [1, 3, 40] {
            let x: Vec<f32> = (0..tokens * dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let x = GPU.upload(&x).unwrap();
            let want = with.apply_on_gpu(&KERNELS, &x, None).unwrap().0;
            let mut early = without.start_on_gpu(&KERNELS, (&x).into()).unwrap();
            early.add_to(shared.alone_on_gpu(&KERNELS, (&x).into()).unwrap());
            let got = (without.finish_on_gpu(&KERNELS, (&x).into(), early, None)).unwrap();
            let [got, want] = [&got.0, &want].map(|out| GPU.download(out).unwrap());
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{tokens} tokens");
        }
    }
}

/// The bytes expert `e` of `moe`, in memory, takes in an arena.
fn span(moe: &Moe, e: usize) -> Bytes {
    Arena::span(
        moe.experts[e]
            .in_memory()
            .unwrap()
            .map(|m| Bytes(m.bytes().len())),
    )
}

/// Experts that leave the GPU keep their bytes, in places freed by experts of their matrices'
/// shapes or else in memory mapped for them; memory the GPU has not locked frees no places.
#[test]
fn experts_off_the_gpu_take_free_places_of_their_shapes_or_new_memory() {
    let mut moe = two_sizes(11);
    let bytes = |moe: &Moe, e: usize| -> Vec<Vec<u8>> {
        let residents = moe.experts[e].residents().unwrap();
        residents
            .iter()
            .map(|r| r.matrix().bytes().to_vec())
            .collect()
    };
    let originals = [bytes(&moe, 0), bytes(&moe, 1)];
    let [even, odd] = originals
        .each_ref()
        .map(|b| b.iter().map(Vec::len).sum::<usize>());
    assert_ne!(even, odd);
    let mut arena = GPU.arena(Bytes(span(&moe, 0).0 + span(&moe, 1).0)).unwrap();
    let mut spare = Spare::default();
    for e in [0, 1] {
        moe.admit(&GPU, ExpertId(e), &mut spare, &mut arena)
            .unwrap();
    }
    moe.evict(&GPU, ExpertId(1), &mut spare, &mut arena)
        .unwrap();
    assert_eq!(spare.mapped(), Bytes(odd));
    moe.admit(&GPU, ExpertId(1), &mut spare, &mut arena)
        .unwrap();
    moe.evict(&GPU, ExpertId(0), &mut spare, &mut arena)
        .unwrap();
    assert_eq!(spare.mapped(), Bytes(odd + even));
    moe.evict(&GPU, ExpertId(1), &mut spare, &mut arena)
        .unwrap();
    assert_eq!(spare.mapped(), Bytes(odd + even));
    assert_eq!(moe.on(&GPU).count(), 0);
    assert_eq!(
        arena.holes().free(),
        Bytes(span(&moe, 0).0 + span(&moe, 1).0)
    );
    for (e, original) in originals.iter().enumerate() {
        assert_eq!(&bytes(&moe, e), original, "expert {e}");
    }
}

/// An expert of small matrices that comes onto the GPU into the range a large expert left gives
/// the outputs a fresh copy of it gives, a token's and a chunk's.
#[test]
fn a_small_expert_in_a_large_experts_range_gives_a_fresh_copys_outputs() {
    let mut moe = two_sizes(12);
    let (large, small) = (span(&moe, 0), span(&moe, 1));
    let mut arena = GPU.arena(large).unwrap();
    // SAFETY: the expert's memory outlives the copies, done below.
    let fresh = unsafe { moe.experts[1].copied(&GPU) }.unwrap();
    GPU.synchronize().unwrap();
    let mut spare = Spare::default();
    moe.admit(&GPU, ExpertId(0), &mut spare, &mut arena)
        .unwrap();
    moe.evict(&GPU, ExpertId(0), &mut spare, &mut arena)
        .unwrap();
    moe.admit(&GPU, ExpertId(1), &mut spare, &mut arena)
        .unwrap();
    let range = arena.range(moe.experts[1].matrices_on(&GPU).unwrap());
    assert_eq!(range, Some(0..small.0));
    assert_eq!(outputs(&moe.experts[1], 12), outputs(&fresh, 12));
}

/// The outputs on the GPU of `expert`, `dim` 256 wide, for a token and for a chunk of eight drawn
/// from `seed`.
fn outputs(expert: &Expert, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(seed);
    [1, 8]
        .map(|tokens| {
            let x: Vec<f32> = (0..tokens * 256)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let (x, weights) = (
                GPU.upload(&x).unwrap(),
                GPU.upload(&vec![0.5; tokens]).unwrap(),
            );
            let out = expert
                .apply_on_gpu(&KERNELS, &x, &weights.slice(..))
                .unwrap();
            GPU.download(&out).unwrap()
        })
        .to_vec()
}

/// An expert no hole holds, though the arena's free bytes would, comes onto the GPU once the arena
/// is compacted; it and the expert compaction slid by less than its span give fresh copies' outputs.
#[test]
fn an_expert_comes_into_a_compacted_arena_and_both_give_fresh_copies_outputs() {
    let (large, small) = (GgmlType::Q8_0, GgmlType::IQ1_M);
    let mixes = [
        [large, small, small],
        [large; 3],
        [large, small, small],
        [large, large, small],
    ];
    let kinds = |e: usize| mixes[e % 4];
    let mut moe = layer_of(14, 256, kinds, |weights| weights);
    let spans = [0, 1, 2, 3].map(|e| span(&moe, e).0);
    assert!(spans[0] < spans[3] && spans[3] <= 2 * spans[0] && spans[0] < spans[1]);
    let mut arena = GPU.arena(Bytes(spans[0] + spans[1] + spans[2])).unwrap();
    // SAFETY: the experts' memory outlives the copies, done below.
    let fresh = [1, 3].map(|e| unsafe { moe.experts[e].copied(&GPU) }.unwrap());
    GPU.synchronize().unwrap();
    let mut spare = Spare::default();
    for e in [0, 1, 2] {
        moe.admit(&GPU, ExpertId(e), &mut spare, &mut arena)
            .unwrap();
    }
    for e in [0, 2] {
        moe.evict(&GPU, ExpertId(e), &mut spare, &mut arena)
            .unwrap();
    }
    let refused = moe.admit(&GPU, ExpertId(3), &mut spare, &mut arena);
    assert!(matches!(refused, Err(MoveError::NoRoom)), "{refused:?}");
    let moved = arena.compact(&GPU, moe.matrices_on_mut(&GPU)).unwrap();
    assert_eq!(moved, Bytes(spans[1]));
    moe.admit(&GPU, ExpertId(3), &mut spare, &mut arena)
        .unwrap();
    let ranges = [1, 3].map(|e| arena.range(moe.experts[e].matrices_on(&GPU).unwrap()));
    let ends = [spans[1], spans[1] + spans[3]];
    assert_eq!(ranges, [Some(0..ends[0]), Some(ends[0]..ends[1])]);
    for (e, fresh) in [1, 3].into_iter().zip(&fresh) {
        assert_eq!(
            outputs(&moe.experts[e], 14),
            outputs(fresh, 14),
            "expert {e}"
        );
    }
}

/// An expert no hole of the arena holds stays in memory, and the holes stay for an expert they
/// hold.
#[test]
fn an_expert_no_hole_holds_stays_in_memory() {
    let mut moe = two_sizes(13);
    let mut arena = GPU.arena(span(&moe, 1)).unwrap();
    let mut spare = Spare::default();
    moe.admit(&GPU, ExpertId(1), &mut spare, &mut arena)
        .unwrap();
    moe.evict(&GPU, ExpertId(1), &mut spare, &mut arena)
        .unwrap();
    let refused = moe.admit(&GPU, ExpertId(0), &mut spare, &mut arena);
    assert!(matches!(refused, Err(MoveError::NoRoom)), "{refused:?}");
    assert!(moe.experts[0].residents().is_some() && moe.on(&GPU).count() == 0);
    moe.admit(&GPU, ExpertId(3), &mut spare, &mut arena)
        .unwrap();
    assert_eq!(moe.on(&GPU).collect::<Vec<_>>(), [ExpertId(3)]);
}

/// Layers whose experts stream to the GPU give the reference's outputs, whichever of the experts
/// are copied ahead and which once the routes pick them.
#[test]
fn layers_streaming_their_experts_give_the_references_outputs() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let kernels = RowKernels::new(&GPU).unwrap();
    let reference = Reference::open("moe.gguf");
    let choices: [fn(usize) -> bool; 3] = [|_| true, |e| e % 2 == 0, |_| false];
    for i in 0..config.layers.len() {
        let mut moe = layer(&tiny, &config, i);
        for weights in moe.weights_mut().0 {
            onto(weights, &GPU);
        }
        let streamed: Vec<ExpertId> = moe.streamed(&GPU).collect();
        assert_eq!(streamed.len(), moe.experts.len(), "layer {i}");
        let bytes: usize = (moe.experts.iter())
            .flat_map(|expert| expert.in_memory().unwrap())
            .map(|matrix| matrix.bytes().len() + SPAN_ALIGN)
            .sum();
        let [mut ahead, mut routed] = [(); 2].map(|()| CopyMemory::new(&GPU, bytes).unwrap());
        let input = GPU
            .upload(&reference.floats(&format!("moe.{i}.input")))
            .unwrap();
        let want = reference.floats(&format!("moe.{i}.output"));
        for (c, copied_ahead) in choices.iter().enumerate() {
            let ids: Vec<ExpertId> = streamed
                .iter()
                .copied()
                .filter(|id| copied_ahead(id.0))
                .collect();
            let prefetched = moe.prefetch(&GPU, ids.iter().copied(), &mut ahead).unwrap();
            let copies: Vec<ExpertId> = (prefetched.experts.iter().enumerate())
                .filter(|(_, copy)| copy.is_some())
                .map(|(id, _)| ExpertId(id))
                .collect();
            assert_eq!(copies, ids, "layer {i}, choice {c}");
            let streamed = Streamed {
                ahead: &prefetched,
                kept: None,
                routed: Some(&mut routed),
            };
            let got = moe
                .apply_on_gpu(&kernels, &input, Some(streamed))
                .unwrap()
                .0;
            let got = GPU.download(&got).unwrap();
            assert_close(&got, &want, 2e-6, &format!("layer {i}, choice {c}"));
        }
    }
}

/// Layers whose experts are copied ahead together, into one memory, give the reference's outputs.
#[test]
fn layers_copied_ahead_together_give_the_references_outputs() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let kernels = RowKernels::new(&GPU).unwrap();
    let reference = Reference::open("moe.gguf");
    let layers: Vec<Moe> = (0..config.layers.len())
        .map(|i| {
            let mut moe = layer(&tiny, &config, i);
            for weights in moe.weights_mut().0 {
                onto(weights, &GPU);
            }
            moe
        })
        .collect();
    let picked = |i: usize| (0..layers[i].experts.len()).filter(move |e| (e + i).is_multiple_of(2));
    let ids: Vec<Vec<ExpertId>> = (0..layers.len())
        .map(|i| picked(i).map(ExpertId).collect())
        .collect();
    let bytes: usize = (layers.iter().flat_map(|moe| &moe.experts))
        .flat_map(|expert| expert.in_memory().unwrap())
        .map(|matrix| matrix.bytes().len() + SPAN_ALIGN)
        .sum();
    let [mut ahead, mut routed] = [(); 2].map(|()| CopyMemory::new(&GPU, bytes).unwrap());
    let named: Vec<(&Moe, Vec<ExpertId>)> = layers.iter().zip(ids.clone()).collect();
    let prefetched = prefetch_layers(&GPU, &named, &mut ahead).unwrap();
    for (i, (moe, prefetched)) in layers.iter().zip(&prefetched).enumerate() {
        let copies: Vec<ExpertId> = (prefetched.experts.iter().enumerate())
            .filter(|(_, copy)| copy.is_some())
            .map(|(id, _)| ExpertId(id))
            .collect();
        assert_eq!(copies, ids[i], "layer {i}");
        let input = GPU
            .upload(&reference.floats(&format!("moe.{i}.input")))
            .unwrap();
        let streamed = Streamed {
            ahead: prefetched,
            kept: None,
            routed: Some(&mut routed),
        };
        let got = moe
            .apply_on_gpu(&kernels, &input, Some(streamed))
            .unwrap()
            .0;
        let want = reference.floats(&format!("moe.{i}.output"));
        assert_close(
            &GPU.download(&got).unwrap(),
            &want,
            2e-6,
            &format!("layer {i}"),
        );
    }
}

/// `rows` rows of `cols` values of `kind`, in random blocks whose scales lie within ±0.01.
fn drawn(kind: GgmlType, rows: usize, cols: usize, rng: &mut StdRng) -> Weights<'static> {
    let layout = kind.layout().unwrap();
    let mut bytes = vec![0; rows * cols / layout.block * layout.bytes];
    rng.fill(&mut bytes[..]);
    for block in bytes.chunks_exact_mut(layout.bytes) {
        let scale = f16::from_f32(rng.random_range(-0.01..0.01)).to_bits();
        match kind {
            GgmlType::Q8_0 | GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ3_S => {
                block[..2].copy_from_slice(&scale.to_le_bytes());
            }
            // The scale's four nibbles top the block's last four 16-bit words.
            GgmlType::IQ1_M => {
                for i in 0..4 {
                    let at = 48 + 2 * i;
                    let word = u16::from_le_bytes([block[at], block[at + 1]]) & 0x0FFF;
                    let word = word | (scale >> (4 * i) & 0xF) << 12;
                    block[at..at + 2].copy_from_slice(&word.to_le_bytes());
                }
            }
            other => panic!("no scales known for {other:?}"),
        }
    }
    let matrix = Matrix::new(kind, &[cols as u64, rows as u64], &bytes).unwrap();
    Weights::Host(Resident::copy(matrix))
}

/// `weights` read in, decoded to an `F32` matrix.
fn decoded(weights: Weights<'static>) -> Weights<'static> {
    let Weights::Host(host) = weights else {
        panic!("weights read in");
    };
    let matrix = host.matrix();
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let mut values = vec![0.0; rows * cols];
    for (r, row) in values.chunks_exact_mut(cols).enumerate() {
        matrix.row(r, row);
    }
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let matrix = Matrix::new(GgmlType::F32, &[cols as u64, rows as u64], &bytes).unwrap();
    Weights::Host(Resident::copy(matrix))
}

/// A layer of eight experts of `kind` matrices drawn from `seed`, wide enough for the GPU to group
/// their tokens, read into memory.
fn grouped_layer(seed: u64, kind: GgmlType) -> Moe<'static> {
    grouped_layer_as(seed, kind, |weights| weights)
}

/// [`grouped_layer`] with each expert matrix passed through `map`.
fn grouped_layer_as(
    seed: u64,
    kind: GgmlType,
    map: fn(Weights<'static>) -> Weights<'static>,
) -> Moe<'static> {
    let dim = 128.max(kind.layout().unwrap().block);
    layer_of(seed, dim, |_| [kind; 3], map)
}

/// A layer of eight experts `dim` wide drawn from `seed`, expert `e`'s gate, up and down of the
/// types `kinds(e)` gives, the shared expert's those of `kinds(8)`, each read into memory and
/// passed through `map`.
fn layer_of<'a>(
    seed: u64,
    dim: usize,
    kinds: impl Fn(usize) -> [GgmlType; 3],
    map: fn(Weights<'static>) -> Weights<'static>,
) -> Moe<'a> {
    let mut rng = StdRng::seed_from_u64(seed);
    let (hidden, experts) = (256, 8);
    let picking = Picking {
        score: Score::SqrtSoftplus,
        used: 2,
        scale: 1.5,
        normalize: true,
    };
    let scores: Vec<u8> = (0..experts * dim)
        .flat_map(|_| rng.random_range(-0.1_f32..0.1).to_le_bytes())
        .collect();
    let project = Matrix::new(GgmlType::F32, &[dim as u64, experts as u64], &scores).unwrap();
    let router = Router::new(
        Weights::Host(Resident::copy(project)),
        vec![0.0; experts],
        picking,
    );
    let mut expert = |e: usize| {
        let [gate, up, down] = kinds(e);
        let [gate, up] = [gate, up].map(|kind| map(drawn(kind, hidden, dim, &mut rng)));
        Expert::new(gate, up, map(drawn(down, dim, hidden, &mut rng)), 0.0)
    };
    let picked = (0..experts).map(&mut expert).collect();
    Moe::new(router, picked, Some(expert(experts)))
}

/// Experts the GPU groups give, read into memory and streamed to it, whichever of them are copied
/// ahead and which once the routes pick them, the outputs they give kept on the GPU, up to the
/// order their outputs add in.
#[test]
fn layers_streaming_grouped_experts_give_the_outputs_of_experts_on_the_gpu() {
    for kind in [GgmlType::Q8_0, GgmlType::IQ1_M] {
        streamed_grouped_experts_give_those_on_the_gpu(kind);
    }
}

/// [`layers_streaming_grouped_experts_give_the_outputs_of_experts_on_the_gpu`] for experts of `kind`.
fn streamed_grouped_experts_give_those_on_the_gpu(kind: GgmlType) {
    let kernels = RowKernels::new(&GPU).unwrap();
    let mut rng = StdRng::seed_from_u64(8);
    let (seed, tokens) = (9, 40);
    let mut kept = grouped_layer(seed, kind);
    let (always, routed) = kept.weights_mut();
    for weights in always.chain(routed.flatten()) {
        onto(weights, &GPU);
    }
    let mut moe = grouped_layer(seed, kind);
    for weights in moe.weights_mut().0 {
        onto(weights, &GPU);
    }
    let dim = moe.router.project.cols();
    let x: Vec<f32> = (0..tokens * dim)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let x = GPU.upload(&x).unwrap();
    let want = GPU
        .download(&kept.apply_on_gpu(&kernels, &x, None).unwrap().0)
        .unwrap();
    let streamed: Vec<ExpertId> = moe.streamed(&GPU).collect();
    assert_eq!(streamed.len(), moe.experts.len());
    let bytes: usize = (moe.experts.iter())
        .flat_map(|expert| expert.in_memory().unwrap())
        .map(|matrix| matrix.bytes().len() + SPAN_ALIGN)
        .sum();
    let [mut ahead, mut routed] = [(); 2].map(|()| CopyMemory::new(&GPU, bytes).unwrap());
    let choices: [fn(usize) -> bool; 3] = [|_| true, |e| e % 2 == 0, |_| false];
    for (c, copied_ahead) in choices.iter().enumerate() {
        let ids = streamed.iter().copied().filter(|id| copied_ahead(id.0));
        let prefetched = moe.prefetch(&GPU, ids, &mut ahead).unwrap();
        let streamed = Streamed {
            ahead: &prefetched,
            kept: None,
            routed: Some(&mut routed),
        };
        let got = moe.apply_on_gpu(&kernels, &x, Some(streamed)).unwrap().0;
        assert_close(
            &GPU.download(&got).unwrap(),
            &want,
            1e-5,
            &format!("{kind:?}, choice {c}"),
        );
    }
}

/// A layer's experts copied ahead, with no memory for the others its routes pick, run from their
/// copies for a single token and for many, giving the outputs of experts on the GPU.
#[test]
fn experts_copied_ahead_run_from_their_copies_for_any_tokens() {
    let kernels = RowKernels::new(&GPU).unwrap();
    let mut rng = StdRng::seed_from_u64(11);
    let (seed, kind) = (12, GgmlType::IQ1_M);
    let mut kept = grouped_layer(seed, kind);
    let (always, routed) = kept.weights_mut();
    for weights in always.chain(routed.flatten()) {
        onto(weights, &GPU);
    }
    let mut moe = grouped_layer(seed, kind);
    for weights in moe.weights_mut().0 {
        onto(weights, &GPU);
    }
    let bytes: usize = (moe.experts.iter())
        .flat_map(|expert| expert.in_memory().unwrap())
        .map(|matrix| matrix.bytes().len() + SPAN_ALIGN)
        .sum();
    let mut ahead = CopyMemory::new(&GPU, bytes).unwrap();
    let prefetched = moe.prefetch(&GPU, moe.streamed(&GPU), &mut ahead).unwrap();
    let dim = moe.router.project.cols();
    for tokens in [1, 40] {
        let x: Vec<f32> = (0..tokens * dim)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let x = GPU.upload(&x).unwrap();
        let want = GPU
            .download(&kept.apply_on_gpu(&kernels, &x, None).unwrap().0)
            .unwrap();
        let streamed = Streamed {
            ahead: &prefetched,
            kept: None,
            routed: None,
        };
        let got = moe.apply_on_gpu(&kernels, &x, Some(streamed)).unwrap().0;
        let got = GPU.download(&got).unwrap();
        assert_close(&got, &want, 1e-5, &format!("{tokens} tokens"));
    }
}

/// An expert copied over another's copy, whose matrices are as large, runs from it once the copies
/// are done, as when held on the GPU.
#[test]
fn experts_copied_over_another_copy_run_as_held_on_the_gpu() {
    let kernels = RowKernels::new(&GPU).unwrap();
    let mut rng = StdRng::seed_from_u64(13);
    let (seed, kind) = (14, GgmlType::IQ1_M);
    let mut kept = grouped_layer(seed, kind);
    let (always, routed) = kept.weights_mut();
    for weights in always.chain(routed.flatten()) {
        onto(weights, &GPU);
    }
    let mut moe = grouped_layer(seed, kind);
    for weights in moe.weights_mut().0 {
        onto(weights, &GPU);
    }
    let dim = moe.router.project.cols();
    let x: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
    let x = GPU.upload(&x).unwrap();
    let (want, picked) = kept.apply_on_gpu(&kernels, &x, None).unwrap();
    let want = GPU.download(&want).unwrap();
    // A picked expert goes over a second copy of the one after it.
    let promoted = picked[0].expert;
    let other = ExpertId((promoted.0 + 1) % moe.experts.len());
    let rest: Vec<ExpertId> = moe.streamed(&GPU).filter(|&id| id != promoted).collect();
    let bytes: usize = (moe.experts.iter())
        .flat_map(|expert| expert.in_memory().unwrap())
        .map(|matrix| matrix.bytes().len() + SPAN_ALIGN)
        .sum();
    let mut memory = CopyMemory::new(&GPU, 2 * bytes).unwrap();
    let layers = [(&moe, rest), (&moe, vec![other])];
    let [mut prefetched, mut spare]: [Prefetched; 2] = prefetch_layers(&GPU, &layers, &mut memory)
        .unwrap()
        .try_into()
        .unwrap();
    let old = spare.take(other).unwrap();
    prefetched.put(promoted, moe.copy_over(&GPU, promoted, old).unwrap());
    let marker = GPU.mark_copies().unwrap();
    while !marker.reached().unwrap() {
        thread::yield_now();
    }
    let streamed = Streamed {
        ahead: &prefetched,
        kept: None,
        routed: None,
    };
    let (got, _) = moe.apply_on_gpu(&kernels, &x, Some(streamed)).unwrap();
    assert_close(&GPU.download(&got).unwrap(), &want, 1e-5, "copied over");
}

/// Grouped experts of a type the GPU multiplies a whole block at a time in int8 give the outputs
/// of their decoded matrices on the host, within the rounding of their tokens to int8: 2% of the
/// outputs' norm, where losing one token's outputs of the 40 leaves them 16% off.
#[test]
fn grouped_experts_in_int8_give_the_outputs_of_their_decoded_matrices() {
    assert!(!GPU.halves(WeightType::IQ1_M), "IQ1_M multiplies in int8");
    let kernels = RowKernels::new(&GPU).unwrap();
    let mut rng = StdRng::seed_from_u64(10);
    let tokens = 40;
    let exact = grouped_layer_as(11, GgmlType::IQ1_M, decoded);
    let mut moe = grouped_layer(11, GgmlType::IQ1_M);
    let (always, routed) = moe.weights_mut();
    for weights in always.chain(routed.flatten()) {
        onto(weights, &GPU);
    }
    let dim = moe.router.project.cols();
    let x: Vec<f32> = (0..tokens * dim)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let ones = vec![1.0; tokens];
    // The routed experts' share: the outputs less the shared expert's, which runs alone.
    let (mut want, mut shared) = (vec![0.0; x.len()], vec![0.0; x.len()]);
    exact.apply(&x, &mut want);
    shared_of(&exact).apply(&x, &ones, &mut shared);
    let want: Vec<f32> = want.iter().zip(&shared).map(|(w, s)| w - s).collect();
    let input = GPU.upload(&x).unwrap();
    let got = moe.apply_on_gpu(&kernels, &input, None).unwrap().0;
    let ones = GPU.upload(&ones).unwrap();
    let shared = shared_of(&moe)
        .apply_on_gpu(&kernels, &input, &ones.slice(..))
        .unwrap();
    let (got, shared) = (GPU.download(&got).unwrap(), GPU.download(&shared).unwrap());
    let got: Vec<f32> = got.iter().zip(&shared).map(|(g, s)| g - s).collect();
    let off = off_by(&got, &want);
    assert!(off <= 0.02, "routed experts off by {off} of their norm");
}

/// How far `got` is from `want`, as a share of `want`'s norm.
fn off_by(got: &[f32], want: &[f32]) -> f64 {
    let norm = |values: &mut dyn Iterator<Item = f32>| {
        values.map(|v| f64::from(v).powi(2)).sum::<f64>().sqrt()
    };
    norm(&mut got.iter().zip(want).map(|(g, w)| g - w)) / norm(&mut want.iter().copied())
}

/// On each architecture, a chunk's experts of a width that the int8 kernels leave columns of give
/// the host's outputs, within the rounding of their activations to int8.
#[test]
fn experts_of_any_width_give_the_hosts_outputs() {
    let mut rng = StdRng::seed_from_u64(13);
    let (dim, tokens) = (160, 40);
    let x: Vec<f32> = (0..tokens * dim)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    for ordinal in Gpu::roomiest_of_each_architecture().unwrap() {
        let gpu = Gpu::new(ordinal).unwrap();
        let mut moe = layer_of(14, dim, |_| [GgmlType::Q8_0; 3], |weights| weights);
        let mut want = vec![0.0; x.len()];
        moe.apply(&x, &mut want);
        let (always, routed) = moe.weights_mut();
        for weights in always.chain(routed.flatten()) {
            onto(weights, &gpu);
        }
        let kernels = RowKernels::new(&gpu).unwrap();
        let got = moe.apply_on_gpu(&kernels, &gpu.upload(&x).unwrap(), None);
        let got = gpu.download(&got.unwrap().0).unwrap();
        let off = off_by(&got, &want);
        assert!(off <= 0.02, "off by {off} of their norm on {gpu:?}");
    }
}

/// `moe` with its router, its shared expert and its routed experts on the GPU, but the routed
/// experts `off` names.
fn on_gpu_but(mut moe: Moe<'static>, off: impl Fn(usize) -> bool) -> Moe<'static> {
    let (always, routed) = moe.weights_mut();
    for weights in always {
        onto(weights, &GPU);
    }
    for (e, expert) in routed.enumerate() {
        if !off(e) {
            for weights in expert {
                onto(weights, &GPU);
            }
        }
    }
    moe
}

/// A single token's picks of the experts of `picked` with their weights.
fn token_picks(picked: &[(usize, f32)]) -> Vec<Pick> {
    (picked.iter())
        .map(|&(e, weight)| (ExpertId(e), 0, weight))
        .collect()
}

/// The bits of `start` plus the weighted outputs of the experts of `groups` for the single token
/// `x`: the experts run together, and each alone.
fn together_and_alone(moe: &Moe, x: &[f32], start: &[f32], groups: &[&[Pick]]) -> [Vec<u32>; 2] {
    let x = GPU.upload(x).unwrap();
    let on = |id: ExpertId| &moe.experts[id.0];
    let mut together = GPU.upload(start).unwrap();
    (moe.single_grouped_on_gpu(&KERNELS, (&x).into(), groups, on, &mut together)).unwrap();
    let mut alone = GPU.upload(start).unwrap();
    (moe.each_on_gpu(&KERNELS, &x, groups, on, &mut alone)).unwrap();
    [together, alone].map(|out| {
        let floats = GPU.download(&out).unwrap();
        floats.iter().map(|v| v.to_bits()).collect()
    })
}

/// A single token's experts on the GPU run together and add the floats each adds alone, with
/// matrices of one type, with a type for each step and with a type for each expert.
#[test]
fn a_single_tokens_experts_together_add_the_floats_of_each_alone() {
    let mut rng = StdRng::seed_from_u64(16);
    let steps = |_| [GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::IQ1_M];
    let each = |e| [[GgmlType::Q8_0, GgmlType::IQ1_M, GgmlType::IQ3_S][e % 3]; 3];
    let layers = [
        grouped_layer(17, GgmlType::Q8_0),
        grouped_layer(17, GgmlType::IQ1_M),
        layer_of(17, 256, steps, |weights| weights),
        layer_of(17, 256, each, |weights| weights),
    ];
    let picks = token_picks(&[(0, 0.7), (2, 0.4), (3, 1.1), (7, 0.2)]);
    let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
    for (l, moe) in layers.into_iter().enumerate() {
        let moe = on_gpu_but(moe, |_| false);
        let dim = moe.router.project.cols();
        let [x, start] = [(); 2].map(|()| {
            (0..dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect::<Vec<f32>>()
        });
        assert!(
            together_on(&GPU, &groups, |id| &moe.experts[id.0]),
            "layer {l}"
        );
        let [together, alone] = together_and_alone(&moe, &x, &start, &groups);
        assert_eq!(together, alone, "layer {l}");
    }
}

/// A single token's experts run alone when one of them is not on the GPU; without it, as a pass
/// runs it on the host, the others run together and add the floats each adds alone.
#[test]
fn experts_run_alone_beside_one_off_the_gpu() {
    let mut rng = StdRng::seed_from_u64(18);
    let moe = on_gpu_but(grouped_layer(19, GgmlType::IQ1_M), |e| e == 3);
    let on = |id: ExpertId| &moe.experts[id.0];
    let picks = token_picks(&[(1, 0.5), (3, 0.8), (6, 0.3)]);
    let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
    assert!(!together_on(&GPU, &groups, on), "an expert off the GPU");
    let rest = [groups[0], groups[2]];
    assert!(together_on(&GPU, &rest, on), "the experts on the GPU");
    let dim = moe.router.project.cols();
    let [x, start] = [(); 2].map(|()| {
        (0..dim)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect::<Vec<f32>>()
    });
    let [together, alone] = together_and_alone(&moe, &x, &start, &rest);
    assert_eq!(together, alone, "the experts on the GPU");
}

/// A few tokens' shared expert, its gate and up in one launch over the tokens' int8 rows, and the
/// routed experts reading those rows give the floats each gives with roundings of its own; a
/// shared expert whose gate and up differ in type gives those of its matrices one by one.
#[test]
fn a_few_tokens_experts_share_their_rounding_as_with_their_own() {
    let mut rng = StdRng::seed_from_u64(21);
    let bits = |out: &CudaSlice<f32>| {
        let floats = GPU.download(out).unwrap();
        floats.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    for kind in [GgmlType::Q8_0, GgmlType::IQ1_M] {
        let moe = on_gpu_but(grouped_layer(22, kind), |_| false);
        assert!(shared_of(&moe).few_matrices(&GPU, 3).is_some(), "{kind:?}");
        let dim = moe.router.project.cols();
        let [x, start] = [(); 2].map(|()| {
            (0..dim)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect::<Vec<f32>>()
        });
        let x = GPU.upload(&x).unwrap();
        let rounded = GPU.rounded_to_int8(&x, dim).unwrap();
        let (with_rows, alone) = (Tokens::Rounded(&x, &rounded), Tokens::Floats(&x));
        let shared = |x| bits(&shared_of(&moe).alone_on_gpu(&KERNELS, x).unwrap());
        assert_eq!(shared(with_rows), shared(alone), "{kind:?} shared");
        let picks = token_picks(&[(1, 0.6), (4, 0.9), (5, 0.3)]);
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        let routed = |x| {
            let mut out = GPU.upload(&start).unwrap();
            let on = |id: ExpertId| &moe.experts[id.0];
            (moe.single_grouped_on_gpu(&KERNELS, x, &groups, on, &mut out)).unwrap();
            bits(&out)
        };
        assert_eq!(routed(with_rows), routed(alone), "{kind:?} routed");

        let x: Vec<f32> = (0..3 * dim).map(|_| rng.random_range(-1.0..1.0)).collect();
        let x = GPU.upload(&x).unwrap();
        let rounded = GPU.rounded_to_int8(&x, dim).unwrap();
        let shared = |x| bits(&shared_of(&moe).alone_on_gpu(&KERNELS, x).unwrap());
        let (with_rows, alone) = (Tokens::Rounded(&x, &rounded), Tokens::Floats(&x));
        assert_eq!(shared(with_rows), shared(alone), "{kind:?} shared, 3");
        let picks = [(1, 0, 0.6), (1, 2, 0.2), (4, 1, 0.9), (5, 0, 0.3)];
        let picks = picks.map(|(id, token, weight)| (ExpertId(id), token, weight));
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        let routed = |x: Tokens| {
            let mut out = GPU.zeros(3 * dim).unwrap();
            let on = |id: ExpertId| &moe.experts[id.0];
            (moe.grouped_on_gpu(&KERNELS, x, &groups, 4, on, &mut out)).unwrap();
            bits(&out)
        };
        assert_eq!(routed(with_rows), routed(alone), "{kind:?} routed, 3");
    }
    let kinds = |e: usize| match e {
        8 => [GgmlType::Q8_0, GgmlType::IQ1_M, GgmlType::Q8_0],
        _ => [GgmlType::Q8_0; 3],
    };
    let mixed = on_gpu_but(layer_of(23, 256, kinds, |weights| weights), |_| false);
    let dim = mixed.router.project.cols();
    let x: Vec<f32> = (0..3 * dim).map(|_| rng.random_range(-1.0..1.0)).collect();
    let x = GPU.upload(&x).unwrap();
    let ones = KERNELS.ones(3).unwrap();
    let (shared, x) = (shared_of(&mixed), Tokens::Floats(&x));
    let alone = shared.apply_on_gpu(&KERNELS, x, &ones.slice(..3)).unwrap();
    let together = shared.alone_on_gpu(&KERNELS, x).unwrap();
    assert_eq!(bits(&together), bits(&alone), "mixed types");
}

/// An expert on the GPU gives the outputs it gives through the host, up to the rounding of `exp`.
#[test]
fn experts_run_on_the_gpu_as_through_the_host() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let kernels = RowKernels::new(&GPU).unwrap();
    let dim = config.dim;
    for i in [0, 5] {
        let mut moe = layer(&tiny, &config, i);
        let (always, routed) = moe.weights_mut();
        for weights in always.chain(routed.flatten()) {
            onto(weights, &GPU);
        }
        // The GPU picks the host's experts, weighed to within the rounding of `exp`.
        let experts = moe.experts.len();
        let logits: Vec<f32> = (0..37 * experts)
            .map(|j| f32::from(u16::try_from((j * 7919) % 1009).unwrap()) / 50.0 - 10.0)
            .collect();
        let want = moe.router.routes(&logits);
        let got = moe
            .router
            .routes_on_gpu(&kernels, &GPU.upload(&logits).unwrap())
            .and_then(Routes::choices)
            .unwrap();
        for (token, (got, want)) in got.iter().zip(&want).enumerate() {
            let ids = |choices: &[Choice]| choices.iter().map(|c| c.expert.0).collect::<Vec<_>>();
            assert_eq!(ids(got), ids(want), "layer {i} token {token}");
            let weights = |choices: &[Choice]| choices.iter().map(|c| c.weight).collect::<Vec<_>>();
            assert_close(
                &weights(got),
                &weights(want),
                1e-6,
                &format!("layer {i} token {token}"),
            );
        }
        for (e, expert) in moe.experts.iter().take(3).chain(&moe.shared).enumerate() {
            for tokens in [1, 5] {
                let x: Vec<f32> = (0..tokens * dim)
                    .map(|j| f32::from(u8::try_from((j * 7 + e) % 13).unwrap()) / 4.0 - 1.5)
                    .collect();
                let weights: Vec<f32> = (1..=tokens)
                    .map(|t| f32::from(u8::try_from(t).unwrap()) / 4.0)
                    .collect();
                let mut want = vec![0.0; x.len()];
                expert.apply(&x, &weights, &mut want);
                let weights = GPU.upload(&weights).unwrap();
                let got =
                    expert.apply_on_gpu(&kernels, &GPU.upload(&x).unwrap(), &weights.slice(..));
                let got = GPU.download(&got.unwrap()).unwrap();
                assert_close(
                    &got,
                    &want,
                    1e-6,
                    &format!("layer {i} expert {e}, {tokens} tokens"),
                );
            }
        }
    }
}

/// A miss of the main GPU runs on the experts' copies on a cache GPU, before their copies in
/// memory, together there as each runs alone.
#[test]
fn cached_experts_run_together_on_their_cache_gpu_before_the_host() {
    let copy = |moe: &Moe<'static>, id: usize| {
        let expert = &moe.experts[id];
        [&expert.gate, &expert.up, &expert.down]
            .map(|weights| Weights::Host(Resident::copy(weights.in_memory().unwrap())))
    };
    let on_gpu = |moe: &Moe<'static>, id: usize| {
        let mut weights = copy(moe, id);
        for weights in &mut weights {
            onto(weights, &GPU);
        }
        weights
    };
    // Each cached copy holds another expert's matrices, so the outputs show which copy ran.
    let kernels = Arc::new(RowKernels::new(&GPU).unwrap());
    let (mut moe, mut want) = (
        grouped_layer(7, GgmlType::Q8_0),
        grouped_layer(7, GgmlType::Q8_0),
    );
    moe.keep_caches(&[kernels]);
    for (id, from) in [(0, 1), (2, 3)] {
        moe.cache(&GPU, ExpertId(id), on_gpu(&moe, from));
        let [gate, up, down] = on_gpu(&want, from);
        want.experts[id] = Expert::new(gate, up, down, 0.0);
    }
    let dim = moe.router.project.cols();
    let x: Vec<f32> = (0..64 * dim)
        .map(|j| f32::from(u8::try_from((j * 7) % 13).unwrap()) / 4.0 - 1.5)
        .collect();
    let routes = moe.router.route(&x);
    let picked = picks(&routes, moe.experts.len());
    for id in [0, 2] {
        let picks = picked.iter().filter(|pick| pick.0 == ExpertId(id)).count();
        assert!(picks > 1, "tokens pick cached expert {id}");
    }
    let (mut got, mut expected) = (vec![0.0; x.len()], vec![0.0; x.len()]);
    moe.apply(&x, &mut got);
    want.apply(&x, &mut expected);
    // The copies run together in the tile kernels, the experts alone in the few-token kernel.
    assert_close(&got, &expected, 1e-4, "outputs");
}

/// A single token's picks with copies on a cache GPU run together there, a launch for each step,
/// and give the sums the copies give run each alone.
#[test]
fn a_single_tokens_cached_experts_together_give_the_sums_of_each_alone() {
    let mut rng = StdRng::seed_from_u64(21);
    let kernels = Arc::new(RowKernels::new(&GPU).unwrap());
    let mut moe = grouped_layer(23, GgmlType::IQ1_M);
    moe.keep_caches(&[kernels]);
    // Each cached copy holds another expert's matrices, so the sums show which copy ran.
    for (id, from) in [(0, 1), (2, 3), (5, 4)] {
        let expert = &moe.experts[from];
        let mut weights = [&expert.gate, &expert.up, &expert.down]
            .map(|weights| Weights::Host(Resident::copy(weights.in_memory().unwrap())));
        for weights in &mut weights {
            onto(weights, &GPU);
        }
        moe.cache(&GPU, ExpertId(id), weights);
    }
    let picks = token_picks(&[(0, 0.7), (2, 0.4), (5, 1.1)]);
    let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
    let gpus = &*moe.cache_gpus();
    let cached = |id: ExpertId| gpus[0].copies.get(id).unwrap();
    assert!(
        together_on(&GPU, &groups, cached),
        "the copies run together"
    );
    let dim = moe.router.project.cols();
    let x: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
    let queued = (moe.queue_cached(gpus, &groups, &x, &|_| 0)).unwrap();
    assert_eq!(queued.len(), 1, "one cache GPU");
    let mut alone = GPU.zeros(dim).unwrap();
    (moe.each_on_gpu(
        &KERNELS,
        &GPU.upload(&x).unwrap(),
        &groups,
        cached,
        &mut alone,
    ))
    .unwrap();
    let bits = |sums: &CudaSlice<f32>| {
        let floats = GPU.download(sums).unwrap();
        floats.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    assert_eq!(bits(&queued[0].sums), bits(&alone));
}

/// A chunk's picks with copies on a cache GPU run together there, a launch for each step and type,
/// and give the sums of the grouped launches, for groups of one, two and three tokens.
#[test]
fn a_chunks_cached_experts_run_in_grouped_launches() {
    let mut rng = StdRng::seed_from_u64(22);
    let kernels = Arc::new(RowKernels::new(&GPU).unwrap());
    let mut moe = grouped_layer(24, GgmlType::IQ1_M);
    moe.keep_caches(std::slice::from_ref(&kernels));
    // Each cached copy holds another expert's matrices, so the sums show which copy ran.
    for (id, from) in [(0, 1), (2, 3), (5, 4)] {
        let expert = &moe.experts[from];
        let mut weights = [&expert.gate, &expert.up, &expert.down]
            .map(|weights| Weights::Host(Resident::copy(weights.in_memory().unwrap())));
        for weights in &mut weights {
            onto(weights, &GPU);
        }
        moe.cache(&GPU, ExpertId(id), weights);
    }
    let picks: Vec<Pick> = [(0, 2, 0.7), (2, 1, 0.4), (2, 3, 0.9), (5, 0, 1.1)]
        .into_iter()
        .chain([(5, 2, 0.3), (5, 3, 0.6)])
        .map(|(e, token, weight)| (ExpertId(e), token, weight))
        .collect();
    let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
    let (dim, tokens) = (moe.router.project.cols(), 4);
    let x: Vec<f32> = (0..tokens * dim)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let gpus = &*moe.cache_gpus();
    let queued = (moe.queue_cached(gpus, &groups, &x, &|token| token)).unwrap();
    assert_eq!(queued.len(), 1, "one cache GPU");
    assert_eq!(queued[0].tokens, [0, 1, 2, 3], "a row for each token");
    let cached = |id: ExpertId| gpus[0].copies.get(id).unwrap();
    let mut grouped = GPU.zeros(tokens * dim).unwrap();
    let x = GPU.upload(&x).unwrap();
    (moe.grouped_on_gpu(
        &kernels,
        (&x).into(),
        &groups,
        picks.len(),
        cached,
        &mut grouped,
    ))
    .unwrap();
    let bits = |sums: &CudaSlice<f32>| {
        let floats = GPU.download(sums).unwrap();
        floats.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    assert_eq!(bits(&queued[0].sums), bits(&grouped));
}

/// Without a limit the activations pass unclamped, as with an infinite one.
/// A step waiting on a value that a failed step never sets fails too, so the job ends.
#[test]
fn a_failed_step_fails_the_steps_waiting_on_it() {
    let steps = Steps::default();
    let value: OnceLock<u32> = OnceLock::new();
    let job = catch_unwind(AssertUnwindSafe(|| {
        crew().for_each(vec![0, 1], |step| {
            steps.run(|| {
                assert!(step != 0, "the first step fails");
                steps.wait(&value);
            });
        });
    }));
    assert!(job.is_err());
}

#[test]
fn a_zero_limit_clamps_nothing() {
    let tiny = Reference::open("tiny.gguf");
    let expert = |limit| {
        let part = |role: &str| {
            Weights::Host(Resident::copy(
                tiny.matrix(&format!("blk.0.ffn_{role}_shexp.weight")),
            ))
        };
        Expert::new(part("gate"), part("up"), part("down"), limit)
    };
    let x: Vec<f32> = (0..64_u8).map(|i| f32::from(i) / 8.0 - 4.0).collect();
    let (mut unlimited, mut infinite) = (vec![0.0; 64], vec![0.0; 64]);
    expert(0.0).apply(&x, &[1.0], &mut unlimited);
    expert(f32::INFINITY).apply(&x, &[1.0], &mut infinite);
    assert_eq!(unlimited, infinite);
}

#[test]
fn large_logits_score_their_square_root() {
    assert_eq!(sqrt_softplus(100.0).to_bits(), 10_f32.to_bits());
    assert_eq!(sqrt_softplus(1e30).to_bits(), 1e15_f32.to_bits());
    assert!(sqrt_softplus(-100.0) > 0.0);
}

proptest! {
    /// The bias picks the experts; the weights come from the unbiased scores, scaled to sum to
    /// `scale` when a token uses more than one expert.
    #[test]
    fn choices_take_the_highest_biased_scores(
        (scores, bias) in (2_usize..40).prop_flat_map(|n| (vec(0.0_f32..5.0, n), vec(-1.0_f32..1.0, n))),
        used in 1_usize..8,
        normalize: bool,
    ) {
        let experts = scores.len();
        let used = used.min(experts);
        let biased: Vec<f32> = scores.iter().zip(&bias).map(|(s, b)| s + b).collect();
        let mut ranked = biased.clone();
        ranked.sort_by(|a, b| b.total_cmp(a));
        prop_assume!(ranked.windows(2).all(|w| w[0] > w[1]));
        let picking = Picking { score: Score::SqrtSoftplus, used, scale: 1.5, normalize };
        let bytes = vec![0; experts * 4];
        let project = Matrix::new(GgmlType::F32, &[1, experts as u64], &bytes).unwrap();
        let router = Router::new(Weights::Host(Resident::copy(project)), bias, picking);
        let choices = router.choose(&scores);
        let picked: Vec<f32> = choices.iter().map(|c| biased[c.expert.0]).collect();
        prop_assert_eq!(&picked, &ranked[..used]);
        let total: f32 = choices.iter().map(|c| scores[c.expert.0]).sum();
        for c in &choices {
            let share = if normalize && used > 1 { scores[c.expert.0] / total } else { scores[c.expert.0] };
            prop_assert!((c.weight - 1.5 * share).abs() <= 1e-6 * c.weight.abs().max(1.0));
        }
    }
}

/// A router that scores an expert for each of `bias`, of which a token uses `used`, weighed to
/// sum to 1.5 when `normalize`.
fn router(bias: Vec<f32>, used: usize, normalize: bool) -> Router<'static> {
    let experts = bias.len();
    let picking = Picking {
        score: Score::SqrtSoftplus,
        used,
        scale: 1.5,
        normalize,
    };
    let bytes = vec![0; experts * 4];
    let project = Matrix::new(GgmlType::F32, &[1, experts as u64], &bytes).unwrap();
    Router::new(Weights::Host(Resident::copy(project)), bias, picking)
}

/// The experts of `choices`, in their order.
fn ids(choices: &[Choice]) -> Vec<usize> {
    choices.iter().map(|c| c.expert.0).collect()
}

/// A bonus is a share from 0 to 1, as a float or as text.
#[test]
fn a_bonus_is_a_share_from_0_to_1() {
    for share in ["0", "0.2", "1"] {
        let bonus: ExpertBonus = share.parse().unwrap();
        let float: f32 = share.parse().unwrap();
        assert_eq!(bonus, ExpertBonus::try_from(float).unwrap());
    }
    for other in ["-0.1", "1.5", "NaN", "inf", "a fifth", ""] {
        assert!(other.parse::<ExpertBonus>().is_err(), "{other:?}");
    }
}

/// A bonus swaps a token's lowest picks for experts on the GPU, the more the higher it is, keeps
/// its two highest picks, and weighs the picks by their shares.
#[test]
fn a_bonus_swaps_the_lowest_picks_for_experts_on_the_gpu() {
    let scores = [10.0_f32, 9.0, 8.0, 7.0, 6.0, 5.5, 5.0, 4.5];
    let logits = scores.map(|score| score * score);
    let router = router(vec![0.0; 8], 4, true);
    let on = |id: ExpertId| [4, 6].contains(&id.0);
    let steered = |share: f32| {
        let bonus = ExpertBonus::try_from(share).unwrap();
        router.steered(&logits, bonus, on)
    };
    assert_eq!(ids(&router.routes(&logits)[0]), [0, 1, 2, 3]);
    assert_eq!(ids(&steered(0.0)), [0, 1, 2, 3]);
    assert_eq!(ids(&steered(0.2)), [0, 1, 2, 4]);
    assert_eq!(ids(&steered(1.0)), [0, 1, 4, 6]);
    let half = steered(0.5);
    assert_eq!(ids(&half), [0, 1, 4, 2]);
    let weights: Vec<f32> = half.iter().map(|c| c.weight).collect();
    let shares = [10.0_f32, 9.0, 6.0, 8.0].map(|score| score / 33.0 * 1.5);
    assert_close(&weights, &shares, 1e-6, "weights");
}

/// Two experts on the GPU whose scores the bonus rounds to one float are picked by their scores,
/// whichever comes first.
#[test]
fn scores_a_bonus_rounds_together_are_picked_by_the_scores() {
    let logits = [100.0; 5];
    let (next, whole) = (2.0_f32.powi(-20), ExpertBonus::try_from(1.0).unwrap());
    assert_eq!(10.0 + next + 8.5, 18.5_f32, "scores rounded together");
    for bias in [[2.0, 1.0, next, 0.0, -6.5], [2.0, 1.0, 0.0, next, -6.5]] {
        let router = router(bias.to_vec(), 3, true);
        let plain = router.routes(&logits).swap_remove(0);
        assert_eq!(router.steered(&logits, whole, |_| true), plain);
    }
}

proptest! {
    /// Steering keeps a token's highest picks and swaps others only for experts on the GPU, the
    /// one change an answer pays for; a zero bonus, or a GPU with every expert or none, swaps none.
    #[test]
    fn steered_picks_keep_the_highest_and_change_only_to_experts_on_the_gpu(
        (logits, bias, held) in (8_usize..48).prop_flat_map(|n| {
            (vec(-8.0_f32..8.0, n), vec(-1.0_f32..1.0, n), vec(any::<bool>(), n))
        }),
        used in 1_usize..8,
        share in 0.0_f32..=1.0,
        normalize: bool,
    ) {
        let biased: Vec<f32> = logits.iter().zip(&bias).map(|(l, b)| sqrt_softplus(*l) + b).collect();
        let mut ranked = biased.clone();
        ranked.sort_by(|a, b| b.total_cmp(a));
        prop_assume!(ranked.windows(2).all(|w| w[0] > w[1]));
        let router = router(bias, used, normalize);
        let bonus = ExpertBonus::try_from(share).unwrap();
        let plain = router.routes(&logits).swap_remove(0);
        let steered = router.steered(&logits, bonus, |id| held[id.0]);
        let (plain_ids, steered_ids) = (ids(&plain), ids(&steered));
        let kept = KEPT_PICKS.min(used);
        prop_assert_eq!(&steered_ids[..kept], &plain_ids[..kept]);
        let mut distinct = steered_ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        prop_assert_eq!(distinct.len(), used);
        for e in &steered_ids {
            prop_assert!(plain_ids.contains(e) || held[*e], "expert {} off the GPU came in", e);
        }
        for e in &plain_ids {
            prop_assert!(steered_ids.contains(e) || !held[*e], "expert {} on the GPU went out", e);
        }
        let none = ExpertBonus::try_from(0.0).unwrap();
        prop_assert_eq!(&router.steered(&logits, none, |id| held[id.0]), &plain);
        prop_assert_eq!(&router.steered(&logits, bonus, |_| true), &plain);
        prop_assert_eq!(&router.steered(&logits, bonus, |_| false), &plain);
    }
}

/// A steered layer runs a token's and a step's picks as its router steers them to the experts on
/// its GPU, held there or copied ahead, and a longer chunk's tokens as routed.
#[test]
fn a_steered_layer_runs_the_picks_steered_to_its_gpu() {
    let mut rng = StdRng::seed_from_u64(31);
    let layer = || {
        let mut moe = grouped_layer(32, GgmlType::IQ1_M);
        moe.router.picking.used = 4;
        moe
    };
    let mut copied = layer();
    let dim = copied.router.project.cols();
    let bonus = ExpertBonus::try_from(1.0).unwrap();
    let values = (STEP_TOKENS + 1) * dim;
    let x: Vec<f32> = (0..values).map(|_| rng.random_range(-1.0..1.0)).collect();
    // The experts the first token picks after its highest are off the GPU, every other on it.
    let off = ids(&copied.router.route(&x[..dim])[0])[KEPT_PICKS..].to_vec();
    let on = |id: ExpertId| !off.contains(&id.0);
    let held = on_gpu_but(layer(), |e| off.contains(&e));
    for weights in copied.weights_mut().0 {
        onto(weights, &GPU);
    }
    let bytes: usize = (copied.experts.iter())
        .flat_map(|expert| expert.in_memory().unwrap())
        .map(|matrix| matrix.bytes().len() + SPAN_ALIGN)
        .sum();
    let mut memory = CopyMemory::new(&GPU, bytes).unwrap();
    let ahead = copied.streamed(&GPU).filter(|&id| on(id));
    let ahead = copied.prefetch(&GPU, ahead, &mut memory).unwrap();
    let chunk = GPU.upload(&x).unwrap();
    let step = |tokens: usize| {
        let x = &x[..tokens * dim];
        let on_gpu = GPU.upload(x).unwrap();
        let logits = held.router.project.apply_on_gpu(&GPU, &on_gpu).unwrap();
        let logits = GPU.download(&logits).unwrap();
        let rows = logits.chunks_exact(held.experts.len());
        let steered = rows.map(|row| held.router.steered(row, bonus, on));
        let steered: Vec<Vec<Choice>> = steered.collect();
        assert_ne!(
            ids(&steered[0]),
            ids(&held.router.routes(&logits)[0]),
            "picks to steer"
        );
        let mut want = vec![0.0; x.len()];
        shared_of(&held).apply(x, &vec![1.0; tokens], &mut want);
        for ((x, want), choices) in
            (x.chunks_exact(dim).zip(want.chunks_exact_mut(dim))).zip(&steered)
        {
            for choice in choices {
                let mut output = vec![0.0; dim];
                held.experts[choice.expert.0].apply(x, &[choice.weight], &mut output);
                for (sum, output) in want.iter_mut().zip(&output) {
                    *sum += output;
                }
            }
        }
        let picks = picks(&steered, held.experts.len());
        let picked: Vec<Picked> = (picks.chunk_by(|a, b| a.0 == b.0))
            .map(|group| Picked {
                expert: group[0].0,
                tokens: Picks(u32::try_from(group.len()).unwrap()),
            })
            .collect();
        (on_gpu, picked, want)
    };
    let steps = [1, 2, STEP_TOKENS].map(|tokens| (tokens, step(tokens)));
    let held = on_gpu_but(layer(), |e| off.contains(&e));
    for (mut moe, ahead, what) in [(held, None, "held"), (copied, Some(&ahead), "copied")] {
        let streamed = || {
            let routed = None;
            ahead.map(|ahead| Streamed {
                ahead,
                kept: None,
                routed,
            })
        };
        let (_, unsteered) = moe.apply_on_gpu(&KERNELS, &chunk, streamed()).unwrap();
        moe.steer(Some(bonus));
        for (tokens, (x, picks, want)) in &steps {
            let what = format!("{what}, {tokens} tokens");
            let (got, picked) = moe.apply_on_gpu(&KERNELS, x, streamed()).unwrap();
            assert_eq!(&picked, picks, "{what}");
            assert_close(&GPU.download(&got).unwrap(), want, 1e-5, &what);
        }
        let (_, chunked) = moe.apply_on_gpu(&KERNELS, &chunk, streamed()).unwrap();
        assert_eq!(chunked, unsteered, "{what}: a chunk's picks");
    }
}

proptest! {
    /// Picks hold each expert's tokens together, the experts by id and each one's tokens in order.
    #[test]
    fn picks_list_each_experts_tokens_in_order(
        routes in vec(vec((0_usize..16, -2.0_f32..2.0), 0..6), 0..40),
    ) {
        let routes: Vec<Vec<Choice>> = (routes.into_iter())
            .map(|choices| choices.into_iter().map(|(e, weight)| Choice { expert: ExpertId(e), weight }).collect())
            .collect();
        let mut expected: Vec<Pick> = (routes.iter().enumerate())
            .flat_map(|(t, choices)| choices.iter().map(move |c| (c.expert, t, c.weight)))
            .collect();
        expected.sort_by_key(|&(expert, token, _)| (expert, token));
        prop_assert_eq!(picks(&routes, 16), expected);
    }
}

thread_local! {
    /// A layer of `IQ1_M` experts, all on the GPU.
    static ON_GPU: Moe<'static> = on_gpu_but(grouped_layer(20, GgmlType::IQ1_M), |_| false);

    /// A layer of experts in memory of the types the host multiplies, gate and up of one type or
    /// of two, their activations clamped.
    static IN_MEMORY: Moe<'static> = {
        let (xxs, xs, m) = (GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ1_M);
        let mixes = [[xxs; 3], [m; 3], [xs; 3], [xxs, xxs, m], [xxs, xs, m]];
        let mut moe = layer_of(22, 256, |e| mixes[e % mixes.len()], |weights| weights);
        for expert in &mut moe.experts {
            expert.limit = 0.5;
        }
        moe
    };
}

proptest! {
    // Each case runs a crew job of up to eight small experts.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Experts in memory, run together over the crew for up to three tokens, add into each
    /// token's row the floats each adds alone, in the order of their picks.
    #[test]
    fn experts_in_memory_add_the_floats_of_each_alone(
        picked in vec(subsequence((0..8).collect::<Vec<usize>>(), 1..=4), 1..=3),
        weights in vec(-2.0_f32..2.0, 3 * 8),
        x in vec(-1.0_f32..1.0, 3 * 256),
        start in vec(-1.0_f32..1.0, 3 * 256),
    ) {
        IN_MEMORY.with(|moe| {
            let routes: Vec<Vec<Choice>> = (picked.iter().enumerate())
                .map(|(t, experts)| {
                    (experts.iter())
                        .map(|&e| Choice { expert: ExpertId(e), weight: weights[8 * t + e] })
                        .collect()
                })
                .collect();
            let rows = routes.len() * 256;
            let (x, start) = (&x[..rows], &start[..rows]);
            let picks = picks(&routes, 8);
            let mut together = start.to_vec();
            moe.add_routed(picks.chunk_by(|a, b| a.0 == b.0), x, |t| t, &mut together, || ());
            let mut alone = start.to_vec();
            for group in picks.chunk_by(|a, b| a.0 == b.0) {
                let inputs: Vec<f32> = (group.iter())
                    .flat_map(|(_, t, _)| &x[t * 256..(t + 1) * 256])
                    .copied()
                    .collect();
                let weights: Vec<f32> = group.iter().map(|(_, _, w)| *w).collect();
                let mut outputs = vec![0.0; inputs.len()];
                moe.experts[group[0].0.0].apply(&inputs, &weights, &mut outputs);
                for ((_, t, _), y) in group.iter().zip(outputs.as_chunks::<256>().0) {
                    for (out, y) in alone[t * 256..(t + 1) * 256].iter_mut().zip(y) {
                        *out += y;
                    }
                }
            }
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            prop_assert_eq!(bits(&together), bits(&alone));
            Ok(())
        })?;
    }
}

proptest! {
    // Each case runs a dozen launches on small matrices.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Whichever experts a single token picks, with whatever weights, together they add the floats
    /// each adds alone: the picks set each matrix's place in the launches, each row's weight and
    /// the order of the sum.
    #[test]
    fn picked_experts_together_add_the_floats_of_each_alone(
        picked in subsequence((0..8).collect::<Vec<usize>>(), 1..=8),
        weights in vec(-2.0_f32..2.0, 8),
        x in vec(-1.0_f32..1.0, 256),
        start in vec(-1.0_f32..1.0, 256),
    ) {
        ON_GPU.with(|moe| {
            let picked: Vec<(usize, f32)> = picked.iter().map(|&e| (e, weights[e])).collect();
            let picks = token_picks(&picked);
            let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
            let [together, alone] = together_and_alone(moe, &x, &start, &groups);
            prop_assert_eq!(together, alone);
            Ok(())
        })?;
    }
}

proptest! {
    // Each case runs dozens of parallel products on tiny matrices.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A batch gives each token what it gets alone, however the tokens share experts.
    #[test]
    fn batches_match_single_tokens(x in vec(-3.0_f32..3.0, 64..=6 * 64), i in 0_usize..8) {
        let tiny = Reference::open("tiny.gguf");
        let moe = layer(&tiny, &tiny.config(), i);
        let x = &x[..x.len() / 64 * 64];
        let mut batch = vec![0.0; x.len()];
        moe.apply(x, &mut batch);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (x, batch) in x.as_chunks::<64>().0.iter().zip(batch.as_chunks::<64>().0) {
            let mut alone = vec![0.0; 64];
            moe.apply(x, &mut alone);
            prop_assert_eq!(bits(batch), bits(&alone));
        }
    }

    /// A layer counts how often its router picks each expert, over all its passes, until the
    /// counts are taken; a pick in a pass of a few tokens counts as `DECODED` picks.
    #[test]
    fn picks_are_counted_until_taken(x in vec(-3.0_f32..3.0, 64..=12 * 64), i in 0_usize..8) {
        let tiny = Reference::open("tiny.gguf");
        let moe = layer(&tiny, &tiny.config(), i);
        let x = &x[..x.len() / 64 * 64];
        let each = if x.len() <= STEP_TOKENS * 64 { DECODED.0 } else { 1 };
        let mut twice = vec![Picks(0); moe.experts.len()];
        for choice in moe.router.route(x).iter().flatten() {
            twice[choice.expert.0].0 += 2 * each;
        }
        let mut out = vec![0.0; x.len()];
        moe.apply(x, &mut out);
        moe.apply(x, &mut out);
        prop_assert_eq!(moe.take_picks(), twice);
        prop_assert_eq!(moe.take_picks(), vec![Picks(0); moe.experts.len()]);
    }

    /// A layer's shares of its picks since it was loaded are those of all its passes, whether
    /// their counts were taken or wait to be: the stats tell them beside a profile that takes
    /// the counts after every answer.
    #[test]
    fn picks_stay_in_the_shares_since_the_load_once_taken(
        first in vec(-3.0_f32..3.0, 64..=12 * 64),
        second in vec(-3.0_f32..3.0, 64..=12 * 64),
        i in 0_usize..8,
    ) {
        let tiny = Reference::open("tiny.gguf");
        let moe = layer(&tiny, &tiny.config(), i);
        prop_assert_eq!(moe.picked(), vec![0.0; moe.experts.len()]);
        let mut counts = vec![0_u32; moe.experts.len()];
        let mut pass = |x: &[f32]| {
            let x = &x[..x.len() / 64 * 64];
            let each = if x.len() <= STEP_TOKENS * 64 { DECODED.0 } else { 1 };
            for choice in moe.router.route(x).iter().flatten() {
                counts[choice.expert.0] += each;
            }
            moe.apply(x, &mut vec![0.0; x.len()]);
        };
        pass(&first);
        let _ = moe.take_picks();
        pass(&second);
        let total: u32 = counts.iter().sum();
        let shares: Vec<f64> = (counts.iter())
            .map(|count| f64::from(*count) / f64::from(total))
            .collect();
        prop_assert_eq!(moe.picked(), shares);
    }
}
