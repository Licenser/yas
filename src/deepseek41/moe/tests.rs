use super::{Expert, ExpertId, Moe, Router, score};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::load::Loader;
use crate::gguf::GgmlType;
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::matrix::{Matrix, Resident};
use crate::weights::Weights;
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::LazyLock;

/// The GPU with the most memory, shared by the tests of this process.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

/// Layer `layer` of the tiny model, its routed experts still in the model's file.
fn mapped<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Moe<'a> {
    Loader::new(tiny.gguf(), config.clone()).moe(layer).unwrap()
}

/// Layer `layer` of the tiny model, its routed experts read into memory.
fn layer<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Moe<'a> {
    let mut moe = mapped(tiny, config, layer);
    moe.read_in(tiny.gguf()).unwrap();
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
    assert_eq!(moe.shared.limit.to_bits(), (routed + 1.0).to_bits());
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

/// Experts go to the GPU while they fit, the rest into memory.
#[test]
fn experts_go_to_the_gpu_in_order_while_they_fit() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    // A routed expert of the tiny model is three BF16 matrices.
    let expert = 3 * config.dim * config.moe.hidden * 2;
    let mut moe = mapped(&tiny, &config, 0);
    let mut room = Bytes(2 * expert + expert / 2);
    moe.place_experts(tiny.gguf(), &GPU, &mut room).unwrap();
    let placed: Vec<bool> = moe
        .experts
        .iter()
        .map(|e| format!("{e:?}").matches("GpuMatrix").count() == 3)
        .collect();
    let mut want = vec![false; config.moe.experts];
    want[..2].fill(true);
    assert_eq!(placed, want);
    assert_eq!(room, Bytes(expert / 2));
    assert!(!format!("{:?}", moe.shared).contains("GpuMatrix"));
    moe.read_in(tiny.gguf()).unwrap();
    let resident: Vec<bool> = (moe.experts.iter())
        .map(|e| format!("{e:?}").matches("Resident").count() == 3)
        .collect();
    assert_eq!(resident, placed.iter().map(|p| !p).collect::<Vec<_>>());
}

/// Experts are read onto the GPU from the model's files.
#[test]
fn an_expert_outside_the_models_files_does_not_go_to_the_gpu() {
    let tiny = Reference::open("tiny.gguf");
    let bytes = [0; 8];
    let matrix = || Weights::Mapped(Matrix::new(GgmlType::BF16, &[2, 2], &bytes).unwrap());
    let mut expert = Expert::new(matrix(), matrix(), matrix(), 0.0);
    let mut room = Bytes(1000);
    let error = expert.place(tiny.gguf(), &GPU, &mut room).unwrap_err();
    assert!(matches!(error, GpuError::Read(_)), "{error}");
    assert_eq!(room, Bytes(1000));
}

#[test]
fn an_expert_of_a_type_without_a_kernel_stays_off_the_gpu() {
    let tiny = Reference::open("tiny.gguf");
    let bytes = [0; 8];
    let matrix = || Weights::Mapped(Matrix::new(GgmlType::F16, &[2, 2], &bytes).unwrap());
    let mut expert = Expert::new(matrix(), matrix(), matrix(), 0.0);
    let mut room = Bytes(1000);
    expert.place(tiny.gguf(), &GPU, &mut room).unwrap();
    assert!(!format!("{expert:?}").contains("GpuMatrix"));
    assert_eq!(room, Bytes(1000));
}

#[test]
fn experts_on_the_gpu_give_the_references_outputs() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = Reference::open("moe.gguf");
    for i in 0..config.layers.len() {
        let mut moe = mapped(&tiny, &config, i);
        moe.place_experts(tiny.gguf(), &GPU, &mut Bytes(usize::MAX))
            .unwrap();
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

/// Without a limit the activations pass unclamped, as with an infinite one.
#[test]
fn a_zero_limit_clamps_nothing() {
    let tiny = Reference::open("tiny.gguf");
    let expert = |limit| {
        let part = |role: &str| {
            Weights::Host(
                Resident::read(
                    tiny.gguf(),
                    tiny.matrix(&format!("blk.0.ffn_{role}_shexp.weight")),
                )
                .unwrap(),
            )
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
    assert_eq!(score(100.0).to_bits(), 10_f32.to_bits());
    assert_eq!(score(1e30).to_bits(), 1e15_f32.to_bits());
    assert!(score(-100.0) > 0.0);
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
        let sizes = config::Moe { experts, used, hidden: 1, scale: 1.5, normalize };
        let bytes = vec![0; experts * 4];
        let project = Matrix::new(GgmlType::F32, &[1, experts as u64], &bytes).unwrap();
        let router = Router::new(Weights::Host(Resident::copy(project)), bias, &sizes);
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
}
