use super::{Expert, ExpertId, Moe, Router, score};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::gguf::GgmlType;
use crate::matrix::Matrix;
use proptest::collection::vec;
use proptest::prelude::*;

/// Layer `layer` of the tiny model.
fn layer<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Moe<'a> {
    let name = |part: &str| format!("blk.{layer}.{part}.weight");
    let limits = &config.layers[layer];
    let expert = |kind: &str, limit| {
        let part = |role: &str| tiny.matrix(&name(&format!("ffn_{role}_{kind}")));
        Expert::new(part("gate"), part("up"), part("down"), limit)
    };
    let experts = tiny
        .stack(&name("ffn_gate_exps"))
        .into_iter()
        .zip(tiny.stack(&name("ffn_up_exps")))
        .zip(tiny.stack(&name("ffn_down_exps")))
        .map(|((gate, up), down)| Expert::new(gate, up, down, limits.swiglu_limit))
        .collect();
    let bias = tiny.floats(&format!("blk.{layer}.exp_probs_b.bias"));
    let router = Router::new(tiny.matrix(&name("ffn_gate_inp")), bias, &config.moe);
    Moe::new(router, experts, expert("shexp", limits.shared_swiglu_limit))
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

/// Without a limit the activations pass unclamped, as with an infinite one.
#[test]
fn a_zero_limit_clamps_nothing() {
    let tiny = Reference::open("tiny.gguf");
    let expert = |limit| {
        let part = |role: &str| tiny.matrix(&format!("blk.0.ffn_{role}_shexp.weight"));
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
        let router = Router::new(Matrix::new(GgmlType::F32, &[1, experts as u64], &bytes).unwrap(), bias, &sizes);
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
