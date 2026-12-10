use super::{Model, plan_dense, plan_experts};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::load::Loader;
use crate::gguf::GgmlType;
use crate::gpu::{Bytes, Gpu};
use crate::matrix::Matrix;
use crate::tokens::TokenId;
use crate::weights::Weights;
use crate::weights::plan::{Placed, Plan, Planned, Readers};
use proptest::prelude::*;
use std::sync::LazyLock;

/// The reference's tokens.
fn tokens(reference: &Reference) -> Vec<TokenId> {
    let ids = reference.ints("model.tokens").into_iter();
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// How many tokens the reference runs.
const TOKENS: usize = 20;

/// The logits after the last token of each chunk, `tokens` fed to a new sequence a chunk of
/// `chunks` tokens at a time.
fn logits(model: &Model, tokens: &[TokenId], chunks: &[usize]) -> Vec<f32> {
    let mut sequence = model.sequence();
    let mut logits = Vec::new();
    let mut start = 0;
    for &chunk in chunks {
        logits.extend(model.forward(&tokens[start..start + chunk], &mut sequence));
        start += chunk;
    }
    logits
}

/// Each chunk's last row of `logits`, which holds a row per token.
fn ends(logits: &[f32], chunks: &[usize]) -> Vec<f32> {
    let vocab = logits.len() / TOKENS;
    let mut end = 0;
    let mut rows = Vec::new();
    for chunk in chunks {
        end += chunk;
        rows.extend_from_slice(&logits[(end - 1) * vocab..end * vocab]);
    }
    rows
}

/// The logits after each of the reference's tokens, fed one at a time.
static ALONE: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], Readers::default()).unwrap();
    logits(
        &model,
        &tokens(&Reference::open("model.gguf")),
        &[1; TOKENS],
    )
});

#[test]
fn logits_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], Readers::default()).unwrap();
    let shown = format!("{model:?}");
    assert!(
        !shown.contains("Mapped(") && !shown.contains("GpuMatrix"),
        "every multiplied weight in memory"
    );
    let reference = Reference::open("model.gguf");
    let want = reference.floats("model.logits");
    // Rounding gathers over the eight layers and the head.
    assert_close(&ALONE, &want, 4e-6, "logits");
    // Chunks of one and of several tokens, some ending inside a group, one longer than the window.
    let chunks = [1, 3, 5, 11];
    let chunked = logits(&model, &tokens(&reference), &chunks);
    assert_close(&chunked, &ends(&want, &chunks), 4e-6, "chunked logits");
    let likeliest = |logits: &[f32]| -> Vec<usize> {
        let rows = logits.chunks_exact(model.vocab());
        rows.map(|row| {
            (0..row.len())
                .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                .unwrap()
        })
        .collect()
    };
    assert_eq!(likeliest(&ALONE), likeliest(&want));
}

proptest! {
    // Each case runs twenty tokens through the whole model.
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// However a sequence is cut into chunks, a chunk's last token gets the logits it gets fed
    /// alone.
    #[test]
    fn chunks_give_the_logits_of_single_tokens(cuts in proptest::collection::vec(1_usize..20, 0..6)) {
        let tiny = Reference::open("tiny.gguf");
        let model = Model::load(tiny.gguf(), tiny.config(), &[], Readers::default()).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        let mut cuts = cuts;
        cuts.extend([0, TOKENS]);
        cuts.sort_unstable();
        cuts.dedup();
        let chunks: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
        let bits = |logits: Vec<f32>| logits.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        prop_assert_eq!(bits(logits(&model, &tokens, &chunks)), bits(ends(&ALONE, &chunks)));
    }
}

#[test]
fn a_model_on_the_gpu_gives_the_references_logits() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(
        tiny.gguf(),
        tiny.config(),
        std::slice::from_ref(&gpu),
        Readers::default(),
    )
    .unwrap();
    let shown = format!("{model:?}");
    assert!(shown.contains("GpuMatrix"), "weights on the GPU");
    assert!(
        !shown.contains("Host("),
        "every multiplied weight on the GPU"
    );
    let reference = Reference::open("model.gguf");
    let want = reference.floats("model.logits");
    let tokens = tokens(&reference);
    // The GPU sums in other orders than the CPU, which rounds no further from the reference.
    assert_close(&logits(&model, &tokens, &[1; TOKENS]), &want, 4e-6, "alone");
    let chunks = [1, 3, 5, 11];
    let got = logits(&model, &tokens, &chunks);
    assert_close(&got, &ends(&want, &chunks), 4e-6, "chunked");
}

/// The tiny model's routed experts of its first two layers, in order.
fn experts(tiny: &Reference) -> Vec<[Matrix<'_>; 3]> {
    let loader = Loader::new(tiny.gguf(), tiny.config());
    let layer = |layer| {
        let mut moe = loader.moe(layer).unwrap();
        let (_, routed) = moe.weights_mut();
        let matrices = routed.map(|expert| expert.map(|weights| weights.mapped().unwrap()));
        matrices.collect::<Vec<_>>()
    };
    (0..2).flat_map(layer).collect()
}

/// Which of `gpus` the weights `planned` placed were read onto, if any.
fn gpu_of(placed: &mut Placed, planned: Planned, gpus: &[Gpu]) -> Option<usize> {
    match placed.take(planned) {
        Weights::Gpu(gpu, _) => gpus.iter().position(|g| std::ptr::eq(g, gpu)),
        Weights::Host(_) => None,
        Weights::Mapped(_) => panic!("planned weights are read"),
    }
}

/// Which of `gpus` each expert `planned` placed was read onto, if any.
fn gpus_of(placed: &mut Placed, planned: Vec<[Planned; 3]>, gpus: &[Gpu]) -> Vec<Option<usize>> {
    let expert = |expert: [Planned; 3]| {
        let [gate, up, down] = expert.map(|planned| gpu_of(placed, planned, gpus));
        assert!(gate == up && up == down, "an expert's matrices go together");
        gate
    };
    planned.into_iter().map(expert).collect()
}

#[test]
fn routed_experts_fill_each_gpu_in_turn() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    // A routed expert of the tiny model is three BF16 matrices.
    let expert = 3 * config.dim * config.moe.hidden * 2;
    let experts = experts(&tiny);
    let mut plan = Plan::new(tiny.gguf());
    let mut rooms = [
        (&gpus[0], Bytes(expert + expert / 2)),
        (&gpus[1], Bytes(2 * expert + 1)),
    ];
    let planned = plan_experts(&mut plan, &experts, &mut rooms).unwrap();
    assert_eq!(rooms.map(|(_, room)| room), [Bytes(expert / 2), Bytes(1)]);
    let mut want = vec![None; experts.len()];
    want[..3].copy_from_slice(&[Some(0), Some(1), Some(1)]);
    let mut placed = plan.read(Readers::default()).unwrap();
    assert_eq!(gpus_of(&mut placed, planned, &gpus), want);
}

/// Weights of a type without a GPU kernel go into memory and take none of the GPU's room.
#[test]
fn weights_of_a_type_without_a_gpu_kernel_go_into_memory() {
    let gpus = [Gpu::new(Gpu::roomiest().unwrap()).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let bf16 = tiny.matrix("blk.0.attn_q_a.weight");
    let dims = [bf16.cols(), bf16.rows()].map(|n| u64::try_from(n).unwrap());
    // F16 takes the BF16 tensor's bytes, and only the CPU decodes it.
    let f16 = Matrix::new(GgmlType::F16, &dims, bf16.bytes()).unwrap();
    let mut plan = Plan::new(tiny.gguf());
    let dense = [f16, bf16].map(|matrix| plan_dense(&mut plan, Some(&gpus[0]), matrix).unwrap());
    let mut rooms = [(&gpus[0], Bytes(usize::MAX))];
    let planned = plan_experts(&mut plan, &[[f16; 3], [bf16; 3]], &mut rooms).unwrap();
    assert_eq!(rooms[0].1, Bytes(usize::MAX - 3 * bf16.bytes().len()));
    let mut placed = plan.read(Readers::default()).unwrap();
    let dense = dense.map(|planned| gpu_of(&mut placed, planned, &gpus));
    assert_eq!(dense, [None, Some(0)]);
    assert_eq!(gpus_of(&mut placed, planned, &gpus), [None, Some(0)]);
}
