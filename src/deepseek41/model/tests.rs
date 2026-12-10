use super::{LOCKED_PER_TABLE_BYTE, Model, pass_bytes, plan_dense, plan_experts, reaching};
use crate::deepseek41::config::Config;
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::load::Loader;
use crate::gguf::GgmlType;
use crate::gpu::{Bytes, Gpu};
use crate::matrix::Matrix;
use crate::tokens::{TokenCount, TokenId};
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

/// A pass that takes every chunk the tests feed whole.
const WHOLE: TokenCount = TokenCount(64);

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
    let model = Model::load(tiny.gguf(), tiny.config(), &[], Readers::default(), WHOLE).unwrap();
    logits(
        &model,
        &tokens(&Reference::open("model.gguf")),
        &[1; TOKENS],
    )
});

#[test]
fn logits_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], Readers::default(), WHOLE).unwrap();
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

    /// However a sequence is cut into chunks, and however few tokens a pass takes, a chunk's last
    /// token gets the logits it gets fed alone.
    #[test]
    fn chunks_give_the_logits_of_single_tokens(
        cuts in proptest::collection::vec(1_usize..20, 0..6),
        pass in 1_u32..24,
    ) {
        let tiny = Reference::open("tiny.gguf");
        let readers = Readers::default();
        let model = Model::load(tiny.gguf(), tiny.config(), &[], readers, TokenCount(pass)).unwrap();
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

/// Blocks up to the last that compresses or looks up run every token; each later one runs a
/// window more than the next, less the prompt's tokens after the pass.
#[test]
fn blocks_past_the_last_writer_run_the_windows_reach() {
    let mut config = Reference::open("tiny.gguf").config();
    let window = config.attention.window;
    let last = config.layers.len() - 1;
    let reach = |config: &Config, ahead| {
        (0..=last)
            .map(|l| reaching(config, l, ahead))
            .collect::<Vec<_>>()
    };
    let all = usize::MAX;
    assert_eq!(
        reach(&config, 0),
        [all, all, all, all, all, 3 * window, 2 * window, window]
    );
    assert_eq!(
        reach(&config, window + 1)[5..],
        [2 * window - 1, window - 1, 0]
    );
    // A lookup takes every token of its pass.
    config.layers[6].engram = true;
    assert_eq!(reach(&config, 0)[5..], [all, all, window]);
}

/// A model on the GPU gives the reference's logits, and its passes fit in the room it leaves.
#[test]
fn a_model_on_the_gpu_gives_the_references_logits_in_its_room() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    // Passes shorter than the window's reach, so a chunk's earlier passes stop before the last block.
    let model = Model::load(
        tiny.gguf(),
        tiny.config(),
        std::slice::from_ref(&gpu),
        Readers::default(),
        TokenCount(4),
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
    // A new process would wait for its own GPU context, which the suite has no time for.
    assert_passes_fit(&gpu);
}

/// A pass takes no more of `gpu`'s memory than the model leaves free for it, a longer pass no
/// more than the room grows by, and a prompt fed in shorter passes takes less.
fn assert_passes_fit(gpu: &Gpu) {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = tokens(&Reference::open("model.gguf"));
    let taken = |pass: usize, count: usize| {
        let gpus = std::slice::from_ref(gpu);
        let pass = TokenCount(u32::try_from(pass).unwrap());
        let model = Model::load(tiny.gguf(), config.clone(), gpus, Readers::default(), pass);
        let model = model.unwrap();
        let tokens: Vec<TokenId> = reference.iter().copied().cycle().take(count).collect();
        let mut sequence = model.sequence();
        let before = gpu.reset_peak().unwrap();
        model.forward(&tokens, &mut sequence);
        gpu.peak().unwrap().0 - before.0
    };
    let room = |count: usize| pass_bytes(&config, count).0;
    let (few, many) = (8, WHOLE.0 as usize);
    let (taken_few, taken_many) = (taken(many, few), taken(many, many));
    assert!(
        taken_many <= room(many),
        "{many} tokens took {taken_many} bytes"
    );
    let grown = taken_many.saturating_sub(taken_few);
    assert!(
        grown <= room(many) - room(few),
        "{} more tokens took {grown} bytes",
        many - few
    );
    let in_passes = taken(few, many);
    assert!(
        in_passes < taken_many,
        "passes of {few} took {in_passes} bytes"
    );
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
        (&gpus[1], Bytes(2 * expert + expert / 4)),
    ];
    let planned = plan_experts(&mut plan, &experts, &mut rooms).unwrap();
    let left = rooms.map(|(_, room)| room);
    assert_eq!(left, [Bytes(expert / 2), Bytes(expert / 4)]);
    let mut want = vec![None; experts.len()];
    want[..3].copy_from_slice(&[Some(0), Some(1), Some(1)]);
    let mut placed = plan.read(Readers::default()).unwrap();
    assert_eq!(gpus_of(&mut placed, planned, &gpus), want);
}

/// An expert goes to a GPU only with room left for the page tables each GPU keeps of the memory
/// locked for them: what is planned in memory, and the experts that stay there.
#[test]
fn experts_leave_room_for_the_page_tables_of_locked_memory() {
    let gpus = [Gpu::new(Gpu::roomiest().unwrap()).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let dense = tiny.matrix("blk.0.attn_q_a.weight");
    let experts = experts(&tiny);
    let size = |expert: &[Matrix; 3]| expert.iter().map(|m| m.bytes().len()).sum::<usize>();
    let two = size(&experts[0]) + size(&experts[1]);
    let stays = dense.bytes().len() + experts.iter().map(size).sum::<usize>() - two;
    let tables = stays.div_ceil(LOCKED_PER_TABLE_BYTE);
    for (room, on_gpu) in [(two + tables - 1, 1), (two + tables, 2)] {
        let mut plan = Plan::new(tiny.gguf());
        plan.memory(dense);
        let mut rooms = [(&gpus[0], Bytes(room))];
        let planned = plan_experts(&mut plan, &experts, &mut rooms).unwrap();
        let mut placed = plan.read(Readers::default()).unwrap();
        let placed = gpus_of(&mut placed, planned, &gpus);
        assert_eq!(
            placed.iter().flatten().count(),
            on_gpu,
            "a room of {room} bytes"
        );
    }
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
