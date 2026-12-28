//! A Mistral 5 model made up for the tests: every kind of layer the model has, few and small, with the
//! sizes its kernels take and random weights.

use super::config::{ARCHITECTURE, Config, Feed, Mixer};
use super::model::Model;
use crate::experts::places::{Places, Settings};
use crate::gpu::{Bytes, Gpu, MATRIX_ALIGN, opened_for_models};
use crate::model_files::fixture::{Drawing, model, parts};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use std::ops::Deref;
use std::sync::{LazyLock, Mutex, PoisonError};

/// What a made model's matrices are stored as.
#[derive(Clone, Copy)]
struct Kinds {
    /// The projections of the mixers, and the shared expert, the dense networks and the latents.
    dense: NumberFormat,
    /// To the gates of the delta nets' states.
    gates: NumberFormat,
    /// The routed experts' ups, then their downs.
    experts: [NumberFormat; 2],
}

/// Types a GPU multiplies in int8, beside gates it does not, as served models have them.
const LEVELS: Kinds = Kinds {
    dense: NumberFormat::Q6_K,
    gates: NumberFormat::BF16,
    experts: [NumberFormat::Q5_K, NumberFormat::Q4_K],
};

/// The type every engine multiplies without rounding what it reads.
const FLOATS: Kinds = Kinds {
    dense: NumberFormat::F32,
    gates: NumberFormat::F32,
    experts: [NumberFormat::F32; 2],
};

pub const VOCAB: usize = 512;

/// `gguf`, a made model, with a vocabulary that names the tokens of a picture.
pub fn seeing(gguf: &ModelFiles) -> ModelFiles {
    let (mut settings, tensors) = parts(gguf);
    let names = ["[IMG]", "[IMG_BREAK]", "[IMG_END]"].map(|name| Value::String(name.into()));
    let key = "tokenizer.ggml.tokens".to_owned();
    settings.push((key, Value::Array(names.into())));
    model(&settings, &tensors)
}

/// The norm before the routed experts alone.
const EXPERTS_NORM: &str = "ffn_pre_exp_norm";

/// The made models, each made once for all tests of a process: of [`FLOATS`] and of [`LEVELS`], each
/// with the bias of the routers on the scores and on the logits.
pub static FLOATING: LazyLock<ModelFiles> = LazyLock::new(|| tiny(FLOATS));
pub static FLOATING_LOGIT: LazyLock<ModelFiles> = LazyLock::new(|| on_logits(&FLOATING));
pub static LEVELLED: LazyLock<ModelFiles> = LazyLock::new(|| tiny(LEVELS));
pub static LEVELLED_LOGIT: LazyLock<ModelFiles> = LazyLock::new(|| on_logits(&LEVELLED));

/// The model of [`LEVELLED_LOGIT`] with its next-token layer, whole on a GPU of each architecture models
/// run on, loaded once for all tests of a process. One test at a time runs one, as a model has its GPU
/// for itself.
static WHOLE: LazyLock<Vec<Mutex<Model>>> = LazyLock::new(|| {
    let load = |gpu: &'static Gpu| {
        let gpus: &'static [&Gpu] = Box::leak(Box::new([gpu]));
        Mutex::new(among(&LEVELLED_LOGIT, gpus, true, 3 * EXPERTS, 0))
    };
    let gpus: &'static [Gpu] = opened_for_models().leak();
    gpus.iter().map(load).collect()
});

/// Runs `check` with each of the models of [`WHOLE`].
pub fn on_each(check: impl Fn(&Model)) {
    on_first(WHOLE.len(), check);
}

/// Runs `check` with the model on the first card, as what a model does with passes and drafts is the same on any card.
pub fn on_one(check: impl Fn(&Model)) {
    on_first(1, check);
}

/// Runs `check` with the first `count` of the models of [`WHOLE`].
fn on_first(count: usize, check: impl Fn(&Model)) {
    for shared in WHOLE.iter().take(count) {
        let model = shared.lock().unwrap_or_else(PoisonError::into_inner);
        println!("on {:?}", model.gpu().architecture());
        check(&model);
    }
}

/// The experts of each layer that has some.
pub const EXPERTS: usize = 10;

/// The settings of the made model: a dense layer, two blocks that end in experts, one after an
/// attention layer and one after a delta net and a bare layer, a dense layer, and the next-token
/// layer. The bias of its routers goes to the `space` named.
pub fn metadata(space: &str) -> Vec<(String, Value)> {
    let each = |values: [u32; 6]| Value::Array(values.map(Value::U32).to_vec());
    let mut pairs = vec![(
        "general.architecture".into(),
        Value::String(ARCHITECTURE.into()),
    )];
    let settings = [
        ("block_count", Value::U32(6)),
        ("nextn_predict_layers", Value::U32(1)),
        ("context_length", Value::U32(8192)),
        ("embedding_length", Value::U32(512)),
        ("vocab_size", Value::U32(u32::try_from(VOCAB).unwrap())),
        ("feed_forward_length", each([768, 0, 0, 0, 1024, 0])),
        ("expert_feed_forward_length", each([0, 512, 0, 512, 0, 512])),
        ("attention.head_count", Value::U32(4)),
        ("attention.head_count_kv", each([0, 1, 0, 0, 0, 1])),
        ("attention.key_length", Value::U32(256)),
        ("attention.value_length", Value::U32(256)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("attention.indexer.key_length", Value::U32(128)),
        // So few rows that some tens of tokens pick among their own, by so many heads that few rows tie.
        ("attention.indexer.head_count", Value::U32(8)),
        ("attention.indexer.top_k", Value::U32(16)),
        ("expert_count", Value::U32(u32::try_from(EXPERTS).unwrap())),
        ("expert_used_count", Value::U32(3)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_weights_scale", Value::F32(3.16)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_gating_func", Value::U32(2)),
        ("moe_latent_size", Value::U32(256)),
        ("router_bias_space", Value::String(space.into())),
        ("ssm.conv_kernel", Value::U32(4)),
        ("ssm.state_size", Value::U32(128)),
        ("ssm.group_count", Value::U32(4)),
        ("ssm.time_step_rank", Value::U32(4)),
        ("ssm.inner_size", Value::U32(256)),
        ("ssm.decay_min", Value::F32(-20.0)),
        ("hyper_connection.count", Value::U32(3)),
    ];
    pairs.extend(settings.map(|(key, value)| (format!("{ARCHITECTURE}.{key}"), value)));
    pairs
}

/// The made model with matrices of `kinds`, the bias of its routers on the scores, the same every time.
fn tiny(kinds: Kinds) -> ModelFiles {
    let metadata = metadata("score");
    let config = Config::from_metadata(&metadata.iter().cloned().collect()).unwrap();
    let mut draw = Drawing::new(5);
    let dim = config.dim;
    draw.matrix("token_embd.weight", kinds.dense, [dim, VOCAB]);
    draw.matrix("output.weight", kinds.dense, [dim, VOCAB]);
    draw.floats("output_norm.weight", &[dim], 0.5..1.5);
    draw.floats("hc_head_read.weight", &[config.streams], -0.5..1.0);
    for (l, layer) in config.layers.iter().enumerate() {
        let name = |part: &str| format!("blk.{l}.{part}.weight");
        match layer.mixer {
            Mixer::Delta => delta(&mut draw, &config, kinds, l),
            Mixer::Attention => attention(&mut draw, &config, kinds, l),
        }
        connect(&mut draw, &config, l, "attn");
        draw.floats(&name("attn_norm"), &[dim], 0.5..1.5);
        let Some(feed) = layer.feed else { continue };
        connect(&mut draw, &config, l, "ffn");
        draw.floats(&name("ffn_norm"), &[dim], 0.5..1.5);
        match feed {
            Feed::Dense { hidden } => {
                draw.matrix(&name("ffn_up"), kinds.dense, [dim, hidden]);
                draw.matrix(&name("ffn_down"), kinds.dense, [hidden, dim]);
            }
            Feed::Experts => {
                draw.floats(&name("hc_moe_read"), &[config.streams], -0.5..1.0);
                draw.floats(&name("ffn_pre_exp_norm"), &[dim], 0.5..1.5);
                experts(&mut draw, &config, kinds, l);
            }
        }
    }
    let l = config.layers.len();
    attention(&mut draw, &config, kinds, l);
    experts(&mut draw, &config, kinds, l);
    let name = |part: &str| format!("blk.{l}.{part}.weight");
    draw.matrix(&name("nextn.eh_proj"), kinds.dense, [2 * dim, dim]);
    let norms = ["nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm"];
    let own = ["attn_norm", "ffn_norm", EXPERTS_NORM];
    for part in norms.into_iter().chain(own) {
        draw.floats(&name(part), &[dim], 0.5..1.5);
    }
    model(&metadata, &draw.tensors)
}

/// The made model `scores` with the bias of its routers on the logits and one norm before the experts
/// of its next-token layer, as Flash has them.
fn on_logits(scores: &ModelFiles) -> ModelFiles {
    let config = Config::from_metadata(scores.metadata()).unwrap();
    let norm = format!("blk.{}.{EXPERTS_NORM}.weight", config.layers.len());
    let (_, mut tensors) = parts(scores);
    tensors.retain(|tensor| tensor.name != norm);
    model(&metadata("logit"), &tensors)
}

/// How layer `l` reads the streams before its part `part` and writes to them after it.
fn connect(draw: &mut Drawing, config: &Config, l: usize, part: &str) {
    let (count, name) = (config.streams, |what: &str| {
        format!("blk.{l}.hc_{part}_{what}.weight")
    });
    draw.floats(&name("read"), &[count], -0.5..1.0);
    draw.floats(&name("write"), &[count], -0.5..1.0);
    draw.floats(&name("mix"), &[count, count], -0.3..0.6);
}

/// The tensors of layer `l`'s delta net.
fn delta(draw: &mut Drawing, config: &Config, kinds: Kinds, l: usize) {
    let name = |part: &str| format!("blk.{l}.{part}");
    let (dim, d) = (config.dim, &config.delta);
    let (heads, output) = (d.value_heads, d.output());
    for (part, rows) in ["q", "k", "v"].into_iter().zip(d.kinds()) {
        let name = name(&format!("attn_{part}.weight"));
        draw.matrix(&name, kinds.dense, [dim, rows]);
    }
    draw.matrix(&name("attn_gate.weight"), kinds.dense, [dim, output]);
    draw.matrix(&name("attn_output.weight"), kinds.dense, [output, dim]);
    draw.matrix(
        &name("ssm_beta.weight"),
        kinds.gates,
        [dim, d.updates * heads],
    );
    draw.matrix(&name("ssm_alpha.weight"), kinds.gates, [dim, heads]);
    draw.floats(
        &name("ssm_conv1d.weight"),
        &[d.taps, d.channels()],
        -0.5..0.5,
    );
    draw.floats(&name("ssm_dt.bias"), &[heads], -1.0..1.0);
    draw.floats(&name("ssm_a.weight"), &[heads], -2.0..-0.1);
    draw.floats(&name("ssm_norm.weight"), &[output], 0.5..1.5);
}

/// The tensors of layer `l`'s attention and its indexer.
fn attention(draw: &mut Drawing, config: &Config, kinds: Kinds, l: usize) {
    let name = |part: &str| format!("blk.{l}.{part}");
    let (dim, a, i) = (config.dim, config.attention, &config.indexer);
    let (queries, own) = (a.queries * a.dim, a.keys * a.dim);
    let matrices = [
        ("attn_q", [dim, queries]),
        ("attn_k", [dim, own]),
        ("attn_v", [dim, own]),
        ("attn_output", [queries, dim]),
        ("indexer.attn_q_b", [dim, i.heads * i.head_dim]),
        ("indexer.attn_k", [dim, i.head_dim]),
        ("indexer.proj", [dim, i.heads]),
    ];
    for (part, shape) in matrices {
        draw.matrix(&name(&format!("{part}.weight")), kinds.dense, shape);
    }
    for (part, width) in [("q_norm", dim), ("k_norm", i.head_dim)] {
        draw.floats(&name(&format!("indexer.{part}.weight")), &[width], 0.5..1.5);
        draw.floats(&name(&format!("indexer.{part}.bias")), &[width], -0.5..0.5);
    }
}

/// The tensors of layer `l`'s experts.
fn experts(draw: &mut Drawing, config: &Config, kinds: Kinds, l: usize) {
    let name = |part: &str| format!("blk.{l}.{part}");
    let (dim, m) = (config.dim, &config.moe);
    let [up, down] = kinds.experts;
    draw.floats(&name("ffn_routed_norm.weight"), &[m.latent], 0.5..1.5);
    draw.floats(&name("exp_probs_b.bias"), &[m.experts], -0.1..0.1);
    let shape = [dim, m.experts];
    draw.matrix(&name("ffn_gate_inp.weight"), NumberFormat::F32, shape);
    draw.stack(
        &name("ffn_up_exps.weight"),
        up,
        [m.latent, m.hidden, m.experts],
    );
    draw.stack(
        &name("ffn_down_exps.weight"),
        down,
        [m.hidden, m.latent, m.experts],
    );
    let matrices = [
        ("ffn_up_shexp", [dim, m.hidden]),
        ("ffn_down_shexp", [m.hidden, dim]),
        ("ffn_latent_down", [dim, m.latent]),
        ("ffn_latent_up", [m.latent, dim]),
    ];
    for (part, shape) in matrices {
        draw.matrix(&name(&format!("{part}.weight")), kinds.dense, shape);
    }
}

/// The model in `gguf`, with its next-token layer where it `drafts`, among `gpus`, each with room for
/// `experts` of its routed experts beside the page tables of the others, `ram` of them in memory too.
pub fn among<'a>(
    gguf: &'a ModelFiles,
    gpus: &'a [impl Deref<Target = Gpu>],
    drafts: bool,
    experts: usize,
    ram: usize,
) -> Model<'a> {
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    configured(gguf, config, gpus, drafts, experts, ram)
}

/// [`among`] with the settings `config`.
pub fn configured<'a>(
    gguf: &'a ModelFiles,
    config: Config,
    gpus: &'a [impl Deref<Target = Gpu>],
    drafts: bool,
    experts: usize,
    ram: usize,
) -> Model<'a> {
    let matrices = gguf.tensors().filter(|(name, _)| name.contains("_exps."));
    let sizes = matrices.map(|(_, tensor)| tensor.mapped().unwrap().len() / config.moe.experts);
    let expert = 2 * sizes.max().unwrap().next_multiple_of(MATRIX_ALIGN);
    let settings = Settings {
        card: Bytes(experts * expert + expert / 2),
        ram: Some(Bytes(ram * expert)),
        ..Settings::default()
    };
    let places = Places::new(gpus.iter().map(|gpu| &**gpu), settings).unwrap();
    Model::load_among(gguf, None, config, drafts, places).unwrap()
}
