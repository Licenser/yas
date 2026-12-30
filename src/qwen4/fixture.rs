//! A Qwen4 model made up for the tests: every kind of layer the model has, few and small, with the
//! sizes its kernels take and random weights.

use crate::attention::kept::Precision;
use crate::experts::places::{Places, Settings};
use crate::gpu::{Bytes, Gpu, MATRIX_ALIGN, Own};
use crate::matrix::Matrix;
use crate::model_files::fixture::{Drawing, model, parts, spec};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::qwen4::config::{ARCHITECTURE, Config, Mixer};
use crate::qwen4::memory::Drafted;
use crate::qwen4::model::Model;

/// What a made model's matrices are stored as.
#[derive(Clone, Copy, Debug)]
pub struct Kinds {
    /// The projections of the mixers, the shared expert and the per-layer embedding.
    pub dense: NumberFormat,
    /// The hyper-connections' projections, narrower than a K type's block.
    pub hyper: NumberFormat,
    /// The routed experts' gates and ups, then their downs, the other way round in every other layer.
    pub experts: [NumberFormat; 2],
}

/// Types a GPU multiplies in int8, as a served model has them.
pub const LEVELS: Kinds = Kinds {
    dense: NumberFormat::Q6_K,
    hyper: NumberFormat::Q8_0,
    experts: [NumberFormat::Q5_K, NumberFormat::Q4_K],
};

/// Types whose products are sums of floats everywhere, the CPU included.
pub const FLOATS: Kinds = Kinds {
    dense: NumberFormat::BF16,
    hyper: NumberFormat::F32,
    experts: [NumberFormat::BF16; 2],
};

/// The vocabulary of most tests, and one longer than the ids a draft's head starts from.
pub const VOCAB: usize = 512;
pub const LONG_VOCAB: usize = 33_024;

/// How far logits lie apart, relative to the larger of 1 and their size, that another order of the
/// same sums gives: keys, values and long calls of the delta nets round to f16.
pub const HALVES: f32 = 2e-3;

/// How far logits of a model in [`LEVELS`] lie apart, as [`HALVES`] counts it, once a rounding of
/// what an int8 product reads falls to the other side; those of another text lie further apart.
pub const STEPS: f32 = 0.1;

/// Rows of each range of the table that the n-grams' heads hash into.
const BUCKET: u64 = 251;

/// The settings of the made model: an attention layer, which adds the per-layer embedding, between
/// two delta nets, and an attention layer that predicts the next token. Counts and widths that mean
/// different things are different numbers where the kernels let them.
pub fn metadata() -> Vec<(String, Value)> {
    let u32s = |values: &[u32]| Value::Array(values.iter().copied().map(Value::U32).collect());
    let u64s = |values: &[u64]| Value::Array(values.iter().copied().map(Value::U64).collect());
    let delta = [true, false, true, false];
    let mut pairs = vec![(
        "general.architecture".into(),
        Value::String(ARCHITECTURE.into()),
    )];
    let settings = [
        ("block_count", Value::U32(4)),
        ("nextn_predict_layers", Value::U32(1)),
        ("context_length", Value::U32(8192)),
        ("embedding_length", Value::U32(256)),
        ("attention.head_count", Value::U32(8)),
        ("attention.head_count_kv", Value::U32(1)),
        ("attention.key_length", Value::U32(256)),
        ("attention.value_length", Value::U32(256)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("rope.dimension_count", Value::U32(64)),
        ("rope.freq_base", Value::F32(1e7)),
        ("expert_count", Value::U32(10)),
        ("expert_used_count", Value::U32(3)),
        ("expert_feed_forward_length", Value::U32(512)),
        ("expert_shared_feed_forward_length", Value::U32(256)),
        ("ssm.conv_kernel", Value::U32(4)),
        ("ssm.state_size", Value::U32(128)),
        ("ssm.group_count", Value::U32(2)),
        ("ssm.time_step_rank", Value::U32(4)),
        ("ssm.inner_size", Value::U32(512)),
        (
            "attention.recurrent_layers",
            Value::Array(delta.map(Value::Bool).to_vec()),
        ),
        ("hyper_connection.count", Value::U32(4)),
        ("hyper_connection.low_rank", Value::U32(64)),
        ("attention.indexer.head_count", Value::U32(2)),
        ("attention.indexer.key_length", Value::U32(128)),
        // Four blocks of four rows, so that a few tens of tokens pick among theirs.
        ("attention.indexer.top_k", Value::U32(16)),
        (
            "attention.compress_ratios",
            u32s(&delta.map(|delta| if delta { 0 } else { 4 })),
        ),
        ("ple.layers", u32s(&[1])),
        ("ple.ngram_size", Value::U32(3)),
        ("ple.heads_per_ngram", Value::U32(2)),
        ("ple.conv_kernel", Value::U32(4)),
        ("ple.eos_token_id", Value::U32(1)),
        ("embedding_length_per_layer_input", Value::U32(64)),
        (
            "ple.layer_multipliers",
            u64s(&[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
        ),
        (
            "ple.head_offsets",
            u64s(&[0, BUCKET, 2 * BUCKET, 3 * BUCKET]),
        ),
        ("ple.head_vocab_sizes", u64s(&[BUCKET; 4])),
    ];
    pairs.extend(settings.map(|(key, value)| (format!("{ARCHITECTURE}.{key}"), value)));
    pairs
}

/// The made model of `vocab` tokens with matrices of `kinds`, the same every time.
pub fn tiny(kinds: Kinds, vocab: usize) -> ModelFiles {
    tiny_with(kinds, vocab, &[])
}

/// [`tiny`] with the counts and widths `changed` among its settings.
pub fn tiny_with(kinds: Kinds, vocab: usize, changed: &[(&str, usize)]) -> ModelFiles {
    let mut metadata = metadata();
    for &(name, count) in changed {
        let key = format!("{ARCHITECTURE}.{name}");
        let (_, value) = metadata.iter_mut().find(|(at, _)| *at == key).unwrap();
        *value = Value::U32(u32::try_from(count).unwrap());
    }
    let config = Config::from_metadata(&metadata.iter().cloned().collect()).unwrap();
    // A draw whose attention picks the same blocks of rows however its sums round.
    let mut draw = Drawing::new(5);
    let (dim, width) = (config.dim, config.hyper.copies * config.dim);
    draw.matrix("token_embd.weight", kinds.dense, [dim, vocab]);
    draw.matrix("output.weight", kinds.dense, [dim, vocab]);
    let table = config.ple.buckets.iter().sum::<i64>();
    let table = usize::try_from(table).unwrap();
    draw.matrix(
        "per_layer_token_embd.weight",
        kinds.hyper,
        [config.ple.head_dim, table],
    );
    hyper(&mut draw, &config, kinds, "output_hc", false);
    let trunk = config.layers.len();
    for (l, &mixer) in config.layers.iter().chain(&config.next).enumerate() {
        layer(&mut draw, &config, kinds, l, mixer);
    }
    let name = |part: &str| format!("blk.{}.ple_{part}.weight", config.ple.layer);
    draw.matrix(&name("key"), kinds.dense, [dim, width]);
    draw.matrix(&name("value"), kinds.dense, [dim, dim]);
    for part in ["norm_key", "norm_query", "norm_conv"] {
        draw.floats(&name(part), &[width], 0.5..1.5);
    }
    draw.floats(&name("conv1d"), &[config.ple.taps, width], -0.5..0.5);
    let name = |part: &str| format!("blk.{trunk}.nextn.{part}");
    draw.floats(&name("enorm.weight"), &[dim], 0.5..1.5);
    draw.floats(&name("hnorm.weight"), &[width], 0.5..1.5);
    draw.matrix(&name("eh_proj.weight"), kinds.dense, [2 * dim, dim]);
    hyper(&mut draw, &config, kinds, &name("hc_head"), false);
    model(&metadata, &draw.tensors)
}

/// `gguf`, a made model, with the setting that names the token of a picture's rows.
pub fn seeing(gguf: &ModelFiles) -> ModelFiles {
    let (mut settings, tensors) = parts(gguf);
    let key = format!("{ARCHITECTURE}.ple.image_token_id");
    settings.push((key, Value::U32(3)));
    model(&settings, &tensors)
}

/// `gguf` with the projections that read the same input in a tensor each, as some files store them:
/// in the type they share, or the second of each pair `decoded` to f32.
pub fn apart(gguf: &ModelFiles, decoded: bool) -> ModelFiles {
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let (rank, delta) = (config.hyper.rank, config.delta);
    let pairs = [
        ("attn_qkv_gate", ["attn_qkv", "attn_gate"], delta.channels()),
        (
            "ssm_beta_alpha",
            ["ssm_beta", "ssm_alpha"],
            delta.value_heads,
        ),
        (
            "hc_attn_down_inject",
            ["hc_attn_down", "hc_attn_inject"],
            rank,
        ),
        ("hc_ffn_down_inject", ["hc_ffn_down", "hc_ffn_inject"], rank),
    ];
    let (settings, tensors) = parts(gguf);
    let mut stored = Vec::new();
    for tensor in tensors {
        let found = (pairs.iter()).find(|(whole, ..)| tensor.name.contains(&format!(".{whole}.")));
        let Some((whole, names, first)) = found else {
            stored.push(tensor);
            continue;
        };
        let &[cols, rows] = &tensor.dims[..] else {
            panic!("a matrix")
        };
        let first = *first as u64;
        let cut =
            tensor.data.len() / usize::try_from(rows).unwrap() * usize::try_from(first).unwrap();
        let (before, after) = tensor.data.split_at(cut);
        let [before_name, after_name] = names.map(|name| tensor.name.replace(whole, name));
        stored.push(spec(
            &before_name,
            tensor.kind,
            &[cols, first],
            before.to_vec(),
        ));
        let shape = [cols, rows - first];
        stored.push(if decoded {
            let matrix = Matrix::new(tensor.kind, &shape, after).unwrap();
            let mut values = vec![0.0; matrix.cols() * matrix.rows()];
            for (row, out) in values.chunks_exact_mut(matrix.cols()).enumerate() {
                matrix.row(row, out);
            }
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            spec(&after_name, NumberFormat::F32, &shape, bytes)
        } else {
            spec(&after_name, tensor.kind, &shape, after.to_vec())
        });
    }
    model(&settings, &stored)
}

/// The tensors of a hyper-connection's read, with an injection where the read has a write.
fn hyper(draw: &mut Drawing, config: &Config, kinds: Kinds, part: &str, inject: bool) {
    let (rank, copies) = (config.hyper.rank, config.hyper.copies);
    let width = copies * config.dim;
    draw.floats(&format!("{part}_norm.weight"), &[width], 0.5..1.5);
    if inject {
        let name = format!("{part}_down_inject.weight");
        draw.matrix(&name, kinds.hyper, [width, rank + copies]);
    } else {
        draw.matrix(&format!("{part}_down.weight"), kinds.hyper, [width, rank]);
    }
    draw.matrix(&format!("{part}_up.weight"), kinds.hyper, [rank, width]);
}

/// The tensors of layer `l`, whose tokens `mixer` mixes.
fn layer(draw: &mut Drawing, config: &Config, kinds: Kinds, l: usize, mixer: Mixer) {
    let name = |part: &str| format!("blk.{l}.{part}");
    let dim = config.dim;
    hyper(draw, config, kinds, &name("hc_attn"), true);
    hyper(draw, config, kinds, &name("hc_ffn"), true);
    match mixer {
        Mixer::Delta => delta(draw, config, kinds, l),
        Mixer::Attention => attention(draw, config, kinds, l),
    }
    let m = &config.moe;
    let matrices = |hidden| {
        [
            ("gate", [dim, hidden]),
            ("up", [dim, hidden]),
            ("down", [hidden, dim]),
        ]
    };
    for (part, [cols, rows]) in matrices(m.hidden) {
        let name = name(&format!("ffn_{part}_exps.weight"));
        let kind = kinds.experts[(l + usize::from(part == "down")) % 2];
        draw.stack(&name, kind, [cols, rows, m.experts]);
    }
    for (part, shape) in matrices(m.shared_hidden) {
        draw.matrix(
            &name(&format!("ffn_{part}_shexp.weight")),
            kinds.dense,
            shape,
        );
    }
    draw.matrix(
        &name("ffn_gate_inp.weight"),
        NumberFormat::F32,
        [dim, m.experts],
    );
    draw.floats(&name("ffn_gate_inp_shexp.weight"), &[dim], -0.1..0.1);
}

/// The tensors of layer `l`'s delta net.
fn delta(draw: &mut Drawing, config: &Config, kinds: Kinds, l: usize) {
    let name = |part: &str| format!("blk.{l}.{part}");
    let (dim, d) = (config.dim, &config.delta);
    let (channels, output) = (d.channels(), d.output());
    draw.matrix(
        &name("attn_qkv_gate.weight"),
        kinds.dense,
        [dim, channels + output],
    );
    draw.matrix(
        &name("ssm_beta_alpha.weight"),
        kinds.dense,
        [dim, 2 * d.value_heads],
    );
    draw.matrix(&name("ssm_out.weight"), kinds.dense, [output, dim]);
    draw.floats(&name("ssm_conv1d.weight"), &[d.taps, channels], -0.5..0.5);
    draw.floats(&name("ssm_dt.bias"), &[d.value_heads], -1.0..1.0);
    draw.floats(&name("ssm_a"), &[d.value_heads], -2.0..-0.1);
    draw.floats(&name("ssm_norm.weight"), &[d.value_dim], 0.5..1.5);
}

/// The tensors of layer `l`'s attention and its indexer.
fn attention(draw: &mut Drawing, config: &Config, kinds: Kinds, l: usize) {
    let name = |part: &str| format!("blk.{l}.{part}");
    let (dim, a, i) = (config.dim, &config.attention, &config.indexer);
    let (queries, keys) = (a.heads * a.head_dim, a.kv_heads * a.head_dim);
    draw.matrix(&name("attn_q.weight"), kinds.dense, [dim, 2 * queries]);
    draw.matrix(&name("attn_k.weight"), kinds.dense, [dim, keys]);
    draw.matrix(&name("attn_v.weight"), kinds.dense, [dim, keys]);
    draw.matrix(&name("attn_output.weight"), kinds.dense, [queries, dim]);
    draw.matrix(
        &name("indexer.q_proj.weight"),
        kinds.dense,
        [dim, i.heads * i.head_dim],
    );
    draw.matrix(
        &name("indexer.k_proj.weight"),
        kinds.dense,
        [dim, i.head_dim],
    );
    for part in ["attn_q_norm", "attn_k_norm"] {
        draw.floats(&name(&format!("{part}.weight")), &[a.head_dim], 0.5..1.5);
    }
    for part in ["indexer.q_norm", "indexer.k_norm"] {
        draw.floats(&name(&format!("{part}.weight")), &[i.head_dim], 0.5..1.5);
    }
}

/// The model in `gguf`, with its next-token layer where it `drafts`, among `gpus`, each with room for
/// `experts` of its routed experts beside the page tables of the others, `ram` of them in memory too.
pub fn among<'a>(
    gguf: &'a ModelFiles,
    gpus: &'a [Own],
    drafts: bool,
    experts: usize,
    ram: usize,
) -> Model<'a> {
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let matrices = gguf.tensors().filter(|(name, _)| name.contains("_exps."));
    let sizes = matrices.map(|(_, tensor)| tensor.mapped().unwrap().len() / config.moe.experts);
    let expert = 3 * sizes.max().unwrap().next_multiple_of(MATRIX_ALIGN);
    let settings = Settings {
        card: Bytes(experts * expert + expert / 2),
        ram: Some(Bytes(ram * expert)),
        ..Settings::default()
    };
    let places = Places::new(gpus.iter().map(|own| &**own), settings).unwrap();
    let drafted = if drafts { Drafted::Next } else { Drafted::No };
    Model::load_among(gguf, None, config, drafted, places).unwrap()
}

/// The model of `gguf` on `gpu`, which keeps its keys and values in `kept`.
pub fn keeping<'a>(gguf: &'a ModelFiles, gpu: &'a Gpu, kept: Precision) -> Model<'a> {
    let mut config = Config::from_metadata(gguf.metadata()).unwrap();
    config.attention.kept = kept;
    let places = Places::new([gpu], Settings::default()).unwrap();
    Model::load_among(gguf, None, config, Drafted::Next, places).unwrap()
}
