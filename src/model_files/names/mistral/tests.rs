use super::{NamesError, Parameters, layers, translate};
use crate::model_files::fixture::{Spec, gguf, model, parts, spec};
use crate::model_files::names::tekken;
use crate::model_files::strata::KNOWN;
use crate::model_files::{Metadata, ModelFiles, NumberFormat, TensorRef, Value};
use crate::nemochonk::fixture::LEVELLED;
use crate::quant::exl3::Bits;
use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::PathBuf;
use tempfile::TempDir;

/// The half-layers of the made model of `nemochonk`, and the numbers there of each layer's mixer and of the
/// network after it.
const PATTERN: &str = "M-*EMMEM-";
const NUMBERS: [(usize, usize); 5] = [(0, 1), (2, 2), (4, 4), (5, 5), (7, 8)];

/// What is stored of a read, a write and a stream's keep, with the weights released files give for it.
const LOGITS: [f32; 3] = [0.0, -5.3125, 2.0];
const READS: [f32; 3] = [0.5, 0.004_905_5, 0.880_797];
const WRITES: [f32; 3] = [1.0, 0.009_811, 1.761_594];
const KEEPS: [f32; 3] = [0.95, 0.900_49, 0.988_08];
/// Logarithms of decays, and the decays.
const LOGS: [f32; 4] = [0.0, -5.3125, 2.0, 1.0];
const DECAYS: [f32; 4] = [-1.0, -0.004_929_7, -7.389_056, -std::f32::consts::E];

/// Mistral's parameters of the made model.
pub fn parameters() -> String {
    serde_json::json!({
        "dim": 512, "n_heads": 4, "n_kv_heads": 1, "head_dim": 256, "hidden_dim": 768,
        "norm_eps": 1e-5, "vocab_size": 512, "max_position_embeddings": 8192,
        "hybrid_layer_pattern": PATTERN, "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "nope": "nope",
        "dsa": {"head_dim": 128, "n_heads": 8, "norm_eps": 1e-6, "topk": 16},
        "gdp": {
            "conv_kernel_size": 4, "decay": {"activation": "softplus", "lower_bound": -20.0},
            "n_qk_heads": 4, "n_v_heads": 4, "num_householder": 3, "output_gate": "mamba2",
            "qk_head_dim": 128, "v_head_dim": 64,
        },
        "moe": {
            "expert_hidden_dim": 512, "expert_latent_dim": 256, "num_experts": 10,
            "num_experts_per_tok": 3, "num_shared_experts": 1, "renorm_strategy": "NORMALIZED_SIGMOID",
            "routed_scale": 3.16, "router_bias_space": "score",
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    })
    .to_string()
}

/// The rows of `tensor` in `rows`.
fn cut(tensor: &Spec, rows: Range<usize>) -> Vec<u8> {
    let row = tensor.data.len() / usize::try_from(tensor.dims[1]).unwrap();
    tensor.data[rows.start * row..rows.end * row].to_vec()
}

/// Rows in runs of `width` that go update by update, put head by head.
fn by_head(tensor: &Spec, from: usize, width: usize) -> Vec<u8> {
    let runs = (0..4).flat_map(|head| (0..3).map(move |update| from + (update * 4 + head) * width));
    runs.flat_map(|start| cut(tensor, start..start + width))
        .collect()
}

/// `tensor` of the made model as files with Mistral's names hold it.
pub fn stored(tensor: &Spec) -> Vec<Spec> {
    let floats = |name: String, values: &[f32]| {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        spec(&name, NumberFormat::F32, &[values.len() as u64], bytes)
    };
    let renamed = |name: String| Spec {
        name,
        ..tensor.clone()
    };
    let Some(part) = tensor.name.strip_prefix("blk.") else {
        return vec![match tensor.name.as_str() {
            "token_embd.weight" => renamed("tok_embeddings.weight".into()),
            "output_norm.weight" => renamed("norm.weight".into()),
            "hc_head_read.weight" => floats("wide_residual_readout.read_logit".into(), &LOGITS),
            _ => renamed(tensor.name.clone()),
        }];
    };
    let (layer, part) = part.split_once('.').unwrap();
    let layer: usize = layer.parse().unwrap();
    let next = layer == NUMBERS.len();
    let (mixer, feed) = match NUMBERS.get(layer) {
        Some((mixer, feed)) => (format!("layers.{mixer}"), format!("layers.{feed}")),
        None => ("mtp_layers.0".into(), "mtp_layers.0".into()),
    };
    let delta = !next && layer != 1;
    let at = |own: &str| renamed(format!("{mixer}.attention.{own}"));
    let after = |own: &str| renamed(format!("{feed}.{own}"));
    let ordered = |own: &str, width| Spec {
        data: by_head(tensor, 0, width),
        ..at(own)
    };
    vec![match part {
        "attn_norm.weight" => renamed(format!("{mixer}.attention_norm.weight")),
        "attn_q.weight" => at("wq.weight"),
        "attn_k.weight" if delta => ordered("wk.weight", 128),
        "attn_v.weight" if delta => ordered("wv.weight", 64),
        "ssm_beta.weight" => ordered("w_beta.weight", 1),
        "attn_k.weight" => at("wk.weight"),
        "attn_v.weight" => at("wv.weight"),
        "attn_output.weight" => at("wo.weight"),
        "attn_gate.weight" => at("wo_gate.weight"),
        "ssm_alpha.weight" => at("w_decay.weight"),
        "ssm_dt.bias" => at("decay.dt_bias"),
        "ssm_norm.weight" => at("o_norm.weight"),
        "ssm_a.weight" => floats(format!("{mixer}.attention.decay.A_log"), &LOGS),
        "ssm_conv1d.weight" => {
            let part = |own: &str, rows: usize, data| {
                let name = format!("{mixer}.attention.{own}_conv1d.weight");
                spec(&name, tensor.kind, &[4, rows as u64], data)
            };
            return vec![
                part("q", 512, cut(tensor, 0..512)),
                part("k", 1536, by_head(tensor, 512, 128)),
                part("v", 768, by_head(tensor, 2048, 64)),
            ];
        }
        "indexer.q_norm.weight" => at("indexer.q_input_norm.weight"),
        "indexer.q_norm.bias" => at("indexer.q_input_norm.bias"),
        "indexer.k_norm.weight" | "indexer.k_norm.bias" => at(part),
        "indexer.attn_q_b.weight" => at("indexer.wq_b.weight"),
        "indexer.attn_k.weight" => at("indexer.wk.weight"),
        "indexer.proj.weight" => at("indexer.weights_proj.weight"),
        "ffn_norm.weight" => after("ffn_norm.weight"),
        "ffn_up.weight" => after("ffn.ffn.w1.weight"),
        "ffn_down.weight" => after("ffn.ffn.w2.weight"),
        "ffn_up_exps.weight" => after("experts.w1.weight"),
        "ffn_down_exps.weight" => after("experts.w2.weight"),
        "ffn_up_shexp.weight" => after("shared_experts.w1.weight"),
        "ffn_down_shexp.weight" => after("shared_experts.w2.weight"),
        "ffn_gate_inp.weight" => after("gate.weight"),
        "exp_probs_b.bias" => after("router_biases"),
        "ffn_latent_down.weight" => after("routed_expert_down_proj.weight"),
        "ffn_latent_up.weight" => after("routed_expert_up_proj.weight"),
        "ffn_routed_norm.weight" => after("routed_expert_norm.weight"),
        "ffn_pre_exp_norm.weight" => after("shortcut_moe_pre_norm.weight"),
        "hc_moe_read.weight" => floats(format!("{feed}.shortcut_moe_reader.read_logit"), &LOGITS),
        "nextn.eh_proj.weight" => renamed("mtp_linear.weight".into()),
        "nextn.enorm.weight" => renamed("mtp_norm_e.weight".into()),
        "nextn.hnorm.weight" => renamed("mtp_norm_h.weight".into()),
        "nextn.shared_head_norm.weight" => renamed("mtp_norm.weight".into()),
        _ => {
            let (place, own) = [("hc_attn_", &mixer), ("hc_ffn_", &feed)]
                .into_iter()
                .find_map(|(of, own)| Some((part.strip_prefix(of)?, own)))
                .unwrap_or_else(|| panic!("no name for {part}"));
            let connection = if part.starts_with("hc_attn_") {
                "attention"
            } else {
                "ffn"
            };
            let logit = match place {
                "read.weight" => "reader.read_logit",
                "write.weight" => "writer.write_logit",
                _ => "writer.discount.retention_logit",
            };
            floats(format!("{own}.{connection}_connection.{logit}"), &LOGITS)
        }
    }]
}

/// The made model in `shards` files with Mistral's names, and the path of the first.
fn written(shards: u16) -> (TempDir, PathBuf) {
    let tensors: Vec<Spec> = parts(&LEVELLED).1.iter().flat_map(stored).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = |no: u16| {
        dir.path()
            .join(format!("m-{:05}-of-{shards:05}.gguf", no + 1))
    };
    let each = tensors.len().div_ceil(shards.into());
    for (no, part) in (0..shards).zip(tensors.chunks(each)) {
        let settings = [
            ("general.architecture", Value::String("nemochonk".into())),
            ("nemochonk.params_json", Value::String(parameters())),
            ("split.no", Value::U16(no)),
            ("split.count", Value::U16(shards)),
            (
                "split.tensors.count",
                Value::I32(tensors.len().try_into().unwrap()),
            ),
        ];
        let settings = settings.map(|(key, value)| (key.to_owned(), value));
        fs::write(path(no), gguf(&settings, part)).unwrap();
    }
    let first = path(0);
    (dir, first)
}

/// The values of a tensor of f32.
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The made weights of the streams and decays, which `name` is one of.
fn known(name: &str) -> Option<Vec<f32>> {
    let kept = |i: usize| (0..3).map(move |j| if i == j { KEEPS[i] } else { 0.0 });
    Some(match name.rsplit_once('.')?.0 {
        name if name.ends_with("_read") => READS.to_vec(),
        name if name.ends_with("_write") => WRITES.to_vec(),
        name if name.ends_with("_mix") => (0..3).flat_map(kept).collect(),
        name if name.ends_with("ssm_a") => DECAYS.to_vec(),
        _ => return None,
    })
}

/// Checks that `model` holds the made model.
fn check(model: &ModelFiles) {
    let own: BTreeMap<_, _> = LEVELLED.tensors().collect();
    let read: BTreeMap<_, _> = model.tensors().collect();
    assert_eq!(
        read.keys().collect::<Vec<_>>(),
        own.keys().collect::<Vec<_>>()
    );
    for (name, tensor) in &own {
        same(name, read[name], *tensor);
    }
}

/// Checks that `got` is `tensor`, the made model's tensor `name`.
pub fn same(name: &str, got: TensorRef, tensor: TensorRef) {
    assert_eq!((got.kind, got.shape), (tensor.kind, tensor.shape), "{name}");
    let Some(want) = known(name) else {
        assert!(got.bytes() == tensor.bytes(), "{name}");
        return;
    };
    let got = floats(&got.bytes());
    let near = got
        .iter()
        .zip(&want)
        .all(|(a, b)| (a - b).abs() <= 2e-6 * b.abs().max(1.0));
    assert!(near, "{name}: {got:?}, not {want:?}");
}

/// The settings yas reads of `metadata`, without the widths of dense networks, which the made model has
/// two of and Mistral's parameters one.
pub fn settings(metadata: &Metadata) -> BTreeMap<String, Value> {
    let read = |key: &str| key.starts_with("nemochonk.") && key != "nemochonk.feed_forward_length";
    metadata.pairs().filter(|(key, _)| read(key)).collect()
}

#[test]
fn a_model_with_mistrals_names_is_the_same_model() {
    for shards in [1, 2] {
        let (_dir, path) = written(shards);
        let model = ModelFiles::open(&path).unwrap();
        check(&model);
        assert_eq!(settings(model.metadata()), settings(LEVELLED.metadata()));
    }
}

/// The keys and values of a delta net in tiles go by names that tell their rows' order, as the file holds them and with
/// their scales.
#[test]
fn keys_and_values_in_tiles_stay_head_by_head() {
    let kind = NumberFormat::EXL3(Bits::new(8).unwrap());
    let own = [("k", 1536_usize), ("v", 768)];
    let held = own.map(|(part, rows)| {
        let name = |end: &str| format!("layers.0.attention.w{part}.{end}");
        let tiles = (0..rows * 512 / 2).map(|at| u8::try_from(at % 251).unwrap());
        let weight = spec(&name("weight"), kind, &[512, rows as u64], tiles.collect());
        let scales = vec![7; 2 * (512 + rows)];
        let count = [512 + rows as u64];
        [
            weight,
            spec(&name("scales"), NumberFormat::F16, &count, scales),
        ]
    });
    let others = parts(&LEVELLED)
        .1
        .iter()
        .flat_map(stored)
        .collect::<Vec<_>>();
    let tensors: Vec<Spec> = (others.into_iter())
        .filter(|tensor| held.iter().all(|[weight, _]| weight.name != tensor.name))
        .chain(held.iter().flatten().cloned())
        .collect();
    let mut model = model(&[], &tensors);
    let settings = [(
        "nemochonk.params_json".to_owned(),
        Value::String(parameters()),
    )];
    let (_, named) = translate(&settings.into_iter().collect(), &model.tensors).unwrap();
    model.tensors = named;
    for ((part, _), [weight, scales]) in own.iter().zip(&held) {
        assert!(!model.tensors.has(&format!("blk.0.attn_{part}.weight")));
        for (end, spec) in [("weight", weight), ("scales", scales)] {
            let name = format!("blk.0.attn_{part}_by_head.{end}");
            let got = model.tensor(&name).unwrap();
            assert_eq!(
                (got.kind, got.shape.dims()),
                (spec.kind, &spec.dims[..]),
                "{name}"
            );
            assert!(*got.bytes() == *spec.data, "{name}");
        }
    }
}

#[test]
fn a_next_token_layer_comes_from_a_file_with_mistrals_names() {
    let (_dir, path) = written(2);
    let (metadata, tensors) = parts(&LEVELLED);
    let trunk: Vec<Spec> = (tensors.into_iter())
        .filter(|tensor| !tensor.name.starts_with("blk.5."))
        .collect();
    let mut model = crate::model_files::fixture::model(&metadata, &trunk);
    model.replace(&path, "blk.5.").unwrap();
    for (name, tensor) in LEVELLED.tensors() {
        assert!(
            model.tensor(name).unwrap().bytes() == tensor.bytes(),
            "{name}"
        );
    }
}

#[test]
fn a_model_yas_does_not_run_is_named() {
    let changed = parameters().replace("mamba2", "other");
    let settings = [("nemochonk.params_json".to_owned(), Value::String(changed))];
    let tensors = [spec(
        "tok_embeddings.weight",
        NumberFormat::F32,
        &[1],
        vec![0; 4],
    )];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    fs::write(&path, gguf(&settings, &tensors)).unwrap();
    let error = ModelFiles::open(&path).unwrap_err().to_string();
    assert!(
        error.ends_with("a model whose output gate is other, only mamba2"),
        "{error}"
    );
}

/// The parameters that yas knows name all it reads, of a model it runs.
#[test]
fn known_parameters_are_whole() {
    for (architecture, known) in KNOWN {
        let settings = [(
            "nemochonk.params_json".to_owned(),
            Value::String(known.into()),
        )];
        let parameters = Parameters::of(&settings.into_iter().collect());
        let layers = layers(&parameters.unwrap().hybrid_layer_pattern);
        assert_eq!(layers.unwrap().len(), 40, "{architecture}");
    }
}

#[test]
fn a_pattern_gives_each_mixer_what_follows_it() {
    let layers = layers("M-M*EME").unwrap();
    let seen: Vec<_> = (layers.iter())
        .map(|layer| {
            (
                layer.mixer,
                layer.attends,
                layer.feed.map(|(number, _)| number),
            )
        })
        .collect();
    let want = [
        (0, false, Some(1)),
        (2, false, None),
        (3, true, Some(3)),
        (5, false, Some(5)),
    ];
    assert_eq!(seen, want);
    for (pattern, at) in [("-M", '-'), ("ME-", '-'), ("MX", 'X')] {
        assert!(
            matches!(super::layers(pattern), Err(NamesError::Pattern(c)) if c == at),
            "{pattern}"
        );
    }
}

#[test]
fn merges_are_the_cuts_of_each_token_lowest_ranks_first() {
    let texts = ["<s>", "a", "b", "ab", "ba", "aba", "<s>a"];
    let merges = tekken::merges(&texts, |rank| rank > 0);
    assert_eq!(merges, ["a b", "b a", "a ba", "ab a"]);
}

/// Merges are listed for the tokens that are text, whichever integers a file gives the types of its tokens in.
#[test]
fn types_of_tokens_are_read_at_any_width() {
    let texts = ["<s>", "a", "b", "ab", "<s>a"].map(|text| Value::String(text.into()));
    let kinds = [3, 1, 1, 1, 3];
    for types in [
        kinds.map(|kind| Value::I32(kind.into())),
        kinds.map(|kind| Value::U32(kind.into())),
        kinds.map(|kind| Value::U64(kind.into())),
        kinds.map(Value::U8),
    ] {
        let settings = [
            (super::PARAMETERS, Value::String(parameters())),
            ("tokenizer.ggml.tokens", Value::Array(texts.to_vec())),
            ("tokenizer.ggml.token_type", Value::Array(types.to_vec())),
        ];
        let settings = settings.map(|(key, value)| (key.to_owned(), value));
        let tokens = spec("tok_embeddings.weight", NumberFormat::F32, &[1], vec![0; 4]);
        let model = crate::model_files::fixture::model(&settings, &[tokens]);
        let merges = model.metadata().get("tokenizer.ggml.merges");
        let want = Value::Array(vec![Value::String("a b".into())]);
        assert_eq!(merges, Some(&want), "{:?}", types[0]);
    }
}
