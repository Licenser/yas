use super::PARAMETERS;
use crate::model_files::fixture::{Spec, gguf, model, parts};
use crate::model_files::listing::regrouped;
use crate::model_files::{FileError, ModelFiles, Value};
use crate::vision::config::Config;
use crate::vision::fixture::tiny_mistral;
use proptest::prelude::*;
use serde_json::{Value as Json, json};
use std::fs;
use std::sync::LazyLock;

/// The made encoder under the names yas reads.
static TINY: LazyLock<ModelFiles> = LazyLock::new(tiny_mistral);

/// What `params.json` would say of the made encoder.
pub fn parameters() -> Json {
    json!({
        "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 3, "num_attention_heads": 4,
        "num_channels": 3, "patch_size": 4, "image_size": 40, "max_image_size": 40, "spatial_merge_size": 2,
        "rope_theta": 10000.0, "mm_projector_id": "patch_merge", "add_pre_mm_projector_layer_norm": true,
        "adapter_bias": false, "projector_gelu_tanh_approximate": true,
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
    })
}

/// The made encoder's tensors as Mistral orders their values, still under the names yas reads.
fn mistrals() -> Vec<Spec> {
    let (dim, heads) = (64, 4);
    let ordered = parts(&TINY).1.into_iter().map(|tensor| {
        let data = if tensor.name.ends_with("attn_qkv.weight") {
            let rows: Vec<&[u8]> = tensor.data.chunks_exact(2 * dim).collect();
            let half = dim / heads / 2;
            // The pairs of each head, of the queries and then the keys: a value beside the one it turns with.
            let turned = (0..2 * heads).flat_map(|head| {
                let start = head * 2 * half;
                (0..half).flat_map(move |pair| [start + pair, start + pair + half])
            });
            let order = turned.chain(2 * dim..3 * dim);
            order.flat_map(|row| rows[row].to_vec()).collect()
        } else if tensor.name == "mm.patch_merger.weight" {
            let rows = tensor.data.chunks_exact(4 * 2 * dim);
            // Of each value of a row those of the token's four patches.
            let of = |row: &[u8]| {
                let values =
                    (0..dim).flat_map(|value| (0..4).map(move |patch| patch * dim + value));
                values
                    .flat_map(|at| [row[2 * at], row[2 * at + 1]])
                    .collect::<Vec<u8>>()
            };
            rows.flat_map(of).collect()
        } else {
            tensor.data
        };
        Spec { data, ..tensor }
    });
    ordered.collect()
}

/// The made encoder's tensors as Aether's files hold them.
pub fn aethers() -> Vec<Spec> {
    let mut own = mistrals();
    for block in 0..3 {
        let [mut gate, up] = ["gate", "up"].map(|part| {
            let name = format!("v.blk.{block}.ffn_{part}.weight");
            let at = own.iter().position(|tensor| tensor.name == name).unwrap();
            own.remove(at)
        });
        gate.name = format!("v.blk.{block}.ffn_gate_up.weight");
        gate.dims[1] += up.dims[1];
        gate.data.extend(up.data);
        own.push(gate);
    }
    let named = own.into_iter().map(|tensor| {
        let name = tensor.name.strip_suffix(".weight").unwrap();
        let name = match name {
            "v.pre_ln" => "v.ln_pre".to_owned(),
            "mm.input_norm" => "v.pre_proj_norm".to_owned(),
            "mm.patch_merger" => "v.merger".to_owned(),
            "mm.1" => "v.adapter_in".to_owned(),
            "mm.2" => "v.adapter_out".to_owned(),
            name => name
                .replace(".ln1", ".attn_norm")
                .replace(".ln2", ".ffn_norm"),
        };
        Spec { name, ..tensor }
    });
    named.collect()
}

/// The made encoder's tensors as Mistral's release holds them.
pub fn released() -> Vec<Spec> {
    let mut named = Vec::new();
    for tensor in mistrals() {
        let name = tensor.name.strip_suffix(".weight").unwrap();
        let alone = match name {
            "v.patch_embd" => Some("vision_encoder.patch_conv"),
            "v.pre_ln" => Some("vision_encoder.ln_pre"),
            "mm.input_norm" => Some("pre_mm_projector_norm"),
            "mm.patch_merger" => Some("patch_merger.merging_layer"),
            "mm.1" => Some("vision_language_adapter.w_in"),
            "mm.2" => Some("vision_language_adapter.w_out"),
            _ => None,
        };
        if let Some(name) = alone {
            let name = format!("{name}.weight");
            named.push(Spec { name, ..tensor });
            continue;
        }
        let (block, part) = name
            .strip_prefix("v.blk.")
            .unwrap()
            .split_once('.')
            .unwrap();
        let parts: &[&str] = match part {
            "ln1" => &["attention_norm"],
            "attn_qkv" => &["attention.wq", "attention.wk", "attention.wv"],
            "attn_out" => &["attention.wo"],
            "ln2" => &["ffn_norm"],
            "ffn_gate" => &["feed_forward.w1"],
            "ffn_down" => &["feed_forward.w2"],
            "ffn_up" => &["feed_forward.w3"],
            _ => panic!("{part}"),
        };
        let mut dims = tensor.dims.clone();
        *dims.last_mut().unwrap() /= parts.len() as u64;
        let each = tensor.data.chunks_exact(tensor.data.len() / parts.len());
        named.extend(parts.iter().zip(each).map(|(part, data)| Spec {
            name: format!("vision_encoder.transformer.layers.{block}.{part}.weight"),
            dims: dims.clone(),
            data: data.to_vec(),
            ..tensor
        }));
    }
    named
}

/// Whether `encoder` is the made one.
pub fn check(encoder: &ModelFiles) {
    let sizes = [encoder, &TINY].map(|files| Config::from_metadata(files.metadata()).unwrap());
    assert_eq!(sizes[0], sizes[1]);
    for (name, tensor) in TINY.tensors() {
        let got = encoder.tensor(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!((got.kind, got.shape), (tensor.kind, tensor.shape), "{name}");
        assert!(got.bytes() == tensor.bytes(), "{name}");
    }
    assert_eq!(encoder.tensors().count(), TINY.tensors().count());
}

/// The settings of an encoder's file that holds `parameters`.
fn stating(parameters: &Json) -> [(String, Value); 2] {
    let settings = [
        ("general.architecture", "clip".to_owned()),
        (PARAMETERS, parameters.to_string()),
    ];
    settings.map(|(key, text)| (key.to_owned(), Value::String(text)))
}

#[test]
fn an_encoder_with_the_names_of_aether_or_of_the_release_is_the_same_encoder() {
    for tensors in [aethers(), released()] {
        check(&model(&stating(&parameters()), &tensors));
    }
}

/// Packs made from a checkpoint of another form tell only the sizes.
#[test]
fn an_encoder_whose_settings_tell_only_its_sizes_is_the_same_encoder() {
    let mut told = parameters();
    for key in [
        "mm_projector_id",
        "add_pre_mm_projector_layer_norm",
        "adapter_bias",
        "projector_gelu_tanh_approximate",
    ] {
        told.as_object_mut().unwrap().remove(key).unwrap();
    }
    check(&model(&stating(&told), &aethers()));
}

#[test]
fn an_encoder_that_yas_does_not_run_is_refused_by_what_it_does() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("encoder.gguf");
    for (key, value) in [
        ("mm_projector_id", json!("mlp")),
        ("num_channels", json!(1)),
        ("add_pre_mm_projector_layer_norm", json!(false)),
        ("adapter_bias", json!(true)),
        ("projector_gelu_tanh_approximate", json!(false)),
    ] {
        let mut stated = parameters();
        stated[key] = value.clone();
        fs::write(&path, gguf(&stating(&stated), &aethers())).unwrap();
        let refused = ModelFiles::open(&path).map(|_| ());
        assert!(
            matches!(refused, Err(FileError::Names { .. })),
            "{key} {value}: {refused:?}"
        );
    }
}

proptest! {
    /// Putting values patch after patch moves each to the place of its patch and its input, whatever its width.
    #[test]
    fn regrouped_values_go_by_their_patch(rows in 1..4_usize, inputs in 1..9_usize, patches in 1..5_usize) {
        let value = |row: usize, input: usize, patch: usize| u16::try_from(row << 8 | input << 4 | patch).unwrap();
        let each = |of: &dyn Fn(usize, usize) -> u16, [first, second]: [usize; 2]| -> Vec<u8> {
            (0..first).flat_map(|a| (0..second).map(move |b| (a, b)))
                .flat_map(|(a, b)| of(a, b).to_le_bytes()).collect()
        };
        let held: Vec<u8> = (0..rows)
            .flat_map(|row| each(&|input, patch| value(row, input, patch), [inputs, patches])).collect();
        let want: Vec<u8> = (0..rows)
            .flat_map(|row| each(&|patch, input| value(row, input, patch), [patches, inputs])).collect();
        let got = regrouped(&held, 2 * inputs * patches, patches, 2);
        prop_assert_eq!(got, want);
    }
}
