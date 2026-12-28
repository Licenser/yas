use super::{ALONE, OF_LAYERS};
use crate::model_files::ModelFiles;
use crate::model_files::aether::fixture::{file, id, sections};
use crate::model_files::fixture::{Spec, parts, spec};
use crate::model_files::names::mistral::tests::{parameters, same, settings, stored};
use crate::model_files::names::pictures;
use crate::nemochonk::fixture::{EXPERTS, LEVELLED};
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::fs;

/// The half-layers of the made model, and those whose experts Mistral's names count by.
const HALVES: usize = 9;
const ROUTED: [&str; 3] = ["layers.2", "layers.5", "mtp_layers.0"];

/// The matrices that Aether's files hold in one, and by how many rows they are padded to a multiple of.
const JOINED: [(&str, &[&str], u64); 5] = [
    ("gdp_in", &["wq", "wk", "wv", "wo_gate"], 1),
    ("gdp_ab", &["w_decay", "w_beta"], 1),
    ("gdp_conv", &["q_conv1d", "k_conv1d", "v_conv1d"], 1),
    ("attn_qkv", &["wq", "wk", "wv"], 1),
    ("idx_kw", &["indexer.wk", "indexer.weights_proj"], 16),
];

/// The rows of `matrices`, one below another as `name`, with rows of zeros up to a multiple of `padded`.
fn join(name: &str, matrices: Vec<Spec>, padded: u64) -> Spec {
    let rows: u64 = matrices.iter().map(|matrix| matrix.dims[1]).sum();
    let (kind, cols) = (matrices[0].kind, matrices[0].dims[0]);
    let row = matrices[0].data.len() / usize::try_from(matrices[0].dims[1]).unwrap();
    let data = matrices.into_iter().flat_map(|matrix| matrix.data);
    let mut data: Vec<u8> = data.collect();
    let rows = rows.next_multiple_of(padded);
    data.resize(row * usize::try_from(rows).unwrap(), 0);
    spec(name, kind, &[cols, rows], data)
}

/// The made model's tensors as Aether's files hold them, those of layer 0 with the delta net's inputs in two parts, and
/// the up and down matrices of the experts of each layer that has some.
fn held() -> (Vec<Spec>, Vec<[Spec; 2]>) {
    let stored = parts(&LEVELLED)
        .1
        .into_iter()
        .flat_map(|tensor| stored(&tensor));
    let mut left: BTreeMap<String, Spec> =
        stored.map(|tensor| (tensor.name.clone(), tensor)).collect();
    let experts = ROUTED.map(|layer| {
        ["w1", "w2"].map(|side| {
            left.remove(&format!("{layer}.experts.{side}.weight"))
                .unwrap()
        })
    });
    let mut held = Vec::new();
    let halves = (0..HALVES).map(|half| (format!("blk.{half}"), format!("layers.{half}")));
    let next = ("mtp".to_owned(), "mtp_layers.0".to_owned());
    for (to, from) in halves.chain([next]) {
        let attends = left.contains_key(&format!("{from}.attention.indexer.wk.weight"));
        for (name, matrices, padded) in JOINED {
            let has = matches!(name, "attn_qkv" | "idx_kw") == attends;
            let own = matrices.iter().filter(|_| has);
            let own = own.map(|matrix| left.remove(&format!("{from}.attention.{matrix}.weight")));
            let Some(mut own) = own
                .collect::<Option<Vec<Spec>>>()
                .filter(|own| !own.is_empty())
            else {
                continue;
            };
            let name = format!("{to}.{name}");
            if name == "blk.0.gdp_in" {
                held.push(join("blk.0.gdp_in.1", own.split_off(3), padded));
                held.push(join("blk.0.gdp_in.0", own, padded));
            } else {
                held.push(join(&name, own, padded));
            }
        }
        for (name, theirs) in OF_LAYERS {
            // A delta net and an attention layer each have a name of their own for what goes to the streams.
            if name == if attends { "gdp_out" } else { "attn_out" } {
                continue;
            }
            let own = left.remove(&format!("{from}.{theirs}"));
            held.extend(own.map(|own| Spec {
                name: format!("{to}.{name}"),
                ..own
            }));
        }
    }
    for (name, theirs) in ALONE {
        let own = left.remove(theirs).unwrap();
        held.push(Spec {
            name: name.to_owned(),
            ..own
        });
    }
    assert!(left.is_empty(), "{:?}", left.keys());
    (held, experts.into())
}

/// The sections of the file that holds the made model with `tensors` and `experts`.
fn written(tensors: Vec<Spec>, experts: &[[Spec; 2]]) -> Vec<(String, Vec<u8>)> {
    let own = json!({
        "general.architecture": "mistral5", "mistral5.expert_latent_length": 256,
        "mistral5.expert_feed_forward_length": 512, "mistral5.expert_count": EXPERTS,
    });
    let tensors: Vec<_> = tensors.into_iter().map(|tensor| ("gguf", tensor)).collect();
    let mut sections = sections(&own, &tensors, &[], &[]);
    sections.retain(|(name, _)| !name.starts_with("experts"));
    let (_, meta) = sections
        .iter_mut()
        .find(|(name, _)| name == "meta")
        .unwrap();
    let mut told: Json = serde_json::from_slice(meta).unwrap();
    told["params"] = serde_json::from_str(&parameters()).unwrap();
    *meta = told.to_string().into_bytes();
    let mut layout = "# layer gu_type d_type offset blob_bytes\n".to_owned();
    let mut bytes = Vec::new();
    for (layer, matrices) in experts.iter().enumerate() {
        let [up, down] = matrices
            .each_ref()
            .map(|matrix| matrix.data.len() / EXPERTS);
        let [ups, downs] = matrices.each_ref().map(|matrix| id(matrix.kind));
        let start = bytes.len();
        writeln!(layout, "{layer} {ups} {downs} {start} {}", up + down).unwrap();
        let [ups, downs] = matrices.each_ref().map(|matrix| &matrix.data);
        for (up, down) in ups.chunks(up).zip(downs.chunks(down)) {
            bytes.extend([up, down].concat());
        }
    }
    sections.push(("experts".to_owned(), bytes));
    sections.push(("experts.layout".to_owned(), layout.into_bytes()));
    sections
}

/// A model in a file of Aether's has the tensors and settings that it has in yas's names, its next-token layer included,
/// with each expert by itself.
#[test]
fn a_model_with_aethers_names_is_the_same_model() {
    let (tensors, experts) = held();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("made.aether");
    fs::write(&path, file(&written(tensors, &experts))).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    assert_eq!(settings(model.metadata()), settings(LEVELLED.metadata()));
    assert_eq!(
        model.metadata().str("general.architecture").unwrap(),
        "nemochonk"
    );
    let mut count = 0;
    for (name, tensor) in LEVELLED.tensors() {
        let Some(name) = name.strip_suffix("_exps.weight") else {
            same(
                name,
                model.tensor(name).unwrap_or_else(|| panic!("no {name}")),
                tensor,
            );
            count += 1;
            continue;
        };
        let all = tensor.bytes();
        for (expert, bytes) in all.chunks(all.len() / EXPERTS).enumerate() {
            let own = model.tensor(&format!("{name}.{expert}.weight")).unwrap();
            assert_eq!(
                (own.kind, own.shape.dims()),
                (tensor.kind, &tensor.shape.dims()[..2])
            );
            assert!(*own.bytes() == *bytes, "{name} of expert {expert}");
            count += 1;
        }
    }
    assert_eq!(model.tensors().count(), count);
}

/// The image encoder among the tensors of such a file comes with the model, apart from it, and a file whose release
/// tells of none that yas runs is read without it.
#[test]
fn a_model_with_aethers_names_brings_its_image_encoder() {
    let (mut tensors, experts) = held();
    tensors.extend(pictures::tests::aethers());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seeing.aether");
    let open = |encoder: Json| {
        let mut sections = written(tensors.clone(), &experts);
        let meta = sections.iter_mut().find(|(name, _)| name == "meta");
        let (_, meta) = meta.unwrap();
        let mut told: Json = serde_json::from_slice(meta).unwrap();
        told["params"]["vision_encoder"] = encoder;
        *meta = told.to_string().into_bytes();
        fs::write(&path, file(&sections)).unwrap();
        ModelFiles::open(&path).unwrap()
    };
    let mut model = open(pictures::tests::parameters());
    pictures::tests::check(&model.take_encoder().unwrap());
    assert!(model.tensor("v.patch_embd").is_none());
    let mut other = pictures::tests::parameters();
    other["adapter_bias"] = json!(true);
    assert!(open(other).take_encoder().is_none());
}
