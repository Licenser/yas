use super::{NAMES, PAIR, QUERIES_KEYS};
use crate::model_files::aether::fixture::{file, sections};
use crate::model_files::fixture::{Spec, spec};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::quant::basalt::{Form, Part};
use crate::quant::fixture::drawn_joint_q2;
use half::bf16;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde_json::json;
use std::fmt::Write;
use std::fs;

const WIDTH: usize = 128;
const HIDDEN: usize = 64;
const EXPERTS: usize = 3;
const HEADS: usize = 4;

/// The one tensor of the layer that lies in a section of the whole model.
const APART: &str = "mlp_hyper_connection.input_mix_weight_up";

/// A file's sections, a layer's tensors but those of the experts by the release's names, and the bytes of the experts.
type Made = (Vec<(String, Vec<u8>)>, Vec<Spec>, Vec<Vec<u8>>);

/// A model of two layers, of which the second attends, with the sections of a next-token layer.
fn model() -> Made {
    let mut rng = StdRng::seed_from_u64(71);
    let settings = json!({
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 2,
        "qwen4exp.embedding_length": WIDTH,
        "qwen4exp.expert_count": EXPERTS,
        "qwen4exp.expert_feed_forward_length": HIDDEN,
        "qwen4exp.attention.indexer.head_count": HEADS,
        "qwen4exp.attention.recurrent_layers": [true, false],
        "qwen4exp.attention.compress_ratios": [0, 4],
    });
    let mut tensors: Vec<Spec> = Vec::new();
    let mut add = |name: &str, kind: NumberFormat, dims: [usize; 2]| {
        let layout = kind.layout();
        let bytes = dims[0] * dims[1] / layout.block * layout.bytes;
        let data = (0..bytes).map(|_| rng.random()).collect();
        tensors.push(spec(name, kind, &dims.map(|dim| dim as u64), data));
    };
    for (name, _) in NAMES {
        let (kind, dims) = match name {
            _ if name.contains("norm") => (NumberFormat::F32, [WIDTH, 1]),
            _ if name.contains("weight") => (NumberFormat::BF16, [WIDTH, 2]),
            _ => (NumberFormat::Q8_0, [WIDTH, 3]),
        };
        add(name, kind, dims);
    }
    for name in PAIR {
        add(name, NumberFormat::Q8_0, [WIDTH, WIDTH]);
    }
    add(QUERIES_KEYS, NumberFormat::BF16, [WIDTH, 5 * (HEADS + 1)]);
    let experts: Vec<_> = (0..EXPERTS)
        .map(|_| drawn_joint_q2([HIDDEN, WIDTH], &mut rng))
        .collect();
    let (mut dense, mut index) = (Vec::new(), String::new());
    for tensor in tensors.iter().filter(|tensor| tensor.name != APART) {
        dense.resize(dense.len().next_multiple_of(256), 0);
        let kind = tensor.kind.name().to_lowercase();
        let [cols, rows] = tensor.dims[..] else {
            panic!("a matrix")
        };
        let (start, len) = (dense.len(), tensor.data.len());
        let name = &tensor.name;
        writeln!(index, "{name}.weight {kind} {rows} {cols} {start} {len}").unwrap();
        dense.extend(&tensor.data);
    }
    let apart = tensors.iter().find(|tensor| tensor.name == APART).unwrap();
    let apart = Spec {
        name: format!("mtp.{APART}.weight"),
        ..apart.clone()
    };
    let mut sections = sections(&settings, &[("gguf", apart)], &[], &[]);
    sections.retain(|(name, _)| !name.starts_with("experts"));
    sections.extend([
        (super::DENSE.to_owned(), dense),
        (super::INDEX.to_owned(), index.into_bytes()),
        (super::EXPERTS.to_owned(), experts.concat()),
    ]);
    (sections, tensors, experts)
}

/// The model of `sections`, opened from a file.
fn opened(sections: &[(String, Vec<u8>)]) -> ModelFiles {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mtp.basalt");
    fs::write(&path, file(sections)).unwrap();
    ModelFiles::open(&path).unwrap()
}

/// The layer comes after the model's own, its tensors under GGUF's names: the two matrices of the pair side by side,
/// the indexer's one cut in two, and each expert's matrices out of the bytes of the whole expert.
#[test]
fn the_next_token_layer_is_listed_as_one_after_the_models() {
    let (sections, tensors, experts) = model();
    let model = opened(&sections);
    let held = |name: &str| {
        &tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap()
            .data
    };
    let read = |name: &str| {
        let tensor = model.tensor(&format!("blk.2.{name}.weight")).unwrap();
        (
            tensor.kind,
            tensor.shape.dims().to_vec(),
            tensor.bytes().into_owned(),
        )
    };
    for (theirs, own) in NAMES {
        assert_eq!(&read(own).2, held(theirs), "{own}");
    }
    let row = held(PAIR[0]).len() / WIDTH;
    let rows = PAIR.map(|name| held(name).chunks_exact(row));
    let [left, right] = rows;
    let beside = left.zip(right).flat_map(|(left, right)| [left, right]);
    let beside = beside.collect::<Vec<_>>().concat();
    let dims = vec![2 * WIDTH as u64, WIDTH as u64];
    assert_eq!(read("nextn.eh_proj"), (NumberFormat::Q8_0, dims, beside));
    let (queries, keys) = held(QUERIES_KEYS).split_at(5 * HEADS * WIDTH * size_of::<bf16>());
    let of_rows = |rows: usize, bytes: &[u8]| {
        (
            NumberFormat::BF16,
            vec![WIDTH as u64, rows as u64],
            bytes.to_vec(),
        )
    };
    assert_eq!(read("indexer.q_proj"), of_rows(5 * HEADS, queries));
    assert_eq!(read("indexer.k_proj"), of_rows(5, keys));
    let parts = Part::of_expert(Form::Q2, [HIDDEN, WIDTH]).unwrap();
    for (number, expert) in experts.iter().enumerate() {
        for (name, part) in ["gate", "up", "down"].iter().zip(parts) {
            let mut blocks = vec![0; part.size()];
            part.lay(expert, &mut blocks);
            assert_eq!(
                read(&format!("ffn_{name}.{number}")).2,
                blocks,
                "{name} {number}"
            );
        }
    }
}

/// The settings count the layer, one that attends with the ratio of the others.
#[test]
fn the_settings_count_the_next_token_layer() {
    let model = opened(&model().0);
    let setting = |name: &str| model.metadata().get(&format!("qwen4exp.{name}")).cloned();
    assert_eq!(setting("block_count"), Some(Value::U64(3)));
    assert_eq!(setting("nextn_predict_layers"), Some(Value::U64(1)));
    let list = |values: [Value; 3]| Some(Value::Array(values.to_vec()));
    let recurrent = [true, false, false].map(Value::Bool);
    assert_eq!(setting("attention.recurrent_layers"), list(recurrent));
    assert_eq!(
        setting("attention.compress_ratios"),
        list([0, 4, 4].map(Value::U64))
    );
}

/// A layer with a tensor that yas does not know, or without one of its own, is left out, and the model stays as it is.
#[test]
fn a_model_is_read_without_a_next_token_layer_that_yas_cannot_read() {
    let (sections, ..) = model();
    let edits: [fn(&str) -> String; 3] = [
        |index| index.replacen("self_attn.q_proj", "self_attn.other", 1),
        |index| index.replacen("bf16", "bf17", 1),
        |index| index.split_inclusive('\n').skip(1).collect(),
    ];
    for edit in edits {
        let mut sections = sections.clone();
        let (_, index) = (sections.iter_mut().find(|(name, _)| name == super::INDEX)).unwrap();
        *index = edit(str::from_utf8(index).unwrap()).into_bytes();
        let model = opened(&sections);
        assert_eq!(model.names().count(), 0);
        let count = model.metadata().get("qwen4exp.block_count");
        assert_eq!(count, Some(&Value::U64(2)));
    }
}
