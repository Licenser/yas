use super::{NAMES, OF_LAYER};
use crate::drafting::dflash2::Settings;
use crate::model_files::aether::fixture::{file, sections};
use crate::model_files::{ModelFiles, NumberFormat};
use crate::tokens::TokenId;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde_json::{Map, Value, json};
use std::fs;

const WIDTH: usize = 64;

/// A drafter's settings, its tensors by their names, and the section that holds them.
type Made = (Value, Vec<(String, Vec<u8>)>, Vec<u8>);

/// A drafter of two layers.
fn drafter() -> Made {
    let mut rng = StdRng::seed_from_u64(83);
    let layers = (0..2).flat_map(|layer| {
        OF_LAYER.map(|(own, to)| (format!("layers.{layer}.{own}"), format!("blk.{layer}.{to}")))
    });
    let names = NAMES.map(|(own, to)| (own.to_owned(), to.to_owned()));
    let (mut section, mut listed, mut tensors) = (Vec::new(), Map::new(), Vec::new());
    for (own, to) in names.into_iter().chain(layers) {
        let shape = if own.contains("norm") {
            vec![WIDTH]
        } else {
            vec![3, WIDTH]
        };
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..2 * count).map(|_| rng.random()).collect();
        let entry =
            json!({"shape": shape, "offset": section.len(), "bytes": bytes.len(), "type": "BF16"});
        listed.insert(own, entry);
        section.extend(&bytes);
        tensors.push((to, bytes));
    }
    let settings = json!({
        "section": "dflash2", "format": "tensors", "layers": 2, "block": 8, "mask_token_id": 77,
        "target_layers": [1, 3], "window": 2048, "causal": true, "heads": 16, "kv_heads": 2, "head_dim": 128,
        "ff": 96, "rope_theta": 1e7, "eps": 1e-6, "conv_group": 16, "rank": 32, "top_k": 16, "tensors": listed,
    });
    (settings, tensors, section)
}

/// The model of a file whose section `meta` states `settings` of a drafter in `section`.
fn opened(settings: &Value, section: Vec<u8>) -> ModelFiles {
    let mut sections = sections(&json!({"general.architecture": "qwen4exp"}), &[], &[], &[]);
    let (_, meta) = sections
        .iter_mut()
        .find(|(name, _)| name == "meta")
        .unwrap();
    let mut told: Value = serde_json::from_slice(meta).unwrap();
    told["dflash2"] = settings.clone();
    *meta = told.to_string().into_bytes();
    sections.retain(|(name, _)| !name.starts_with("experts"));
    sections.push(("dflash2".to_owned(), section));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("drafted.basalt");
    fs::write(&path, file(&sections)).unwrap();
    ModelFiles::open(&path).unwrap()
}

/// The drafter's tensors stand under GGUF's names with the dimensions turned round, and its settings are those that a
/// file of its own states, which names the layers whose inputs it reads.
#[test]
fn a_drafter_in_a_section_reads_as_a_file_of_its_own() {
    let (settings, tensors, section) = drafter();
    let held = opened(&settings, section).take_drafter().unwrap();
    assert_eq!(held.tensors().count(), tensors.len());
    for (name, bytes) in &tensors {
        let got = held.tensor(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(
            (got.kind, got.shape.dims()[0]),
            (NumberFormat::BF16, WIDTH as u64),
            "{name}"
        );
        assert_eq!(*got.bytes(), *bytes, "{name}");
    }
    let read = Settings::from_metadata(held.metadata(), [6, WIDTH]).unwrap();
    assert_eq!(
        (read.targets, read.mask, read.causal),
        (vec![2, 4], TokenId(77), true)
    );
    assert_eq!((read.block, read.window, read.candidates), (8, 2048, 16));
}

/// A drafter that yas cannot read leaves the model without one.
#[test]
fn a_drafter_that_cannot_be_read_is_left_out() {
    let (settings, _, section) = drafter();
    let changed = |change: fn(&mut Value)| {
        let mut settings = settings.clone();
        change(&mut settings);
        opened(&settings, section.clone()).take_drafter()
    };
    assert!(changed(|_| {}).is_some());
    let edits: [fn(&mut Value); 4] = [
        |settings| settings["section"] = json!("elsewhere"),
        |settings| settings["block"] = json!("eight"),
        |settings| settings["tensors"]["fc.weight"]["type"] = json!("unknown"),
        |settings| settings["tensors"]["fc.bias"] = settings["tensors"]["fc.weight"].clone(),
    ];
    assert!(edits.into_iter().all(|edit| changed(edit).is_none()));
}
