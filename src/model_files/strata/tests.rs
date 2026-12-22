use super::fixture::written;
use super::{FOLDER, StrataProblem, parse};
use crate::model_files::fixture::{Spec, planes, spec};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::quant::fixture::drawn;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::fs;
use std::path::PathBuf;
use tempfile::TempDir;

const LATENT: usize = 256;
const HIDDEN: usize = 512;

/// A tensor of drawn values.
fn made(name: &str, kind: NumberFormat, cols: usize, rows: usize, rng: &mut StdRng) -> Spec {
    let data = drawn(kind, rows, cols, rng);
    spec(name, kind, &[cols as u64, rows as u64], data)
}

/// A file of two layers of three experts, each of formats of its own, with what it holds.
fn file() -> (TempDir, PathBuf, Vec<Spec>) {
    let mut rng = StdRng::seed_from_u64(41);
    let formats = [
        [NumberFormat::S2_E8P, NumberFormat::MXFP4],
        [NumberFormat::MXFP4, NumberFormat::S3_K],
        [NumberFormat::S6_K, NumberFormat::S8_K],
    ];
    let layers = [5, 7];
    let project = layers.map(|layer| {
        let name = format!("layers.{layer}.routed_expert_down_proj.weight");
        made(&name, NumberFormat::BF16, 768, LATENT, &mut rng)
    });
    let experts = layers.map(|layer| {
        let expert = |(id, [up, down]): (usize, [NumberFormat; 2])| {
            let name = |part: &str| format!("layers.{layer}.experts.{id}.{part}.weight");
            [
                made(&name("w1"), up, LATENT, HIDDEN, &mut rng),
                made(&name("w2"), down, HIDDEN, LATENT, &mut rng),
            ]
        };
        formats.into_iter().enumerate().map(expert).collect()
    });
    let held = project.iter().chain(experts.iter().flatten().flatten());
    let held = held.cloned().collect();
    let stored = experts.map(|of: Vec<[Spec; 2]>| {
        let each = of.into_iter().map(|expert| expert.map(planes));
        each.collect::<Vec<_>>()
    });
    let dir = tempfile::tempdir().unwrap();
    let path = written(dir.path(), "{}", &project, (&layers, &stored));
    (dir, path, held)
}

/// Every tensor comes under its name with its shape and the blocks of its format, an expert's under its
/// layer and number, and the settings from the folder beside the file.
#[test]
fn a_file_gives_its_tensors_and_the_settings_beside_it() {
    let (_dir, path, held) = file();
    let model = ModelFiles::open(&path).unwrap();
    assert_eq!(model.tensors().count(), held.len());
    for tensor in &held {
        let got = model.tensor(&tensor.name).unwrap();
        assert_eq!(
            (got.kind, got.shape.dims()),
            (tensor.kind, &tensor.dims[..])
        );
        assert!(got.bytes() == tensor.data, "{}", tensor.name);
        let blocks = tensor.kind != NumberFormat::MXFP4;
        assert_eq!(got.mapped().is_some(), blocks, "{}", tensor.name);
    }
    let settings = model.metadata();
    let text = |key: &str| settings.str(key).unwrap();
    assert_eq!(text("general.architecture"), "nemochonk");
    assert_eq!(text("nemochonk.params_json"), "{}");
    assert_eq!(text("tokenizer.chat_template"), "{{ messages }}");
    assert_eq!(settings.u64("tokenizer.ggml.bos_token_id").unwrap(), 1);
    let array = |key: &str| settings.array(&format!("tokenizer.ggml.{key}")).unwrap();
    assert_eq!(array("tokens").len(), 259);
    assert_eq!(array("tokens")[3 + 32], Value::String("Ġ".into()));
    assert_eq!(
        array("token_type")[1..4],
        [Value::I32(3), Value::I32(4), Value::I32(1)]
    );
}

#[test]
fn a_file_that_cannot_be_read_says_why() {
    let (_dir, path, _) = file();
    let bytes = fs::read(&path).unwrap();
    let why = |bytes: &[u8]| parse(&path, bytes).err().unwrap();
    let mut part = bytes.clone();
    part[9] = 1;
    assert_eq!(why(&part), StrataProblem::Part);
    assert_eq!(
        why(&bytes[..bytes.len() - 1]),
        StrataProblem::Truncated("a section")
    );
    fs::remove_file(path.with_file_name(FOLDER).join("params.json")).unwrap();
    let error = why(&bytes).to_string();
    assert!(error.contains("tokenizer/params.json"), "{error}");
}
