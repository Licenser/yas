use super::fixture::{written, written_encoder};
use super::{FOLDER, KNOWN, KNOWN_ENCODERS, StrataProblem, beside, of_encoder, parse};
use crate::catalog::Catalogs;
use crate::model_files::fixture::{Spec, planes, spec};
use crate::model_files::names::pictures;
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::quant::fixture::drawn;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde_json::{Value as Json, json};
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

/// The parameters beside a file go before those yas knows, which stand in where there are none.
#[test]
fn a_known_model_opens_without_its_parameters() {
    let (_dir, path, _) = file();
    let parameters = |architecture: &str| {
        let settings = beside(&path, architecture).unwrap();
        let mut texts = settings.into_iter();
        texts.find(|(key, _)| key == "nemochonk.params_json")
    };
    let is = |text: &str| Some(("nemochonk.params_json".into(), Value::String(text.into())));
    assert_eq!(parameters(KNOWN[0].0), is("{}"));
    fs::remove_file(path.with_file_name(FOLDER).join("params.json")).unwrap();
    for (architecture, known) in KNOWN {
        assert_eq!(parameters(architecture), is(known));
    }
}

/// An image encoder's file holds it under the names of Mistral's release. Its settings are what the parameters beside
/// it say, or those that yas knows where there are none.
#[test]
fn an_encoders_file_gives_the_encoder() {
    let dir = tempfile::tempdir().unwrap();
    let (known, says) = KNOWN_ENCODERS[0];
    let path = written_encoder(dir.path(), known, &pictures::tests::released());
    let stated = |path| {
        let settings = of_encoder(path, known).unwrap();
        let mut texts = settings.into_iter();
        let text = texts.find_map(|(key, text)| match text {
            Value::String(text) if key == pictures::PARAMETERS => Some(text),
            _ => None,
        });
        serde_json::from_str::<Json>(&text.unwrap()).unwrap()
    };
    let says: Json = serde_json::from_str(says).unwrap();
    assert_eq!(stated(&path), says["vision_encoder"]);

    let folder = path.with_file_name(FOLDER);
    fs::create_dir(&folder).unwrap();
    let parameters = json!({"dim": 256, "vision_encoder": pictures::tests::parameters()});
    fs::write(folder.join("params.json"), parameters.to_string()).unwrap();
    assert_eq!(stated(&path), parameters["vision_encoder"]);
    pictures::tests::check(&ModelFiles::open(&path).unwrap());
    fs::write(folder.join("params.json"), "{}").unwrap();
    let error = ModelFiles::open(&path).unwrap_err().to_string();
    assert!(error.contains("vision_encoder"), "{error}");
}

/// yas opens a model of the catalog with nothing beside it but what the catalog lists.
#[test]
fn the_catalog_lists_what_a_file_needs_beside_it() {
    let catalogs = Catalogs::built_in().unwrap();
    for offer in catalogs.offers().into_iter().flat_map(|(_, offers)| offers) {
        let files = &offer.own().files;
        let listed: Vec<String> = files.iter().map(|file| file.path.to_string()).collect();
        if !listed[0].ends_with(".strata") {
            continue;
        }
        let (_dir, path, _) = file();
        for beside in fs::read_dir(path.with_file_name(FOLDER)).unwrap() {
            let beside = beside.unwrap();
            let name = format!("{FOLDER}/{}", beside.file_name().display());
            if !listed.contains(&name) {
                fs::remove_file(beside.path()).unwrap();
            }
        }
        let opened = ModelFiles::open(&path);
        assert!(opened.is_ok(), "{}: {}", offer.name, opened.unwrap_err());
    }
}
