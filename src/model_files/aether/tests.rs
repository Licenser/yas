use super::fixture::{Expert, file, sections};
use super::{AetherProblem, parse};
use crate::model_files::fixture::{Spec, spec};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::quant::stq::Rate;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde_json::json;
use std::fs;

const WIDTH: u64 = 256;
const HIDDEN: u64 = 128;

/// A tensor of drawn bytes.
fn made(name: &str, kind: NumberFormat, dims: &[u64], rng: &mut StdRng) -> Spec {
    let layout = kind.layout();
    let values = usize::try_from(dims.iter().product::<u64>()).unwrap();
    let len = values / layout.block * layout.bytes;
    let data = (0..len).map(|_| rng.random()).collect();
    spec(name, kind, dims, data)
}

/// The STQ format of tiles of `words`.
fn stq(words: u8) -> NumberFormat {
    NumberFormat::STQ(Rate::new(words).unwrap())
}

/// Expert `number` of layer `layer`, its gate, up and down matrices in `kinds`.
fn expert(layer: usize, number: usize, kinds: [NumberFormat; 3], rng: &mut StdRng) -> Expert {
    let parts = [
        ("gate", [WIDTH, HIDDEN]),
        ("up", [WIDTH, HIDDEN]),
        ("down", [HIDDEN, WIDTH]),
    ];
    let mut kinds = kinds.into_iter();
    parts.map(|(part, dims)| {
        let kind = kinds.next().unwrap();
        let name = |end: &str| format!("blk.{layer}.ffn_{part}.{number}.{end}");
        let scales = matches!(kind, NumberFormat::STQ(_)).then(|| {
            let [cols, rows] = dims;
            [("col_scales", cols), ("row_scales", rows)]
                .map(|(end, len)| made(&name(end), NumberFormat::F16, &[len], rng))
        });
        (made(&name("weight"), kind, &dims, rng), scales)
    })
}

/// The sections of a model with a layer of STQ experts, each at rates of its own, and a layer of experts in
/// blocks, with the tensors that they hold.
fn model() -> (Vec<(String, Vec<u8>)>, Vec<Spec>) {
    let mut rng = StdRng::seed_from_u64(43);
    let settings = json!({
        "general.architecture": "made",
        "made.embedding_length": WIDTH,
        "made.expert_feed_forward_length": HIDDEN,
        "made.epsilon": 1e-20,
        "made.lowest": -3,
        "made.recurrent": [true, false],
    });
    let tensors = [
        ("gguf", "token_embd.weight", NumberFormat::Q8_0, [WIDTH, 7]),
        ("gguf", "output.weight", NumberFormat::BF16, [WIDTH, 7]),
        (
            "engram",
            "per_layer_token_embd.weight",
            NumberFormat::MXFP4,
            [64, 9],
        ),
    ];
    let tensors =
        tensors.map(|(section, name, kind, dims)| (section, made(name, kind, &dims, &mut rng)));
    let floats = [
        ("output_norm.weight", NumberFormat::F32, &[WIDTH][..]),
        ("blk.0.ffn_gate_inp.weight", NumberFormat::BF16, &[WIDTH, 3]),
        ("blk.1.ple_conv1d.weight", NumberFormat::F16, &[4, WIDTH]),
    ];
    let floats = floats.map(|(name, kind, dims)| made(name, kind, dims, &mut rng));
    let rates = [[24, 24, 26], [48, 48, 46], [64, 64, 64]];
    let blocks = [NumberFormat::IQ4_NL; 3];
    let layers = [
        (0..3)
            .map(|n| expert(0, n, rates[n].map(stq), &mut rng))
            .collect(),
        (0..3)
            .map(|n| expert(1, n, blocks, &mut rng))
            .collect::<Vec<_>>(),
    ];
    let mut held: Vec<Spec> = tensors.iter().map(|(_, tensor)| tensor.clone()).collect();
    held.extend(floats.iter().cloned());
    for (matrix, scales) in layers.iter().flatten().flatten() {
        held.push(matrix.clone());
        held.extend(scales.iter().flatten().cloned());
    }
    let mut sections = sections(&settings, &tensors, &floats, &layers);
    sections.push((
        "tokenizer/chat_template.jinja".into(),
        b"{{ messages }}".to_vec(),
    ));
    (sections, held)
}

/// `sections` with `from` replaced by `to` in the text of section `name`.
fn edited(
    sections: &[(String, Vec<u8>)],
    name: &str,
    from: &str,
    to: &str,
) -> Vec<(String, Vec<u8>)> {
    let mut sections = sections.to_vec();
    let section = sections
        .iter_mut()
        .find(|(known, _)| known == name)
        .unwrap();
    let text = String::from_utf8(section.1.clone()).unwrap();
    assert!(text.contains(from), "{from} in {name}");
    section.1 = text.replacen(from, to, 1).into_bytes();
    sections
}

/// What is wrong with the file of `sections`.
fn why(sections: &[(String, Vec<u8>)]) -> AetherProblem {
    parse(&file(sections)).err().unwrap()
}

/// Every tensor comes with its shape and bytes wherever the file holds it, an expert's under its layer and
/// number, and the settings with the chat template that lies apart from them.
#[test]
fn a_file_gives_its_settings_and_tensors() {
    let (sections, held) = model();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("made.aether");
    fs::write(&path, file(&sections)).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    assert_eq!(model.tensors().count(), held.len());
    for tensor in &held {
        let got = model.tensor(&tensor.name).unwrap();
        assert_eq!(
            (got.kind, got.shape.dims()),
            (tensor.kind, &tensor.dims[..])
        );
        assert!(got.mapped() == Some(&tensor.data), "{}", tensor.name);
        assert_eq!(got.size(), tensor.data.len(), "{}", tensor.name);
    }
    let settings = model.metadata();
    assert_eq!(settings.u64("made.embedding_length").unwrap(), WIDTH);
    assert_eq!(settings.f32("made.epsilon").unwrap(), 1e-20);
    assert_eq!(settings.i64("made.lowest").unwrap(), -3);
    assert_eq!(
        settings.array("made.recurrent").unwrap(),
        [Value::Bool(true), Value::Bool(false)]
    );
    assert_eq!(
        settings.str("tokenizer.chat_template").unwrap(),
        "{{ messages }}"
    );
}

/// A format, version or place that yas does not know is named, as only that tells what the file needs.
#[test]
fn what_yas_does_not_know_is_named() {
    let (sections, _) = model();
    let format = |name: &str, format: &str| AetherProblem::Format {
        name: name.to_owned(),
        format: format.to_owned(),
    };
    let layout = |from: &str, to: &str| why(&edited(&sections, "experts.layout", from, to));
    assert_eq!(
        layout("\n1 20 20 ", "\n1 40 40 "),
        format("an expert of layer 1", "NVFP4")
    );
    assert_eq!(
        layout("\n1 20 20 ", "\n1 20 46 "),
        format("an expert of layer 1", "MXFP8")
    );
    assert_eq!(
        layout("\ne 0 1 204 ", "\ne 0 1 213 "),
        format("an expert of layer 0", "type 213")
    );
    assert_eq!(
        layout("experts v8", "experts v9"),
        AetherProblem::Layout("# experts v9".into())
    );
    let meta = edited(&sections, "meta", "\"Q8_0\"", "\"TQ1_0\"");
    assert_eq!(why(&meta), format("token_embd.weight", "TQ1_0"));
    let index = |to: &str| {
        why(&edited(
            &sections,
            "dense.index",
            "output_norm.weight 0 2 ",
            to,
        ))
    };
    assert_eq!(
        index("output_norm.weight 0 3 "),
        format("output_norm.weight", "kind 3")
    );
    assert_eq!(
        index("lm_head 0 0 "),
        AetherProblem::Elsewhere("lm_head".into())
    );
    let mut newer = file(&sections);
    newer[8] = 3;
    assert_eq!(parse(&newer).err(), Some(AetherProblem::Version(3)));
}

/// A download that stopped early is told from a damaged file.
#[test]
fn a_file_cut_short_says_so() {
    let whole = file(&model().0);
    let problem = parse(&whole[..whole.len() - 1]).err();
    let (has, of) = (whole.len() as u64 - 1, whole.len() as u64);
    assert_eq!(problem, Some(AetherProblem::Short { has, of }));
}

proptest! {
    /// Files come from others, so no bytes may make the reader panic or list a tensor outside the file.
    #[test]
    fn a_damaged_file_never_leads_outside_it(
        damage in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..4),
        section in any::<prop::sample::Index>(),
    ) {
        let (mut sections, _) = model();
        let texts = ["meta", "experts.layout", "dense.index"];
        let text = sections.iter_mut().find(|(name, _)| name == section.get(&texts)).unwrap();
        for (at, byte) in &damage {
            let at = at.index(text.1.len());
            text.1[at] = *byte;
        }
        let mut bytes = file(&sections);
        for (at, byte) in &damage {
            let at = at.index(super::HEADER + sections.len() * super::ENTRY);
            bytes[at] ^= byte;
        }
        if let Ok(header) = parse(&bytes) {
            for tensor in header.tensors {
                prop_assert!(tensor.bytes.start <= tensor.bytes.end && tensor.bytes.end <= bytes.len());
            }
        }
    }
}
