use super::fixture::{Expert, file, sections};
use super::{AetherProblem, EXPERT_HEADER, EXPERT_HEADER_BYTES, parse};
use crate::chat::{MISTRAL5, QWEN4};
use crate::model_files::fixture::{Spec, gguf, parts, spec};
use crate::model_files::{
    FileError, Listing, MakeError, ModelFiles, NumberFormat, Problem, Value, first_of,
};
use crate::quant::basalt::{Form, Part};
use crate::quant::dequantize;
use crate::quant::exl3::{Bits, FACTOR, Ring};
use crate::quant::fixture::{drawn_interleaved, drawn_nvfp4, drawn_packed};
use crate::quant::packed::{Packed, Side};
use crate::quant::stq::Rate;
use crate::vision::config::Config;
use crate::vision::fixture::tiny;
use half::{bf16, f16};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde_json::{Value as Json, json};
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

/// EXL3 at `bits` for two weights.
fn exl3(bits: u8) -> NumberFormat {
    NumberFormat::EXL3(Bits::new(bits).unwrap())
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
        let scales = kind.code().is_some().then(|| {
            let count = dims.iter().sum();
            made(&name("scales"), NumberFormat::F16, &[count], rng)
        });
        (made(&name("weight"), kind, &dims, rng), scales)
    })
}

/// The sections of a model with a matrix in EXL3, a layer of experts in STQ and EXL3, each at rates of its own, and a
/// layer of experts in blocks, with the tensors that they hold.
fn model() -> (Vec<(String, Vec<u8>)>, Vec<Spec>) {
    let mut rng = StdRng::seed_from_u64(43);
    let settings = json!({
        "general.architecture": "made",
        "made.embedding_length": WIDTH,
        "made.expert_count": 3,
        "made.expert_feed_forward_length": HIDDEN,
        "made.epsilon": 1e-20,
        "made.lowest": -3,
        "made.recurrent": [true, false],
    });
    let tensors = [
        ("gguf", "token_embd.weight", NumberFormat::Q8_0, [WIDTH, 7]),
        ("gguf", "output.weight", NumberFormat::BF16, [WIDTH, 7]),
        (
            "gguf",
            "blk.0.ffn_up_shexp.weight",
            NumberFormat::MXFP8,
            [WIDTH, 5],
        ),
        (
            "engram",
            "per_layer_token_embd.weight",
            NumberFormat::PAIR1(Rate::new(48).unwrap()),
            [WIDTH, 9],
        ),
    ];
    let mut tensors = tensors
        .map(|(section, name, kind, dims)| (section, made(name, kind, &dims, &mut rng)))
        .to_vec();
    let floats = [
        ("output_norm.weight", NumberFormat::F32, &[WIDTH][..]),
        ("blk.0.ffn_gate_inp.weight", NumberFormat::BF16, &[WIDTH, 3]),
        ("blk.1.ple_conv1d.weight", NumberFormat::F16, &[4, WIDTH]),
    ];
    let floats = floats.map(|(name, kind, dims)| made(name, kind, dims, &mut rng));
    let coded = [
        [24, 24, 26].map(stq),
        [stq(48), exl3(5), exl3(12)],
        [12, 12, 16].map(exl3),
    ];
    let blocks = [
        NumberFormat::IQ4_NL,
        NumberFormat::IQ4_NL,
        NumberFormat::MXFP8,
    ];
    let layers = [
        (0..3).map(|n| expert(0, n, coded[n], &mut rng)).collect(),
        (0..3)
            .map(|n| expert(1, n, blocks, &mut rng))
            .collect::<Vec<_>>(),
    ];
    let mut held: Vec<Spec> = tensors.iter().map(|(_, tensor)| tensor.clone()).collect();
    held.extend(floats.iter().cloned());
    let name = |end: &str| format!("blk.0.ffn_down_shexp.{end}");
    let tiles = made(&name("weight"), exl3(10), &[WIDTH, HIDDEN], &mut rng);
    let sides = [WIDTH + HIDDEN];
    let scales = made(&name("scales"), NumberFormat::F16, &sides, &mut rng);
    let mut whole = tiles.clone();
    whole.data.extend(&scales.data);
    tensors.push(("gguf", whole));
    held.extend([tiles, scales]);
    for (matrix, scales) in layers.iter().flatten().flatten() {
        held.push(matrix.clone());
        held.extend(scales.clone());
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
    parse(&[&file(sections)]).err().unwrap()
}

/// The file of `sections` as Basalt writes it, in `version` of the container and as part `part` with `more` after it.
fn basalts(sections: &[(String, Vec<u8>)], version: u8, [part, more]: [u8; 2]) -> Vec<u8> {
    let mut file = file(sections);
    file[..8].copy_from_slice(b"BASALTMF");
    file[8] = version;
    [file[24], file[25]] = [part, more];
    file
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

/// A file of Basalt's holds what one of Aether's does, in either version of the container.
#[test]
fn a_file_of_basalts_is_read_as_aethers() {
    let (sections, held) = model();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("made.basalt");
    for version in [2, 3] {
        fs::write(&path, basalts(&sections, version, [0, 0])).unwrap();
        let model = ModelFiles::open(&path).unwrap();
        assert_eq!(model.tensors().count(), held.len());
        for tensor in &held {
            let got = model.tensor(&tensor.name).unwrap();
            assert!(got.mapped() == Some(&tensor.data), "{}", tensor.name);
        }
    }
    let why = |version, parts| parse(&[&basalts(&sections, version, parts)]).err();
    assert_eq!(why(4, [0, 0]), Some(AetherProblem::Version(4)));
}

/// What the pack jabbatheduck/Qwen3.8-FN-EXL3-3.68 lists its table of n-grams as, and its heads' biases.
const TABLE: &str = r#"{"type": "EXL3R_8", "type_id": 188, "shape": [160, 320001536],
    "bytes": 51840248832, "offset": 5981282304}"#;
const HEAD_BIAS: &str =
    r#"{"type": "F16", "type_id": 1, "shape": [160, 16], "bytes": 5120, "offset": 5981274112}"#;

/// Two rows of that table and the biases of the two heads that read them.
const ROWS: &[u8] = include_bytes!("../../quant/testdata/EXL3R_8.rows");
const BIASES: &[u8] = include_bytes!("../../quant/testdata/EXL3R_8.biases");

/// A pack of those rows and biases, listed as there but for how many they are and where they lie, the table with its
/// `changes`.
fn with_table(changes: &[(&str, Json)]) -> Vec<(String, Vec<u8>)> {
    let settings = json!({
        "general.architecture": "made",
        "made.embedding_length": WIDTH,
        "made.expert_count": 3,
        "made.expert_feed_forward_length": HIDDEN,
    });
    let mut sections = sections(&settings, &[], &[], &[]);
    let listed = |entry: &str, rows: usize, bytes: &[u8], offset: usize| {
        let mut entry: Json = serde_json::from_str(entry).unwrap();
        entry["shape"][1] = json!(rows);
        (entry["bytes"], entry["offset"]) = (json!(bytes.len()), json!(offset));
        entry
    };
    let mut table = listed(TABLE, 2, ROWS, BIASES.len());
    for (key, value) in changes {
        table[key] = value.clone();
    }
    let biases = listed(HEAD_BIAS, 2, BIASES, 0);
    let tensors = json!({
        "per_layer_token_embd.weight": table,
        "per_layer_token_embd.head_bias": biases,
    });
    sections.retain(|(name, _)| name != "meta");
    let meta = json!({"gguf_kv": settings, "tensors": tensors}).to_string();
    sections.push(("meta".to_owned(), meta.into_bytes()));
    sections.push(("gguf".to_owned(), [BIASES, ROWS].concat()));
    sections
}

#[test]
fn a_table_in_exl3_is_read_as_a_pack_lists_it() {
    let kind = NumberFormat::EXL3R(Ring::new(8, 160).unwrap());
    assert_eq!(kind.to_string(), "EXL3R_8");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("made.basalt");
    // An entry may lack the name of its format, which its id tells too.
    for changes in [&[][..], &[("type", Json::Null)]] {
        fs::write(&path, basalts(&with_table(changes), 2, [0, 0])).unwrap();
        let model = ModelFiles::open(&path).unwrap();
        for (name, kind, bytes) in [
            ("weight", kind, ROWS),
            ("head_bias", NumberFormat::F16, BIASES),
        ] {
            let got = model
                .tensor(&format!("per_layer_token_embd.{name}"))
                .unwrap();
            assert_eq!((got.kind, got.shape.dims()), (kind, &[160, 2][..]));
            assert!(got.mapped() == Some(bytes), "{name}");
        }
    }
}

#[test]
fn a_table_in_exl3_of_no_known_rows_is_named() {
    let name = || "per_layer_token_embd.weight".to_owned();
    let why = |changes: &[(&str, Json)]| why(&with_table(changes));
    let format = |format: &str| AetherProblem::Format {
        name: name(),
        format: format.to_owned(),
    };
    assert_eq!(why(&[("type", json!("EXL3R_9"))]), format("EXL3R_9"));
    assert_eq!(why(&[("shape", json!([168, 2]))]), format("EXL3R_8"));
    assert_eq!(
        why(&[("type", Json::Null), ("type_id", json!(189))]),
        format("type 189")
    );
    assert_eq!(
        why(&[("shape", json!([160, 3]))]),
        AetherProblem::Shape(name())
    );
}

/// `sections` in two files of Basalt's, those that `later` names in the second.
fn halved(sections: &[(String, Vec<u8>)], later: &[&str]) -> [Vec<u8>; 2] {
    let model = [7; 32];
    let (second, first): (Vec<_>, Vec<_>) =
        (sections.iter().cloned()).partition(|(name, _)| later.contains(&name.as_str()));
    let mut parts = [basalts(&first, 3, [0, 1]), basalts(&second, 3, [1, 1])];
    for part in &mut parts {
        part[32..64].copy_from_slice(&model);
    }
    let [first, second] = &mut parts;
    // The first file's table goes on with the second's, whose entries name that file, and with its record.
    let entries = |file: &[u8]| file[64..][..128 * usize::from(file[12])].to_vec();
    let (own, mut others) = (entries(first), entries(second));
    for entry in others.as_chunks_mut::<128>().0 {
        entry[112] = 1;
    }
    let more = (others.len() + 40).next_multiple_of(64);
    let mut table = own.clone();
    for entry in table.as_chunks_mut::<128>().0 {
        let start = u64::from_le_bytes(*entry[64..].first_chunk().unwrap());
        entry[64..72].copy_from_slice(&(start + more as u64).to_le_bytes());
    }
    table.extend(others);
    table.extend((second.len() as u64).to_le_bytes());
    table.extend(model);
    table.resize(own.len() + more, 0);
    first.splice(64..64 + own.len(), table);
    first[12] += second[12];
    let len = first.len() as u64;
    first[16..24].copy_from_slice(&len.to_le_bytes());
    parts
}

/// A model in two files is read whole by the first, each tensor out of the file that holds its section.
#[test]
fn a_model_of_basalts_in_two_files_is_read_by_the_first() {
    let (sections, held) = model();
    let parts = halved(&sections, &["gguf", "dense", "meta"]);
    let dir = tempfile::tempdir().unwrap();
    let paths = ["made-01.basalt", "made-02.basalt"].map(|name| dir.path().join(name));
    for (path, part) in paths.iter().zip(&parts) {
        fs::write(path, part).unwrap();
    }
    let model = ModelFiles::open(&paths[0]).unwrap();
    assert_eq!(model.paths().collect::<Vec<_>>(), [&paths[0], &paths[1]]);
    assert_eq!(model.tensors().count(), held.len());
    for tensor in &held {
        let got = model.tensor(&tensor.name).unwrap();
        assert!(got.mapped() == Some(&tensor.data), "{}", tensor.name);
    }
    assert_eq!(first_of(&paths[1]), Some(paths[0].clone()));
    assert_eq!(first_of(&paths[0]), None);
}

/// A model in several files tells why it cannot be read: opened by a later file, under a name that does not lead to the
/// others, or beside one that is not there, of another model or cut short.
#[test]
fn a_model_of_basalts_in_two_files_says_what_is_wrong() {
    let [first, second] = halved(&model().0, &["gguf", "dense", "meta"]);
    let dir = tempfile::tempdir().unwrap();
    let why = |name: &str, second: Option<&[u8]>| {
        let later = dir.path().join("made-02.basalt");
        let _ = fs::remove_file(&later);
        if let Some(second) = second {
            fs::write(&later, second).unwrap();
        }
        let path = dir.path().join(name);
        if name != "made-02.basalt" {
            fs::write(&path, &first).unwrap();
        }
        match ModelFiles::open(&path) {
            Err(FileError::Invalid {
                problem: Problem::Aether(problem),
                ..
            }) => problem,
            other => panic!("{other:?}"),
        }
    };
    let is_first = AetherProblem::Later("made-01.basalt".to_owned());
    assert_eq!(why("made-02.basalt", Some(&second)), is_first);
    assert_eq!(why("made.basalt", Some(&second)), AetherProblem::PartName);
    let mut others = second.clone();
    others[40] ^= 1;
    for (second, told) in [
        (None, "cannot read"),
        (Some(&others[..]), "it is of another model"),
        (Some(&second[..second.len() - 1]), "the file has"),
        (Some(&first), "it is not as long as"),
    ] {
        let problem = why("made-01.basalt", second);
        let AetherProblem::Part { why, .. } = &problem else {
            panic!("{problem:?}")
        };
        assert!(why.starts_with(told), "{why}");
    }
}

/// A table whose rows are runs of 32 FP8 codes behind a power of two is told from one of codes alone by its bytes.
#[test]
fn a_table_in_fp8_is_told_by_its_bytes() {
    const NAME: &str = "per_layer_token_embd.weight";
    let mut rng = StdRng::seed_from_u64(47);
    for kind in [NumberFormat::E8M0_E4M3, NumberFormat::F8_E4M3] {
        let table = made(NAME, kind, &[WIDTH, 5], &mut rng);
        let settings = json!({"general.architecture": "made"});
        let mut sections = sections(&settings, &[("engram", table.clone())], &[], &[]);
        sections.retain(|(name, _)| !name.starts_with("experts"));
        let own = format!("\"{}\"", kind.name());
        let sections = edited(&sections, "meta", &own, "\"F8_E4M3_RAW\"");
        let read = parse(&[&file(&sections)]).unwrap().tensors;
        assert_eq!(read[0].kind, kind);
    }
}

/// A tensor that a file holds in two forms is the one apart from its list of tensors: among the floats, or as the head
/// in rows of 8-bit levels.
#[test]
fn a_tensor_in_two_forms_is_the_one_apart_from_the_list() {
    let (mut sections, held) = model();
    let line = "\ntoken_embd.weight 0 4 0 512 0 512 256 1 0 0 1 0 0 0 0 0 0 0\n";
    let of_floats = file(&edited(&sections, "dense.index", "\n", line));
    let (_, meta) = (sections.iter_mut().find(|(name, _)| name == "meta")).unwrap();
    let mut told: Json = serde_json::from_slice(meta).unwrap();
    told["head_i8"] =
        json!({"section": "head", "in": WIDTH, "out": 1, "scales_offset": WIDTH, "scale": "fp32"});
    *meta = told.to_string().into_bytes();
    let row = usize::try_from(WIDTH).unwrap() + size_of::<f32>();
    sections.push(("head".to_owned(), vec![1; row]));
    for (file, name, kind) in [
        (of_floats, "token_embd.weight", NumberFormat::BF16),
        (file(&sections), "output.weight", NumberFormat::Q8_F32),
    ] {
        let read = parse(&[&file]).unwrap().tensors;
        assert_eq!(read.len(), held.len());
        let mut found = read.iter().filter(|tensor| tensor.name == name);
        assert_eq!(found.next().unwrap().kind, kind);
        assert!(found.next().is_none());
    }
}

/// A file is given the template of the chat format that it names, or of its model where it names none, unless it holds
/// one of its own.
#[test]
fn a_file_that_names_its_chat_format_is_given_the_template() {
    let (sections, _) = model();
    let from = "\"general.architecture\"";
    let named = |format: &str| {
        let to = format!("\"tokenizer.chat_protocol\":\"{format}\",{from}");
        edited(&sections, "meta", from, &to)
    };
    let template = |sections: &[(String, Vec<u8>)]| {
        let settings = parse(&[&file(sections)]).ok().unwrap().metadata;
        settings
            .str("tokenizer.chat_template")
            .ok()
            .map(str::to_owned)
    };
    let own = template(&named("qwen4"));
    assert_eq!(own.as_deref(), Some("{{ messages }}"));
    let bare = |format| {
        let mut sections = named(format);
        sections.retain(|(name, _)| !name.starts_with("tokenizer/"));
        template(&sections)
    };
    assert_eq!(bare("qwen4").as_deref(), Some(QWEN4));
    assert_eq!(bare("other"), None);
    let of_mistral = [
        ("\"made\"", "\"mistral5\""),
        ("\"made.embedding_length", "\"mistral5.embedding_length"),
        ("\"made.expert_feed", "\"mistral5.expert_feed"),
    ];
    let mut sections = of_mistral
        .into_iter()
        .fold(sections, |sections, (from, to)| {
            edited(&sections, "meta", from, to)
        });
    sections.retain(|(name, _)| !name.starts_with("tokenizer/"));
    assert_eq!(template(&sections).as_deref(), Some(MISTRAL5));
}

/// A file whose head is rows of 8-bit `levels` and, from `apart` bytes on, the `scales` of its rows, as `head`
/// describes it.
fn headed(head: &Json, levels: &[u8], apart: usize, scales: &[f32]) -> Vec<u8> {
    let (sections, _) = model();
    let mut sections = edited(&sections, "meta", "\"output.weight\"", "\"other.weight\"");
    let (_, meta) = sections
        .iter_mut()
        .find(|(name, _)| name == "meta")
        .unwrap();
    let mut told: Json = serde_json::from_slice(meta).unwrap();
    told["head_i8"] = head.clone();
    *meta = told.to_string().into_bytes();
    let mut section = levels.to_vec();
    section.resize(apart, 0);
    section.extend(scales.iter().flat_map(|scale| scale.to_le_bytes()));
    sections.push(("head".to_owned(), section));
    let line = "\noutput.weight 0 0 0 0 64 0 512 5 8 0 32 0 0 0 0 0 0 0\n";
    file(&edited(&sections, "dense.index", "\n", line))
}

/// A section of 8-bit copies in a table of `version` that starts with `magic`: each a name, its rows and columns, the
/// f16 a row and its bytes.
fn copied(magic: &[u8], version: u32, copies: &[(&str, [u32; 3], &[u8])]) -> Vec<u8> {
    let count = u32::try_from(copies.len()).unwrap();
    let mut table = [magic, &version.to_le_bytes(), &count.to_le_bytes()].concat();
    let mut data = Vec::new();
    for (name, [rows, cols, scales], bytes) in copies {
        let start = (16 + 160 * copies.len() + data.len()) as u64;
        let mut name = name.as_bytes().to_vec();
        name.resize(128, 0);
        table.extend(name);
        table.extend([*rows, *cols, *scales, 0].map(u32::to_le_bytes).concat());
        table.extend([start, bytes.len() as u64].map(u64::to_le_bytes).concat());
        data.extend(*bytes);
    }
    [table, data].concat()
}

/// The copies in 8 bits of a file of Basalt's stand for the model's own tensors, to multiply with tokens in floats, and
/// once asked for with rounded ones. Each level has the scale of its 32, past the padding of a row's scales.
#[test]
fn copies_of_basalts_stand_for_their_tensors() {
    const NAME: &str = "blk.0.hc_attn_up.weight";
    let (rows, cols) = (3, 320);
    let mut rng = StdRng::seed_from_u64(46);
    let levels: Vec<u8> = (0..rows * cols).map(|_| rng.random()).collect();
    let scales: Vec<[f16; 10]> = (0..rows)
        .map(|_| [(); 10].map(|()| f16::from_f32(rng.random_range(0.001..0.1))))
        .collect();
    let padded = |row: &[f16; 10]| [&row[..], &[f16::NAN; 6]].concat();
    let held = scales.iter().flat_map(padded).flat_map(f16::to_le_bytes);
    let bytes: Vec<u8> = levels.iter().copied().chain(held).collect();
    let (sections, _) = model();
    let line = format!("\n{NAME} 0 4 0 1920 0 1920 320 3 0 0 1 0 0 0 0 0 0 0\n");
    let mut sections = edited(&sections, "dense.index", "\n", &line);
    let copy = copied(b"BASALTH8", 1, &[(NAME, [3, 320, 16], &bytes)]);
    sections.push(("hc8".to_owned(), copy));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("padded.basalt");
    fs::write(&path, basalts(&sections, 2, [0, 0])).unwrap();
    let mut model = ModelFiles::open(&path).unwrap();
    for kind in [NumberFormat::HC8, NumberFormat::Q8_0] {
        let got = model.tensor(NAME).unwrap();
        assert_eq!((got.kind, got.shape.dims()), (kind, &[320, 3][..]));
        let mut values = vec![0.0; rows * cols];
        dequantize(got.kind, &got.bytes(), &mut values).unwrap();
        for (at, (value, level)) in values.iter().zip(&levels).enumerate() {
            let scale = scales[at / cols][at % cols / 32].to_f32();
            assert_eq!(*value, f32::from(level.cast_signed()) * scale);
        }
        model.take_rounded();
    }
}

/// The copies in 8 bits stand for the model's own tensors once asked for, each level times the scale of its 32,
/// but not the drafter's; a table of another version is left alone, and one that is cut or states other scales refused.
#[test]
fn copies_in_8_bits_stand_for_their_tensors_when_asked() {
    const NAME: &str = "blk.0.ffn_gate_inp.weight";
    let (rows, cols) = (3, 256);
    let mut rng = StdRng::seed_from_u64(45);
    let levels: Vec<u8> = (0..rows * cols).map(|_| rng.random()).collect();
    let scales: Vec<f16> = (0..rows * cols / 32)
        .map(|_| f16::from_f32(rng.random_range(0.001..0.1)))
        .collect();
    let held = scales.iter().flat_map(|scale| scale.to_le_bytes());
    let bytes: Vec<u8> = levels.iter().copied().chain(held).collect();
    let holding = |section: Vec<u8>| {
        let (mut sections, _) = model();
        sections.push(("hc8".to_owned(), section));
        file(&sections)
    };
    let both = [
        (NAME, [3, 256, 8], &bytes[..]),
        ("mtp.down", [3, 256, 8], &bytes[..]),
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("copied.aether");
    let [aethers, basalts] = [b"AETHERH8", b"BASALTH8"];
    let of_basalts = parse(&[&holding(copied(basalts, 1, &both))]).unwrap();
    assert_eq!(of_basalts.rounded.len(), 1);
    fs::write(&path, holding(copied(aethers, 1, &both))).unwrap();
    let mut model = ModelFiles::open(&path).unwrap();
    assert!(model.holds_rounded());
    assert_eq!(model.tensor(NAME).unwrap().kind, NumberFormat::BF16);
    assert_eq!(model.take_rounded(), 1);
    let got = model.tensor(NAME).unwrap();
    assert_eq!(
        (got.kind, got.shape.dims()),
        (NumberFormat::Q8_0, &[256, 3][..])
    );
    let mut values = vec![0.0; rows * cols];
    dequantize(got.kind, &got.bytes(), &mut values).unwrap();
    for (at, (value, level)) in values.iter().zip(&levels).enumerate() {
        assert_eq!(
            *value,
            f32::from(level.cast_signed()) * scales[at / 32].to_f32()
        );
    }
    let read = |section| parse(&[&holding(section)]);
    assert!(read(copied(aethers, 2, &both)).unwrap().rounded.is_empty());
    let padded = [(NAME, [3, 256, 16], &bytes[..])];
    assert_eq!(
        read(copied(aethers, 1, &padded)).err(),
        Some(AetherProblem::Shape(NAME.to_owned()))
    );
    let whole = copied(aethers, 1, &both[..1]);
    for len in [17, whole.len() - 1] {
        let cut = read(whole[..len].to_vec()).err();
        assert!(
            matches!(cut, Some(AetherProblem::Truncated(_))),
            "{len} bytes: {cut:?}"
        );
    }
}

/// The image encoder and the drafter in a file come with their own settings and tensors, apart from the model's. A file
/// where one of them is damaged gives the model without it.
#[test]
fn a_file_brings_its_image_encoder_and_its_drafter() {
    type Take = fn(&mut ModelFiles) -> Option<ModelFiles>;
    let encoder = tiny();
    let (settings, mut tensors) = parts(&encoder);
    // A format that such a file has by an id of Aether's.
    let eights = (0..132).collect();
    tensors.push(spec("eights", NumberFormat::MXFP8, &[128], eights));
    let written = gguf(&settings, &tensors);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("whole.aether");
    let open = |name: &str, section: &[u8]| {
        let (mut sections, tensors) = model();
        sections.push((name.to_owned(), section.to_vec()));
        fs::write(&path, file(&sections)).unwrap();
        let model = ModelFiles::open(&path).unwrap();
        assert!(tensors.iter().all(|own| model.tensor(&own.name).is_some()));
        assert!(model.tensor("v.patch_embd.weight").is_none());
        model
    };
    let takes: [(_, Take); 2] = [
        ("vision/mmproj", ModelFiles::take_encoder),
        ("dspark/gguf", ModelFiles::take_drafter),
    ];
    for (section, take) in takes {
        let mut model = open(section, &written);
        let held = take(&mut model).unwrap();
        assert!(takes.iter().all(|(_, take)| take(&mut model).is_none()));
        let sizes = [&held, &encoder].map(|files| Config::from_metadata(files.metadata()).unwrap());
        assert_eq!(sizes[0], sizes[1]);
        for tensor in &tensors {
            let got = held.tensor(&tensor.name).unwrap();
            assert_eq!(
                (got.kind, got.shape.dims()),
                (tensor.kind, &tensor.dims[..])
            );
            assert_eq!(*got.bytes(), tensor.data, "{}", tensor.name);
        }
        let cut = &written[..written.len() / 2];
        assert!(take(&mut open(section, cut)).is_none());
    }
}

/// A head of 8-bit rows holds each level times the scale of its row, and is refused where its scales are of
/// another format, its rows no whole blocks, or its section is too short or not there.
#[test]
fn a_head_of_8_bit_rows_holds_its_levels_under_their_scales() {
    const COLS: usize = 512;
    let mut rng = StdRng::seed_from_u64(44);
    let levels: Vec<u8> = (0..5 * COLS).map(|_| rng.random()).collect();
    let scales: Vec<f32> = (0..5).map(|_| rng.random_range(0.001..0.1)).collect();
    let apart = levels.len().next_multiple_of(1024);
    let head = json!({
        "section": "head", "in": COLS, "out": 5, "scales_offset": apart, "scale": "fp32", "align": 1024,
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("headed.aether");
    fs::write(&path, headed(&head, &levels, apart, &scales)).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    let got = model.tensor("output.weight").unwrap();
    assert_eq!(got.kind, NumberFormat::Q8_F32);
    assert_eq!(got.shape.dims(), [COLS as u64, 5]);
    let mut values = vec![0.0; 5 * COLS];
    dequantize(got.kind, &got.bytes(), &mut values).unwrap();
    for (at, (value, level)) in values.iter().zip(&levels).enumerate() {
        assert_eq!(*value, f32::from(level.cast_signed()) * scales[at / COLS]);
    }
    let name = || "output.weight".to_owned();
    let format = "8-bit rows under scales in fp16".to_owned();
    for (key, value, problem) in [
        (
            "scale",
            json!("fp16"),
            AetherProblem::Format {
                name: name(),
                format,
            },
        ),
        ("in", json!(COLS - 1), AetherProblem::Shape(name())),
        (
            "out",
            json!(6),
            AetherProblem::Truncated("`output.weight`".to_owned()),
        ),
        (
            "section",
            json!("elsewhere"),
            AetherProblem::Elsewhere(name()),
        ),
    ] {
        let mut head = head.clone();
        head[key] = value;
        assert_eq!(
            parse(&[&headed(&head, &levels, apart, &scales)]).err(),
            Some(problem)
        );
    }
}

/// Matrices of 8-bit rows in a section hold their own levels times the scales of their rows where the index of the
/// floats says that they lie elsewhere; one that is also among the floats is read from there.
#[test]
fn matrices_of_8_bit_rows_hold_their_levels_under_their_scales() {
    const TWICE: &str = "blk.0.ffn_gate_inp.weight";
    let mut rng = StdRng::seed_from_u64(47);
    let (mut section, mut told) = (Vec::new(), json!({}));
    let shapes = [
        ("a.weight", [512, 3]),
        ("b.weight", [256, 7]),
        (TWICE, [256, 3]),
    ];
    let drawn = shapes.map(|(name, [cols, rows])| {
        let levels: Vec<u8> = (0..rows * cols).map(|_| rng.random()).collect();
        let scales: Vec<f32> = (0..rows).map(|_| rng.random_range(0.001..0.1)).collect();
        let start = section.len();
        section.extend(&levels);
        section.resize(section.len().next_multiple_of(1024), 0);
        told[name] =
            json!({"offset": start, "in": cols, "out": rows, "scales_offset": section.len()});
        section.extend(scales.iter().flat_map(|scale| scale.to_le_bytes()));
        (levels, scales)
    });
    let (mut sections, held) = model();
    let (_, meta) = (sections.iter_mut())
        .find(|(name, _)| name == "meta")
        .unwrap();
    let mut settings: Json = serde_json::from_slice(meta).unwrap();
    settings["dense_i8"] = json!({"section": "dense_i8", "scale": "fp32", "tensors": told});
    *meta = settings.to_string().into_bytes();
    sections.push(("dense_i8".to_owned(), section));
    let lines = "\na.weight 0 0 0 0 64 0 512 3 8 0 32 0 0 0 0 0 0 0\nb.weight 0 0 0 0 64 0 256 7 8 0 32 0 0 0 0 0 0 0\n";
    let written = file(&edited(&sections, "dense.index", "\n", lines));
    assert_eq!(parse(&[&written]).unwrap().tensors.len(), held.len() + 2);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.aether");
    fs::write(&path, written).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    for ((name, [cols, rows]), (levels, scales)) in shapes.into_iter().zip(&drawn).take(2) {
        let got = model.tensor(name).unwrap();
        assert_eq!(got.kind, NumberFormat::Q8_F32);
        assert_eq!(got.shape.dims(), [cols as u64, rows as u64]);
        let mut values = vec![0.0; rows * cols];
        dequantize(got.kind, &got.bytes(), &mut values).unwrap();
        for (at, (value, level)) in values.iter().zip(levels).enumerate() {
            assert_eq!(*value, f32::from(level.cast_signed()) * scales[at / cols]);
        }
    }
    let float = held.iter().find(|tensor| tensor.name == TWICE).unwrap();
    assert_eq!(*model.tensor(TWICE).unwrap().bytes(), float.data);
}

/// A list that names no format but gives its id, and a layout that tells less, gives an up matrix no format of its own
/// or lists all layers before their experts, are read as those that say it all.
#[test]
fn lists_that_say_less_are_read_alike() {
    let (sections, _) = model();
    let read = |sections: &[(String, Vec<u8>)]| {
        let tensors = parse(&[&file(sections)]).unwrap().tensors;
        let told = tensors.into_iter();
        told.map(|tensor| (tensor.name, tensor.kind, tensor.shape, tensor.bytes))
            .collect::<Vec<_>>()
    };
    let whole = read(&sections);
    let named = "\"type\":\"BF16\",\"type_id\":30";
    let numbered = edited(&sections, "meta", named, "\"type_id\":30");
    assert_eq!(read(&numbered), whole);
    let unknown = edited(&sections, "meta", named, "\"type_id\":300");
    assert!(matches!(why(&unknown), AetherProblem::Format { format, .. } if format == "type 300"));
    let (_, layout) = (sections.iter().find(|(name, _)| name == "experts.layout")).unwrap();
    let text = str::from_utf8(layout).unwrap();
    let (first, rest) = text.split_once('\n').unwrap();
    let up = |line: &str| match line.split(' ').count() {
        5 => format!("{line} -1\n"),
        _ => format!("{line}\n"),
    };
    let ups: String = rest.lines().map(up).collect();
    let (own, all): (Vec<_>, Vec<_>) = rest.lines().partition(|line| line.starts_with("e "));
    for text in [
        rest.to_owned(),
        [&[first][..], &all, &own].concat().join("\n"),
        format!("# experts v8\n{rest}"),
        format!("\n# a word\n{first}\n\n{rest}"),
        format!("{first}\n{ups}"),
    ] {
        let mut sections = sections.clone();
        let (_, layout) = (sections
            .iter_mut()
            .find(|(name, _)| name == "experts.layout"))
        .unwrap();
        *layout = text.into_bytes();
        assert_eq!(read(&sections), whole);
    }
}

/// Floats that Basalt is to round while loading are read as the file holds them.
#[test]
fn floats_to_round_are_read_whole() {
    let (sections, _) = model();
    let read = |sections: &[(String, Vec<u8>)]| {
        let tensors = parse(&[&file(sections)]).unwrap().tensors;
        let mut own = tensors.into_iter();
        own.find(|tensor| tensor.name == "output_norm.weight")
            .map(|tensor| (tensor.kind, tensor.shape, tensor.bytes))
    };
    let kept = read(&sections);
    let line = "output_norm.weight 0 2 ";
    let rounded = edited(&sections, "dense.index", line, "output_norm.weight 0 3 ");
    assert!(kept.is_some());
    assert_eq!(read(&rounded), kept);
}

/// Hyper-connections in rows of FP8 are read in BF16, each value the nearest to its code times the scale of its row,
/// and refused where their scales are of another format, or their section is too short or not there.
#[test]
fn hyper_connections_in_fp8_are_read_in_bf16() {
    const NAME: &str = "blk.1.hc_attn_down.weight";
    let (rows, cols) = (3, 512);
    let mut rng = StdRng::seed_from_u64(48);
    let codes: Vec<u8> = (0..rows * cols)
        .map(|_| rng.random_range(0..0x7F) | rng.random_range(0..2) << 7)
        .collect();
    let scales: Vec<bf16> = (0..rows)
        .map(|_| bf16::from_f32(rng.random_range(1e-5..0.03)))
        .collect();
    let (from, apart) = (256, 2048);
    let mut section = vec![0; from];
    section.extend(&codes);
    section.resize(apart, 0);
    section.extend(scales.iter().flat_map(|scale| scale.to_le_bytes()));
    let told = json!({
        "section": "fp8", "scale": "bf16",
        "tensors": {NAME: {"rows": rows, "cols": cols, "codes": from, "scales": apart}},
    });
    let written = |told: &Json, section: &[u8]| {
        let (mut sections, _) = model();
        let (_, meta) = (sections.iter_mut().find(|(name, _)| name == "meta")).unwrap();
        let mut all: Json = serde_json::from_slice(meta).unwrap();
        all["hc_fp8"] = told.clone();
        *meta = all.to_string().into_bytes();
        sections.push(("fp8".to_owned(), section.to_vec()));
        file(&sections)
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fp8.aether");
    fs::write(&path, written(&told, &section)).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    let got = model.tensor(NAME).unwrap();
    assert_eq!(
        (got.kind, got.shape.dims()),
        (NumberFormat::BF16, &[512, 3][..])
    );
    let mut values = vec![0.0; rows * cols];
    dequantize(got.kind, &got.bytes(), &mut values).unwrap();
    let mut unscaled = vec![0.0; rows * cols];
    dequantize(NumberFormat::F8_E4M3, &codes, &mut unscaled).unwrap();
    for (at, (value, unscaled)) in values.iter().zip(&unscaled).enumerate() {
        assert_eq!(
            *value,
            bf16::from_f32(unscaled * scales[at / cols].to_f32()).to_f32()
        );
    }
    let mut of_f16 = told.clone();
    of_f16["scale"] = json!("fp16");
    let mut elsewhere = told.clone();
    elsewhere["section"] = json!("elsewhere");
    let format = "FP8 rows under scales in fp16".to_owned();
    for (told, section, problem) in [
        (
            &of_f16,
            &section[..],
            AetherProblem::Format {
                name: NAME.to_owned(),
                format,
            },
        ),
        (
            &elsewhere,
            &section,
            AetherProblem::Elsewhere(NAME.to_owned()),
        ),
        (
            &told,
            &section[..apart + 4],
            AetherProblem::Truncated(format!("`{NAME}`")),
        ),
    ] {
        assert_eq!(parse(&[&written(told, section)]).err(), Some(problem));
    }
}

/// The parts of a packed matrix of rows of 512 weights, each as its blocks and as the file holds it, and the entry of
/// the list of tensors that tells them.
fn packed() -> ([[Vec<u8>; 2]; 2], Json) {
    let mut rng = StdRng::seed_from_u64(46);
    let parts = [(NumberFormat::T4_K, 4, 130), (NumberFormat::T5_K, 5, 3)];
    let drawn = parts.map(|(kind, _, rows)| drawn_interleaved(kind, [rows, 2], &mut rng));
    let told = parts.iter().zip(&drawn).map(|((_, bits, rows), [blocks, _])| {
        let (levels, table) = blocks.split_at(2 << bits);
        let float = |at: usize| f32::from_le_bytes(*table[at..].first_chunk().unwrap());
        let digits = levels.iter().flat_map(|level| [level >> 4, level & 15]);
        let levels: String = digits.map(|digit| char::from_digit(digit.into(), 16).unwrap()).collect();
        json!({
            "rows": rows, "runs": 2, "bits": bits, "mid": float(0), "unit": float(4), "levels": levels,
        })
    });
    let entry = json!({
        "type": "PACKED_DENSE", "shape": [512, 133], "offset": 64, "section": "packed",
        "bytes": drawn[0][1].len() + drawn[1][1].len(), "packed": told.collect::<Vec<_>>(),
    });
    (drawn, entry)
}

/// The file of a model with the tensors `told` in a section that holds `parts`.
fn packing(parts: &[[Vec<u8>; 2]; 2], told: &[(&str, &Json)]) -> Vec<u8> {
    let (mut sections, _) = model();
    let mut metas = sections.iter_mut();
    let (_, meta) = metas.find(|(name, _)| name == "meta").unwrap();
    let mut settings: Json = serde_json::from_slice(meta).unwrap();
    for (name, entry) in told {
        settings["tensors"][name] = (*entry).clone();
    }
    *meta = settings.to_string().into_bytes();
    let held = [&[0; 64][..], &parts[0][1], &parts[1][1]];
    sections.push(("packed".to_owned(), held.concat()));
    file(&sections)
}

/// The parts of a packed matrix are told as the blocks that its words make, each under its number, one alone under the
/// matrix's name; their rows can be picked, but not joined with those of another part.
#[test]
fn packed_matrices_are_told_as_the_blocks_of_their_parts() {
    let (parts, both) = packed();
    let mut one = both.clone();
    one["packed"].as_array_mut().unwrap().truncate(1);
    one["shape"][1] = json!(130);
    one["bytes"] = json!(parts[0][1].len());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("packed.aether");
    fs::write(&path, packing(&parts, &[("both", &both), ("one", &one)])).unwrap();
    let mut model = ModelFiles::open(&path).unwrap();
    for (name, kind, [blocks, _]) in [
        ("both.0", NumberFormat::T4_K, &parts[0]),
        ("both.1", NumberFormat::T5_K, &parts[1]),
        ("one", NumberFormat::T4_K, &parts[0]),
    ] {
        let got = model.tensor(name).unwrap();
        let rows = blocks.len() / (2 * kind.layout().bytes);
        assert_eq!(
            (got.kind, got.shape.dims()),
            (kind, &[512, rows as u64][..])
        );
        assert!(*got.bytes() == **blocks, "{name}");
    }
    let mut picked = Listing::default();
    let mut pick = |runs: &[_]| picked.rows("t".into(), &model.tensors, runs);
    for runs in [
        [("both.0", 0..1), ("both.1", 0..1)],
        [("both.0", 0..1), ("both.0", 0..131)],
    ] {
        let refused = MakeError::Rows(runs[1].0.to_owned());
        assert_eq!(pick(&runs), Err(refused));
    }
    pick(&[("both.0", 7..130), ("both.0", 2..4)]).unwrap();
    let mut again = Listing::default();
    let mut pick = |runs: &[_]| again.rows("t".into(), &picked, runs);
    let refused = MakeError::Rows("t".to_owned());
    assert_eq!(pick(&[("t", 0..126)]), Err(refused));
    pick(&[("t", 122..125), ("t", 1..2)]).unwrap();
    let row = 2 * NumberFormat::T4_K.layout().bytes;
    let rows = |rows: std::ops::Range<usize>| &parts[0][0][rows.start * row..rows.end * row];
    model.tensors = again;
    assert!(
        *model.tensor("t").unwrap().bytes() == [rows(129..130), rows(2..4), rows(8..9)].concat()
    );
    model.tensors = picked;
    let got = model.tensor("t").unwrap();
    assert_eq!(got.shape.dims(), [512, 125]);
    assert!(*got.bytes() == [rows(7..130), rows(2..4)].concat());
}

/// A packed matrix is refused where its parts do not make it up, or their tables are of no format of yas's.
#[test]
fn packed_matrices_that_do_not_add_up_are_refused() {
    let (parts, both) = packed();
    let shape = || AetherProblem::Shape("both".to_owned());
    let bits = |bits: usize| AetherProblem::Format {
        name: "both".to_owned(),
        format: format!("PACKED_DENSE of {bits} bits"),
    };
    let cut = || AetherProblem::Truncated("`both`".to_owned());
    for (at, value, problem) in [
        ("/shape/0", json!(768), shape()),
        ("/shape/1", json!(134), shape()),
        ("/bytes", json!(1), shape()),
        ("/packed/1/rows", json!(4), cut()),
        ("/offset", json!(usize::MAX), cut()),
        ("/packed/0/bits", json!(5), bits(5)),
        ("/packed/0/levels", json!("80".repeat(32)), bits(4)),
        ("/packed/0/levels", json!("0g".repeat(32)), bits(4)),
        (
            "/section",
            json!("other"),
            AetherProblem::Elsewhere("both".to_owned()),
        ),
    ] {
        let mut told = both.clone();
        *told.pointer_mut(at).unwrap() = value;
        assert_eq!(
            parse(&[&packing(&parts, &[("both", &told)])]).err(),
            Some(problem),
            "{at}"
        );
    }
}

/// The sections of a model of two layers of three experts without a gate, for tokens projected to 512 values, that
/// `layout` lists after a first line; the experts of the second layer come first.
fn projecting(experts: &[Vec<u8>], layout: &str) -> Vec<(String, Vec<u8>)> {
    let settings = json!({
        "general.architecture": "made", "made.embedding_length": 1024, "made.expert_latent_length": 512,
        "made.expert_feed_forward_length": 256, "made.expert_count": 3,
    });
    let mut all = sections(&settings, &[], &[], &[]);
    all.retain(|(name, _)| !name.starts_with("experts"));
    let blocks = 2 * 256 * 512 / 32 * 17;
    let second: usize = experts[3..].iter().map(Vec::len).sum();
    let layout = format!("{layout}\n0 39 39 {second} {blocks}\n1 39 39 0 {blocks}\n");
    all.push((
        "experts".into(),
        [&experts[3..], &experts[..3]].concat().concat(),
    ));
    all.push(("experts.layout".into(), layout.into_bytes()));
    all
}

/// Packed experts are told as the two matrices that they unpack to, each where the sizes before it end, and are refused
/// where the sizes are not those of experts or do not fit the file.
#[test]
fn packed_experts_are_told_by_their_sizes() {
    let mut rng = StdRng::seed_from_u64(47);
    let experts: Vec<_> = (0..6).map(|_| drawn_packed([256, 512], &mut rng)).collect();
    let layout = "# layer gu_type d_type offset blob_bytes";
    let with = |sizes: &[usize]| {
        let sizes = sizes
            .iter()
            .map(|size| u32::try_from(*size).unwrap().to_le_bytes());
        let mut sections = projecting(&experts, layout);
        sections.push(("experts.packed".into(), sizes.collect::<Vec<_>>().concat()));
        sections
    };
    let sizes: Vec<usize> = experts.iter().map(Vec::len).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("packed.aether");
    fs::write(&path, file(&with(&sizes))).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    for (at, expert) in experts.iter().enumerate() {
        for (name, side, dims) in [
            ("up", Side::Up, [512, 256]),
            ("down", Side::Down, [256, 512]),
        ] {
            let got = model
                .tensor(&format!("experts.{}.{}.{name}", at / 3, at % 3))
                .unwrap();
            assert_eq!(
                (got.kind, got.shape.dims()),
                (NumberFormat::MXFP4, &dims[..])
            );
            let packed = Packed::new(side, [256, 512]).unwrap();
            let mut blocks = vec![0; packed.unpacked()];
            packed.unpack(expert, &mut blocks).unwrap();
            assert!(*got.bytes() == *blocks, "expert {at} {name}");
        }
    }
    assert_eq!(
        why(&with(&sizes[..5])),
        AetherProblem::Truncated("section `experts.packed`".into())
    );
    let mut wrong = sizes.clone();
    wrong[1] += 32;
    assert_eq!(
        why(&with(&wrong)),
        AetherProblem::Shape("experts.0.1".into())
    );
    // A unit more of 4 bits instead of 3 is still an expert's size.
    wrong[1] = sizes[1] + 64;
    assert_eq!(
        why(&with(&wrong)),
        AetherProblem::Truncated("`experts.0.2`".into())
    );
    let mxfp4 = 2 * 256 * 512 / 32 * 17;
    let line = format!("\n1 39 39 0 {mxfp4}");
    let told = |line_of: &str| why(&edited(&with(&sizes), "experts.layout", &line, line_of));
    assert_eq!(
        told(&format!("\n1 46 39 0 {mxfp4}")),
        AetherProblem::Shape("experts.1.0".into())
    );
    let layout = NumberFormat::MXFP8.layout();
    let mxfp8 = 2 * 256 * 512 / layout.block * layout.bytes;
    let unpackable = AetherProblem::Format {
        name: "experts.1.0".into(),
        format: "packed MXFP8".into(),
    };
    assert_eq!(told(&format!("\n1 46 46 0 {mxfp8}")), unpackable);
}

/// Experts without a gate that are not packed lie up before down, as many as the layout's first line says.
#[test]
fn experts_without_a_gate_are_told_in_blocks() {
    let mut rng = StdRng::seed_from_u64(48);
    let side = 256 * 512 / 32 * 17;
    let experts: Vec<Vec<u8>> = (0..6)
        .map(|_| (0..2 * side).map(|_| rng.random()).collect())
        .collect();
    let layout = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 3, total 0; blob [up | down], no gate)";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blocks.aether");
    fs::write(&path, file(&projecting(&experts, layout))).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    for (at, expert) in experts.iter().enumerate() {
        for (name, bytes) in [("up", &expert[..side]), ("down", &expert[side..])] {
            let got = model
                .tensor(&format!("experts.{}.{}.{name}", at / 3, at % 3))
                .unwrap();
            assert!(*got.bytes() == *bytes, "expert {at} {name}");
        }
    }
}

/// Experts without a gate in EXL3 end in the scales of up and then of down, in some files after a header.
#[test]
fn experts_without_a_gate_end_in_their_scales() {
    let mut rng = StdRng::seed_from_u64(50);
    let kinds = [("up", exl3(8), [512, 256]), ("down", exl3(5), [256, 512])];
    let experts = [(); 6].map(|()| {
        let matrices = kinds.map(|(side, kind, dims)| made(side, kind, &dims, &mut rng));
        let scales = kinds.map(|(side, ..)| made(side, NumberFormat::F16, &[768], &mut rng));
        [matrices, scales].concat()
    });
    let mut header = [
        &FACTOR.to_le_bytes()[..],
        &FACTOR.to_le_bytes(),
        EXPERT_HEADER,
    ]
    .concat();
    header.resize(EXPERT_HEADER_BYTES, 7);
    let first =
        "# experts v8: layer gu_type d_type offset slot_bytes up_type (n_expert 3, total 0)";
    let sections = |between: &[u8], cut: usize| {
        let bytes = experts.each_ref().map(|expert| {
            let mut held = expert.iter().map(|part| &part.data[..]).collect::<Vec<_>>();
            held.insert(2, between);
            held.concat()
        });
        let len = bytes[0].len();
        let mut sections = projecting(&bytes, first);
        let (second, len) = (3 * len, len - cut);
        let layout = format!("{first}\n0 168 165 {second} {len} 168\n1 168 165 0 {len} 168\n");
        sections.last_mut().unwrap().1 = layout.into_bytes();
        sections
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scaled.basalt");
    for between in [&[][..], &header] {
        fs::write(&path, basalts(&sections(between, 0), 2, [0, 0])).unwrap();
        let model = ModelFiles::open(&path).unwrap();
        for (at, expert) in experts.iter().enumerate() {
            for (part, end) in expert.iter().zip(["", "", ".scales", ".scales"]) {
                let name = format!("experts.{}.{}.{}{end}", at / 3, at % 3, part.name);
                let got = model.tensor(&name).unwrap();
                assert_eq!((got.kind, got.shape.dims()), (part.kind, &part.dims[..]));
                assert!(*got.bytes() == *part.data, "{name}");
            }
        }
        assert_eq!(
            why(&sections(between, 2)),
            AetherProblem::Shape("experts.0.0".into())
        );
    }
    let unmarked = [7; EXPERT_HEADER_BYTES];
    assert_eq!(
        why(&sections(&unmarked, 0)),
        AetherProblem::Shape("experts.0.0".into())
    );
}

/// Experts in `NVFP4`, whose bytes end in the scales of their matrices, are told as these in blocks.
#[test]
fn nvfp4_experts_are_told_in_blocks() {
    let mut rng = StdRng::seed_from_u64(49);
    let shape = [HIDDEN, WIDTH].map(|dim| usize::try_from(dim).unwrap());
    let experts = [(); 3].map(|()| drawn_nvfp4(shape, &mut rng));
    let len = experts[0].len();
    let (sections, _) = model();
    let of = |name: &str| {
        sections
            .iter()
            .position(|(known, _)| known == name)
            .unwrap()
    };
    let start = sections[of("experts")].1.len();
    let listing = |len: usize| {
        let mut sections = sections.clone();
        sections[of("experts")].1.extend(experts.concat());
        let line = format!("2 40 40 {start} {len}\n");
        sections[of("experts.layout")].1.extend(line.into_bytes());
        sections
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nvfp4.aether");
    fs::write(&path, file(&listing(len))).unwrap();
    let model = ModelFiles::open(&path).unwrap();
    for (number, expert) in experts.iter().enumerate() {
        let parts = ["gate", "up", "down"]
            .into_iter()
            .zip(Part::of_expert(Form::Nvfp4, shape).unwrap());
        for (name, part) in parts {
            let tensor = model
                .tensor(&format!("blk.2.ffn_{name}.{number}.weight"))
                .unwrap();
            let [rows, cols] = part.shape().map(|dim| dim as u64);
            assert_eq!(
                (tensor.kind, tensor.shape.dims()),
                (NumberFormat::NVFP4, &[cols, rows][..])
            );
            let mut blocks = vec![0; part.size()];
            part.lay(expert, &mut blocks);
            assert!(*tensor.bytes() == *blocks, "expert {number} {name}");
        }
    }
    assert_eq!(
        why(&listing(len - 16)),
        AetherProblem::Shape("expert 0 of layer 2".into())
    );
    let beyond = AetherProblem::Truncated("`expert 0 of layer 2`".into());
    assert_eq!(why(&listing(4 * len)), beyond);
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
        layout("\n1 20 46 ", "\n1 40 46 "),
        format("expert 0 of layer 1", "NVFP4 beside IQ4_NL")
    );
    assert_eq!(
        layout("\ne 0 1 204 ", "\ne 0 1 213 "),
        format("an expert of layer 0", "type 213")
    );
    assert_eq!(
        layout("\ne 0 1 204 ", "\ne 0 1 171 "),
        format("an expert of layer 0", "type 171")
    );
    assert_eq!(
        layout("experts v8", "experts v9"),
        AetherProblem::Layout("# experts v9".into())
    );
    let meta = edited(&sections, "meta", "\"Q8_0\"", "\"TQ1_0\"");
    assert_eq!(why(&meta), format("token_embd.weight", "TQ1_0"));
    let meta = edited(&sections, "meta", "\"type_id\":204", "\"type_id\":213");
    assert_eq!(why(&meta), format("per_layer_token_embd.weight", "PAIR1"));
    let dense = |to: &str| why(&edited(&sections, "meta", "\"EXL3_K10\"", to));
    let name = "blk.0.ffn_down_shexp.weight";
    assert_eq!(dense("\"EXL3_K9\""), format(name, "EXL3_K9"));
    assert_eq!(dense("\"EXL3_K8\""), AetherProblem::Shape(name.into()));
    let index = |to: &str| {
        why(&edited(
            &sections,
            "dense.index",
            "output_norm.weight 0 2 ",
            to,
        ))
    };
    assert_eq!(
        index("output_norm.weight 0 1 "),
        format("output_norm.weight", "kind 1")
    );
    assert_eq!(
        index("lm_head 0 0 "),
        AetherProblem::Elsewhere("lm_head".into())
    );
    let mut newer = file(&sections);
    newer[8] = 3;
    assert_eq!(parse(&[&newer]).err(), Some(AetherProblem::Version(3)));
}

/// A download that stopped early is told from a damaged file.
#[test]
fn a_file_cut_short_says_so() {
    let whole = file(&model().0);
    let problem = parse(&[&whole[..whole.len() - 1]]).err();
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
        if let Ok(header) = parse(&[&bytes]) {
            for tensor in header.tensors {
                prop_assert!(tensor.bytes.start <= tensor.bytes.end && tensor.bytes.end <= bytes.len());
            }
        }
    }
}
