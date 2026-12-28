//! Makes files of Strata's for the tests.

use super::{CODES, ENCODER, ENTRY, EXPERT, FOLDER, PARAMETERS, TABLE, VERSION};
use crate::model_files::fixture::Spec;
use crate::quant::E8P_GRID;
use ruzstd::encoding::{CompressionLevel, compress_to_vec};
use serde_json::{Value as Json, json};
use std::fs;
use std::path::{Path, PathBuf};

/// What an expert's bytes are padded to multiples of.
const SLAB: usize = 16 << 10;

/// A vocabulary of the 256 bytes after three special tokens.
pub fn tekken() -> String {
    use base64::prelude::{BASE64_STANDARD, Engine};
    let special = [("<unk>", true), ("<s>", true), ("[THINK]", false)];
    let special = (0..).zip(special).map(
        |(rank, (text, control)): (u32, _)| json!({"rank": rank, "token_str": text, "is_control": control}),
    );
    let bytes = (0..=255_u8).map(|byte| json!({"token_bytes": BASE64_STANDARD.encode([byte])}));
    json!({
        "special_tokens": special.collect::<Vec<_>>(),
        "vocab": bytes.collect::<Vec<_>>(),
        "config": {"default_vocab_size": 259},
    })
    .to_string()
}

/// A file in `dir` that holds `tensors`, whose bytes are as Strata orders them, and `experts`, each layer's
/// two matrices by expert, of the layers numbered `layers`, with `parameters` beside it.
pub fn written(
    dir: &Path,
    parameters: &str,
    tensors: &[Spec],
    (layers, experts): (&[usize], &[Vec<[Spec; 2]>]),
) -> PathBuf {
    let (trunk, listed) = trunk(tensors);
    let (mut directory, mut slabs) = (Vec::new(), Vec::new());
    for (id, matrices) in experts.iter().flat_map(|of| of.iter().enumerate()) {
        let code = |of: &Spec| CODES.iter().find(|(_, kind)| *kind == of.kind).unwrap().0;
        let [first, second] = matrices.each_ref().map(|of| of.data.len());
        directory.extend(u16::try_from(id).unwrap().to_le_bytes());
        directory.extend(matrices.each_ref().map(code));
        directory.extend([0; 4]);
        directory.extend((slabs.len() as u64).to_le_bytes());
        let all = (first + second).next_multiple_of(SLAB);
        for number in [all, first, first, second] {
            directory.extend(u32::try_from(number).unwrap().to_le_bytes());
        }
        assert!(directory.len().is_multiple_of(EXPERT));
        for of in matrices {
            slabs.extend(&of.data);
        }
        slabs.resize(slabs.len().next_multiple_of(SLAB), 0);
    }
    let manifest = json!({
        "format_version": VERSION, "trunk_tensors": listed, "moe_layer_ids": layers,
        "num_experts_per_layer": experts.first().map_or(0, Vec::len),
    });
    let sections = [
        (0, compressed(&manifest)),
        (1, trunk),
        (3, directory),
        (4, slabs),
    ];
    let folder = dir.join(FOLDER);
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("tekken.json"), tekken()).unwrap();
    fs::write(folder.join(PARAMETERS), parameters).unwrap();
    fs::write(folder.join("chat_template.jinja"), "{{ messages }}").unwrap();
    let path = dir.join("made.strata");
    fs::write(&path, in_sections(sections.into())).unwrap();
    path
}

/// A file in `dir` that holds the `tensors` of an image encoder of the made `architecture`.
pub fn written_encoder(dir: &Path, architecture: &str, tensors: &[Spec]) -> PathBuf {
    let (trunk, listed) = trunk(tensors);
    let manifest = json!({
        "architecture": architecture, "profile": ENCODER, "format_version": VERSION, "trunk_tensors": listed,
    });
    let path = dir.join("made-encoder.strata");
    let sections = vec![(0, compressed(&manifest)), (1, trunk)];
    fs::write(&path, in_sections(sections)).unwrap();
    path
}

/// The bytes of `tensors` and of the table every file has beside them, with what the manifest says of each.
fn trunk(tensors: &[Spec]) -> (Vec<u8>, Vec<Json>) {
    let grid: Vec<u8> = E8P_GRID.iter().flat_map(|row| row.to_le_bytes()).collect();
    let (mut trunk, mut listed) = (Vec::new(), Vec::new());
    let own = tensors.iter().map(|tensor| {
        let shape: Vec<u64> = tensor.dims.iter().rev().copied().collect();
        (&*tensor.name, tensor.kind.name(), shape, &tensor.data)
    });
    for (name, format, shape, data) in own.chain([("sq.e8p_tables", "U8", vec![256, 8], &grid)]) {
        listed.push(json!({
            "name": name, "format": format, "shape": shape, "offset": trunk.len(), "bytes": data.len(),
        }));
        trunk.extend(data);
        trunk.resize(trunk.len().next_multiple_of(256), 0);
    }
    (trunk, listed)
}

/// `manifest` as a file holds it.
fn compressed(manifest: &Json) -> Vec<u8> {
    compress_to_vec(manifest.to_string().as_bytes(), CompressionLevel::Fastest)
}

/// The file of `sections`, each with its id.
fn in_sections(sections: Vec<(u32, Vec<u8>)>) -> Vec<u8> {
    let count = u8::try_from(sections.len()).unwrap();
    let mut file = b"STRATA\0\x01".to_vec();
    file.extend(1_u32.to_le_bytes());
    file.extend([0, 0, count, 0]);
    file.resize(TABLE, 0);
    let mut start = TABLE + sections.len() * ENTRY;
    for (id, bytes) in &sections {
        file.extend((start as u64).to_le_bytes());
        file.extend((bytes.len() as u64).to_le_bytes());
        file.extend([0; 32]);
        file.extend(id.to_le_bytes());
        file.extend([0; 12]);
        start += bytes.len();
    }
    for (_, bytes) in sections {
        file.extend(bytes);
    }
    file
}
