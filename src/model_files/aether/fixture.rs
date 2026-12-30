//! Makes files of Aether's for the tests.

use super::{ENTRY, HEADER, MAGIC, NAME, OWN, VERSION};
use crate::model_files::NumberFormat;
use crate::model_files::fixture::Spec;
use crate::model_files::gguf::IDS;
use serde_json::{Map, Value, json};
use std::fmt::Write;

/// What sections and tensors start at multiples of.
const ALIGNMENT: usize = 64;

/// An expert: its gate, up and down matrices, each with the scales of its columns and then rows where it is in
/// STQ or EXL3.
pub type Expert = [(Spec, Option<Spec>); 3];

/// The id that Aether gives `kind`, if it has one.
fn known_id(kind: NumberFormat) -> Option<usize> {
    if let NumberFormat::STQ(rate) | NumberFormat::PAIR1(rate) = kind {
        return Some(192 + (rate.tile_bytes() / 2 - 24) / 2);
    }
    if let NumberFormat::EXL3(bits) = kind {
        return Some(160 + usize::from(u8::from(bits)));
    }
    let mut known = IDS.iter().chain(&OWN);
    known
        .find(|(_, known)| *known == kind)
        .map(|(id, _)| *id as usize)
}

/// The id that Aether gives `kind`.
pub fn id(kind: NumberFormat) -> usize {
    known_id(kind).unwrap()
}

/// `bytes` at the end of `section`, and where they start.
fn put(section: &mut Vec<u8>, bytes: &[u8]) -> usize {
    section.resize(section.len().next_multiple_of(ALIGNMENT), 0);
    let start = section.len();
    section.extend(bytes);
    start
}

/// The sections of a model of `settings`: `tensors` by the section each lies in, `floats` apart from them,
/// and the experts by layer, those of a layer in formats of their own or all in the same.
pub fn sections(
    settings: &Value,
    tensors: &[(&str, Spec)],
    floats: &[Spec],
    layers: &[Vec<Expert>],
) -> Vec<(String, Vec<u8>)> {
    let mut sections: Vec<(String, Vec<u8>)> = Vec::new();
    let mut listed = Map::new();
    for (section, tensor) in tensors {
        let at = sections.iter().position(|(name, _)| name == section);
        let at = at.unwrap_or_else(|| {
            sections.push(((*section).to_owned(), Vec::new()));
            sections.len() - 1
        });
        let start = put(&mut sections[at].1, &tensor.data);
        // A matrix in EXL3 is listed with its scales behind it.
        let format = match tensor.kind {
            NumberFormat::EXL3(bits) => format!("EXL3_K{}", u8::from(bits)),
            kind => kind.name().to_owned(),
        };
        let entry = json!({
            "type": format, "type_id": known_id(tensor.kind), "shape": tensor.dims,
            "offset": start, "bytes": tensor.data.len(), "section": section,
        });
        listed.insert(tensor.name.clone(), entry);
    }
    let (mut dense, mut index) = (Vec::new(), "# dense index v3\n".to_owned());
    for tensor in floats {
        let kind = [NumberFormat::F32, NumberFormat::BF16, NumberFormat::F16];
        let kind = [2, 4, 5][kind.iter().position(|kind| *kind == tensor.kind).unwrap()];
        let (start, len) = (put(&mut dense, &tensor.data), tensor.data.len());
        let [cols, rows] = [0, 1].map(|dim| tensor.dims.get(dim).unwrap_or(&0));
        let name = &tensor.name;
        writeln!(
            index,
            "{name} 0 {kind} {start} {len} {start} {len} {cols} {rows} 0 0 1 0 0 0 0 0 0 0"
        )
        .unwrap();
    }
    let count = layers.first().map_or(0, Vec::len);
    let mut layout =
        format!("# experts v8: layer gu_type d_type offset (n_expert {count}, total)\n");
    let mut experts = Vec::new();
    for (layer, own) in layers.iter().enumerate() {
        let lines: Vec<([usize; 3], usize)> = (own.iter())
            .map(|expert| {
                let scales = expert.iter().filter_map(|(_, scales)| scales.as_ref());
                let specs = expert.iter().map(|(matrix, _)| matrix);
                let len = specs.chain(scales).map(|spec| spec.data.len());
                (
                    expert.each_ref().map(|(matrix, _)| id(matrix.kind)),
                    len.sum(),
                )
            })
            .collect();
        let ([gate, up, down], len) = lines[0];
        let start = experts.len();
        writeln!(layout, "{layer} {gate} {down} {start} {len} {up}").unwrap();
        if lines.iter().any(|line| *line != lines[0]) {
            for (number, ([gate, up, down], len)) in lines.iter().enumerate() {
                writeln!(layout, "e {layer} {number} {gate} {down} {up} {len}").unwrap();
            }
        }
        for expert in own {
            experts.extend(expert.iter().flat_map(|(matrix, _)| &matrix.data));
            let scales = expert.iter().filter_map(|(_, scales)| scales.as_ref());
            experts.extend(scales.flat_map(|scales| &scales.data));
        }
    }
    let meta = json!({"gguf_kv": settings, "tensors": listed}).to_string();
    let texts = [
        ("dense.index", index),
        ("experts.layout", layout),
        ("meta", meta),
    ];
    sections.extend([("dense".to_owned(), dense), ("experts".to_owned(), experts)]);
    sections.extend(texts.map(|(name, text)| (name.to_owned(), text.into_bytes())));
    sections
}

/// The file that holds `sections`.
pub fn file(sections: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut table = Vec::new();
    let mut data = Vec::new();
    let start = (HEADER + sections.len() * ENTRY).next_multiple_of(ALIGNMENT);
    for (name, bytes) in sections {
        let at = start + put(&mut data, bytes);
        let mut entry = name.clone().into_bytes();
        entry.resize(NAME, 0);
        entry.extend((at as u64).to_le_bytes());
        entry.extend((bytes.len() as u64).to_le_bytes());
        entry.resize(ENTRY, 0);
        table.extend(entry);
    }
    let mut file = MAGIC.to_vec();
    file.extend(VERSION.to_le_bytes());
    file.extend(u32::try_from(sections.len()).unwrap().to_le_bytes());
    file.extend(((start + data.len()) as u64).to_le_bytes());
    file.resize(HEADER, 0);
    file.extend(table);
    file.resize(start, 0);
    file.extend(data);
    file
}
