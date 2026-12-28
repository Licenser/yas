//! Reads Strata's container: a table of sections, among them a manifest that lists the tensors besides the
//! experts, a directory of the experts, and the bytes of both. The model's settings and its tokenizer lie in
//! a folder beside the file.

use super::names::tekken;
use super::{Header, Held, NumberFormat, Order, Parsed, Shape, Value};
use crate::quant::E8P_GRID;
use ruzstd::decoding::StreamingDecoder;
use serde::Deserialize;
use std::fs;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The folder beside a file that holds the settings and the tokenizer.
const FOLDER: &str = "tokenizer";

/// Where the table of sections starts, and the bytes of each of its entries.
const TABLE: usize = 0x20;
const ENTRY: usize = 64;

/// The bytes of an expert's entry in the directory.
const EXPERT: usize = 32;

/// The flag of a file that holds a part of a model.
const IN_PARTS: u32 = 0x100;

/// The version of the format that yas reads.
const VERSION: &str = "strata_v3.1_c1.2";

/// Mistral's parameters of Mistral 5 Nano that yas reads.
const MISTRAL_5_NANO: &str = include_str!("strata/mistral-5-nano.json");

/// The parameters of models by the architecture their manifest names, for folders without `params.json`.
pub(super) const KNOWN: [(&str, &str); 2] = [
    ("nemochonk_mistral5_nano_95b_a7b", MISTRAL_5_NANO),
    ("nemochonk_mistral5_nano_95b_a7b_dmtp5", MISTRAL_5_NANO),
];

/// The sections by their ids.
#[derive(Clone, Copy)]
enum Section {
    Manifest = 0,
    Tensors = 1,
    Directory = 3,
    Experts = 4,
}

/// The formats of experts by the codes of the directory.
const CODES: [(u8, NumberFormat); 5] = [
    (3, NumberFormat::S3_K),
    (6, NumberFormat::S6_K),
    (7, NumberFormat::S2_E8P),
    (8, NumberFormat::S8_K),
    (9, NumberFormat::MXFP4),
];

/// The formats of the other tensors by their names in the manifest.
const FORMATS: [NumberFormat; 8] = [
    NumberFormat::F32,
    NumberFormat::F16,
    NumberFormat::BF16,
    NumberFormat::S8_K,
    NumberFormat::S6_K,
    NumberFormat::S3_K,
    NumberFormat::S2_E8P,
    NumberFormat::MXFP4,
];

/// What is wrong with a file of Strata's.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum StrataProblem {
    #[error("the file ends inside {0}")]
    Truncated(&'static str),
    #[error("the file holds one part of a model, which yas reads only whole")]
    Part,
    #[error("the manifest: {0}")]
    Manifest(String),
    #[error("the format is {0}, and yas reads {VERSION}")]
    Version(String),
    #[error("tensor `{name}` is in `{format}`, which yas does not know")]
    Format { name: String, format: String },
    #[error("tensor `{0}` does not hold what its shape says")]
    Shape(String),
    #[error("its grid of `S2_E8P` is another than yas multiplies with")]
    Grid,
    #[error("cannot read {}, which holds what the model needs beside its weights: {why}", path.display())]
    Beside { path: PathBuf, why: String },
}

/// What yas reads of the manifest.
#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    architecture: String,
    format_version: String,
    trunk_tensors: Vec<Listed>,
    /// The layers that have experts, in the directory's order; the next-token layer has them where none is
    /// named.
    moe_layer_ids: Option<Vec<usize>>,
    #[serde(alias = "num_experts_per_layer")]
    num_experts: usize,
}

/// A tensor of the manifest, its dimensions outermost first.
#[derive(Deserialize)]
struct Listed {
    name: String,
    format: String,
    shape: Vec<u64>,
    offset: usize,
    bytes: usize,
}

/// The settings and tensors of the file at `path`, whose bytes are `file`.
pub(super) fn parse(path: &Path, file: &[u8]) -> Result<Header, StrataProblem> {
    if u32_at(file, 8, "its header")? & IN_PARTS != 0 {
        return Err(StrataProblem::Part);
    }
    let manifest = manifest(&file[section(file, Section::Manifest)?])?;
    if manifest.format_version != VERSION {
        return Err(StrataProblem::Version(manifest.format_version));
    }
    let within = section(file, Section::Tensors)?;
    let mut tensors = Vec::with_capacity(manifest.trunk_tensors.len());
    for listed in &manifest.trunk_tensors {
        let bytes = part(&within, listed.offset, listed.bytes);
        let bytes = bytes.ok_or(StrataProblem::Truncated("a tensor"))?;
        if listed.name == "sq.e8p_tables" {
            let (rows, _) = file[bytes].as_chunks::<8>();
            if !(rows.iter().map(|row| u64::from_le_bytes(*row))).eq(E8P_GRID) {
                return Err(StrataProblem::Grid);
            }
            continue;
        }
        tensors.push(listed.parsed(bytes)?);
    }
    let experts = experts(file, &manifest)?;
    tensors.extend(experts);
    let metadata = beside(path, &manifest.architecture)?.into_iter().collect();
    Ok(Header {
        metadata,
        tensors,
        rounded: Vec::new(),
        encoder: None,
        part: None,
    })
}

/// The bytes of `file` that its section `id` takes.
fn section(file: &[u8], id: Section) -> Result<Range<usize>, StrataProblem> {
    let table = "its table of sections";
    let count = usize::from(u16_at(file, 14, table)?);
    for entry in (0..count).map(|n| TABLE + n * ENTRY) {
        if u32_at(file, entry + 48, table)? == id as u32 {
            let [start, len] = [entry, entry + 8].map(|at| u64_at(file, at, table));
            return part(&(0..file.len()), start?, len?)
                .ok_or(StrataProblem::Truncated("a section"));
        }
    }
    Err(StrataProblem::Truncated(table))
}

/// The `len` bytes from `start` on of those `within`.
fn part(within: &Range<usize>, start: usize, len: usize) -> Option<Range<usize>> {
    let start = within.start.checked_add(start)?;
    let end = start.checked_add(len)?;
    (end <= within.end).then_some(start..end)
}

/// The manifest that `section` holds, compressed.
fn manifest(section: &[u8]) -> Result<Manifest, StrataProblem> {
    let mut text = Vec::new();
    let decoder = StreamingDecoder::new(section);
    let mut decoder = decoder.map_err(|err| StrataProblem::Manifest(err.to_string()))?;
    let read = decoder.read_to_end(&mut text);
    read.map_err(|err| StrataProblem::Manifest(err.to_string()))?;
    serde_json::from_slice(&text).map_err(|err| StrataProblem::Manifest(err.to_string()))
}

impl Listed {
    /// The tensor in `bytes`.
    fn parsed(&self, bytes: Range<usize>) -> Result<Parsed, StrataProblem> {
        let kind = FORMATS
            .into_iter()
            .find(|kind| kind.name() == self.format)
            .ok_or_else(|| StrataProblem::Format {
                name: self.name.clone(),
                format: self.format.clone(),
            })?;
        let dims = self.shape.iter().rev().copied().collect();
        tensor(self.name.clone(), kind, dims, bytes)
    }
}

/// The tensor `name` of dimensions `dims`, innermost first, in `bytes`, which are as many as it takes.
fn tensor(
    name: String,
    kind: NumberFormat,
    dims: Vec<u64>,
    bytes: Range<usize>,
) -> Result<Parsed, StrataProblem> {
    let (layout, elements) = (kind.layout(), dims.iter().product::<u64>());
    let blocks = elements.div_ceil(layout.block as u64);
    let whole = dims[0].is_multiple_of(layout.block as u64);
    if !whole || blocks * layout.bytes as u64 != bytes.len() as u64 {
        return Err(StrataProblem::Shape(name));
    }
    Ok(Parsed {
        name,
        kind,
        shape: Shape::from(dims),
        bytes,
        held: Held::Blocks(match kind {
            NumberFormat::MXFP4 => Order::Planar,
            _ => Order::Blocks,
        }),
    })
}

/// The matrices of every expert that the directory of `file` lists, named by their layer and number.
fn experts(file: &[u8], manifest: &Manifest) -> Result<Vec<Parsed>, StrataProblem> {
    let directory = section(file, Section::Directory)?;
    let within = section(file, Section::Experts)?;
    let layers = manifest.moe_layer_ids.as_ref().map_or_else(
        || vec!["mtp_layers.0".to_owned()],
        |ids| ids.iter().map(|id| format!("layers.{id}")).collect(),
    );
    let mut tensors = Vec::with_capacity(2 * layers.len() * manifest.num_experts);
    for (row, layer) in layers.iter().enumerate() {
        let project = format!("{layer}.routed_expert_down_proj.weight");
        let mut listed = manifest.trunk_tensors.iter();
        let width = listed
            .find(|tensor| tensor.name == project)
            .and_then(|tensor| tensor.shape.first().copied())
            .filter(|&width| width > 0)
            .ok_or(StrataProblem::Shape(project))?;
        for expert in 0..manifest.num_experts {
            let what = "its directory of experts";
            let at = (row * manifest.num_experts + expert) * EXPERT;
            let entry = part(&directory, at, EXPERT).ok_or(StrataProblem::Truncated(what))?;
            let entry = &file[entry];
            let id = u16_at(entry, 0, what)?;
            let start = u64_at(entry, 8, what)?;
            // Where the second matrix starts after the first, and the bytes of each.
            let numbers = [20, 24, 28].map(|at| u32_at(entry, at, what).map(|n| n as usize));
            let [second, first_len, second_len] = numbers;
            for (matrix, code, at, len) in [
                ("w1", entry[2], 0, first_len?),
                ("w2", entry[3], second?, second_len?),
            ] {
                let name = format!("{layer}.experts.{id}.{matrix}.weight");
                let Some(&(_, kind)) = CODES.iter().find(|(known, _)| *known == code) else {
                    let format = code.to_string();
                    return Err(StrataProblem::Format { name, format });
                };
                let layout = kind.layout();
                let values = (len / layout.bytes * layout.block) as u64;
                let dims = match matrix {
                    "w1" => vec![width, values / width],
                    _ => vec![values / width, width],
                };
                let bytes = part(&within, start.saturating_add(at), len);
                let bytes = bytes.ok_or(StrataProblem::Truncated("an expert"))?;
                tensors.push(tensor(name, kind, dims, bytes)?);
            }
        }
    }
    Ok(tensors)
}

/// The settings that the folder beside the file at `path` holds, under the names of GGUF; the parameters of a known
/// `architecture` need not be there.
fn beside(path: &Path, architecture: &str) -> Result<Vec<(String, Value)>, StrataProblem> {
    let folder = path.with_file_name(FOLDER);
    let read = |name: &str| {
        let path = folder.join(name);
        fs::read_to_string(&path).map_err(|err| StrataProblem::Beside {
            path,
            why: err.to_string(),
        })
    };
    let name = path.file_stem().unwrap_or_default().to_string_lossy();
    let mut settings = tekken::settings(&read("tekken.json")?).map_err(|err| {
        let path = folder.join("tekken.json");
        let why = err.to_string();
        StrataProblem::Beside { path, why }
    })?;
    let parameters = read("params.json").or_else(|missing| {
        let mut known = KNOWN.iter();
        let known = known.find(|(named, _)| *named == architecture);
        known.map(|(_, text)| (*text).to_owned()).ok_or(missing)
    })?;
    let texts = [
        ("general.architecture", "nemochonk".to_owned()),
        ("general.name", name.into_owned()),
        ("nemochonk.params_json", parameters),
        ("tokenizer.chat_template", read("chat_template.jinja")?),
    ];
    settings.extend(texts.map(|(key, text)| (key.to_owned(), Value::String(text))));
    Ok(settings)
}

/// The `N` bytes of `bytes` at `at`, which lie in `what`.
fn taken<const N: usize>(
    bytes: &[u8],
    at: usize,
    what: &'static str,
) -> Result<[u8; N], StrataProblem> {
    let bytes = bytes.get(at..).and_then(|rest| rest.first_chunk());
    bytes.copied().ok_or(StrataProblem::Truncated(what))
}

fn u16_at(bytes: &[u8], at: usize, what: &'static str) -> Result<u16, StrataProblem> {
    taken(bytes, at, what).map(u16::from_le_bytes)
}

fn u32_at(bytes: &[u8], at: usize, what: &'static str) -> Result<u32, StrataProblem> {
    taken(bytes, at, what).map(u32::from_le_bytes)
}

fn u64_at(bytes: &[u8], at: usize, what: &'static str) -> Result<usize, StrataProblem> {
    let value = taken(bytes, at, what).map(u64::from_le_bytes)?;
    usize::try_from(value).map_err(|_| StrataProblem::Truncated(what))
}

#[cfg(test)]
pub(super) mod fixture;
#[cfg(test)]
mod tests;
