//! Reads the container of Aether and Basalt: a table of named sections, among them the settings and a list of tensors
//! as JSON, a list of the tensors that are floats, and the experts with a list of their formats.

mod deepseek41;
mod dflash2;
mod mistral5;
mod mtp;

use super::gguf::{self, IDS};
use super::{
    Header, Held, Mapped, NumberFormat, Order, Parsed, Problem, RowScales, Shape, Value, scales_of,
};
use crate::chat::{MISTRAL5, QWEN4};
use crate::quant::Interleaved;
use crate::quant::basalt::{Form, Part, Planes};
use crate::quant::exl3::{Bits, Ring};
use crate::quant::packed::{Packed as PackedExpert, Side};
use crate::quant::stq::Rate;
use serde::Deserialize;
use serde_json::{Map, Value as Json};
use std::collections::BTreeMap;
use std::iter;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Once;

/// The bytes a file of Aether's starts with, and the version of the container that yas reads.
pub(super) const MAGIC: &[u8] = b"AETHERMF";
const VERSION: u32 = 2;

/// The bytes a file of Basalt's starts with, and the version that also tells which of a model's files it is and how
/// many follow the first, in the bytes from `PART` on, before what identifies the model: the same in each of its files.
pub(super) const BASALT: &[u8] = b"BASALTMF";
const PARTED: u32 = 3;
const PART: usize = 24;
const MODEL: Range<usize> = 32..64;

/// The bytes of the record that the first of a model's files has of each later one, after its table: the length of the
/// file, and what identifies the model.
const RECORD: usize = 40;

/// Where an entry of the table tells which of the files holds the section.
const HOLDER: usize = 112;

/// The bytes of the header, of each entry of the table after it, and of the name an entry starts with.
const HEADER: usize = 64;
const ENTRY: usize = 128;
const NAME: usize = 64;

/// The latest version of the experts' layout that yas reads, and the one of the floats' index.
const LAYOUT: u32 = 8;
const INDEX: &str = "# dense index v3";

/// The last id of a format that means the same in a layout as in GGUF, the id of STQ's lowest rate, and the one that
/// the ids of EXL3 follow by the bits of two weights.
const LAST_SHARED: usize = 42;
const STQ: usize = 192;
const EXL3: usize = 160;

/// The ids of the formats that a layout, and a GGUF file that is a section, have beside GGUF's and STQ.
pub(super) const OWN: [(u32, NumberFormat); 1] = [(46, NumberFormat::MXFP8)];

/// The id of `NVFP4`, in which a layout means experts of [`Part`]s.
const NVFP4: usize = 40;

/// The format of matrices whose levels a trellis codes, each of parts that lie one after another.
const PACKED: &str = "PACKED_DENSE";

/// What the format of a matrix in EXL3 starts with, before the bits of two weights: its scales follow its tiles.
const DENSE_EXL3: &str = "EXL3_K";

/// What the format of a table's rows in EXL3 starts with, and what its id follows, before the bits of a step.
const TABLE_EXL3: &str = "EXL3R_";
const EXL3R: usize = 180;

/// The mark of a header of 256 bytes between an expert's matrices and their scales, which tells their places: it comes
/// after a number of four bytes for each matrix.
const EXPERT_HEADER: &[u8] = b"NCEXLB01";
const EXPERT_HEADER_BYTES: usize = 256;

/// The format of tables in FP8 (E4M3), with a power of two before each 32 codes or without.
const RAW: &str = "F8_E4M3_RAW";

/// The format of matrices in [`Planes`].
const PLANES: &str = "NVFP4_PLANES";

/// The output head, whose rows of 8-bit levels `meta` tells of apart from its tensors.
const HEAD: &str = "output.weight";

/// The setting that holds the chat template.
const TEMPLATE: &str = "tokenizer.chat_template";

/// The sections read under their own names, besides those that the list of tensors names.
const READ: [&str; 6] = [
    "meta",
    "dense",
    "dense.index",
    "experts",
    "experts.layout",
    LENGTHS,
];

/// The section of the bytes of each packed expert, a `u32` for each of a layer and layer after layer.
const LENGTHS: &str = "experts.packed";

/// The section of the hyper-connections' copies in 8 bits: what it starts with, the version of its table that yas
/// reads, the bytes of the table's header and of an entry, and those of an entry's name.
const COPIES: &str = "hc8";
const COPIES_MAGIC: [&[u8]; 2] = [b"AETHERH8", b"BASALTH8"];
const COPIES_VERSION: u32 = 1;
const COPIES_HEADER: usize = 16;
const COPY: usize = 160;
const COPY_NAME: usize = 128;

/// The sections of an image encoder and of a drafter, GGUF files as they are.
const ENCODER: &str = "vision/mmproj";
const DRAFTER: &str = "dspark/gguf";

/// What is wrong with a file of Aether's or Basalt's.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum AetherProblem {
    #[error("the container is of version {0}, which yas does not read")]
    Version(u32),
    #[error("the file is a later one of a model's, which is opened by its first: {0}")]
    Later(String),
    #[error(
        "the file is the first of several, and its name does not end in `-01` before its extension"
    )]
    PartName,
    #[error("{name}, another of the model's files: {why}")]
    Part { name: String, why: String },
    #[error("the file has {has} of its {of} bytes")]
    Short { has: u64, of: u64 },
    #[error("the file ends inside {0}")]
    Truncated(String),
    #[error("the file has no section `{0}`")]
    Missing(&'static str),
    #[error("the file has no tensor `{0}`")]
    Tensor(&'static str),
    #[error("its section `{0}` is not text")]
    Text(&'static str),
    #[error("its section `meta`: {0}")]
    Meta(String),
    #[error("setting `{0}` is missing or not of a kind yas reads")]
    Setting(String),
    #[error("yas does not read `{0}` in its list of the experts' formats")]
    Layout(String),
    #[error("yas does not read `{0}` in its list of floats")]
    Index(String),
    #[error("{name} is in {format}, which yas does not know")]
    Format { name: String, format: String },
    #[error("`{0}` is stored in a form of its own, which yas does not read")]
    Elsewhere(String),
    #[error("`{0}` does not hold what its shape says")]
    Shape(String),
}

/// What yas reads of the section `meta`.
#[derive(Deserialize)]
struct Meta {
    /// The settings, under the names of GGUF.
    gguf_kv: Map<String, Json>,
    tensors: Map<String, Json>,
    head_i8: Option<Head>,
    dense_i8: Option<Dense>,
    hc_fp8: Option<Connections>,
    dflash2: Option<Json>,
    /// The settings of the release that the model was made from, as it states them.
    params: Option<Json>,
}

/// The output head in [`Levels`], and its section.
#[derive(Deserialize)]
struct Head {
    section: String,
    /// The format of the scales.
    scale: String,
    #[serde(flatten)]
    levels: Levels,
}

/// Matrices in [`Levels`] by name, and the section of all.
#[derive(Deserialize)]
struct Dense {
    section: String,
    /// The format of the scales.
    scale: String,
    tensors: BTreeMap<String, Levels>,
}

/// A matrix as rows of 8-bit levels, with a scale for each row.
#[derive(Deserialize)]
struct Levels {
    #[serde(rename = "in")]
    cols: u64,
    #[serde(rename = "out")]
    rows: u64,
    /// Where the levels start in the section.
    #[serde(default)]
    offset: usize,
    /// Where the scales start in the section.
    scales_offset: usize,
}

/// Hyper-connections in rows of FP8, by their names.
#[derive(Deserialize)]
struct Connections {
    section: String,
    scale: String,
    tensors: BTreeMap<String, Connection>,
}

/// A matrix as rows of FP8 codes (E4M3) and a scale for each row, and where both start in their section.
#[derive(Deserialize)]
struct Connection {
    rows: u64,
    cols: u64,
    codes: usize,
    scales: usize,
}

/// A tensor of `meta`, its dimensions innermost first.
#[derive(Deserialize)]
struct Listed {
    /// The name of its format, which goes before the id.
    #[serde(rename = "type")]
    format: Option<String>,
    /// Aether's id of the format, which tells a table's rate in STQ.
    type_id: Option<usize>,
    shape: Vec<u64>,
    /// Where it starts in its section.
    offset: usize,
    bytes: usize,
    #[serde(default = "gguf")]
    section: String,
    /// What each weight of a matrix in [`PLANES`] counts for.
    scale: Option<f32>,
    /// The parts of a tensor in [`PACKED`].
    #[serde(default)]
    packed: Vec<Packed>,
}

/// Rows of a matrix in [`PACKED`] under a table of their own.
#[derive(Deserialize)]
struct Packed {
    rows: usize,
    /// Runs of 256 weights a row.
    runs: usize,
    bits: usize,
    #[serde(rename = "mid")]
    middle: f32,
    unit: f32,
    /// The table's levels, two hexadecimal digits each.
    levels: String,
}

/// The section of the tensors that name none.
fn gguf() -> String {
    "gguf".to_owned()
}

/// Whether `file` starts as a later one of a model's files.
pub(super) fn is_later(file: &[u8]) -> bool {
    part_of(file).is_some_and(|[no, _]| no > 0)
}

/// Which of a model's files the one that starts as `file` is, from 0, and how many follow the first, if it tells.
fn part_of(file: &[u8]) -> Option<[u8; 2]> {
    let header = file.get(..HEADER)?;
    let parted = header.starts_with(BASALT) && u32_at(header, 8) == PARTED;
    parted.then(|| [header[PART], header[PART + 1]])
}

/// The path of file `no`, from 1, of the model that the one at `path` is of by its name.
pub(super) fn part_path(path: &Path, no: usize) -> Option<PathBuf> {
    let (stem, extension) = (path.file_stem()?.to_str()?, path.extension()?.to_str()?);
    let (name, own) = stem.rsplit_once('-')?;
    let numbered = own.len() == 2 && own.bytes().all(|digit| digit.is_ascii_digit());
    numbered.then(|| path.with_file_name(format!("{name}-{no:02}.{extension}")))
}

/// The settings and tensors of the model whose first file is that at `path`, of the bytes `file`.
pub(super) fn open(path: &Path, file: &[u8]) -> Result<Header, Problem> {
    let [no, more] = part_of(file).unwrap_or_default();
    let name = |path: &Path| path.file_name().unwrap_or_default().display().to_string();
    if no > 0 {
        let first = part_path(path, 1);
        return Err(AetherProblem::Later(first.map_or_default(|first| name(&first))).into());
    }
    let mut later = Vec::with_capacity(usize::from(more));
    for no in 2..usize::from(more) + 2 {
        let path = part_path(path, no).ok_or(AetherProblem::PartName)?;
        let opened = Mapped::open(&path).map_err(|err| {
            let (name, why) = (name(&path), err.to_string());
            AetherProblem::Part { name, why }
        });
        later.push(opened?);
    }
    let files: Vec<&[u8]> = iter::once(file)
        .chain(later.iter().map(|later| &later.map[..]))
        .collect();
    let mut header = parse(&files)?;
    header.later = later;
    Ok(header)
}

/// The settings and tensors of the model that `files` hold, the bytes of each counted on from those before.
pub(super) fn parse(files: &[&[u8]]) -> Result<Header, AetherProblem> {
    let sections = Sections::of(files)?;
    let wrong = |err: serde_json::Error| AetherProblem::Meta(err.to_string());
    let mut meta: Meta =
        serde_json::from_slice(sections.bytes(sections.range("meta")?)).map_err(wrong)?;
    let mut tensors = Vec::with_capacity(meta.tensors.len());
    let mut read = READ.map(str::to_owned).to_vec();
    for (name, listed) in meta.tensors {
        let listed: Listed = serde_json::from_value(listed).map_err(wrong)?;
        if listed.format.as_deref() == Some(PACKED) {
            tensors.extend(listed.parts(&name, &sections)?);
        } else if let Some(bits) = listed.in_exl3() {
            tensors.extend(listed.with_scales(name, bits, &sections)?);
        } else {
            tensors.push(listed.parsed(name, &sections)?);
        }
        if !read.contains(&listed.section) {
            read.push(listed.section);
        }
    }
    let listed = tensors.len();
    if let Some(head) = meta.head_i8 {
        let lies = (&*head.section, &*head.scale);
        let levels = head.levels.parsed(HEAD.to_owned(), lies, &sections)?;
        stand(&mut tensors, listed, levels);
        read.push(head.section);
    }
    if let Some(Connections {
        section,
        scale,
        tensors: connections,
    }) = meta.hc_fp8
    {
        for (name, connection) in connections {
            let connection = connection.parsed(name, (&section, &scale), &sections)?;
            stand(&mut tensors, listed, connection);
        }
        read.push(section);
    }
    // Those that `dense` holds in BF16 too are the indexers', which Basalt decodes with those.
    // TODO: multiply a prompt's tokens with the indexers' 8-bit rows, as Basalt does.
    if sections.find("dense.index").is_some() {
        floats(&sections, meta.dense_i8.as_ref(), &mut tensors)?;
        read.extend(meta.dense_i8.map(|dense| dense.section));
    }
    let rounded = copies(&sections)?;
    if let Some(copies) = &rounded {
        read.push(COPIES.to_owned());
        // Basalt runs the copies too, but with tokens in f32.
        if files[0].starts_with(BASALT) {
            unrounded(copies, &mut tensors);
        }
    }
    if sections.find("experts.layout").is_some() {
        experts(&sections, &meta.gguf_kv, &mut tensors)?;
    }
    if let Some(sections) = mtp::add(&sections, &mut meta.gguf_kv, &mut tensors) {
        read.extend(sections.map(str::to_owned));
    }
    let [mut encoder, drafter] = [(ENCODER, "image encoder"), (DRAFTER, "drafter")]
        .map(|(section, what)| within(&sections, section, what, &mut read));
    let drafter = drafter.or_else(|| beside(meta.dflash2, &sections, &mut read));
    let template = template(&sections, &meta.gguf_kv)?;
    let architecture = meta.gguf_kv.get("general.architecture");
    let architecture = architecture.and_then(Json::as_str).map(str::to_owned);
    let mut settings = Vec::with_capacity(meta.gguf_kv.len() + 1);
    for (key, json) in meta.gguf_kv {
        let value = value(json).ok_or_else(|| AetherProblem::Setting(key.clone()))?;
        settings.push((key, value));
    }
    settings.extend(template.map(|text| (TEMPLATE.to_owned(), Value::String(text.to_owned()))));
    if architecture.as_deref() == Some(deepseek41::ARCHITECTURE) {
        deepseek41::complete(&mut settings, &tensors);
    }
    let release = meta
        .params
        .filter(|_| architecture.as_deref() == Some(mistral5::ARCHITECTURE));
    if let Some(parameters) = release {
        mistral5::complete(&mut settings, &parameters);
        encoder = encoder.or(mistral5::encoder(&mut tensors, &parameters));
    }
    tell_unread(&sections, &read);
    Ok(Header {
        metadata: settings.into_iter().collect(),
        tensors,
        rounded: rounded.unwrap_or_default(),
        encoder: encoder.map(Box::new),
        drafter: drafter.map(Box::new),
        ..Header::default()
    })
}

// TODO: read the drafter of a `dmtp` section, which Basalt takes before this one on a single card.
/// The drafter that `listed` tells of, whose section is then among the `read`.
fn beside(listed: Option<Json>, sections: &Sections, read: &mut Vec<String>) -> Option<Header> {
    let (header, section) = dflash2::beside(listed?, sections)?;
    read.push(section);
    Some(header)
}

/// The chat template of a file whose `settings` hold none: the one in its section, or else the one of the
/// chat format that it names, or of its model where it names none.
fn template<'a>(
    sections: &Sections<'a>,
    settings: &Map<String, Json>,
) -> Result<Option<&'a str>, AetherProblem> {
    let lies = "tokenizer/chat_template.jinja";
    if settings.contains_key(TEMPLATE) {
        return Ok(None);
    }
    if sections.find(lies).is_some() {
        return sections.text(lies).map(Some);
    }
    let named = |setting| settings.get(setting).and_then(Json::as_str);
    let format = named("tokenizer.chat_protocol").or_else(|| named("general.architecture"));
    Ok(match format {
        Some("qwen4") => Some(QWEN4),
        Some("mistral5") => Some(MISTRAL5),
        _ => None,
    })
}

/// The settings and tensors of the GGUF file that is `section`, `what` it is to the model, if one is there that yas can
/// read; the section is then among those `read`.
fn within(
    sections: &Sections,
    section: &str,
    what: &str,
    read: &mut Vec<String>,
) -> Option<Header> {
    let lies = sections.find(section)?;
    let mut header = gguf::parse_with(&OWN, sections.bytes(lies.clone()))
        .inspect_err(|err| tracing::warn!("cannot read the file's {what}: {err}"))
        .ok()?;
    read.push(section.to_owned());
    for tensor in &mut header.tensors {
        tensor.bytes = lies.start + tensor.bytes.start..lies.start + tensor.bytes.end;
    }
    Some(header)
}

/// Says in the log which sections besides those in `read` the file has.
fn tell_unread(sections: &Sections, read: &[String]) {
    let names = sections.named.iter().map(|(name, _)| *name);
    let unread: Vec<&str> = names
        .filter(|name| !name.starts_with("tokenizer/") && !read.iter().any(|known| known == name))
        .collect();
    if !unread.is_empty() {
        // A load opens the file once for its settings and once for its tensors.
        static TOLD: Once = Once::new();
        // TODO: read those of Mistral 5's drafts and of the cache's scales.
        TOLD.call_once(|| tracing::warn!("sections yas does not read: {}", unread.join(", ")));
    }
}

/// The sections of a model's files by name, in the order of the table of the first; the bytes of each file are counted
/// on from those before.
struct Sections<'a> {
    files: Vec<&'a [u8]>,
    named: Vec<(&'a str, Range<usize>)>,
}

/// Checks that `file`, of a whole header at least, is as long as that says.
fn whole_file(file: &[u8]) -> Result<(), AetherProblem> {
    let (has, of) = (file.len() as u64, u64_at(file, 16));
    if has < of {
        return Err(AetherProblem::Short { has, of });
    }
    Ok(())
}

impl<'a> Sections<'a> {
    /// The sections that the table of the first of `files` lists, each inside the file that it names.
    fn of(files: &[&'a [u8]]) -> Result<Self, AetherProblem> {
        let file = files[0];
        let cut = || AetherProblem::Truncated("its table of sections".to_owned());
        let header = file.get(..HEADER).ok_or_else(cut)?;
        let version = u32_at(header, 8);
        let parted = header.starts_with(BASALT) && version == PARTED;
        if version != VERSION && !parted {
            return Err(AetherProblem::Version(version));
        }
        whole_file(file)?;
        let count = u32_at(header, 12) as usize;
        let table = file[HEADER..].get(..count.saturating_mul(ENTRY));
        let table = table.ok_or_else(cut)?;
        let records = file[HEADER + table.len()..].get(..(files.len() - 1) * RECORD);
        let (records, _) = records.ok_or_else(cut)?.as_chunks::<RECORD>();
        for (no, (later, record)) in (2..).zip(files[1..].iter().zip(records)) {
            its_later(header, later, record).map_err(|why| {
                let name = format!("file {no}");
                AetherProblem::Part { name, why }
            })?;
        }
        let mut places = Vec::with_capacity(files.len());
        for file in files {
            let start = places.last().map_or(0, |before: &Range<usize>| before.end);
            places.push(start..start + file.len());
        }
        let (entries, _) = table.as_chunks::<ENTRY>();
        let mut named = Vec::with_capacity(entries.len());
        for entry in entries {
            let name = entry[..NAME].split(|byte| *byte == 0).next();
            let name = name
                .and_then(|name| str::from_utf8(name).ok())
                .ok_or_else(cut)?;
            let [start, len] = [NAME, NAME + 8].map(|at| usize::try_from(u64_at(entry, at)).ok());
            let holder = if parted { entry[HOLDER] } else { 0 };
            let within = places.get(usize::from(holder));
            let range = start.zip(len).zip(within);
            let range = range.and_then(|((start, len), within)| part(within, start, len));
            let range =
                range.ok_or_else(|| AetherProblem::Truncated(format!("section `{name}`")))?;
            named.push((name, range));
        }
        Ok(Self {
            files: files.to_vec(),
            named,
        })
    }

    /// The bytes of `range`, which lies in one of the files.
    fn bytes(&self, range: Range<usize>) -> &'a [u8] {
        let mut before = 0;
        for file in &self.files {
            if range.end <= before + file.len() {
                return &file[range.start - before..range.end - before];
            }
            before += file.len();
        }
        &[]
    }

    /// The bytes of section `name`, if there is one.
    fn find(&self, name: &str) -> Option<Range<usize>> {
        let mut named = self.named.iter();
        named
            .find(|(known, _)| *known == name)
            .map(|(_, range)| range.clone())
    }

    /// The bytes of section `name`.
    fn range(&self, name: &'static str) -> Result<Range<usize>, AetherProblem> {
        self.find(name).ok_or(AetherProblem::Missing(name))
    }

    /// The text of section `name`.
    fn text(&self, name: &'static str) -> Result<&'a str, AetherProblem> {
        str::from_utf8(self.bytes(self.range(name)?)).map_err(|_| AetherProblem::Text(name))
    }
}

/// Checks that `later` is the file that `record` tells of in the first one, which starts with `header`; else says why
/// not.
fn its_later(header: &[u8], later: &[u8], record: &[u8; RECORD]) -> Result<(), String> {
    let (len, model) = record.split_at(size_of::<u64>());
    let own = later.get(..HEADER).filter(|own| own.starts_with(BASALT));
    let own = own.ok_or("it is none of Basalt's")?;
    if own[MODEL] != *model || own[MODEL] != header[MODEL] {
        return Err("it is of another model".to_owned());
    }
    whole_file(later).map_err(|err| err.to_string())?;
    if later.len() as u64 != u64_at(len, 0) {
        return Err("it is not as long as the first file says".to_owned());
    }
    Ok(())
}

/// The `len` bytes from `start` on of those `within`.
fn part(within: &Range<usize>, start: usize, len: usize) -> Option<Range<usize>> {
    let start = within.start.checked_add(start)?;
    let end = start.checked_add(len)?;
    (end <= within.end).then_some(start..end)
}

/// The number in the 4 bytes of `bytes` at `at`.
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|n| bytes[at + n]))
}

/// The number in the 8 bytes of `bytes` at `at`.
fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|n| bytes[at + n]))
}

/// The setting that `json` states, if settings can hold it.
fn value(json: Json) -> Option<Value> {
    Some(match json {
        Json::Bool(value) => Value::Bool(value),
        Json::String(value) => Value::String(value),
        Json::Array(items) => Value::Array(items.into_iter().map(value).collect::<Option<_>>()?),
        Json::Number(number) => match (number.as_u64(), number.as_i64()) {
            (Some(value), _) => Value::U64(value),
            (None, Some(value)) => Value::I64(value),
            (None, None) => Value::F64(number.as_f64()?),
        },
        Json::Null | Json::Object(_) => return None,
    })
}

/// The bytes that a tensor of `kind` and dimensions `dims`, innermost first, takes, if it is of whole blocks
/// and has any.
fn size(kind: NumberFormat, dims: &[u64]) -> Option<usize> {
    let layout = kind.layout();
    let mut each = dims.iter();
    let elements = each.try_fold(1_u64, |product, dim| product.checked_mul(*dim))?;
    // A tile of STQ or EXL3 is of several rows, a block of every other format of one.
    let run = match kind.code() {
        Some(_) => elements,
        None => *dims.first()?,
    };
    let whole = run.is_multiple_of(layout.block as u64);
    let blocks = usize::try_from(elements / layout.block as u64).ok()?;
    let bytes = blocks.checked_mul(layout.bytes)?;
    (whole && bytes > 0).then_some(bytes)
}

/// The tensor `name` of `kind` and dimensions `dims`, innermost first, from `start` on of the bytes `within`.
fn tensor(
    name: String,
    kind: NumberFormat,
    dims: &[u64],
    (within, start): (&Range<usize>, usize),
) -> Result<Parsed, AetherProblem> {
    let Some(len) = size(kind, dims) else {
        return Err(AetherProblem::Shape(name));
    };
    let Some(bytes) = part(within, start, len) else {
        return Err(AetherProblem::Truncated(format!("`{name}`")));
    };
    Ok(Parsed {
        name,
        kind,
        shape: Shape::from(dims.to_vec()),
        bytes,
        held: Held::Blocks(Order::Blocks),
    })
}

/// Whether the file holds the blocks of `tensor` one after another.
fn in_blocks(tensor: &Parsed) -> bool {
    matches!(tensor.held, Held::Blocks(Order::Blocks))
}

/// The matrix `name`, each row of which is that of every one of `parts` in turn, which are alike.
fn side_by_side(name: String, parts: Vec<Parsed>) -> Result<Parsed, AetherProblem> {
    let count = parts.len() as u64;
    let mut parts = parts.into_iter();
    let Some(first) = parts.next().filter(in_blocks) else {
        return Err(AetherProblem::Shape(name));
    };
    let mut others = Vec::new();
    for part in parts {
        if !in_blocks(&part) || (part.kind, &part.shape) != (first.kind, &first.shape) {
            return Err(AetherProblem::Shape(part.name));
        }
        others.push(part.bytes);
    }
    let mut dims = first.shape.dims().to_vec();
    dims[0] *= count;
    Ok(Parsed {
        name,
        kind: first.kind,
        shape: Shape::from(dims),
        bytes: first.bytes,
        held: Held::Beside { others },
    })
}

impl Levels {
    /// The tensor `name` in `section`, its scales in the format `scale`, as blocks that repeat the scale of their row.
    fn parsed(
        &self,
        name: String,
        (section, scale): (&str, &str),
        sections: &Sections,
    ) -> Result<Parsed, AetherProblem> {
        let kind = NumberFormat::Q8_F32;
        if scale != "fp32" {
            let format = format!("8-bit rows under scales in {scale}");
            return Err(AetherProblem::Format { name, format });
        }
        let Some(within) = sections.find(section) else {
            return Err(AetherProblem::Elsewhere(name));
        };
        let dims = [self.cols, self.rows];
        if size(kind, &dims).is_none() {
            return Err(AetherProblem::Shape(name));
        }
        let held = |start, dims: &[u64], kind| part(&within, start, size(kind, dims)?);
        let levels = held(self.offset, &dims, NumberFormat::I8);
        let scales = held(self.scales_offset, &[self.rows], NumberFormat::F32);
        let Some((bytes, scales)) = levels.zip(scales) else {
            return Err(AetherProblem::Truncated(format!("`{name}`")));
        };
        let [own, padded] = [size_of::<f32>(); 2];
        Ok(Parsed {
            name,
            kind,
            shape: Shape::from(dims.to_vec()),
            bytes,
            held: Held::Levels {
                scales,
                row: RowScales { own, padded },
            },
        })
    }
}

impl Connection {
    /// The tensor `name` in `section`, its scales in the format `scale`: read in BF16, which rounds each value once.
    // TODO: multiply the rows in FP8 as they lie where `--with-scissors=fp8` allows it, as Basalt does on Ada's cards and
    // later; that is lossy, as it rounds the tokens to FP8 too.
    fn parsed(
        &self,
        name: String,
        (section, scale): (&str, &str),
        sections: &Sections,
    ) -> Result<Parsed, AetherProblem> {
        if scale != "bf16" {
            let format = format!("FP8 rows under scales in {scale}");
            return Err(AetherProblem::Format { name, format });
        }
        let Some(within) = sections.find(section) else {
            return Err(AetherProblem::Elsewhere(name));
        };
        let dims = [self.cols, self.rows];
        let held = |start, dims: &[u64], kind| part(&within, start, size(kind, dims)?);
        let codes = held(self.codes, &dims, NumberFormat::F8_E4M3);
        let scales = held(self.scales, &[self.rows], NumberFormat::BF16);
        let Some((bytes, scales)) = codes.zip(scales) else {
            return Err(AetherProblem::Truncated(format!("`{name}`")));
        };
        Ok(Parsed {
            name,
            kind: NumberFormat::BF16,
            shape: Shape::from(dims.to_vec()),
            bytes,
            held: Held::Fp8 { scales },
        })
    }
}

/// The scales, of its columns and then of its rows, of the matrix `name` of `cols` and `rows`, from `start` on of the
/// bytes `within`.
fn scales(
    name: &str,
    [cols, rows]: [u64; 2],
    within: (&Range<usize>, usize),
) -> Result<Parsed, AetherProblem> {
    tensor(
        scales_of(name),
        NumberFormat::F16,
        &[cols.saturating_add(rows)],
        within,
    )
}

impl Listed {
    /// The tensor under its `name`.
    fn parsed(&self, name: String, sections: &Sections) -> Result<Parsed, AetherProblem> {
        if self.format.as_deref() == Some(PLANES) {
            return self.in_planes(name, sections);
        }
        let own = OWN.iter().map(|(_, kind)| *kind);
        let table = (self.type_id.and_then(rate_of)).map(NumberFormat::PAIR1);
        let mut known = IDS.iter().map(|(_, kind)| *kind).chain(own).chain(table);
        let known = match self.format.as_deref() {
            _ if let Some(ring) = self.ring() => Some(NumberFormat::EXL3R(ring)),
            Some(RAW) => {
                let fits = |kind: &NumberFormat| size(*kind, &self.shape) == Some(self.bytes);
                [NumberFormat::F8_E4M3, NumberFormat::E8M0_E4M3]
                    .into_iter()
                    .find(fits)
            }
            Some(format) => known.find(|kind| kind.name() == format),
            None => self.type_id.and_then(format_of),
        };
        let Some(kind) = known else {
            let id = || self.type_id.map(|id| format!("type {id}"));
            let format = self.format.clone().or_else(id);
            let format = format.unwrap_or_else(|| "no format".to_owned());
            return Err(AetherProblem::Format { name, format });
        };
        let within = sections.find(&self.section);
        let within = within.ok_or_else(|| AetherProblem::Elsewhere(name.clone()))?;
        if size(kind, &self.shape) != Some(self.bytes) {
            return Err(AetherProblem::Shape(name));
        }
        tensor(name, kind, &self.shape, (&within, self.offset))
    }

    /// The matrix `name` in [`PLANES`].
    fn in_planes(&self, name: String, sections: &Sections) -> Result<Parsed, AetherProblem> {
        let within = sections.find(&self.section);
        let within = within.ok_or_else(|| AetherProblem::Elsewhere(name.clone()))?;
        let dim = |at: usize| {
            self.shape
                .get(at)
                .and_then(|&dim| usize::try_from(dim).ok())
        };
        let shape = (dim(1).zip(dim(0))).filter(|_| self.shape.len() == 2);
        let of = shape.zip(self.scale);
        let of = of.and_then(|((rows, cols), scale)| Planes::new([rows, cols], scale));
        let of = of.filter(|of| of.held() == Some(self.bytes));
        let Some(of) = of else {
            return Err(AetherProblem::Shape(name));
        };
        let Some(bytes) = part(&within, self.offset, self.bytes) else {
            return Err(AetherProblem::Truncated(format!("`{name}`")));
        };
        Ok(Parsed {
            name,
            kind: NumberFormat::NVFP4,
            shape: Shape::from(self.shape.clone()),
            bytes,
            held: Held::Planes(of),
        })
    }

    /// The rows of a table in EXL3.
    fn ring(&self) -> Option<Ring> {
        let bits = match self.format.as_deref() {
            Some(format) => format.strip_prefix(TABLE_EXL3)?.parse().ok()?,
            None => u8::try_from(self.type_id?.checked_sub(EXL3R)?).ok()?,
        };
        Ring::new(bits, *self.shape.first()?)
    }

    /// The bits of two weights of a matrix in EXL3.
    fn in_exl3(&self) -> Option<Bits> {
        let bits = self.format.as_deref()?.strip_prefix(DENSE_EXL3)?;
        bits.parse().ok().and_then(Bits::new)
    }

    /// The matrix `name` in EXL3 at `bits` for two weights, and its scales.
    fn with_scales(
        &self,
        name: String,
        bits: Bits,
        sections: &Sections,
    ) -> Result<[Parsed; 2], AetherProblem> {
        let within = sections.find(&self.section);
        let within = within.ok_or_else(|| AetherProblem::Elsewhere(name.clone()))?;
        let &[cols, rows] = &self.shape[..] else {
            return Err(AetherProblem::Shape(name));
        };
        let tiles = tensor(
            name,
            NumberFormat::EXL3(bits),
            &self.shape,
            (&within, self.offset),
        )?;
        let scales = scales(
            &tiles.name,
            [cols, rows],
            (&within, self.offset + tiles.bytes.len()),
        )?;
        if tiles.bytes.len() + scales.bytes.len() != self.bytes {
            return Err(AetherProblem::Shape(tiles.name));
        }
        Ok([tiles, scales])
    }

    /// The parts of the tensor `name` in [`PACKED`], one below another: under its name where there is one alone, else
    /// each with its number behind it.
    fn parts(&self, name: &str, sections: &Sections) -> Result<Vec<Parsed>, AetherProblem> {
        let shape = || AetherProblem::Shape(name.to_owned());
        let within = sections.find(&self.section);
        let within = within.ok_or_else(|| AetherProblem::Elsewhere(name.to_owned()))?;
        let mut parts = Vec::with_capacity(self.packed.len());
        let (mut rows, mut size) = (0, 0);
        for (number, packed) in self.packed.iter().enumerate() {
            let of = packed.table().ok_or_else(|| AetherProblem::Format {
                name: name.to_owned(),
                format: format!("{PACKED} of {} bits", packed.bits),
            })?;
            let [own, cols] = of.shape().map(|dim| dim as u64);
            if self.shape.first() != Some(&cols) {
                return Err(shape());
            }
            let start = self.offset.checked_add(size);
            let bytes = start.and_then(|start| part(&within, start, of.size()));
            let bytes = bytes.ok_or_else(|| AetherProblem::Truncated(format!("`{name}`")))?;
            (rows, size) = (rows + own, size + of.size());
            parts.push(Parsed {
                name: match self.packed.len() {
                    1 => name.to_owned(),
                    _ => format!("{name}.{number}"),
                },
                kind: of.kind(),
                shape: Shape::from(vec![cols, own]),
                bytes,
                held: Held::Interleaved(of),
            });
        }
        let whole = self.shape.get(1..) == Some(&[rows][..]) && size == self.bytes;
        whole.then_some(parts).ok_or_else(shape)
    }
}

impl Packed {
    /// How its rows lie in their bytes, if it is of a kind that yas multiplies.
    fn table(&self) -> Option<Interleaved> {
        let digit = |digit: u8| char::from(digit).to_digit(16);
        let levels = self.levels.as_bytes().chunks(2).map(|level| match level {
            &[high, low] => u8::try_from(16 * digit(high)? + digit(low)?).ok(),
            _ => None,
        });
        let levels: Vec<u8> = levels.collect::<Option<_>>()?;
        let table = Interleaved::new(levels, [self.middle, self.unit], [self.rows, self.runs])?;
        let bits = if table.kind() == NumberFormat::T4_K {
            4
        } else {
            5
        };
        (bits == self.bits).then_some(table)
    }
}

/// Puts `tensor` among `tensors`, instead of the one of its name if the first `listed` have one: a file that holds a
/// tensor in two forms runs in the one apart from its list, as in the engine it is made for.
fn stand(tensors: &mut Vec<Parsed>, listed: usize, tensor: Parsed) {
    let mut own = tensors[..listed].iter_mut();
    match own.find(|own| own.name == tensor.name) {
        Some(own) => *own = tensor,
        None => tensors.push(tensor),
    }
}

/// Adds to `tensors` the floats that lie apart from them, and of the matrices `dense` those that the index of the floats
/// says lie elsewhere.
fn floats(
    sections: &Sections,
    dense: Option<&Dense>,
    tensors: &mut Vec<Parsed>,
) -> Result<(), AetherProblem> {
    let within = sections.range("dense")?;
    let mut lines = sections.text("dense.index")?.lines();
    let first = lines.next().unwrap_or_default();
    if first != INDEX {
        return Err(AetherProblem::Index(first.to_owned()));
    }
    let listed = tensors.len();
    for line in lines.filter(|line| !line.starts_with('#')) {
        let unread = || AetherProblem::Index(line.to_owned());
        let (name, rest) = line.split_once(' ').ok_or_else(unread)?;
        // Its file, its kind, where it starts, its bytes, both again once loaded, and its dimensions.
        let numbers = numbers::<usize>(rest.split(' ').take(8)).ok_or_else(unread)?;
        let [0, kind, start, bytes, _, _, cols, rows] = numbers[..] else {
            return Err(unread());
        };
        let name = name.to_owned();
        let kind = match kind {
            0 => {
                let found = dense.and_then(|dense| Some((dense, dense.tensors.get(&name)?)));
                if let Some((dense, levels)) = found {
                    let levels = levels.parsed(name, (&dense.section, &dense.scale), sections)?;
                    stand(tensors, listed, levels);
                } else if tensors[..listed].iter().all(|tensor| tensor.name != name) {
                    return Err(AetherProblem::Elsewhere(name));
                }
                continue;
            }
            // The second is what Basalt rounds to F16 while loading.
            2 | 3 => NumberFormat::F32,
            4 => NumberFormat::BF16,
            5 => NumberFormat::F16,
            other => {
                let format = format!("kind {other}");
                return Err(AetherProblem::Format { name, format });
            }
        };
        let dims = [cols, rows.max(1)].map(|dim| dim as u64);
        if size(kind, &dims) != Some(bytes) {
            return Err(AetherProblem::Shape(name));
        }
        let tensor = tensor(name, kind, &dims, (&within, start))?;
        stand(tensors, listed, tensor);
    }
    Ok(())
}

/// The model's hyper-connections in 8 bits, whose section holds each one's rows of levels and then their f16 scales,
/// one for each 32 levels and a row's padded to a multiple of 8, if it has a table that yas reads.
fn copies(sections: &Sections) -> Result<Option<Vec<Parsed>>, AetherProblem> {
    let Some(within) = sections.find(COPIES) else {
        return Ok(None);
    };
    let section = sections.bytes(within.clone());
    let cut = || AetherProblem::Truncated(format!("the table of `{COPIES}`"));
    let header = section.get(..COPIES_HEADER).ok_or_else(cut)?;
    let known = COPIES_MAGIC.iter().any(|magic| header.starts_with(magic));
    if !known || u32_at(header, 8) != COPIES_VERSION {
        return Ok(None);
    }
    let count = u32_at(header, 12) as usize;
    let table = section[COPIES_HEADER..].get(..count.saturating_mul(COPY));
    let (entries, _) = table.ok_or_else(cut)?.as_chunks::<COPY>();
    let mut copies = Vec::with_capacity(count);
    for entry in entries {
        let name = entry[..COPY_NAME].split(|byte| *byte == 0).next();
        let name = name.and_then(|name| str::from_utf8(name).ok());
        let name = name.ok_or_else(cut)?.to_owned();
        // The drafter's stand under names of its own.
        if name.starts_with("mtp.") {
            continue;
        }
        let [rows, cols, scales] = [0, 4, 8].map(|at| u64::from(u32_at(entry, COPY_NAME + at)));
        let (kind, dims) = (NumberFormat::Q8_0, [cols, rows]);
        let own = cols / kind.layout().block as u64;
        if size(kind, &dims).is_none() || scales != own.next_multiple_of(8) {
            return Err(AetherProblem::Shape(name));
        }
        let of_row = |scales| size(NumberFormat::F16, &[scales]);
        let Some((own, padded)) = of_row(own).zip(of_row(scales)) else {
            return Err(AetherProblem::Shape(name));
        };
        let start = usize::try_from(u64_at(entry, COPY_NAME + 16)).ok();
        let levels = start.and_then(|start| part(&within, start, size(NumberFormat::I8, &dims)?));
        let of_scales = levels.as_ref().and_then(|levels| {
            let len = size(NumberFormat::F16, &[scales, rows])?;
            part(&within, levels.end - within.start, len)
        });
        let Some((bytes, of_scales)) = levels.zip(of_scales) else {
            return Err(AetherProblem::Truncated(format!("the copy of `{name}`")));
        };
        copies.push(Parsed {
            name,
            kind,
            shape: Shape::from(dims.to_vec()),
            bytes,
            held: Held::Levels {
                scales: of_scales,
                row: RowScales { own, padded },
            },
        });
    }
    Ok(Some(copies))
}

/// Has each of the `copies` in 8 bits stand for its tensor among `tensors`, to multiply with tokens in floats.
fn unrounded(copies: &[Parsed], tensors: &mut [Parsed]) {
    for copy in copies {
        let its = (tensors.iter_mut()).find(|own| own.name == copy.name && own.shape == copy.shape);
        let whole = size(NumberFormat::HC8, copy.shape.dims()).is_some();
        if let (Some(own), Held::Levels { scales, row }, true) = (its, &copy.held, whole) {
            own.kind = NumberFormat::HC8;
            own.bytes = copy.bytes.clone();
            own.held = Held::Levels {
                scales: scales.clone(),
                row: *row,
            };
        }
    }
}

/// The numbers that `words` spell, if all do.
fn numbers<'a, T: FromStr>(words: impl Iterator<Item = &'a str>) -> Option<Vec<T>> {
    words.map(|word| word.parse().ok()).collect()
}

/// The formats of an expert's gate, up and down matrices, and its bytes.
type Formats = ([NumberFormat; 3], usize);

/// The experts of a layer as the layout lists them.
struct Layer {
    number: usize,
    /// Where the first one starts; the others follow it.
    start: usize,
    /// What every expert is that the layout does not list by itself.
    all: Formats,
    /// The experts that it lists, in their order.
    own: Vec<Formats>,
}

/// Adds to `tensors` the matrices of every expert, named by its layer and number, those in STQ with the
/// scales of their columns and then rows.
fn experts(
    sections: &Sections,
    settings: &Map<String, Json>,
    tensors: &mut Vec<Parsed>,
) -> Result<(), AetherProblem> {
    let architecture = settings.get("general.architecture").and_then(Json::as_str);
    let length = |key: &str| {
        let key = format!("{}.{key}", architecture.unwrap_or_default());
        let length = settings.get(&key).and_then(Json::as_u64);
        length.ok_or(AetherProblem::Setting(key))
    };
    let text = sections.text("experts.layout")?;
    let count = || {
        usize::try_from(length("expert_count")?)
            .map_err(|_| AetherProblem::Shape("the experts".into()))
    };
    let (layers, count) = layout(text, count)?;
    let hidden = length("expert_feed_forward_length")?;
    if let Ok(latent) = length("expert_latent_length") {
        return ungated(sections, (&layers, count), [latent, hidden], tensors);
    }
    let within = sections.range("experts")?;
    let width = length("embedding_length")?;
    let parts = [
        ("gate", [width, hidden]),
        ("up", [width, hidden]),
        ("down", [hidden, width]),
    ];
    let mut headed = None;
    for layer in &layers {
        let mut at = layer.start;
        for number in 0..count {
            let (kinds, bytes) = layer.own.get(number).unwrap_or(&layer.all);
            let start = at;
            let name =
                |part: &str, end: &str| format!("blk.{}.ffn_{part}.{number}.{end}", layer.number);
            if kinds.contains(&NumberFormat::NVFP4) {
                let expert = format!("expert {number} of layer {}", layer.number);
                if let Some(kind) = kinds.iter().find(|kind| **kind != NumberFormat::NVFP4) {
                    let format = format!("NVFP4 beside {}", kind.name());
                    return Err(AetherProblem::Format {
                        name: expert,
                        format,
                    });
                }
                let held = part(&within, at, *bytes);
                let held = held.ok_or_else(|| AetherProblem::Truncated(format!("`{expert}`")))?;
                let matrices = whole(Form::Nvfp4, &held, [hidden, width], |part| {
                    name(part, "weight")
                });
                tensors.extend(matrices.ok_or(AetherProblem::Shape(expert))?);
                at += bytes;
                continue;
            }
            let named = parts.map(|(part, dims)| (name(part, "weight"), dims));
            at = matrices(
                sections,
                named.into_iter().zip(*kinds),
                (&within, at, *bytes),
                &mut headed,
                tensors,
            )?;
            if at - start != *bytes {
                let expert = format!("expert {number} of layer {}", layer.number);
                return Err(AetherProblem::Shape(expert));
            }
        }
    }
    Ok(())
}

/// Adds to `tensors` the `matrices` of an expert, each a name and dimensions in a format, which lie one after another
/// in the `bytes` from `at` on of those `within`, and after all of them the scales of those that have some; and where
/// they end. `headed` keeps whether the file's first expert with room for a header has one, as looking reads the disk.
// TODO: read a model that is cut in two for two machines, whose experts have empty scales between up's and down's.
fn matrices(
    sections: &Sections,
    matrices: impl Iterator<Item = ((String, [u64; 2]), NumberFormat)>,
    (within, mut at, bytes): (&Range<usize>, usize, usize),
    headed: &mut Option<bool>,
    tensors: &mut Vec<Parsed>,
) -> Result<usize, AetherProblem> {
    let end = at.checked_add(bytes);
    let mut scaled = Vec::new();
    for ((name, dims), kind) in matrices {
        if kind.code().is_some() {
            scaled.push((name.clone(), dims));
        }
        let matrix = tensor(name, kind, &dims, (within, at))?;
        at += matrix.bytes.len();
        tensors.push(matrix);
    }
    let sides = (scaled.iter()).map(|(_, [cols, rows])| cols.saturating_add(*rows));
    let scales_bytes = size(NumberFormat::F16, &[sides.fold(0, u64::saturating_add)]);
    let room = end.and_then(|end| end.checked_sub(at)?.checked_sub(scales_bytes?));
    if room == Some(EXPERT_HEADER_BYTES) {
        let mark = at + scaled.len() * size_of::<u32>();
        let marked = || {
            let mark = part(within, mark, EXPERT_HEADER.len());
            mark.is_some_and(|mark| sections.bytes(mark) == EXPERT_HEADER)
        };
        if *headed.get_or_insert_with(marked) {
            at += EXPERT_HEADER_BYTES;
        }
    }
    for (name, dims) in scaled {
        let its = scales(&name, dims, (within, at))?;
        at += its.bytes.len();
        tensors.push(its);
    }
    Ok(at)
}

/// The matrices of an expert in `form` of `hidden` activations for tokens of `width` values, whose bytes are `held`, by
/// the names that `named` gives gate, up and down; `None` where the bytes are not as many as theirs.
fn whole(
    form: Form,
    held: &Range<usize>,
    [hidden, width]: [u64; 2],
    named: impl Fn(&str) -> String,
) -> Option<[Parsed; 3]> {
    let shape = [hidden, width].map(|dim| usize::try_from(dim).unwrap_or(usize::MAX));
    let parts = Part::of_expert(form, shape).filter(|[part, ..]| part.whole() == held.len())?;
    let mut order = ["gate", "up", "down"].iter();
    Some(parts.map(|part| {
        let [rows, cols] = part.shape().map(|dim| dim as u64);
        Parsed {
            name: order.next().map_or_default(|name| named(name)),
            kind: part.kind(),
            shape: Shape::from(vec![cols, rows]),
            bytes: held.clone(),
            held: Held::Blocks(Order::Basalt(part)),
        }
    }))
}

/// Adds to `tensors` the matrices of every expert of `layers`, `count` in each, that have no gate and take tokens of
/// `latent` values to `hidden` activations, named by the layer's number among those of experts and by their own.
fn ungated(
    sections: &Sections,
    (layers, count): (&[Layer], usize),
    [latent, hidden]: [u64; 2],
    tensors: &mut Vec<Parsed>,
) -> Result<(), AetherProblem> {
    let within = sections.range("experts")?;
    let lengths = lengths(sections, layers.len().checked_mul(count))?;
    let dims = [[latent, hidden], [hidden, latent]];
    let mut headed = None;
    for layer in layers {
        let mut at = layer.start;
        for number in 0..count {
            let expert = format!("experts.{}.{number}", layer.number);
            let ([_, up, down], bytes) = *layer.own.get(number).unwrap_or(&layer.all);
            if [up, down].contains(&NumberFormat::NVFP4) {
                let format = "NVFP4 without a gate".to_owned();
                return Err(AetherProblem::Format {
                    name: expert,
                    format,
                });
            }
            let Some(lengths) = &lengths else {
                let start = at;
                let named = [("up", dims[0]), ("down", dims[1])]
                    .map(|(side, dims)| (format!("{expert}.{side}"), dims));
                at = matrices(
                    sections,
                    named.into_iter().zip([up, down]),
                    (&within, at, bytes),
                    &mut headed,
                    tensors,
                )?;
                if at - start != bytes {
                    return Err(AetherProblem::Shape(expert));
                }
                continue;
            };
            let blocks = [size(up, &dims[0]), size(down, &dims[1])];
            if blocks.into_iter().sum::<Option<usize>>() != Some(bytes) {
                return Err(AetherProblem::Shape(expert));
            }
            if let Some(kind) = [up, down].iter().find(|kind| **kind != NumberFormat::MXFP4) {
                return Err(AetherProblem::Format {
                    name: expert,
                    format: format!("packed {}", kind.name()),
                });
            }
            let first = layer.number.checked_mul(count);
            let own = first.and_then(|first| lengths.get(first..)?.get(number));
            let own =
                own.ok_or_else(|| AetherProblem::Layout(format!("layer {}", layer.number)))?;
            let held = part(&within, at, *own);
            let held = held.ok_or_else(|| AetherProblem::Truncated(format!("`{expert}`")))?;
            tensors.extend(packed(&expert, &held, dims)?);
            at += own;
        }
    }
    Ok(())
}

/// The bytes of each packed expert, layer after layer, of which there are to be `count`; `None` where the file's experts
/// are not packed.
fn lengths(sections: &Sections, count: Option<usize>) -> Result<Option<Vec<usize>>, AetherProblem> {
    let Some(range) = sections.find(LENGTHS) else {
        return Ok(None);
    };
    let (lengths, rest) = sections.bytes(range).as_chunks::<4>();
    if Some(lengths.len()) != count || !rest.is_empty() {
        return Err(AetherProblem::Truncated(format!("section `{LENGTHS}`")));
    }
    let lengths = lengths.iter().map(|own| u32::from_le_bytes(*own) as usize);
    Ok(Some(lengths.collect()))
}

/// The matrices of `dims`, up and down, that `expert` unpacks to, both from the bytes `held`.
fn packed(
    expert: &str,
    held: &Range<usize>,
    dims: [[u64; 2]; 2],
) -> Result<[Parsed; 2], AetherProblem> {
    let shape = || AetherProblem::Shape(expert.to_owned());
    let whole = dims[1].map(|dim| usize::try_from(dim).unwrap_or(usize::MAX));
    let matrix = |name: &str, side, dims: [u64; 2]| {
        let of = PackedExpert::new(side, whole).filter(|of| of.may_take(held.len()))?;
        Some(Parsed {
            name: format!("{expert}.{name}"),
            kind: NumberFormat::MXFP4,
            shape: Shape::from(dims.to_vec()),
            bytes: held.clone(),
            held: Held::Blocks(Order::Packed(of)),
        })
    };
    let [up, down] = dims;
    let up = matrix("up", Side::Up, up).ok_or_else(shape)?;
    let down = matrix("down", Side::Down, down).ok_or_else(shape)?;
    Ok([up, down])
}

/// The layers of experts that `text` lists, and how many experts each has, which `count` gives where it does not say.
fn layout(
    text: &str,
    count: impl Fn() -> Result<usize, AetherProblem>,
) -> Result<(Vec<Layer>, usize), AetherProblem> {
    let mut said = None;
    for line in text.lines().filter(|line| line.starts_with('#')) {
        said = told(line)?.or(said);
    }
    let count = said.map_or_else(count, Ok)?;
    let mut layers: Vec<Layer> = Vec::new();
    let lines = text
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty());
    for line in lines {
        let unread = || AetherProblem::Layout(line.to_owned());
        // An up matrix without a format of its own.
        let line = line.strip_suffix(" -1").unwrap_or(line);
        let own = line.strip_prefix("e ");
        let numbers = numbers::<usize>(own.unwrap_or(line).split(' ')).ok_or_else(unread)?;
        match (own, &numbers[..]) {
            (Some(_), &[layer, number, gate, down, up, bytes]) => {
                // Mostly the last, where each layer's experts follow it.
                let of = layers.iter_mut().rfind(|of| of.number == layer);
                let of = of.filter(|of| of.own.len() == number);
                let formats = (formats(layer, [gate, up, down])?, bytes);
                of.ok_or_else(unread)?.own.push(formats);
            }
            (None, &[number, gate, down, start, bytes, ref up @ ..]) if up.len() <= 1 => {
                let up = up.first().copied().unwrap_or(gate);
                layers.push(Layer {
                    number,
                    start,
                    all: (formats(number, [gate, up, down])?, bytes),
                    own: Vec::new(),
                });
            }
            _ => return Err(unread()),
        }
    }
    let listed = |layer: &Layer| layer.own.is_empty() || layer.own.len() == count;
    match layers.iter().find(|layer| !listed(layer)) {
        Some(layer) => Err(AetherProblem::Truncated(format!(
            "the list of layer {}",
            layer.number
        ))),
        None => Ok((layers, count)),
    }
}

/// How many experts a layer has by the comment `line` of a layout, if it says so; one that tells a version is to tell
/// one that yas reads.
fn told(line: &str) -> Result<Option<usize>, AetherProblem> {
    if let Some(told) = line.strip_prefix("# experts v") {
        let (version, _) = told.split_once(':').unwrap_or((told, ""));
        if version
            .parse()
            .map_or(true, |version: u32| version > LAYOUT)
        {
            return Err(AetherProblem::Layout(format!("# experts v{version}")));
        }
    }
    let Some((_, count)) = line.split_once("(n_expert ") else {
        return Ok(None);
    };
    let count = count
        .split([',', ')'])
        .next()
        .and_then(|count| count.parse().ok());
    let count = count.ok_or_else(|| AetherProblem::Layout(line.to_owned()))?;
    Ok(Some(count))
}

/// The formats that a layout gives the `ids` of for an expert of layer `layer`.
fn formats(layer: usize, ids: [usize; 3]) -> Result<[NumberFormat; 3], AetherProblem> {
    let mut kinds = [NumberFormat::F32; 3];
    for (kind, id) in kinds.iter_mut().zip(ids) {
        *kind = format_of(id).ok_or_else(|| {
            let name = format!("an expert of layer {layer}");
            let format = format!("type {id}");
            AetherProblem::Format { name, format }
        })?;
    }
    Ok(kinds)
}

/// The format that a layout calls `id`.
fn format_of(id: usize) -> Option<NumberFormat> {
    if id == NVFP4 {
        return Some(NumberFormat::NVFP4);
    }
    if id <= LAST_SHARED {
        let mut shared = IDS.iter();
        return shared
            .find(|(known, _)| *known as usize == id)
            .map(|(_, kind)| *kind);
    }
    if let Some((_, kind)) = OWN.iter().find(|(known, _)| *known as usize == id) {
        return Some(*kind);
    }
    let bits = id
        .checked_sub(EXL3)
        .and_then(|bits| u8::try_from(bits).ok());
    if let Some(bits) = bits.and_then(Bits::new) {
        return Some(NumberFormat::EXL3(bits));
    }
    rate_of(id).map(NumberFormat::STQ)
}

/// The rate of STQ whose id is `id`.
fn rate_of(id: usize) -> Option<Rate> {
    let step = u8::try_from(id.checked_sub(STQ)?).ok()?;
    let words = step.checked_mul(2)?.checked_add(24)?;
    Rate::new(words)
}

#[cfg(test)]
pub(super) mod fixture;
#[cfg(test)]
mod tests;
