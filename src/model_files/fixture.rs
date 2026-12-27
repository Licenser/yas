//! Makes GGUF files for the tests, and the tensors of small models.

use super::listing::{From, Placed};
use super::{ModelFiles, NumberFormat, Order, Shape, Value};
use crate::quant::fixture::drawn_to_size;
use crate::quant::packed::{Packed, Side};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::io::Write;
use std::ops::Range;
use std::os::fd::IntoRawFd;
use std::path::Path;

/// A tensor to write into a test file.
#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub kind: NumberFormat,
    pub dims: Vec<u64>,
    pub data: Vec<u8>,
    /// Offset to record in place of the aligned one the writer would choose.
    pub offset: Option<u64>,
}

/// Tensor `name` of `kind` and `dims`, innermost first, over `data`.
pub fn spec(name: &str, kind: NumberFormat, dims: &[u64], data: Vec<u8>) -> Spec {
    Spec {
        name: name.into(),
        kind,
        dims: dims.to_vec(),
        data,
        offset: None,
    }
}

/// The GGUF value type id of `value`.
fn tag(value: &Value) -> u32 {
    match value {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put_u64(out: &mut Vec<u8>, n: usize) {
    out.extend(u64::try_from(n).unwrap().to_le_bytes());
}

fn put_string(out: &mut Vec<u8>, text: &str) {
    put_u64(out, text.len());
    out.extend(text.as_bytes());
}

fn put_value(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::U8(v) => out.push(*v),
        Value::I8(v) => out.extend(v.to_le_bytes()),
        Value::U16(v) => out.extend(v.to_le_bytes()),
        Value::I16(v) => out.extend(v.to_le_bytes()),
        Value::U32(v) => out.extend(v.to_le_bytes()),
        Value::I32(v) => out.extend(v.to_le_bytes()),
        Value::F32(v) => out.extend(v.to_le_bytes()),
        Value::Bool(v) => out.push(u8::from(*v)),
        Value::String(v) => put_string(out, v),
        Value::Array(items) => {
            out.extend(items.first().map_or(0, tag).to_le_bytes());
            put_u64(out, items.len());
            for item in items {
                put_value(out, item);
            }
        }
        Value::U64(v) => out.extend(v.to_le_bytes()),
        Value::I64(v) => out.extend(v.to_le_bytes()),
        Value::F64(v) => out.extend(v.to_le_bytes()),
    }
}

/// A GGUF v3 file holding `metadata` and `tensors`, laid out as the format prescribes.
pub fn gguf(metadata: &[(String, Value)], tensors: &[Spec]) -> Vec<u8> {
    let alignment = metadata
        .iter()
        .find_map(|(key, value)| match (key.as_str(), value) {
            ("general.alignment", Value::U32(n)) => Some(usize::try_from(*n).unwrap()),
            _ => None,
        })
        .unwrap_or(32);
    let mut out = b"GGUF".to_vec();
    out.extend(3_u32.to_le_bytes());
    put_u64(&mut out, tensors.len());
    put_u64(&mut out, metadata.len());
    for (key, value) in metadata {
        put_string(&mut out, key);
        out.extend(tag(value).to_le_bytes());
        put_value(&mut out, value);
    }
    let mut next = 0;
    let mut offsets = vec![];
    for tensor in tensors {
        put_string(&mut out, &tensor.name);
        out.extend(u32::try_from(tensor.dims.len()).unwrap().to_le_bytes());
        for dim in &tensor.dims {
            out.extend(dim.to_le_bytes());
        }
        let (id, _) = (super::gguf::IDS.iter())
            .find(|(_, format)| *format == tensor.kind)
            .unwrap();
        out.extend(id.to_le_bytes());
        let offset = tensor.offset.map_or(next, |o| usize::try_from(o).unwrap());
        put_u64(&mut out, offset);
        offsets.push(offset);
        next = (offset + tensor.data.len()).next_multiple_of(alignment);
    }
    if !tensors.is_empty() {
        out.resize(out.len().next_multiple_of(alignment), 0);
        let start = out.len();
        for (tensor, offset) in tensors.iter().zip(offsets) {
            out.resize(start + offset, 0);
            out.extend(&tensor.data);
        }
    }
    out
}

/// Whether GGUF has an id for `kind`.
fn in_gguf(kind: NumberFormat) -> bool {
    super::gguf::IDS.iter().any(|(_, format)| *format == kind)
}

/// The model of `metadata` and `tensors`, read from a file that no directory lists, which holds the
/// tensors of formats that GGUF lacks as bytes.
pub fn model(metadata: &[(String, Value)], tensors: &[Spec]) -> ModelFiles {
    let mut file = tempfile::tempfile().unwrap();
    let written = tensors.iter().cloned().map(|tensor| {
        if in_gguf(tensor.kind) {
            return tensor;
        }
        let bytes = [tensor.data.len() as u64];
        spec(&tensor.name, NumberFormat::I8, &bytes, tensor.data)
    });
    let written: Vec<Spec> = written.collect();
    file.write_all(&gguf(metadata, &written)).unwrap();
    // The file stays open for the rest of the process, as a load opens it again by its path.
    let path = format!("/proc/self/fd/{}", file.into_raw_fd());
    let mut model = ModelFiles::open(Path::new(&path)).unwrap();
    for tensor in tensors.iter().filter(|tensor| !in_gguf(tensor.kind)) {
        let placed = model.tensors.0.get_mut(&tensor.name).unwrap();
        (placed.kind, placed.shape) = (tensor.kind, Shape::from(tensor.dims.clone()));
    }
    model
}

/// `tensor` with its bytes in [`Order::Planar`] where it is in `MXFP4`.
pub fn planes(mut tensor: Spec) -> Spec {
    if tensor.kind == NumberFormat::MXFP4 {
        let blocks = tensor.data.as_chunks::<17>().0;
        let code = |block: &[u8; 17], value: usize| block[1 + value % 16] >> (value / 16 * 4) & 0xF;
        let two = |block, at: usize| code(block, 2 * at) | code(block, 2 * at + 1) << 4;
        let codes = (blocks.iter()).flat_map(|block| (0..16).map(move |at| two(block, at)));
        tensor.data = codes.chain(blocks.iter().map(|block| block[0])).collect();
    }
    tensor
}

/// [`model`] of the tensors of `gguf` in a file that holds those in `MXFP4` in [`Order::Planar`].
pub fn in_planes(gguf: &ModelFiles) -> ModelFiles {
    let (settings, tensors) = parts(gguf);
    let tensors: Vec<Spec> = tensors.into_iter().map(planes).collect();
    let mut model = model(&settings, &tensors);
    for placed in model.tensors.0.values_mut() {
        if let (NumberFormat::MXFP4, From::File(span)) = (placed.kind, &placed.from) {
            placed.from = From::Planar(span.clone());
        }
    }
    model
}

/// Lists tensor `name` of `model`, whose bytes are a packed expert of `shape`, as the expert's matrices up and down, named
/// `matrices`.
pub fn list_packed(model: &mut ModelFiles, name: &str, shape: [usize; 2], matrices: [&str; 2]) {
    let expert = model.tensors.0.remove(name).unwrap();
    let From::File(span) = expert.from else {
        panic!("{name} lies in the file as it is");
    };
    for (side, name) in [Side::Up, Side::Down].into_iter().zip(matrices) {
        let packed = Packed::new(side, shape).unwrap();
        let [rows, cols] = packed.shape();
        let placed = Placed {
            kind: NumberFormat::MXFP4,
            shape: Shape::from(vec![cols as u64, rows as u64]),
            from: From::file(span.clone(), Order::Packed(packed)),
        };
        model.tensors.0.insert(name.to_owned(), placed);
    }
}

/// The settings and the tensors of `gguf`, to write into another file.
pub fn parts(gguf: &ModelFiles) -> (Vec<(String, Value)>, Vec<Spec>) {
    let settings = (gguf.metadata().0.iter())
        .map(|(key, stated)| (key.clone(), stated.value.clone()))
        .collect();
    let tensors = gguf
        .tensors()
        .map(|(name, tensor)| {
            spec(
                name,
                tensor.kind,
                tensor.shape.dims(),
                tensor.mapped().unwrap().to_vec(),
            )
        })
        .collect();
    (settings, tensors)
}

/// Draws the tensors of a model whose products keep the size of what they read.
pub struct Drawing {
    rng: StdRng,
    pub tensors: Vec<Spec>,
}

impl Drawing {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            tensors: Vec::new(),
        }
    }

    /// Adds tensor `name`, `count` matrices of `kind` of `rows` rows of `cols` values.
    pub fn stack(&mut self, name: &str, kind: NumberFormat, [cols, rows, count]: [usize; 3]) {
        let bytes = drawn_to_size(kind, rows * count, cols, &mut self.rng);
        let dims = [cols, rows, count].map(|n| n as u64);
        self.tensors.push(spec(name, kind, &dims, bytes));
    }

    /// Adds tensor `name`, a matrix of `kind` of `rows` rows of `cols` values.
    pub fn matrix(&mut self, name: &str, kind: NumberFormat, [cols, rows]: [usize; 2]) {
        let bytes = drawn_to_size(kind, rows, cols, &mut self.rng);
        let dims = [cols, rows].map(|n| n as u64);
        self.tensors.push(spec(name, kind, &dims, bytes));
    }

    /// Adds tensor `name` of f32 values drawn evenly from `range`.
    pub fn floats(&mut self, name: &str, dims: &[usize], range: Range<f32>) {
        let count = dims.iter().product::<usize>();
        let bytes = (0..count)
            .flat_map(|_| self.rng.random_range(range.clone()).to_le_bytes())
            .collect();
        let dims: Vec<u64> = dims.iter().map(|&n| n as u64).collect();
        self.tensors
            .push(spec(name, NumberFormat::F32, &dims, bytes));
    }
}
