//! Writes GGUF files for the tests.

use super::{GgmlType, Value};

/// A tensor to write into a test file.
#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub kind: GgmlType,
    pub dims: Vec<u64>,
    pub data: Vec<u8>,
    /// Offset to record in place of the aligned one the writer would choose.
    pub offset: Option<u64>,
}

/// Tensor `name` of `kind` and `dims`, innermost first, over `data`.
pub fn spec(name: &str, kind: GgmlType, dims: &[u64], data: Vec<u8>) -> Spec {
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
        out.extend(tensor.kind.0.to_le_bytes());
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
