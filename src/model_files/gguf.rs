//! Reads GGUF, llama.cpp's container: a header of settings and tensors, then the tensors' bytes.

use super::metadata::integer;
use super::{Header, Held, Metadata, NumberFormat, Order, Parsed, Part, Shape, Value};

/// The formats by the ids GGUF gives them.
pub(super) const IDS: [(u32, NumberFormat); 32] = [
    (0, NumberFormat::F32),
    (1, NumberFormat::F16),
    (2, NumberFormat::Q4_0),
    (3, NumberFormat::Q4_1),
    (6, NumberFormat::Q5_0),
    (7, NumberFormat::Q5_1),
    (8, NumberFormat::Q8_0),
    (9, NumberFormat::Q8_1),
    (10, NumberFormat::Q2_K),
    (11, NumberFormat::Q3_K),
    (12, NumberFormat::Q4_K),
    (13, NumberFormat::Q5_K),
    (14, NumberFormat::Q6_K),
    (15, NumberFormat::Q8_K),
    (16, NumberFormat::IQ2_XXS),
    (17, NumberFormat::IQ2_XS),
    (18, NumberFormat::IQ3_XXS),
    (19, NumberFormat::IQ1_S),
    (20, NumberFormat::IQ4_NL),
    (21, NumberFormat::IQ3_S),
    (22, NumberFormat::IQ2_S),
    (23, NumberFormat::IQ4_XS),
    (24, NumberFormat::I8),
    (25, NumberFormat::I16),
    (26, NumberFormat::I32),
    (27, NumberFormat::I64),
    (28, NumberFormat::F64),
    (29, NumberFormat::IQ1_M),
    (30, NumberFormat::BF16),
    (39, NumberFormat::MXFP4),
    (42, NumberFormat::Q2_0),
    (43, NumberFormat::F8_E4M3),
];

/// What is wrong with a GGUF file.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum GgufProblem {
    #[error("GGUF version {0} is unsupported")]
    Version(u32),
    #[error("the file ends inside its header")]
    Truncated,
    #[error("metadata value type {0} is unknown")]
    ValueType(u32),
    #[error("a string is not UTF-8")]
    Utf8,
    #[error("metadata arrays nest too deep")]
    Nesting,
    #[error("`general.alignment` must be a power of two, got {0}")]
    Alignment(u64),
    #[error("tensor `{tensor}` has {count} dimensions, at most 4 are allowed")]
    Dims { tensor: String, count: u32 },
    #[error("tensor `{tensor}` has type id {id}, which is unknown")]
    UnknownType { tensor: String, id: u32 },
    #[error("tensor `{tensor}` does not divide into whole blocks of its type")]
    Shape { tensor: String },
    #[error("tensor `{tensor}` starts off the file's alignment")]
    Misaligned { tensor: String },
    #[error("tensor `{tensor}` reaches past the end of the file")]
    Bounds { tensor: String },
    #[error("tensor `{tensor}` appears twice")]
    Repeated { tensor: String },
}

/// How deep metadata arrays may nest; real files nest at most once.
const MAX_NESTING: usize = 8;

pub(super) fn parse(file: &[u8]) -> Result<Header, GgufProblem> {
    parse_with(&[], file)
}

/// [`parse`] of a file whose tensors may be of the formats of `own` too, by their ids there.
pub(super) fn parse_with(own: &[(u32, NumberFormat)], file: &[u8]) -> Result<Header, GgufProblem> {
    let mut at = Cursor { file, at: 0 };
    at.take(4)?;
    let version = at.u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufProblem::Version(version));
    }
    let tensor_count = at.u64()?;
    let value_count = at.u64()?;
    let mut metadata = Vec::new();
    for _ in 0..value_count {
        let key = at.string()?;
        let kind = at.u32()?;
        metadata.push((key, at.value(kind, 0)?));
    }
    let metadata: Metadata = metadata.into_iter().collect();
    let alignment = match metadata.get("general.alignment") {
        Some(value) => integer(value)
            .and_then(|n| u64::try_from(n).ok())
            .filter(|n| n.is_power_of_two())
            .ok_or_else(|| {
                GgufProblem::Alignment(
                    integer(value)
                        .and_then(|n| u64::try_from(n).ok())
                        .unwrap_or(0),
                )
            })?,
        None => 32,
    };
    let alignment = usize::try_from(alignment).map_err(|_| GgufProblem::Alignment(alignment))?;

    let mut infos = Vec::new();
    for _ in 0..tensor_count {
        let name = at.string()?;
        let count = at.u32()?;
        if count > 4 {
            return Err(GgufProblem::Dims {
                tensor: name,
                count,
            });
        }
        let dims = (0..count)
            .map(|_| at.u64())
            .collect::<Result<Vec<_>, _>>()?;
        let id = at.u32()?;
        // TODO: read rows of tables in EXL3 in a GGUF file of its own too: ids 181 to 188, by the bits of a step.
        let mut known = IDS.iter().chain(own);
        let Some(&(_, kind)) = known.find(|(known, _)| *known == id) else {
            return Err(GgufProblem::UnknownType { tensor: name, id });
        };
        let offset = at.u64()?;
        infos.push((name, Shape::from(dims), kind, offset));
    }

    let data = at.at.next_multiple_of(alignment);
    let mut names = std::collections::HashSet::new();
    let mut tensors = Vec::with_capacity(infos.len());
    for (name, shape, kind, offset) in infos {
        let bytes = tensor_bytes(&shape, kind, &name)?;
        if offset % alignment as u64 != 0 {
            return Err(GgufProblem::Misaligned { tensor: name });
        }
        let start = usize::try_from(offset)
            .ok()
            .and_then(|offset| data.checked_add(offset));
        let range = start
            .and_then(|start| Some(start..start.checked_add(bytes)?))
            .filter(|range| range.end <= file.len())
            .ok_or_else(|| GgufProblem::Bounds {
                tensor: name.clone(),
            })?;
        if !names.insert(name.clone()) {
            return Err(GgufProblem::Repeated { tensor: name });
        }
        tensors.push(Parsed {
            name,
            kind,
            shape,
            bytes: range,
            held: Held::Blocks(Order::Blocks),
        });
    }
    let part = metadata.split_value("split.count").map(|of| Part {
        no: metadata.split_value("split.no").unwrap_or(0),
        of,
        tensors: metadata.split_value("split.tensors.count"),
    });
    Ok(Header {
        metadata,
        tensors,
        part,
        ..Header::default()
    })
}

/// The size in bytes of a tensor of `kind` and `shape`.
fn tensor_bytes(shape: &Shape, kind: NumberFormat, name: &str) -> Result<usize, GgufProblem> {
    let layout = kind.layout();
    let shape_error = || GgufProblem::Shape {
        tensor: name.into(),
    };
    let block = u64::try_from(layout.block).map_err(|_| shape_error())?;
    let inner = shape.dims().first().copied().unwrap_or(1);
    if inner % block != 0 {
        return Err(shape_error());
    }
    let elements = shape
        .dims()
        .iter()
        .try_fold(1_u64, |product, dim| product.checked_mul(*dim))
        .ok_or_else(shape_error)?;
    (elements / block)
        .checked_mul(u64::try_from(layout.bytes).map_err(|_| shape_error())?)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| GgufProblem::Bounds {
            tensor: name.into(),
        })
}

/// Reads a GGUF header front to back.
struct Cursor<'a> {
    file: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufProblem> {
        let end = self.at.checked_add(n).ok_or(GgufProblem::Truncated)?;
        let bytes = self.file.get(self.at..end).ok_or(GgufProblem::Truncated)?;
        self.at = end;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufProblem> {
        Ok(self.take(N)?.try_into().expect("take returns N bytes"))
    }

    fn u32(&mut self) -> Result<u32, GgufProblem> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, GgufProblem> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn len(&mut self) -> Result<usize, GgufProblem> {
        usize::try_from(self.u64()?).map_err(|_| GgufProblem::Truncated)
    }

    fn string(&mut self) -> Result<String, GgufProblem> {
        let len = self.len()?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| GgufProblem::Utf8)
    }

    fn value(&mut self, kind: u32, depth: usize) -> Result<Value, GgufProblem> {
        Ok(match kind {
            0 => Value::U8(u8::from_le_bytes(self.array()?)),
            1 => Value::I8(i8::from_le_bytes(self.array()?)),
            2 => Value::U16(u16::from_le_bytes(self.array()?)),
            3 => Value::I16(i16::from_le_bytes(self.array()?)),
            4 => Value::U32(u32::from_le_bytes(self.array()?)),
            5 => Value::I32(i32::from_le_bytes(self.array()?)),
            6 => Value::F32(f32::from_le_bytes(self.array()?)),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::String(self.string()?),
            9 => {
                if depth >= MAX_NESTING {
                    return Err(GgufProblem::Nesting);
                }
                let inner = self.u32()?;
                let count = self.len()?;
                // Every element takes at least one byte, which bounds what a damaged count can claim.
                if count > self.file.len() - self.at {
                    return Err(GgufProblem::Truncated);
                }
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.value(inner, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.array()?)),
            12 => Value::F64(f64::from_le_bytes(self.array()?)),
            other => return Err(GgufProblem::ValueType(other)),
        })
    }
}
