//! The tensors of a model by name, each where a file holds it or put together from others.

use super::{Mapped, NumberFormat, Order, Shape, scales_of};
use crate::quant::basalt::Planes;
use crate::quant::{Interleaved, decoder_of};
use half::bf16;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// Where bytes lie: in which of the model's files, and which of its bytes.
#[derive(Clone, Debug)]
pub(super) struct Span {
    pub(super) file: usize,
    pub(super) bytes: Range<usize>,
}

/// A tensor and where its bytes come from.
#[derive(Clone, Debug)]
pub(super) struct Placed {
    pub(super) kind: NumberFormat,
    pub(super) shape: Shape,
    pub(super) from: From,
}

/// Where a tensor's bytes come from.
#[derive(Clone, Debug)]
pub(super) enum From {
    File(Span),
    /// Bytes of a file whose blocks lie in another order.
    Ordered(Order, Span),
    Made(Recipe),
}

/// Makes the values of a tensor from those of others.
pub(super) type Make = Arc<dyn Fn(&[Vec<f32>]) -> Vec<f32> + Send + Sync>;

/// How a tensor is put together.
#[derive(Clone)]
pub(super) enum Recipe {
    /// The bytes of spans, one after another.
    Joined(Vec<Span>),
    /// The f32 values that `make` gives of the values of tensors, each decoded from its format.
    Values {
        of: Vec<(NumberFormat, Span)>,
        make: Make,
    },
    /// Blocks of `kind`, 8-bit levels under a scale, of rows of `levels` in turn and the scales of runs of them.
    Scaled {
        kind: NumberFormat,
        levels: Span,
        scales: Span,
        row: RowScales,
    },
    /// The BF16 values of rows of FP8 `codes`, each row under one of the BF16 `scales`.
    Fp8 { codes: Span, scales: Span },
    /// The blocks of the matrix `of`, whose codes and scales lie apart in `held`.
    Planes { of: Planes, held: Span },
    /// The values of the rows in `held`, of `value` bytes each and `each` of them for one input of a patch after another,
    /// put patch after patch.
    Regrouped {
        held: Span,
        row: usize,
        each: usize,
        value: usize,
    },
    /// The blocks of `rows` of the matrix `of`, whose words lie interleaved in `held`.
    Interleaved {
        of: Arc<Interleaved>,
        held: Span,
        rows: Vec<Range<usize>>,
    },
    /// `rows` rows, each of a part from every span of `of` in turn.
    Beside { of: Vec<Span>, rows: u64 },
}

/// The bytes of a row's scales, and those with the padding after them.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowScales {
    pub(super) own: usize,
    pub(super) padded: usize,
}

impl fmt::Debug for Recipe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Joined(spans) => f.debug_tuple("Joined").field(spans).finish(),
            Self::Values { of, .. } => f.debug_tuple("Values").field(of).finish(),
            Self::Scaled { levels, scales, .. } => {
                f.debug_tuple("Scaled").field(levels).field(scales).finish()
            }
            Self::Fp8 { codes, scales } => f.debug_tuple("Fp8").field(codes).field(scales).finish(),
            Self::Planes { of, held } => f.debug_tuple("Planes").field(of).field(held).finish(),
            Self::Regrouped { held, .. } => f.debug_tuple("Regrouped").field(held).finish(),
            Self::Interleaved { held, rows, .. } => {
                (f.debug_tuple("Interleaved").field(held).field(rows)).finish()
            }
            Self::Beside { of, .. } => f.debug_tuple("Beside").field(of).finish(),
        }
    }
}

/// The bytes of a tensor.
#[derive(Clone, Copy, Debug)]
pub enum Source<'a> {
    /// As a file holds them.
    Mapped(&'a [u8]),
    /// As a file holds them, their blocks in another order.
    Ordered(Order, &'a [u8]),
    /// Made anew each time they are asked for.
    Made(Unmade<'a>),
}

/// A tensor that is put together when its bytes are asked for.
#[derive(Clone, Copy, Debug)]
pub struct Unmade<'a> {
    pub(super) recipe: &'a Recipe,
    pub(super) files: &'a [Mapped],
}

/// A tensor's type, dimensions and bytes.
#[derive(Clone, Copy, Debug)]
pub struct TensorRef<'a> {
    pub kind: NumberFormat,
    pub shape: &'a Shape,
    pub source: Source<'a>,
}

impl<'a> TensorRef<'a> {
    /// How many bytes the tensor is long.
    ///
    /// # Panics
    ///
    /// When that is more than memory can address.
    #[must_use]
    pub fn size(&self) -> usize {
        let layout = self.kind.layout();
        let values = usize::try_from(self.shape.elements()).expect("a tensor that memory holds");
        values / layout.block * layout.bytes
    }

    /// The tensor's bytes.
    ///
    /// # Panics
    ///
    /// When it is packed in bytes that do not hold an expert.
    #[must_use]
    pub fn bytes(&self) -> Cow<'a, [u8]> {
        let (order, held) = match self.source {
            Source::Mapped(bytes) => return Cow::Borrowed(bytes),
            Source::Made(unmade) => return Cow::Owned(unmade.bytes()),
            Source::Ordered(order, held) => (order, held),
        };
        let mut bytes = vec![0; order.placed(held.len())];
        (order.lay(held, &mut bytes)).expect("the bytes of an expert");
        Cow::Owned(bytes)
    }

    /// The tensor's bytes where a file holds them block after block.
    #[must_use]
    pub fn mapped(&self) -> Option<&'a [u8]> {
        match self.source {
            Source::Mapped(bytes) => Some(bytes),
            Source::Ordered(..) | Source::Made(_) => None,
        }
    }
}

impl Unmade<'_> {
    /// Puts the tensor together.
    ///
    /// # Panics
    ///
    /// When `make` reads values of a format without a decoder, which [`Listing::values`] refuses.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        let at = |span: &Span| &self.files[span.file].map[span.bytes.clone()];
        match self.recipe {
            Recipe::Joined(spans) => spans.iter().map(at).collect::<Vec<_>>().concat(),
            Recipe::Values { of, make } => {
                let values: Vec<Vec<f32>> = (of.iter())
                    .map(|(kind, span)| {
                        let (bytes, layout) = (at(span), kind.layout());
                        let mut values = vec![0.0; bytes.len() / layout.bytes * layout.block];
                        let decode = decoder_of(*kind).expect("values of a format that decodes");
                        decode(bytes, &mut values);
                        values
                    })
                    .collect();
                make(&values)
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            }
            Recipe::Scaled {
                kind,
                levels,
                scales,
                row,
            } => scaled(*kind, at(levels), at(scales), *row),
            Recipe::Fp8 { codes, scales } => halved(at(codes), at(scales)),
            Recipe::Planes { of, held } => of.blocks(at(held)),
            Recipe::Regrouped {
                held,
                row,
                each,
                value,
            } => regrouped(at(held), *row, *each, *value),
            Recipe::Interleaved { of, held, rows } => of.blocks(at(held), rows),
            Recipe::Beside { of, rows } => {
                let rows = usize::try_from(*rows).expect("rows in memory");
                let parts: Vec<&[u8]> = of.iter().map(at).collect();
                let mut beside = Vec::with_capacity(parts.iter().map(|part| part.len()).sum());
                for row in 0..rows {
                    for part in &parts {
                        let bytes = part.len() / rows;
                        beside.extend_from_slice(&part[row * bytes..][..bytes]);
                    }
                }
                beside
            }
        }
    }
}

/// The blocks of `kind`, each a scale and then 8-bit levels, of `levels`, as many of them in turn under each of
/// `scales`, which lie as `row` tells.
fn scaled(kind: NumberFormat, levels: &[u8], scales: &[u8], row: RowScales) -> Vec<u8> {
    let layout = kind.layout();
    let scale = layout.bytes - layout.block;
    let rows = scales.chunks_exact(row.padded);
    let run = levels.len() / (rows.len() * row.own / scale);
    let scales = rows.flat_map(|scales| scales[..row.own].chunks_exact(scale));
    let mut blocks = Vec::with_capacity(levels.len() / layout.block * layout.bytes);
    for (run, scale) in levels.chunks_exact(run).zip(scales) {
        for levels in run.chunks_exact(layout.block) {
            blocks.extend_from_slice(scale);
            blocks.extend_from_slice(levels);
        }
    }
    blocks
}

/// The BF16 values of rows of FP8 `codes`, each row under one of the BF16 `scales`: those nearest to the products.
fn halved(codes: &[u8], scales: &[u8]) -> Vec<u8> {
    let (all, mut unscaled) = ((0..=u8::MAX).collect::<Vec<_>>(), [0.0; 256]);
    decoder_of(NumberFormat::F8_E4M3).expect("a decoder of FP8")(&all, &mut unscaled);
    let (scales, _) = scales.as_chunks::<2>();
    let mut halves = Vec::with_capacity(2 * codes.len());
    for (row, scale) in codes.chunks_exact(codes.len() / scales.len()).zip(scales) {
        let scale = bf16::from_le_bytes(*scale).to_f32();
        let values = unscaled.map(|value| bf16::from_f32(value * scale).to_le_bytes());
        halves.extend(row.iter().flat_map(|&code| values[usize::from(code)]));
    }
    halves
}

/// The bytes of rows of `row` bytes, whose values of `value` bytes come `each` for one input after another, with those
/// for the first of each before those for the second.
pub(super) fn regrouped(bytes: &[u8], row: usize, each: usize, value: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for row in bytes.chunks_exact(row) {
        for first in 0..each {
            let values = row.chunks_exact(value).skip(first).step_by(each);
            values.for_each(|value| out.extend_from_slice(value));
        }
    }
    out
}

impl From {
    /// The bytes of `span`, whose blocks lie in `order`.
    pub(super) fn file(span: Span, order: Order) -> Self {
        match order {
            Order::Blocks => Self::File(span),
            order => Self::Ordered(order, span),
        }
    }

    /// The same bytes once `files` others go before the files they are in.
    fn shift(&mut self, files: usize) {
        match self {
            Self::File(span) | Self::Ordered(_, span) => span.file += files,
            Self::Made(Recipe::Joined(spans)) => {
                for span in spans {
                    span.file += files;
                }
            }
            Self::Made(Recipe::Values { of, .. }) => {
                for (_, span) in of {
                    span.file += files;
                }
            }
            Self::Made(
                Recipe::Scaled { levels, scales, .. }
                | Recipe::Fp8 {
                    codes: levels,
                    scales,
                },
            ) => {
                levels.file += files;
                scales.file += files;
            }
            Self::Made(
                Recipe::Regrouped { held, .. }
                | Recipe::Interleaved { held, .. }
                | Recipe::Planes { held, .. },
            ) => {
                held.file += files;
            }
            Self::Made(Recipe::Beside { of, .. }) => {
                for part in of {
                    part.file += files;
                }
            }
        }
    }

    /// The spans of the files it reads.
    pub(super) fn spans(&self) -> Vec<&Span> {
        match self {
            Self::File(span) | Self::Ordered(_, span) => vec![span],
            Self::Made(Recipe::Joined(spans)) => spans.iter().collect(),
            Self::Made(Recipe::Values { of, .. }) => of.iter().map(|(_, span)| span).collect(),
            Self::Made(
                Recipe::Scaled { levels, scales, .. }
                | Recipe::Fp8 {
                    codes: levels,
                    scales,
                },
            ) => vec![levels, scales],
            Self::Made(
                Recipe::Regrouped { held, .. }
                | Recipe::Interleaved { held, .. }
                | Recipe::Planes { held, .. },
            ) => {
                vec![held]
            }
            Self::Made(Recipe::Beside { of, .. }) => of.iter().collect(),
        }
    }
}

/// Where the rows `own` of those that `picked` names, one run after another, lie.
fn among(picked: &[Range<usize>], own: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let runs = picked.iter().scan(0, |end, run| {
        let start = *end;
        *end += run.len();
        Some((start, run))
    });
    runs.filter_map(move |(start, run)| {
        let held = own.start.max(start)..own.end.min(start + run.len());
        (!held.is_empty()).then(|| run.start + held.start - start..run.start + held.end - start)
    })
}

/// Why a tensor cannot be put together as a naming scheme says.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum MakeError {
    #[error("tensor `{0}` is not of whole rows that it can be cut or joined by")]
    Rows(String),
    #[error("tensor `{0}` has no values to make others from")]
    Values(String),
}

/// A model's tensors by name.
#[derive(Debug, Default)]
pub struct Listing(pub(super) HashMap<String, Placed>);

impl Listing {
    /// Whether there is a tensor `name`.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Whether tensor `name` is a matrix of tiles, whose scales lie apart.
    pub(super) fn is_in_tiles(&self, name: &str) -> bool {
        (self.0.get(name)).is_some_and(|placed| placed.kind.code().is_some())
    }

    /// How many rows tensor `name` has, 0 where there is none.
    pub(super) fn height(&self, name: &str) -> usize {
        let dims = self.0.get(name).map(|placed| placed.shape.dims());
        let rows = dims.map_or(0, |dims| dims.iter().skip(1).product());
        usize::try_from(rows).unwrap_or(usize::MAX)
    }

    /// How many values a row of tensor `name` has, 0 where there is none.
    pub(super) fn width(&self, name: &str) -> usize {
        let dims = self.0.get(name).map(|placed| placed.shape.dims());
        usize::try_from(dims.map_or(0, |dims| dims[0])).unwrap_or(usize::MAX)
    }

    /// Every tensor's name, in no particular order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    /// The same tensors once `files` others go before the files they are in.
    pub(super) fn shift(&mut self, files: usize) {
        self.0
            .values_mut()
            .for_each(|placed| placed.from.shift(files));
    }

    /// Lists tensor `from` of `of` as `name`, and its scales beside it where they lie apart; does nothing where `of`
    /// lacks it.
    pub fn take(&mut self, name: String, of: &Self, from: &str) {
        let Some(placed) = of.0.get(from) else {
            return;
        };
        if placed.kind.code().is_some() {
            self.take(scales_of(&name), of, &scales_of(from));
        }
        self.0.insert(name, placed.clone());
    }

    /// Lists as `name` the matrix of the rows `runs` of tensors of `of`, one run after another, in the
    /// format they are all stored in; does nothing where `of` lacks one of the tensors.
    ///
    /// # Errors
    ///
    /// [`MakeError::Rows`] when a tensor has not such rows, or rows unlike the others', among which are those of
    /// another tensor beside interleaved ones.
    pub fn rows(
        &mut self,
        name: String,
        of: &Self,
        runs: &[(&str, Range<usize>)],
    ) -> Result<(), MakeError> {
        let coded = |from: &str| of.0.get(from).filter(|placed| placed.kind.code().is_some());
        let coded = (runs.iter()).find_map(|(from, own)| Some((*from, own, coded(from)?)));
        // A tile is of several rows, so a matrix of tiles is taken whole.
        if let Some((from, own, placed)) = coded {
            if runs.len() > 1 || placed.shape.dims()[1..] != [own.len() as u64] {
                return Err(MakeError::Rows(from.to_owned()));
            }
            self.take(name, of, from);
            return Ok(());
        }
        let first = runs.first().and_then(|(from, _)| of.0.get(*from));
        if let Some(Placed {
            kind,
            shape,
            from: From::Made(Recipe::Interleaved { of, held, rows }),
        }) = first
        {
            let all: usize = rows.iter().map(Range::len).sum();
            let has = |own: &Range<usize>| own.end <= all;
            if let Some((other, _)) = (runs.iter()).find(|run| run.0 != runs[0].0 || !has(&run.1)) {
                return Err(MakeError::Rows((*other).to_owned()));
            }
            let rows: Vec<_> = (runs.iter())
                .flat_map(|(_, own)| among(rows, own.clone()))
                .collect();
            let total: usize = rows.iter().map(Range::len).sum();
            let (kind, shape) = (*kind, Shape::from(vec![shape.dims()[0], total as u64]));
            let (of, held) = (Arc::clone(of), held.clone());
            let from = From::Made(Recipe::Interleaved { of, held, rows });
            self.0.insert(name, Placed { kind, shape, from });
            return Ok(());
        }
        let mut spans: Vec<Span> = Vec::new();
        let (mut alike, mut total) = (None, 0);
        for (from, rows) in runs {
            let Some(placed) = of.0.get(*from) else {
                return Ok(());
            };
            let unfit = || MakeError::Rows((*from).to_owned());
            let (From::File(span), dims) = (&placed.from, placed.shape.dims()) else {
                return Err(unfit());
            };
            let all: u64 = dims[1..].iter().product();
            let all = usize::try_from(all).map_err(|_| unfit())?;
            if rows.end > all
                || *alike.get_or_insert((placed.kind, dims[0])) != (placed.kind, dims[0])
            {
                return Err(unfit());
            }
            let row = span.bytes.len() / all;
            let start = span.bytes.start;
            let bytes = start + rows.start * row..start + rows.end * row;
            total += rows.len();
            match spans.last_mut() {
                Some(last) if last.file == span.file && last.bytes.end == bytes.start => {
                    last.bytes.end = bytes.end;
                }
                _ => spans.push(Span {
                    file: span.file,
                    bytes,
                }),
            }
        }
        let Some((kind, cols)) = alike else {
            return Ok(());
        };
        let from = match <[Span; 1]>::try_from(spans) {
            Ok([span]) => From::File(span),
            Err(spans) => From::Made(Recipe::Joined(spans)),
        };
        let shape = Shape::from(vec![cols, total as u64]);
        self.0.insert(name, Placed { kind, shape, from });
        Ok(())
    }

    /// Lists as `name` the matrix `from` of `of`, whose rows hold `each` values for one input after another, with those
    /// for the first of each before those for the second; does nothing where `of` lacks it.
    ///
    /// # Errors
    ///
    /// [`MakeError::Values`] when its values are not of whole bytes each.
    pub fn regrouped(
        &mut self,
        name: String,
        of: &Self,
        from: &str,
        each: usize,
    ) -> Result<(), MakeError> {
        let Some(placed) = of.0.get(from) else {
            return Ok(());
        };
        let shape = placed.shape.clone();
        self.regroup(name, (from, placed), shape, each)
    }

    /// Lists as `name` the convolution `from` of `of`, whose steps are as wide as its square, as the matrix that takes the
    /// channels of one place of the square after those of another, line by line; does nothing where `of` lacks it.
    ///
    /// # Errors
    ///
    /// [`MakeError::Values`] when it is no convolution in two directions, or its values are not of whole bytes each.
    pub fn convolved(&mut self, name: String, of: &Self, from: &str) -> Result<(), MakeError> {
        let Some(placed) = of.0.get(from) else {
            return Ok(());
        };
        let &[across, down, channels, rows] = placed.shape.dims() else {
            return Err(MakeError::Values(from.to_owned()));
        };
        let shape = Shape::from(vec![across * down * channels, rows]);
        let square = usize::try_from(across * down).unwrap_or(0);
        self.regroup(name, (from, placed), shape, square)
    }

    /// Lists as `name` the values of `placed`, the tensor `from`, as a matrix of `shape`, each row regrouped from `each`
    /// values for one input after another.
    fn regroup(
        &mut self,
        name: String,
        (from, placed): (&str, &Placed),
        shape: Shape,
        each: usize,
    ) -> Result<(), MakeError> {
        let layout = placed.kind.layout();
        let row = usize::try_from(shape.dims()[0]).unwrap_or(0) * layout.bytes;
        let whole = layout.block == 1 && each > 0 && row.is_multiple_of(each * layout.bytes);
        let (From::File(held), true) = (&placed.from, whole) else {
            return Err(MakeError::Values(from.to_owned()));
        };
        let recipe = Recipe::Regrouped {
            held: held.clone(),
            row,
            each,
            value: layout.bytes,
        };
        let placed = Placed {
            kind: placed.kind,
            shape,
            from: From::Made(recipe),
        };
        self.0.insert(name, placed);
        Ok(())
    }

    /// Lists as `name` a tensor of `shape` whose f32 values `make` gives of the values of the tensors
    /// `from` of `of`; does nothing where `of` lacks one of them.
    ///
    /// # Errors
    ///
    /// [`MakeError::Values`] when a tensor's format does not decode.
    pub fn values(
        &mut self,
        name: String,
        of: &Self,
        from: &[&str],
        shape: Vec<u64>,
        make: Make,
    ) -> Result<(), MakeError> {
        let mut sources = Vec::new();
        for from in from {
            let Some(placed) = of.0.get(*from) else {
                return Ok(());
            };
            match &placed.from {
                From::File(span) if decoder_of(placed.kind).is_some() => {
                    sources.push((placed.kind, span.clone()));
                }
                _ => return Err(MakeError::Values((*from).to_owned())),
            }
        }
        let placed = Placed {
            kind: NumberFormat::F32,
            shape: Shape::from(shape),
            from: From::Made(Recipe::Values { of: sources, make }),
        };
        self.0.insert(name, placed);
        Ok(())
    }
}
