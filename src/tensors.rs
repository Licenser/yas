//! Finds a model's tensors in its files by name, each checked against the shape the model's
//! settings give it.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, stq_product_bytes};
use crate::lora::{Change, LoraError, Loras};
use crate::matrix::{Matrix, MatrixError, Table};
use crate::model_files::{ModelFiles, NumberFormat, Shape, Source, TensorRef, scales_of};
use crate::weights::{Made, Weights};
use std::ops::Range;

/// Whether the tensor `name` holds matrices of routed experts, stacked or one expert's own, as [`Tensors::stack`] finds
/// them.
pub(crate) fn of_experts(name: &str) -> bool {
    let number = || name.split_once(".ffn_")?.1.split('.').nth(1);
    name.contains("_exps.") || number().is_some_and(|number| number.parse::<usize>().is_ok())
}

/// GPU memory that a token's product takes beside its input and output with the widest matrix of the layers of `files`
/// in STQ or EXL3 but the experts', 0 without one.
pub(crate) fn dense_in_tiles(files: &ModelFiles) -> usize {
    let dense = files.tensors().filter(|(name, tensor)| {
        tensor.kind.code().is_some() && name.starts_with("blk.") && !of_experts(name)
    });
    let bytes = dense.filter_map(|(_, tensor)| {
        let side = |dim: &u64| usize::try_from(*dim).ok();
        let [cols, rows] = tensor.shape.dims() else {
            return None;
        };
        Some(stq_product_bytes(side(rows)?, side(cols)?))
    });
    bytes.max().unwrap_or(0)
}

/// Why a tensor is not what a model's settings say.
#[derive(Debug, thiserror::Error)]
pub enum TensorError {
    #[error("the model has no tensor {}", .0.join(" or "))]
    Missing(Vec<String>),
    #[error("tensor {name} is {found:?}, where the model's settings make it {expected:?}")]
    Shape {
        name: String,
        found: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error("tensor {name}: {source}")]
    Matrix {
        name: String,
        #[source]
        source: MatrixError,
    },
    #[error("tensor {0} is put together from others, where a file must hold it")]
    Made(String),
    #[error(
        "tensor {name} is in {kind}, whose rows lack biases that yas knows no tensor of for this model"
    )]
    Unbiased { name: String, kind: NumberFormat },
    #[error("tensor {name} holds {found} values, where integers belong")]
    Integers { name: String, found: NumberFormat },
    #[error("tensor {name} holds {value} at {index}, where {expected}")]
    Value {
        name: String,
        index: usize,
        value: i64,
        expected: &'static str,
    },
    #[error("tensor {name} has {rows} rows, where the model reads {reach}")]
    Short {
        name: String,
        rows: usize,
        reach: usize,
    },
    #[error(transparent)]
    Lora(#[from] LoraError),
}

/// Finds a model's tensors by name.
pub(crate) type Lookup<'a> = dyn Fn(&str) -> Option<TensorRef<'a>> + 'a;

/// A model's tensors.
pub struct Tensors<'a> {
    lookup: Box<Lookup<'a>>,
    /// The files that are told which of their bytes are copied.
    files: Option<&'a ModelFiles>,
    /// The LoRAs the matrices take on.
    loras: Option<&'a Loras>,
}

impl<'a> Tensors<'a> {
    /// The tensors in `files`.
    #[must_use]
    pub fn new(files: &'a ModelFiles) -> Self {
        Self {
            files: Some(files),
            ..Self::found_by(Box::new(|name| files.tensor(name)))
        }
    }

    /// The tensors `lookup` finds.
    pub(crate) fn found_by(lookup: Box<Lookup<'a>>) -> Self {
        Self {
            lookup,
            files: None,
            loras: None,
        }
    }

    /// The tensors, whose matrices take on the changes of `loras` where a model multiplies with them.
    #[must_use]
    pub fn with_loras(self, loras: Option<&'a Loras>) -> Self {
        Self { loras, ..self }
    }

    /// Checks, once every tensor is read, that the model took on every change of the LoRAs to them.
    ///
    /// # Errors
    ///
    /// [`TensorError::Lora`] naming a tensor whose change it did not take on.
    pub fn check_loras(&self) -> Result<(), TensorError> {
        if let Some(loras) = self.loras {
            loras.check(|name| self.has(name))?;
        }
        Ok(())
    }

    /// Whether the model has tensor `name`.
    pub(crate) fn has(&self, name: &str) -> bool {
        (self.lookup)(name).is_some()
    }

    /// The values of a row of tensor `name`.
    pub(crate) fn cols(&self, name: &str) -> Result<usize, TensorError> {
        Ok(self
            .get(name)?
            .shape
            .dims()
            .first()
            .copied()
            .map_or(0, count))
    }

    fn get(&self, name: &str) -> Result<TensorRef<'a>, TensorError> {
        if let Some(loras) = self.loras {
            loras.note_read(name);
        }
        (self.lookup)(name).ok_or_else(|| TensorError::Missing(vec![name.to_owned()]))
    }

    /// The first of `names`, each a name the same tensor may be stored under, that the model has.
    pub(crate) fn first(&self, names: &[String]) -> Result<String, TensorError> {
        (names.iter().find(|name| self.has(name)).cloned())
            .ok_or_else(|| TensorError::Missing(names.to_vec()))
    }

    /// Tensor `name`, whose dimensions, innermost first, must be `expected`.
    fn shaped(&self, name: &str, expected: &[usize]) -> Result<TensorRef<'a>, TensorError> {
        let tensor = self.get(name)?;
        let expected = Shape::from(expected.iter().copied().map(width).collect::<Vec<_>>());
        if *tensor.shape != expected {
            return Err(TensorError::Shape {
                name: name.to_owned(),
                found: tensor.shape.dims().to_vec(),
                expected: expected.dims().to_vec(),
            });
        }
        Ok(tensor)
    }

    /// The matrix `name` of `rows` rows of `cols` values.
    pub(crate) fn matrix(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Matrix<'a>, TensorError> {
        let tensor = self.shaped(name, &[cols, rows])?;
        let bytes = in_file(name, &tensor)?;
        Matrix::new(tensor.kind, tensor.shape.dims(), bytes).map_err(undecodable(name))
    }

    /// The matrix `name` of `rows` rows of `cols` values, in the order its file holds it in, to be placed
    /// before it multiplies.
    fn to_place(&self, name: &str, cols: usize, rows: usize) -> Result<Matrix<'a>, TensorError> {
        let tensor = self.shaped(name, &[cols, rows])?;
        match (tensor.kind, tensor.source) {
            (kind, Source::Mapped(tiles)) if let Some(code) = kind.code() => {
                let scales = self.scales(name, cols + rows)?;
                Matrix::stq(code, [cols, rows], tiles, scales).map_err(undecodable(name))
            }
            (kind, Source::Ordered(order, bytes)) => {
                Matrix::ordered(order, kind, tensor.shape.dims(), bytes).map_err(undecodable(name))
            }
            (_, Source::Mapped(_) | Source::Made(_)) => self.matrix(name, cols, rows),
        }
    }

    /// The `count` f16 that scale the matrix `name` in STQ or EXL3, which a file holds beside its `weight`.
    fn scales(&self, name: &str, count: usize) -> Result<&'a [u8], TensorError> {
        let name = scales_of(name);
        let tensor = self.shaped(&name, &[count])?;
        in_file(&name, &tensor)
    }

    /// The table `name`, whose rows of `cols` values a model reads by number, up to `reach` rows.
    pub(crate) fn table(
        &self,
        name: &str,
        cols: usize,
        reach: usize,
    ) -> Result<Table<'a>, TensorError> {
        let kind = self.get(name)?.kind;
        if matches!(kind, NumberFormat::EXL3R(_)) {
            let name = name.to_owned();
            return Err(TensorError::Unbiased { name, kind });
        }
        self.rows_of(name, cols, reach)
    }

    /// [`Tensors::table`], and what each of `heads` heads adds to the rows it reads, where the table's format leaves
    /// that to them.
    pub(crate) fn table_of_heads(
        &self,
        name: &str,
        cols: usize,
        reach: usize,
        heads: usize,
    ) -> Result<(Table<'a>, Vec<f32>), TensorError> {
        let table = self.rows_of(name, cols, reach)?;
        let biases = if matches!(self.get(name)?.kind, NumberFormat::EXL3R(_)) {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            self.floats(&format!("{stem}.head_bias"), &[cols, heads])?
        } else {
            Vec::new()
        };
        Ok((table, biases))
    }

    /// The table `name` of rows of `cols` values, `reach` of them or more.
    fn rows_of(&self, name: &str, cols: usize, reach: usize) -> Result<Table<'a>, TensorError> {
        let rows = self.rows(name)?.unwrap_or(reach);
        let tensor = self.shaped(name, &[cols, rows])?;
        let table = Table::new(tensor.kind, tensor.shape.dims(), in_file(name, &tensor)?);
        let table = table.map_err(undecodable(name))?;
        if rows < reach {
            return Err(TensorError::Short {
                name: name.to_owned(),
                rows,
                reach,
            });
        }
        Ok(table)
    }

    /// The matrix `name` of `cols` values a row, with a row for each token of the vocabulary.
    pub(crate) fn embedding(&self, name: &str, cols: usize) -> Result<Matrix<'a>, TensorError> {
        self.matrix(name, cols, self.rows(name)?.unwrap_or(1))
    }

    /// The rows of tensor `name`, where it has at most two dimensions.
    fn rows(&self, name: &str) -> Result<Option<usize>, TensorError> {
        Ok(match *self.get(name)?.shape.dims() {
            [_] => Some(1),
            [_, rows] => Some(count(rows)),
            _ => None,
        })
    }

    /// The matrix `name`, which the model multiplies with, still in the model's file or yet to be made.
    pub(crate) fn weights(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Weights<'a>, TensorError> {
        let tensor = self.shaped(name, &[cols, rows])?;
        let weights = match tensor.source {
            Source::Mapped(_) | Source::Ordered(..) => {
                Weights::Mapped(self.to_place(name, cols, rows)?)
            }
            Source::Made(unmade) => {
                let made = Made::new(tensor.kind, [cols, rows], unmade);
                Weights::Made(made.map_err(undecodable(name))?)
            }
        };
        self.changed(weights, &[(name, 0..rows)])
    }

    /// `weights` with the changes of the LoRAs to the tensors of `parts`, each beside the rows of the
    /// matrix that it holds.
    pub(crate) fn changed(
        &self,
        weights: Weights<'a>,
        parts: &[(&str, Range<usize>)],
    ) -> Result<Weights<'a>, TensorError> {
        let Some(loras) = self.loras else {
            return Ok(weights);
        };
        let mut changes = Vec::new();
        for (name, held) in parts {
            let change = loras.changes(name, [weights.cols(), held.len(), 1])?;
            let change = change.into_iter().flatten();
            changes.extend(change.map(|change| change.among(held.start, weights.rows())));
        }
        Ok(match changes.into_iter().reduce(Change::and) {
            Some(change) => weights.changed(change.low_rank(parts[0].0)?),
            None => weights,
        })
    }

    /// Whether the two tensors of `names` hold values of the same type.
    pub(crate) fn alike(&self, names: [&str; 2]) -> bool {
        let [first, second] = names.map(|name| (self.lookup)(name).map(|tensor| tensor.kind));
        first == second
    }

    /// What `read` makes of the matrix with the rows of `parts`, tensors of `cols` values a row beside
    /// how many rows each holds, one after another: as they are stored, or in f32 where their types
    /// differ.
    pub(crate) fn joined<T>(
        &self,
        cols: usize,
        parts: &[(String, usize); 2],
        read: impl FnOnce(&Matrix) -> T,
    ) -> Result<T, TensorError> {
        let [(first, above), (second, below)] = parts;
        let held =
            |name: &str| Ok::<_, TensorError>(self.get(name)?.mapped().map_or(0, <[u8]>::len));
        let stored = held(first)? + held(second)?;
        let (kind, bytes) = if self.alike([first, second]) {
            let above = self.shaped(first, &[cols, *above])?;
            let below = self.shaped(second, &[cols, *below])?;
            (above.kind, [above.bytes(), below.bytes()].concat())
        } else {
            let mut values = self.floats(first, &[cols, *above])?;
            values.extend(self.floats(second, &[cols, *below])?);
            let bytes = values.iter().flat_map(|value| value.to_le_bytes());
            (NumberFormat::F32, bytes.collect())
        };
        let dims = [cols, above + below].map(width);
        let matrix = Matrix::new(kind, &dims, &bytes).map_err(undecodable(first))?;
        let read = read(&matrix);
        if let Some(files) = self.files {
            files.copied(Bytes(stored));
        }
        Ok(read)
    }

    /// The `count` matrices of `rows` rows in `name`: stacked, one after another in one matrix of all
    /// their rows, or each in a tensor of its own that has its number in place of `_exps`.
    pub(crate) fn stack(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Vec<Matrix<'a>>, TensorError> {
        if let Some((before, after)) = name.split_once("_exps.") {
            let own = |number: usize| format!("{before}.{number}.{after}");
            if !self.has(name) && self.has(&own(0)) {
                let each = (0..count).map(|number| self.to_place(&own(number), cols, rows));
                return each.collect();
            }
        }
        let tensor = match self.get(name)?.shape.dims().len() {
            2 => self.shaped(name, &[cols, rows * count])?,
            _ => self.shaped(name, &[cols, rows, count])?,
        };
        let dims = [cols, rows, count].map(width);
        Matrix::stack(tensor.kind, &dims, in_file(name, &tensor)?).map_err(undecodable(name))
    }

    /// [`Tensors::stack`]'s matrices, which the model multiplies with, still in the model's file or yet to be made where
    /// each is a tensor of its own.
    pub(crate) fn stacked_weights(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Vec<Weights<'a>>, TensorError> {
        let (stem, end) = name.rsplit_once('.').unwrap_or((name, ""));
        let own = |number: usize| format!("{stem}.{number}.{end}");
        if !self.has(name) && self.has(&own(0)) {
            return (0..count)
                .map(|number| self.weights(&own(number), cols, rows))
                .collect();
        }
        let matrices = self.stack(name, cols, rows, count)?;
        let weights = matrices.into_iter().map(Weights::Mapped);
        let changes = self
            .loras
            .map(|loras| loras.changes(name, [cols, rows, count]));
        let Some(changes) = changes.transpose()?.flatten() else {
            return Ok(weights.collect());
        };
        let each = weights.zip(changes);
        each.map(|(weights, change)| Ok(weights.changed(change.low_rank(name)?)))
            .collect()
    }

    /// Tensor `name`'s values decoded to f32, innermost dimension first.
    pub(crate) fn floats(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, TensorError> {
        let tensor = self.shaped(name, expected)?;
        let cols = expected[0];
        let rows = expected[1..].iter().product();
        let bytes = tensor.bytes();
        let matrix = Matrix::new(tensor.kind, &[width(cols), width(rows)], &bytes)
            .map_err(undecodable(name))?;
        let mut values = vec![0.0; cols * rows];
        for (row, out) in values.chunks_exact_mut(cols).enumerate() {
            matrix.row(row, out);
        }
        Ok(values)
    }

    /// Tensor `name`'s integers, innermost dimension first.
    pub(crate) fn integers(&self, name: &str, expected: &[usize]) -> Result<Vec<i64>, TensorError> {
        let tensor = self.shaped(name, expected)?;
        let bytes = tensor.bytes();
        match tensor.kind {
            NumberFormat::I32 => {
                let (values, _) = bytes.as_chunks::<4>();
                Ok(values
                    .iter()
                    .map(|b| i64::from(i32::from_le_bytes(*b)))
                    .collect())
            }
            NumberFormat::I64 => {
                let (values, _) = bytes.as_chunks::<8>();
                Ok(values.iter().map(|b| i64::from_le_bytes(*b)).collect())
            }
            found => Err(TensorError::Integers {
                name: name.to_owned(),
                found,
            }),
        }
    }

    /// Tensor `name`'s integers, each at least `least`, as `rule` says.
    pub(crate) fn bounded(
        &self,
        name: &str,
        expected: &[usize],
        least: i64,
        rule: &'static str,
    ) -> Result<Vec<i64>, TensorError> {
        let values = self.integers(name, expected)?;
        match values.iter().position(|v| *v < least) {
            Some(index) => Err(TensorError::Value {
                name: name.to_owned(),
                index,
                value: values[index],
                expected: rule,
            }),
            None => Ok(values),
        }
    }
}

/// The bytes of `tensor`, called `name`, as its file holds them.
fn in_file<'a>(name: &str, tensor: &TensorRef<'a>) -> Result<&'a [u8], TensorError> {
    (tensor.mapped()).ok_or_else(|| TensorError::Made(name.to_owned()))
}

/// Names tensor `name` in the reason it cannot be decoded.
fn undecodable(name: &str) -> impl FnOnce(MatrixError) -> TensorError + '_ {
    move |source| TensorError::Matrix {
        name: name.to_owned(),
        source,
    }
}

/// A count GGUF stores, as the 64-bit targets this runs on hold it.
fn count(n: u64) -> usize {
    usize::try_from(n).expect("64-bit targets")
}

/// A dimension as GGUF stores it.
fn width(n: usize) -> u64 {
    u64::try_from(n).expect("dimensions fit in u64")
}
