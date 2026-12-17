//! Weight matrices as GGUF stores them, and their products with activations.

mod resident;
#[cfg(test)]
mod tests;

pub use resident::{Region, Resident};

use crate::gguf::GgmlType;
use crate::host;
use crate::ops::dot;
use crate::probes;
use crate::quant::int8::{self, Product, Q8Token};
use crate::quant::{Decode, WeightType, decoder};
use crate::threads::crew;
use rayon::prelude::*;
use std::cell::RefCell;
use std::fmt;

/// Tasks per pool thread, so threads that finish early take work from slow ones.
const TASKS_PER_THREAD: usize = 4;

/// The least work of a task of [`multiply_all`], in rows times their tokens and one: 16 rows of a
/// token.
const TASK_WORK: usize = 32;

/// Tasks of [`multiply_all`] per thread of the crew, so threads that finish early take from slow ones.
const CREW_TASKS_PER_THREAD: usize = 16;

thread_local! {
    /// A decoded row, reused across products on this thread.
    static ROW: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Tokens as a matrix multiplies them: quantized to 8 bits where its kind has an integer product,
/// else as they are.
#[derive(Debug)]
pub enum Tokens<'x> {
    Quantized(Vec<Q8Token>),
    Floats(&'x [f32]),
}

/// A matrix's products with tokens, a row's products together in `out`.
pub struct Job<'m, 't, 'o> {
    pub matrix: Matrix<'m>,
    pub tokens: &'t Tokens<'t>,
    pub out: &'o mut [f32],
}

/// Fills each job's `out` as [`Matrix::products`] does from its first row, the rows of all the
/// jobs spread over the engine's [`crew`] as one piece of work.
pub fn multiply_all(jobs: Vec<Job>) {
    multiply_all_beside(jobs, || ());
}

/// [`multiply_all`], the crew starting on the jobs while the calling thread runs `beside`, as
/// [`Crew::for_each_beside`](crate::threads::Crew::for_each_beside) runs it; gives what `beside`
/// gives.
pub fn multiply_all_beside<R>(jobs: Vec<Job>, beside: impl FnOnce() -> R) -> R {
    let jobs: Vec<Job> = jobs.into_iter().filter(|job| !job.out.is_empty()).collect();
    let tokens = |job: &Job| job.out.len() / job.matrix.rows();
    let split = Split::new(jobs.iter().map(|job| (job.matrix.rows(), tokens(job))));
    let mut tasks = Vec::new();
    let matrices: Vec<(Matrix, &Tokens, usize)> = (jobs.into_iter().enumerate())
        .map(|(j, job)| {
            let rows_per_task = split.rows(tokens(&job));
            let per_row = tokens(&job);
            let parts = job.out.chunks_mut(rows_per_task * per_row).enumerate();
            tasks.extend(parts.map(|(task, out)| (j, task * rows_per_task, out)));
            (job.matrix, job.tokens, per_row)
        })
        .collect();
    // Tasks stay small, as each is read from the cache of the thread that made it.
    let task = |(j, first, out): (usize, usize, &mut [f32])| {
        let (matrix, tokens, per_row) = matrices[j];
        let rows = out.len() / per_row;
        probes::rows_start(first, rows, rows * matrix.layout.row_bytes);
        matrix.products(first, tokens, out);
        probes::rows_done(first);
    };
    crew().for_each_beside(tasks, task, beside)
}

/// How a multiply over the [`crew`] cuts its matrices' rows into tasks: about
/// [`CREW_TASKS_PER_THREAD`] for each of the crew's threads, each of at least [`TASK_WORK`].
#[derive(Clone, Copy, Debug)]
pub struct Split {
    per_task: usize,
}

impl Split {
    /// The split of matrices of `rows` rows, each multiplying `tokens` tokens, as one piece of work.
    pub fn new(matrices: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let total: usize = (matrices.into_iter())
            .map(|(rows, tokens)| rows * row_work(tokens))
            .sum();
        let per_task = total.div_ceil(crew().threads() * CREW_TASKS_PER_THREAD);
        Split {
            per_task: per_task.max(TASK_WORK),
        }
    }

    /// The rows of a task of a matrix multiplying `tokens` tokens.
    #[must_use]
    pub fn rows(self, tokens: usize) -> usize {
        (self.per_task / row_work(tokens)).max(1)
    }
}

/// A row's work: it grows with its tokens, and decoding the row costs about one token's more.
fn row_work(tokens: usize) -> usize {
    tokens + 1
}

/// `rows` rows of `cols` values, each row a run of whole blocks of one type.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    layout: Layout,
    bytes: &'a [u8],
}

/// How a matrix's rows are laid out in its bytes, and how they multiply.
#[derive(Clone, Copy)]
struct Layout {
    kind: WeightType,
    decode: Decode,
    product: Option<Product>,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

/// Why bytes do not form a matrix.
#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    #[error("{0} values cannot be decoded")]
    Unsupported(GgmlType),
    #[error("expected {expected} dimensions, found {found:?}")]
    Dimensions { expected: usize, found: Vec<u64> },
    #[error("rows of {cols} {kind} values are not whole blocks")]
    Blocks { kind: GgmlType, cols: u64 },
    #[error("{bytes} bytes do not hold {dims:?} {kind} values")]
    Length {
        kind: GgmlType,
        dims: Vec<u64>,
        bytes: usize,
    },
}

impl<'a> Matrix<'a> {
    /// The matrix in `bytes`, a 2-D tensor of `kind` whose rows are ggml's innermost dimension.
    ///
    /// # Errors
    ///
    /// [`MatrixError`] when `kind` has no decoder or `dims` do not describe `bytes`.
    pub fn new(kind: GgmlType, dims: &[u64], bytes: &'a [u8]) -> Result<Self, MatrixError> {
        let &[cols, rows] = dims else {
            return Err(MatrixError::Dimensions {
                expected: 2,
                found: dims.to_vec(),
            });
        };
        Self::tall(kind, dims, cols, rows, 1, bytes).map(|(matrix, _)| matrix)
    }

    /// The matrices of a 3-D tensor of `kind`, one per index of ggml's outermost dimension.
    ///
    /// # Errors
    ///
    /// [`MatrixError`] when `kind` has no decoder or `dims` do not describe `bytes`.
    pub fn stack(kind: GgmlType, dims: &[u64], bytes: &'a [u8]) -> Result<Vec<Self>, MatrixError> {
        let &[cols, rows, count] = dims else {
            return Err(MatrixError::Dimensions {
                expected: 3,
                found: dims.to_vec(),
            });
        };
        let (all, rows) = Self::tall(kind, dims, cols, rows, count, bytes)?;
        Ok(all
            .bytes
            .chunks_exact(rows * all.layout.row_bytes)
            .map(|bytes| Self {
                layout: Layout { rows, ..all.layout },
                bytes,
            })
            .collect())
    }

    /// `count` matrices of `rows` rows as one, checked against the tensor's `dims` and `bytes`;
    /// with the rows of each.
    fn tall(
        kind: GgmlType,
        dims: &[u64],
        cols: u64,
        rows: u64,
        count: u64,
        bytes: &'a [u8],
    ) -> Result<(Self, usize), MatrixError> {
        let weights = WeightType::of(kind).ok_or(MatrixError::Unsupported(kind))?;
        let layout = kind.layout().ok_or(MatrixError::Unsupported(kind))?;
        let blocks = usize::try_from(cols)
            .ok()
            .filter(|&cols| cols > 0 && cols.is_multiple_of(layout.block))
            .ok_or(MatrixError::Blocks { kind, cols })?
            / layout.block;
        let length = || MatrixError::Length {
            kind,
            dims: dims.to_vec(),
            bytes: bytes.len(),
        };
        let positive = |n: u64| usize::try_from(n).ok().filter(|&n| n > 0);
        let (rows, count) = positive(rows).zip(positive(count)).ok_or_else(length)?;
        let row_bytes = blocks * layout.bytes;
        let total = rows.checked_mul(count).ok_or_else(length)?;
        if total.checked_mul(row_bytes) != Some(bytes.len()) {
            return Err(length());
        }
        let all = Self {
            layout: Layout {
                kind: weights,
                decode: decoder(weights),
                // Tokens quantize in whole blocks of `int8::BLOCK` values.
                product: int8::product(weights)
                    .filter(|_| (blocks * layout.block).is_multiple_of(int8::BLOCK)),
                rows: total,
                cols: blocks * layout.block,
                row_bytes,
            },
            bytes,
        };
        Ok((all, rows))
    }

    /// How many outputs a token gets.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.layout.rows
    }

    /// How many inputs a token gives.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.layout.cols
    }

    /// The type of the matrix's values.
    #[must_use]
    pub fn kind(&self) -> WeightType {
        self.layout.kind
    }

    /// The matrix's rows as they are stored, one after another.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Decodes row `row` into `out`.
    ///
    /// # Panics
    ///
    /// When `row` is out of range or `out` does not hold `cols` values.
    pub fn row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.layout.rows, "row {row} of {}", self.layout.rows);
        assert_eq!(
            out.len(),
            self.layout.cols,
            "a row holds {} values",
            self.layout.cols
        );
        let start = row * self.layout.row_bytes;
        (self.layout.decode)(&self.bytes[start..start + self.layout.row_bytes], out);
    }

    /// Reads row `row`'s bytes into memory, a byte of each page it spans.
    pub fn touch_row(&self, row: usize) {
        let bytes = &self.bytes[row * self.layout.row_bytes..][..self.layout.row_bytes];
        let pages = bytes.iter().step_by(host::page()).chain(bytes.last());
        std::hint::black_box(pages.fold(0_u8, |sum, byte| sum ^ byte));
    }

    /// Multiplies each token in `x`, `cols` values each, by the matrix into `out`, `rows` each;
    /// the rows are spread over the global thread pool. Kinds with an integer product multiply
    /// the tokens quantized to 8 bits.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` does not hold one output per token.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        assert!(
            x.len().is_multiple_of(self.layout.cols),
            "tokens of {}",
            self.layout.cols
        );
        let tokens = x.len() / self.layout.cols;
        assert_eq!(out.len(), tokens * self.layout.rows, "{tokens} outputs");
        probes::matrix_start(
            self.layout.rows,
            self.layout.cols,
            tokens,
            self.layout.rows * self.layout.row_bytes,
        );
        if tokens == 1 {
            self.by_row(x, out);
        } else {
            let mut by_row = vec![0.0; out.len()];
            self.by_row(x, &mut by_row);
            for (r, products) in by_row.chunks_exact(tokens).enumerate() {
                for (t, &product) in products.iter().enumerate() {
                    out[t * self.layout.rows + r] = product;
                }
            }
        }
        probes::matrix_done(self.layout.rows);
    }

    /// The tokens of `x`, `cols` values each, as [`Matrix::products`] takes them.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    #[must_use]
    pub fn prepare<'x>(&self, x: &'x [f32]) -> Tokens<'x> {
        let cols = self.layout.cols;
        assert!(x.len().is_multiple_of(cols), "tokens of {cols}");
        if self.layout.product.is_some() {
            let token = |x| Q8Token::of(self.layout.kind, x);
            Tokens::Quantized(x.chunks_exact(cols).map(token).collect())
        } else {
            Tokens::Floats(x)
        }
    }

    /// Fills `out` with the products of the rows from `first` on with each of `tokens`, a row's
    /// products together, as many rows as `out` holds.
    ///
    /// # Panics
    ///
    /// When `tokens` were prepared for a kind that multiplies otherwise, or the rows run past
    /// the matrix's.
    pub fn products(&self, first: usize, tokens: &Tokens, out: &mut [f32]) {
        let (cols, row_bytes) = (self.layout.cols, self.layout.row_bytes);
        let count = match tokens {
            Tokens::Quantized(tokens) => tokens.len(),
            Tokens::Floats(x) => x.len() / cols,
        };
        assert!(
            first + out.len() / count <= self.layout.rows,
            "rows of the matrix"
        );
        let rows = out.chunks_exact_mut(count).enumerate();
        match (self.layout.product, tokens) {
            (Some(product), Tokens::Quantized(tokens)) => {
                for (i, out) in rows {
                    let r = first + i;
                    product(&self.bytes[r * row_bytes..(r + 1) * row_bytes], tokens, out);
                }
            }
            (None, Tokens::Floats(x)) => ROW.with_borrow_mut(|row| {
                row.resize(cols, 0.0);
                for (i, out) in rows {
                    self.row(first + i, row);
                    for (out, token) in out.iter_mut().zip(x.chunks_exact(cols)) {
                        *out = dot(row, token);
                    }
                }
            }),
            _ => panic!("tokens prepared for a {} matrix", self.layout.kind),
        }
    }

    /// Fills `out` with each row's products, one per token.
    fn by_row(&self, x: &[f32], out: &mut [f32]) {
        let tokens = self.prepare(x);
        self.in_tasks(x.len() / self.layout.cols, out, |first, products| {
            self.products(first, &tokens, products);
        });
    }

    /// Fills `out`, `tokens` products per row, in tasks of consecutive rows, each filled by
    /// `products` from its first row.
    fn in_tasks(
        &self,
        tokens: usize,
        out: &mut [f32],
        products: impl Fn(usize, &mut [f32]) + Sync,
    ) {
        let rows_per_task = self
            .layout
            .rows
            .div_ceil(rayon::current_num_threads() * TASKS_PER_THREAD);
        out.par_chunks_mut(rows_per_task * tokens)
            .enumerate()
            .for_each(|(task, out)| {
                let (first, count) = (task * rows_per_task, out.len() / tokens);
                probes::rows_start(first, count, count * self.layout.row_bytes);
                products(first, out);
                probes::rows_done(first);
            });
    }
}

impl fmt::Debug for Matrix<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matrix")
            .field("kind", &self.layout.kind)
            .field("rows", &self.layout.rows)
            .field("cols", &self.layout.cols)
            .finish_non_exhaustive()
    }
}
