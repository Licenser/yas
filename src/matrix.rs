//! Weight matrices as model files store them, and their products with activations.

mod resident;
#[cfg(test)]
mod tests;

pub use resident::{Region, Resident, Space};

use crate::gpu::Bytes;
use crate::host;
use crate::model_files::{NumberFormat, Order};
use crate::ops::dots;
use crate::probes;
use crate::quant::int8::{self, Products, Q8Blocks, Q8Token};
use crate::quant::stq::{self, Code, Stq, StqError};
use crate::quant::{Decode, TURNED, WeightType, decoder_of};
use crate::quickest::{Compared, Quickest};
use crate::threads::crew;
use crate::tokens::TokenCount;
use half::f16;
use serde::Serialize;
use std::borrow::Cow;
use std::cell::RefCell;
use std::fmt;
use std::mem;
use std::ops::Range;
use std::ptr;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// The least work of a task of rows, as [`row_work`] counts it: 8 KiB that a token reads, beside
/// which handing a thread the task takes little.
const TASK_WORK: usize = 16 << 10;

/// Tasks of rows for each thread of the crew, so threads that finish early take from slow ones.
const TASKS_PER_THREAD: usize = 16;

/// The most work of a task's rows of one matrix, where an equal split's is less: 128 KiB a token reads.
// TODO: timed on a Threadripper 3960X alone; a CPU whose cores read faster may gain from more.
const SHARE_WORK: usize = 256 << 10;

/// Whether a product is the quicker over the [`crew`] or on the calling thread alone, by the type of
/// its matrix and the bytes it reads. A row's products are the same either way.
static SPREAD: Mutex<Vec<(NumberFormat, Quickest<2>)>> = Mutex::new(Vec::new());

/// The way of [`SPREAD`] that takes the calling thread alone.
const ALONE: usize = 1;

/// The threads that multiply a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Threads {
    Crew,
    /// The calling thread alone.
    Alone,
}

/// A product on the host with a matrix of a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct HostProduct {
    #[serde(rename = "type")]
    pub kind: NumberFormat,
    /// The matrix's bytes for each token, and once more.
    pub bytes: Bytes,
}

/// The latest times of the products on the host, of every type and size that was timed.
#[must_use]
pub fn compared() -> Vec<Compared<HostProduct, Threads>> {
    let types = SPREAD.lock().unwrap_or_else(PoisonError::into_inner);
    let of = |kind, bytes| HostProduct {
        kind,
        bytes: Bytes(bytes),
    };
    (types.iter())
        .flat_map(|&(kind, ref ways)| {
            ways.compared([Threads::Crew, Threads::Alone], move |bytes| {
                of(kind, bytes)
            })
        })
        .collect()
}

/// Rows that are decoded for one token at once, few enough that a core's cache holds them.
const AT_ONCE: usize = 4;

thread_local! {
    /// The decoded rows, reused across products on this thread.
    static DECODED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Tokens as a matrix multiplies them: quantized to 8 bits where its kind has an integer product,
/// rotated and scaled for the one matrix where that is in STQ or EXL3, else as they are.
#[derive(Debug)]
pub enum Tokens<'x> {
    Quantized(Vec<Q8Token>),
    Rotated(stq::Tokens),
    Floats(&'x [f32]),
}

impl Tokens<'_> {
    /// How many tokens of `cols` values there are.
    fn count(&self, cols: usize) -> usize {
        match self {
            Self::Quantized(tokens) => tokens.len(),
            Self::Rotated(tokens) => tokens.count(),
            Self::Floats(x) => x.len() / cols,
        }
    }
}

/// How a multiply or a look-up over the [`crew`] cuts its matrices' rows into tasks.
#[derive(Clone, Copy, Debug)]
pub struct Split {
    threads: usize,
    /// The work of a task of an equal split into [`TASKS_PER_THREAD`], at least [`TASK_WORK`].
    per_task: usize,
}

impl Split {
    /// The split of `matrices`, each beside how many tokens it multiplies, as one piece of work.
    pub fn new<'m>(matrices: impl IntoIterator<Item = (Matrix<'m>, TokenCount)>) -> Self {
        let total: usize = (matrices.into_iter())
            .map(|(matrix, tokens)| matrix.rows() * row_work(&matrix, tokens))
            .sum();
        Self::of(total, crew().threads())
    }

    /// The rows of a task of decoding `rows` rows of `table`, which multiply no token.
    #[must_use]
    pub fn decoding(table: &Table, rows: usize) -> usize {
        let split = Self::of(rows * table.row_bytes, crew().threads());
        (split.per_task / table.row_bytes).max(1)
    }

    /// The split over `threads` threads of `total` work, as [`row_work`] counts it.
    fn of(total: usize, threads: usize) -> Self {
        let per_task = total.div_ceil(threads * TASKS_PER_THREAD).max(TASK_WORK);
        Split { threads, per_task }
    }

    /// Each task's matrix and rows, whole runs of those that are summed together.
    #[must_use]
    pub fn cut(self, matrices: &[(Matrix, TokenCount)]) -> Vec<(usize, Range<usize>)> {
        let work =
            |(matrix, tokens): &(Matrix, TokenCount)| matrix.rows() * row_work(matrix, *tokens);
        let mut left: usize = matrices.iter().map(work).sum();
        let mut tasks = Vec::new();
        for (at, (matrix, tokens)) in matrices.iter().enumerate() {
            let work = row_work(matrix, *tokens);
            let mut first = 0;
            while first < matrix.rows() {
                let rows = (self.share(left) / work).max(1);
                let rows = rows.next_multiple_of(matrix.layout.summed());
                let rows = rows.min(matrix.rows() - first);
                tasks.push((at, first..first + rows));
                first += rows;
                left -= rows * work;
            }
        }
        tasks
    }

    /// The next task's work: a thread's share of what is `left`, within limits (guided scheduling).
    fn share(self, left: usize) -> usize {
        let least = (self.per_task / 4).max(TASK_WORK);
        (left / self.threads).clamp(least, self.per_task.max(SHARE_WORK))
    }
}

/// How many tasks a piece of work is shared in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tasks(pub(crate) usize);

/// The tasks that the crew's threads share a piece of work in.
pub(crate) fn tasks() -> Tasks {
    Tasks(crew().threads() * TASKS_PER_THREAD)
}

/// The work of a row of `matrix`: its bytes for each of `tokens` tokens, and once more to decode it.
fn row_work(matrix: &Matrix, tokens: TokenCount) -> usize {
    matrix.layout.row_bytes() * (tokens.0 as usize + 1)
}

/// `rows` rows of `cols` values to decode, each row a run of whole blocks of one type.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    kind: NumberFormat,
    decode: Decode,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    bytes: &'a [u8],
}

/// Weights that multiply tokens: the rows of a [`Table`], or a matrix in STQ or EXL3.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    layout: Layout,
    bytes: &'a [u8],
    /// The scales of a matrix in STQ or EXL3 while they lie apart from its tiles, as in a file.
    scales: &'a [u8],
    order: Order,
}

/// The shape of a matrix and how its bytes hold its weights.
#[derive(Clone, Copy)]
struct Layout {
    rows: usize,
    cols: usize,
    form: Form,
}

/// How a matrix holds its weights.
#[derive(Clone, Copy)]
enum Form {
    /// Row after row, each decoded and multiplied by itself.
    Rows(Rows),
    /// In STQ or EXL3: its tiles, then the scales of its columns and of its rows.
    Stq(Code),
}

/// How a matrix's rows are laid out in its bytes, and how they multiply.
#[derive(Clone, Copy)]
struct Rows {
    kind: WeightType,
    decode: Decode,
    products: Option<Products>,
    row_bytes: usize,
}

impl Layout {
    /// The memory a matrix laid out so takes.
    fn size(&self) -> Bytes {
        Bytes(match self.form {
            Form::Rows(rows) => self.rows * rows.row_bytes,
            Form::Stq(code) => code.matrix_bytes([self.rows, self.cols]).iter().sum(),
        })
    }

    /// The bytes of a row, its share of them where rows lie together.
    fn row_bytes(&self) -> usize {
        self.size().0 / self.rows
    }

    /// How many rows are summed together, from a multiple of as many on.
    fn summed(&self) -> usize {
        match self.form {
            Form::Rows(_) => 1,
            Form::Stq(_) => stq::SUMMED,
        }
    }

    /// The matrix laid out so in `bytes`, where it was placed.
    fn placed(self, bytes: &[u8]) -> Matrix<'_> {
        Matrix {
            layout: self,
            bytes,
            scales: &[],
            order: Order::Blocks,
        }
    }
}

/// Why bytes do not form a table or a matrix.
#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    #[error("{0} values cannot be decoded")]
    Unsupported(NumberFormat),
    #[error("{0} values are looked up, not multiplied")]
    LookedUp(NumberFormat),
    #[error("expected {expected} dimensions, found {found:?}")]
    Dimensions { expected: usize, found: Vec<u64> },
    #[error("rows of {cols} {kind} values are not whole blocks")]
    Blocks { kind: NumberFormat, cols: u64 },
    #[error("{bytes} bytes do not hold {dims:?} {kind} values")]
    Length {
        kind: NumberFormat,
        dims: Vec<u64>,
        bytes: usize,
    },
    #[error(transparent)]
    Stq(#[from] StqError),
}

impl<'a> Table<'a> {
    /// The table in `bytes`, a 2-D tensor of `kind` whose rows are ggml's innermost dimension, or a
    /// single row.
    ///
    /// # Errors
    ///
    /// [`MatrixError`] when `kind` has no decoder or `dims` do not describe `bytes`.
    pub fn new(kind: NumberFormat, dims: &[u64], bytes: &'a [u8]) -> Result<Self, MatrixError> {
        let (cols, rows) = match *dims {
            [cols] => (cols, 1),
            [cols, rows] => (cols, rows),
            _ => {
                return Err(MatrixError::Dimensions {
                    expected: 2,
                    found: dims.to_vec(),
                });
            }
        };
        Self::tall(kind, dims, cols, rows, 1, bytes).map(|(table, _)| table)
    }

    /// `count` tables of `rows` rows as one, checked against the tensor's `dims` and `bytes`;
    /// with the rows of each.
    fn tall(
        kind: NumberFormat,
        dims: &[u64],
        cols: u64,
        rows: u64,
        count: u64,
        bytes: &'a [u8],
    ) -> Result<(Self, usize), MatrixError> {
        let decode = decoder_of(kind).ok_or(MatrixError::Unsupported(kind))?;
        let layout = kind.layout();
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
            kind,
            decode,
            rows: total,
            cols: blocks * layout.block,
            row_bytes,
            bytes,
        };
        Ok((all, rows))
    }

    /// How many rows it holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// How many values a row holds.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The table of its `rows` alone.
    ///
    /// # Panics
    ///
    /// When it holds fewer.
    pub(crate) fn part(&self, rows: Range<usize>) -> Self {
        let bytes = rows.start * self.row_bytes..rows.end * self.row_bytes;
        Self {
            rows: rows.len(),
            bytes: &self.bytes[bytes],
            ..*self
        }
    }

    /// The table's rows as they are stored, one after another.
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
        assert!(row < self.rows, "row {row} of {}", self.rows);
        self.decode_row(self.row_bytes(row), out);
    }

    /// Decodes `bytes`, a row as the table stores it, into `out`.
    ///
    /// # Panics
    ///
    /// When `out` does not hold `cols` values.
    pub(crate) fn decode_row(&self, bytes: &[u8], out: &mut [f32]) {
        assert_eq!(out.len(), self.cols, "a row holds {} values", self.cols);
        (self.decode)(bytes, out);
    }

    /// How many bytes a row takes.
    pub(crate) fn row_len(&self) -> usize {
        self.row_bytes
    }

    /// Reads row `row`'s bytes into memory, a byte of each page it spans.
    pub fn touch_row(&self, row: usize) {
        let bytes = self.row_bytes(row);
        let pages = bytes.iter().step_by(host::page()).chain(bytes.last());
        std::hint::black_box(pages.fold(0_u8, |sum, byte| sum ^ byte));
    }

    /// Row `row` as it is stored.
    pub(crate) fn row_bytes(&self, row: usize) -> &'a [u8] {
        &self.bytes[row * self.row_bytes..][..self.row_bytes]
    }
}

impl<'a> Matrix<'a> {
    /// The matrix in `bytes`, a 2-D tensor of `kind` whose rows are ggml's innermost dimension.
    ///
    /// # Errors
    ///
    /// As [`Table::new`], and [`MatrixError::LookedUp`] for a `kind` that only tables hold.
    pub fn new(kind: NumberFormat, dims: &[u64], bytes: &'a [u8]) -> Result<Self, MatrixError> {
        Table::new(kind, dims, bytes).and_then(Self::of)
    }

    /// The matrix of `kind` that a file holds in `bytes`, whose blocks lie in `order`: it multiplies once it is placed.
    ///
    /// # Errors
    ///
    /// As [`Matrix::new`], and [`MatrixError::Length`] when no expert of such matrices takes as many bytes.
    pub fn ordered(
        order: Order,
        kind: NumberFormat,
        dims: &[u64],
        bytes: &'a [u8],
    ) -> Result<Self, MatrixError> {
        let Some((of, [rows, cols])) = order.of_expert() else {
            let matrix = Self::new(kind, dims, bytes)?;
            return Ok(Self { order, ..matrix });
        };
        let fits = kind == of && *dims == [cols as u64, rows as u64];
        if !fits || !order.may_take(bytes.len()) {
            return Err(MatrixError::Length {
                kind,
                dims: dims.to_vec(),
                bytes: bytes.len(),
            });
        }
        let matrix = Self::of(Table {
            kind,
            decode: decoder_of(kind).ok_or(MatrixError::Unsupported(kind))?,
            rows,
            cols,
            row_bytes: order.placed(bytes.len()) / rows,
            bytes,
        })?;
        Ok(Self { order, ..matrix })
    }

    /// The matrix in `order` of the expert whose file holds all its matrices in `bytes`.
    #[cfg(test)]
    pub(crate) fn of_expert(order: Order, bytes: &'a [u8]) -> Result<Self, MatrixError> {
        let (kind, [rows, cols]) = order.of_expert().expect("an expert's order");
        Self::ordered(order, kind, &[cols as u64, rows as u64], bytes)
    }

    /// The matrix of `rows` rows of `cols` weights in STQ or EXL3 whose file holds its `tiles` and, elsewhere, the
    /// `scales` of its columns and then of its rows.
    ///
    /// # Errors
    ///
    /// [`MatrixError::Stq`] when they are not those of such a matrix.
    pub fn stq(
        code: impl Into<Code>,
        [cols, rows]: [usize; 2],
        tiles: &'a [u8],
        scales: &'a [u8],
    ) -> Result<Self, MatrixError> {
        let code = code.into();
        stq_of(code, [rows, cols], tiles, scales)?;
        let form = Form::Stq(code);
        Ok(Self {
            layout: Layout { rows, cols, form },
            bytes: tiles,
            scales,
            order: Order::Blocks,
        })
    }

    /// Its first `rows` rows, of a matrix in STQ or EXL3 that has them, where they are whole runs of [`TURNED`]: the
    /// tiles of a run and the scales lie behind those of the runs before.
    #[must_use]
    pub fn first_runs(&self, rows: usize) -> Option<Self> {
        let Form::Stq(code) = self.layout.form else {
            return None;
        };
        let cols = self.layout.cols;
        let whole = (1..=self.layout.rows).contains(&rows) && rows.is_multiple_of(TURNED);
        let [tiles, scales] = code.matrix_bytes([rows, cols]);
        let form = Form::Stq(code);
        whole.then(|| Self {
            layout: Layout { rows, cols, form },
            bytes: &self.bytes[..tiles],
            scales: &self.scales[..scales],
            order: self.order,
        })
    }

    /// How the blocks of its rows lie in its bytes.
    #[must_use]
    pub fn order(&self) -> Order {
        self.order
    }

    /// Its bytes as they lie where it is placed.
    ///
    /// # Panics
    ///
    /// As [`Matrix::write_blocks`].
    pub(crate) fn blocks(&self) -> Cow<'a, [u8]> {
        if self.order == Order::Blocks && self.scales.is_empty() {
            return Cow::Borrowed(self.bytes);
        }
        let mut blocks = vec![0; self.size().0];
        self.write_blocks(&mut blocks);
        Cow::Owned(blocks)
    }

    /// The bytes of a matrix that was placed, whose blocks lie one after another.
    ///
    /// # Panics
    ///
    /// When they do not.
    pub(crate) fn placed_bytes(&self) -> &'a [u8] {
        assert_eq!(self.order, Order::Blocks, "a matrix that was placed");
        self.bytes()
    }

    /// Writes its bytes as they lie where it is placed into `out`, which is as long.
    ///
    /// # Panics
    ///
    /// When it is packed in bytes that do not hold an expert.
    pub(crate) fn write_blocks(&self, out: &mut [u8]) {
        let (blocks, scales) = out.split_at_mut(self.order.placed(self.bytes.len()));
        (self.order.lay(self.bytes, blocks)).expect("the bytes of an expert");
        scales.copy_from_slice(self.scales);
    }

    /// The matrices of a 3-D tensor of `kind`, one per index of ggml's outermost dimension.
    ///
    /// # Errors
    ///
    /// As [`Table::new`], and [`MatrixError::LookedUp`] for a `kind` that only tables hold.
    pub fn stack(
        kind: NumberFormat,
        dims: &[u64],
        bytes: &'a [u8],
    ) -> Result<Vec<Self>, MatrixError> {
        let &[cols, rows, count] = dims else {
            return Err(MatrixError::Dimensions {
                expected: 3,
                found: dims.to_vec(),
            });
        };
        let (all, rows) = Table::tall(kind, dims, cols, rows, count, bytes)?;
        let all = Self::of(all)?;
        let layout = Layout { rows, ..all.layout };
        let each = all.bytes.chunks_exact(layout.size().0);
        Ok(each.map(|bytes| layout.placed(bytes)).collect())
    }

    /// The matrix of `table`'s rows.
    fn of(table: Table<'a>) -> Result<Self, MatrixError> {
        let Table {
            kind,
            decode,
            rows,
            cols,
            row_bytes,
            bytes,
        } = table;
        let kind = WeightType::of(kind).ok_or(MatrixError::LookedUp(kind))?;
        let form = Form::Rows(Rows {
            kind,
            decode,
            // Tokens quantize in whole blocks of `int8::BLOCK` values.
            products: int8::product(kind).filter(|_| cols.is_multiple_of(int8::BLOCK)),
            row_bytes,
        });
        Ok(Layout { rows, cols, form }.placed(bytes))
    }

    /// The matrix's rows, to decode.
    ///
    /// # Panics
    ///
    /// When it is in STQ or EXL3, whose rows decode together.
    #[must_use]
    pub fn table(&self) -> Table<'a> {
        debug_assert_eq!(self.order, Order::Blocks, "rows of blocks");
        let Form::Rows(rows) = self.layout.form else {
            panic!("a {} matrix has no rows of its own", self.kind());
        };
        Table {
            kind: rows.kind.format(),
            decode: rows.decode,
            rows: self.layout.rows,
            cols: self.layout.cols,
            row_bytes: rows.row_bytes,
            bytes: self.bytes,
        }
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

    /// The format of the matrix's values.
    #[must_use]
    pub fn kind(&self) -> NumberFormat {
        match self.layout.form {
            Form::Rows(rows) => rows.kind.format(),
            Form::Stq(code) => code.into(),
        }
    }

    /// The matrix's bytes as they are stored.
    ///
    /// # Panics
    ///
    /// When they lie in several parts of a file.
    #[must_use]
    pub fn bytes(&self) -> &'a [u8] {
        assert!(self.scales.is_empty(), "a matrix in one part");
        self.bytes
    }

    /// The parts of a file that hold the matrix, which lie back to back once it is placed.
    pub fn parts(&self) -> impl Iterator<Item = &'a [u8]> + use<'a> {
        let parts = [self.bytes, self.scales].into_iter();
        parts.filter(|part| !part.is_empty())
    }

    /// The parts of a file that hold `matrices`, an expert's, each once where they are packed together.
    pub(crate) fn parts_of<'m>(
        matrices: impl IntoIterator<Item = &'m Self>,
    ) -> impl Iterator<Item = &'a [u8]>
    where
        'a: 'm,
    {
        let mut last: Option<&[u8]> = None;
        let parts = matrices.into_iter().flat_map(Self::parts);
        parts.filter(move |&part| !last.replace(part).is_some_and(|last| ptr::eq(last, part)))
    }

    /// The memory it takes where it is placed.
    #[must_use]
    pub fn size(&self) -> Bytes {
        self.layout.size()
    }

    /// The matrix's rows in BF16, where it holds f32 values that are all values of BF16 too.
    #[must_use]
    pub fn in_bf16(&self) -> Option<Vec<u8>> {
        if self.kind() != NumberFormat::F32 {
            return None;
        }
        let mut halves = Vec::with_capacity(self.rows() * self.cols());
        for row in self.bytes.chunks_exact(self.layout.row_bytes()) {
            let (values, _) = row.as_chunks::<4>();
            // BF16 is the upper half of an f32.
            if values.iter().fold(0, |low, [a, b, ..]| low | a | b) != 0 {
                return None;
            }
            halves.extend(values.iter().map(|&[.., c, d]| [c, d]));
        }
        Some(halves.into_flattened())
    }

    /// Decodes row `row` into `out`.
    ///
    /// # Panics
    ///
    /// As [`Table::row`].
    pub fn row(&self, row: usize, out: &mut [f32]) {
        self.table().row(row, out);
    }

    /// Multiplies each token in `x`, `cols` values each, by the matrix into `out`, `rows` each;
    /// the rows are spread over the engine's [`crew`]. Kinds with an integer product multiply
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
        probes::matrix_start(self.layout.rows, self.layout.cols, tokens, self.size().0);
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
        match self.layout.form {
            Form::Stq(code) => Tokens::Rotated(self.as_stq(code).prepare(x)),
            Form::Rows(rows) if rows.products.is_some() => {
                let token = |x| Q8Token::of(rows.kind, x);
                Tokens::Quantized(x.chunks_exact(cols).map(token).collect())
            }
            Form::Rows(_) => Tokens::Floats(x),
        }
    }

    /// Room for `tokens` tokens that several threads round in blocks, where it takes them so.
    #[must_use]
    pub fn prepared_in_blocks(&self, tokens: TokenCount) -> Option<Q8Blocks> {
        let blocks = self.layout.cols / int8::BLOCK;
        match self.layout.form {
            Form::Rows(rows) if rows.products.is_some() => {
                Some(Q8Blocks::new(rows.kind, blocks, tokens))
            }
            // TODO: STQ and floats in blocks too; one thread still prepares them whole.
            _ => None,
        }
    }

    /// Whether it multiplies tokens as they are prepared for `other`.
    #[must_use]
    pub fn reads_as(&self, other: &Self) -> bool {
        match (self.layout.form, other.layout.form) {
            (Form::Rows(rows), Form::Rows(others)) => rows.kind == others.kind,
            _ => false,
        }
    }

    /// Its tiles and scales, those of a matrix in STQ or EXL3 whose tiles are in `code`.
    fn as_stq(&self, code: Code) -> Stq<'a> {
        let sides = [self.layout.rows, self.layout.cols];
        let [tiles, _] = code.matrix_bytes(sides);
        let (tiles, scales) = match self.scales {
            [] => self.bytes.split_at(tiles),
            scales => (self.bytes, scales),
        };
        stq_of(code, sides, tiles, scales).expect("a matrix's own tiles and scales")
    }

    /// Fills `out` with the products of the rows from `first` on with each of `tokens`, a row's
    /// products together, as many rows as `out` holds.
    ///
    /// # Panics
    ///
    /// When `tokens` were prepared for a kind that multiplies otherwise, the rows run past the
    /// matrix's, or they are not whole runs of those that are finished together.
    pub fn products(&self, first: usize, tokens: &Tokens, out: &mut [f32]) {
        self.sums(first, tokens, out);
        self.finish(first, tokens.count(self.layout.cols), out);
    }

    /// How many rows, from a multiple of as many on, [`Matrix::finish`] makes products of together, where
    /// [`Matrix::sums`] gives none yet.
    #[must_use]
    pub fn finished(&self) -> Option<usize> {
        match self.layout.form {
            Form::Rows(_) => None,
            Form::Stq(_) => Some(TURNED),
        }
    }

    /// Makes the [`Matrix::sums`] in `out` of the rows from `first` on, `count` tokens a row, their products.
    ///
    /// # Panics
    ///
    /// When the rows run past the matrix's, or are not whole runs of those that are finished together.
    pub fn finish(&self, first: usize, count: usize, out: &mut [f32]) {
        if let Form::Stq(code) = self.layout.form {
            self.as_stq(code).finish(first, count, out);
        }
    }

    /// Fills `out` as [`Matrix::products`], but with sums where the rows are yet to be
    /// [finished](Matrix::finished).
    ///
    /// # Panics
    ///
    /// When `tokens` were prepared for a kind that multiplies otherwise, the rows run past the
    /// matrix's, or they are not whole runs of those that are summed together.
    pub fn sums(&self, first: usize, tokens: &Tokens, out: &mut [f32]) {
        let cols = self.layout.cols;
        let count = tokens.count(cols);
        assert!(
            first + out.len() / count <= self.layout.rows,
            "rows of the matrix"
        );
        let (products, row_bytes) = match (self.layout.form, tokens) {
            (Form::Stq(code), Tokens::Rotated(tokens)) => {
                return self.as_stq(code).sums(first, tokens, out);
            }
            (Form::Rows(rows), _) => (rows.products, rows.row_bytes),
            (Form::Stq(_), _) => panic!("tokens prepared for another matrix"),
        };
        match (products, tokens) {
            (Some(products), Tokens::Quantized(tokens)) => {
                let products = products.quickest(TokenCount::of(count));
                for (i, out) in out.chunks_exact_mut(count).enumerate() {
                    let r = first + i;
                    let row = &self.bytes[r * row_bytes..(r + 1) * row_bytes];
                    products.multiply(row, tokens, out);
                }
            }
            // TODO: multiply many tokens of f16 and BF16 rows in f16 where allowed, on CPUs with AVX512-FP16.
            // TODO: sum the products of BF16 rows by `vdpbf16ps` where a flag allows its rounding, on CPUs with AVX512-BF16.
            (None, Tokens::Floats(x)) => DECODED.with_borrow_mut(|decoded| {
                let together = if count == 1 { AT_ONCE } else { 1 };
                decoded.resize(together * cols, 0.0);
                for (i, out) in out.chunks_mut(together * count).enumerate() {
                    let decoded = &mut decoded[..out.len() / count * cols];
                    let rows = decoded.chunks_exact_mut(cols);
                    for (row, values) in (first + i * together..).zip(rows) {
                        self.row(row, values);
                    }
                    if count == 1 {
                        dots(x, decoded, out);
                    } else {
                        dots(decoded, x, out);
                    }
                }
            }),
            _ => panic!("tokens prepared for a {} matrix", self.kind()),
        }
    }

    /// Fills `out` with each row's products, one per token.
    fn by_row(&self, x: &[f32], out: &mut [f32]) {
        let count = x.len() / self.layout.cols;
        // TODO: round many tokens over the crew too; the calling thread does it alone.
        let tokens = self.prepare(x);
        if !crew().spreads() {
            self.products(0, &tokens, out);
            return;
        }
        let work = self.layout.rows * row_work(self, TokenCount::of(count));
        let run = self.learned(|quickest| quickest.pick(work));
        let started = run.timed.then(Instant::now);
        if run.way == ALONE {
            self.products(0, &tokens, out);
        } else {
            self.spread(count, &tokens, out);
        }
        if let Some(started) = started {
            let time = started.elapsed();
            self.learned(|quickest| quickest.learn(run, time));
        }
    }

    /// `ask` of what is learned of matrices of this type.
    fn learned<R>(&self, ask: impl FnOnce(&mut Quickest<2>) -> R) -> R {
        let mut types = SPREAD.lock().unwrap_or_else(PoisonError::into_inner);
        let kind = self.kind();
        let known = types.iter().position(|(known, _)| *known == kind);
        let at = known.unwrap_or_else(|| {
            types.push((kind, Quickest::default()));
            types.len() - 1
        });
        ask(&mut types[at].1)
    }

    /// Fills `out` with each row's products with `count` `tokens`, over the [`crew`].
    fn spread(&self, count: usize, tokens: &Tokens, out: &mut [f32]) {
        let each = TokenCount::of(count);
        let split = Split::new([(*self, each)]);
        let mut rest = &mut *out;
        let tasks = split.cut(&[(*self, each)]).into_iter().map(|(_, rows)| {
            let (out, after) = mem::take(&mut rest).split_at_mut(rows.len() * count);
            rest = after;
            (rows, out)
        });
        crew().for_each(tasks.collect(), |(rows, out)| {
            probes::rows_start(rows.start, rows.len(), rows.len() * self.layout.row_bytes());
            self.sums(rows.start, tokens, out);
            probes::rows_done(rows.start);
        });
        if let Some(rows) = self.finished() {
            let runs = out.chunks_mut(rows * count).enumerate();
            crew().for_each(runs.collect(), |(run, out)| {
                self.finish(run * rows, count, out);
            });
        }
    }
}

/// The matrix in STQ or EXL3 of `tiles` and of `scales`, those of its columns before those of its rows.
fn stq_of<'a>(
    code: Code,
    [rows, cols]: [usize; 2],
    tiles: &'a [u8],
    scales: &'a [u8],
) -> Result<Stq<'a>, StqError> {
    let (of_cols, of_rows) = scales.split_at(scales.len().min(cols * size_of::<f16>()));
    Stq::new(code, [rows, cols], tiles, [of_rows, of_cols])
}

impl fmt::Debug for Table<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Table")
            .field("kind", &self.kind)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for Matrix<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matrix")
            .field("kind", &self.kind())
            .field("rows", &self.layout.rows)
            .field("cols", &self.layout.cols)
            .finish_non_exhaustive()
    }
}
