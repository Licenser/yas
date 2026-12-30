//! The first rows of a model's output in two bits, by which a draft's head finds the few ids whose
//! rows it multiplies as they are; or those rows as they are, where they are in STQ or EXL3.

#[cfg(test)]
mod tests;

use super::head_ids::HeadIds;
use crate::gpu::{Buffer, Gpu, GpuError, GpuMatrix, Slice, Tokens};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::rounding::to_q2_0;
use crate::quant::{TURNED, WeightType};
use crate::rows::{Likeliest, RowKernels};
use crate::weights::{LowRank, Weights};

/// The ids a rough head reads: the vocabulary's first.
// TODO: as many as pay on the model's card: 16,384 more take 14 us a draft (A40, 2,048 values a row).
pub const ROUGH_IDS: usize = 65_536;

/// The output's first rows on the model's GPU, in `Q2_0` or as they are in STQ or EXL3.
#[derive(Debug)]
pub struct RoughHead(GpuMatrix);

/// The rough logits of some tokens, with what a change to the output adds to them.
pub(crate) struct Scored {
    /// A row of logits a token.
    pub logits: Buffer<f32>,
    pub change: Option<Lowered>,
}

/// What of a change to an output tells the logits of the candidates of a [`Scored`].
pub(crate) struct Lowered {
    /// Its rows of the ids that the rough logits are of.
    pub first: GpuMatrix,
    /// What those multiply, a row a token.
    pub x: Buffer<f32>,
}

/// A matrix whose products are a token's logits, or add to them.
pub(crate) struct Named<'m> {
    /// Its rows of the ids that the rough logits are of.
    pub first: &'m GpuMatrix,
    /// Its rows of the later ids, then room for those of the candidates.
    pub rows: &'m mut GpuMatrix,
    /// What its rows multiply for the token.
    pub x: Tokens<'m>,
}

impl RoughHead {
    /// Rounds the `first` rows of `output`, below any change to it, onto `gpu`, before the matrix is
    /// placed; none where [`rounded`] gives none.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn of(gpu: &Gpu, output: &Weights, first: usize) -> Result<Option<Self>, GpuError> {
        let rounded = rounded_weights(output, first);
        let placed = rounded.map(|rows| gpu.matrix(&in_two_bits(&rows, output.cols())));
        Ok(placed.transpose()?.map(Self))
    }

    /// [`RoughHead::of`], or the `first` rows as they are of an output in STQ or EXL3.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn or_exact(gpu: &Gpu, output: &Weights, first: usize) -> Result<Option<Self>, GpuError> {
        // TODO: keep `Q2_0` of such rows too, which multiplies 65,536 in 212 us where EXL3 takes 298 (RTX 2080 Ti).
        let matrix = output.unchanged().mapped();
        match matrix.and_then(|matrix| matrix.first_runs(first)) {
            Some(rows) => Ok(Some(Self(gpu.matrix(&rows)?))),
            None => Self::of(gpu, output, first),
        }
    }

    /// Whether its products are the output's own.
    #[must_use]
    pub fn is_exact(&self) -> bool {
        self.0.is_in_stq()
    }

    /// The ids of the rows of a sequence's drafts that holds nothing yet.
    #[must_use]
    pub fn head_ids(&self) -> HeadIds {
        HeadIds::in_runs(self.ids(), if self.is_exact() { TURNED } else { 1 })
    }

    /// How many ids it reads.
    #[must_use]
    pub fn ids(&self) -> usize {
        self.0.rows()
    }

    /// The products of each token of `x` with its rows.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn apply(&self, gpu: &Gpu, x: Tokens<'_>) -> Result<Buffer<f32>, GpuError> {
        products(gpu, &self.0, x)
    }

    /// The rough logits of the tokens of `x`, with what a `change` to the output adds to each.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the change is not on the GPU, or `x` is in f16 alone beside one.
    pub(crate) fn score(
        &self,
        kernels: &RowKernels,
        change: Option<&LowRank>,
        x: Tokens<'_>,
    ) -> Result<Scored, GpuError> {
        let gpu = kernels.gpu;
        let mut logits = self.apply(gpu, x)?;
        let Some(change) = change else {
            return Ok(Scored {
                logits,
                change: None,
            });
        };
        let rows = change.rows_on(gpu).expect("a change on the GPU");
        let first = rows.first_rows(self.ids());
        let first = first.expect("a change's rows lie one after another");
        let x = change.lowered_on_gpu(gpu, x)?;
        let added = products(gpu, &first, Tokens::Floats(&x))?;
        kernels.add(&mut logits, &added)?;
        let change = Some(Lowered { first, x });
        Ok(Scored { logits, change })
    }
}

/// The products of each token of `x` with the rows of `matrix`.
pub(super) fn products(
    gpu: &Gpu,
    matrix: &GpuMatrix,
    x: Tokens<'_>,
) -> Result<Buffer<f32>, GpuError> {
    let tokens = x.len() / matrix.cols();
    // SAFETY: `apply` writes every product.
    let mut products = unsafe { gpu.unwritten::<f32>(tokens * matrix.rows()) }?;
    matrix.apply(gpu, x, &mut products)?;
    Ok(products)
}

/// The likeliest id by the sum of the products of `parts`, among the candidates that the rough
/// `logits` name and the later ids; its chance takes the others by their rough logits.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot do the work.
///
/// # Panics
///
/// When there is no part, or one has not a row for each logit and room for the candidates'.
pub(crate) fn likeliest<'m>(
    kernels: &RowKernels,
    logits: &Slice<f32>,
    parts: impl IntoIterator<Item = Named<'m>>,
) -> Result<Likeliest, GpuError> {
    let gpu = kernels.gpu;
    let mut summed: Option<(Buffer<u64>, Buffer<f32>)> = None;
    for Named { first, rows, x } in parts {
        let keys = kernels.candidate_rows(logits, first, rows)?;
        let products = products(gpu, rows, x)?;
        match &mut summed {
            Some((_, sum)) => kernels.add(sum, &products)?,
            None => summed = Some((keys, products)),
        }
    }
    let (keys, exact) = summed.expect("a part");
    kernels.likeliest_candidate(logits, &keys, &exact)
}

/// [`rounded`] of the matrix of `output` below any change to it, which is not yet placed.
fn rounded_weights(output: &Weights, first: usize) -> Option<Vec<u8>> {
    match output.unchanged() {
        Weights::Mapped(matrix) => rounded(matrix, first),
        Weights::Made(made) => made.read(|matrix| rounded(&matrix, first)),
        Weights::Changed(_) | Weights::Host(_) | Weights::Gpu(..) => None,
    }
}

/// The `first` rows of `matrix` in `Q2_0`; none where it has fewer rows, rows that are no whole
/// blocks, or a type that takes no more memory.
fn rounded(matrix: &Matrix, first: usize) -> Option<Vec<u8>> {
    let (layout, kind) = (NumberFormat::Q2_0.layout(), WeightType::of(matrix.kind())?);
    let (rows, cols) = (matrix.rows(), matrix.cols());
    if rows < first || !cols.is_multiple_of(layout.block) {
        return None;
    }
    let bytes = matrix.size().0 / rows * first;
    let mut rounded = vec![0; first * cols / layout.block * layout.bytes];
    if rounded.len() >= bytes {
        return None;
    }
    to_q2_0(kind, &matrix.blocks()[..bytes], &mut rounded).expect("rows of whole blocks");
    Some(rounded)
}

/// The matrix of `rows` in `Q2_0`, `cols` values each.
fn in_two_bits(rows: &[u8], cols: usize) -> Matrix<'_> {
    let layout = NumberFormat::Q2_0.layout();
    let count = rows.len() / layout.bytes * layout.block / cols;
    let dims = [cols, count].map(|n| u64::try_from(n).expect("a matrix's sides fit in u64"));
    Matrix::new(NumberFormat::Q2_0, &dims, rows).expect("whole rows")
}
