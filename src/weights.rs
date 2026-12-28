//! A matrix of a model's weights, kept where the model multiplies with it: in host memory or on a
//! GPU.

mod low_rank;
pub mod plan;
#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Forms, Gpu, GpuError, GpuMatrix, Tokens};
use crate::matrix::{Matrix, MatrixError, Resident};
use crate::model_files::{ModelFiles, NumberFormat, Unmade};
use crate::products;
use crate::quant::{Rounding, WeightType};
use std::ptr;

pub use low_rank::LowRank;

/// A matrix of weights, multiplied where it is kept.
#[derive(Debug)]
pub enum Weights<'a> {
    /// Rows in memory the process owns, which the CPU multiplies.
    Host(Resident),
    /// Rows still in the model's file, until a [`plan::Plan`] reads them into memory or onto a
    /// GPU.
    Mapped(Matrix<'a>),
    /// Rows to put together from the model's files once they are placed.
    Made(Made<'a>),
    /// A copy on a GPU, which multiplies tokens copied to it and copies the products back.
    Gpu(&'a Gpu, GpuMatrix),
    /// Weights whose products a low-rank change adds to.
    Changed(Box<Changed<'a>>),
}

/// A matrix that is put together from parts of a model's files.
#[derive(Clone, Copy, Debug)]
pub struct Made<'a> {
    kind: NumberFormat,
    cols: usize,
    rows: usize,
    from: Unmade<'a>,
}

impl<'a> Made<'a> {
    /// The matrix of `rows` rows of `cols` values of `kind` that `from` makes.
    ///
    /// # Errors
    ///
    /// [`MatrixError::Unsupported`] when no matrix is multiplied in `kind`.
    pub fn new(
        kind: NumberFormat,
        [cols, rows]: [usize; 2],
        from: Unmade<'a>,
    ) -> Result<Self, MatrixError> {
        WeightType::of(kind).ok_or(MatrixError::Unsupported(kind))?;
        Ok(Self {
            kind,
            cols,
            rows,
            from,
        })
    }

    /// What `read` makes of the matrix, put together for it.
    pub(crate) fn read<T>(&self, read: impl FnOnce(Matrix) -> T) -> T {
        let bytes = self.from.bytes();
        let dims = [self.cols as u64, self.rows as u64];
        read(Matrix::new(self.kind, &dims, &bytes).expect("bytes made of its shape"))
    }

    /// The matrix on `gpu`, or in memory without one.
    ///
    /// # Errors
    ///
    /// As [`Gpu::reserve`].
    pub(crate) fn place(&self, gpu: Option<&'a Gpu>) -> Result<Weights<'a>, GpuError> {
        self.read(|matrix| {
            Ok(match gpu {
                Some(gpu) => Weights::Gpu(gpu, gpu.matrix(&matrix)?),
                None => Weights::Host(Resident::copy(matrix)),
            })
        })
    }
}

/// Weights and the change that adds to their products.
#[derive(Debug)]
pub struct Changed<'a> {
    weights: Weights<'a>,
    change: LowRank<'a>,
}

/// Reads those of `weights` still in `files` into one region of memory, for what is made of them, and puts together
/// those yet to be made.
///
/// # Errors
///
/// As [`plan::Plan::read`].
pub(crate) fn read_in<'w, 'a: 'w>(
    files: &'a ModelFiles,
    weights: impl Iterator<Item = &'w mut Weights<'a>>,
) -> Result<(), plan::ReadError> {
    let mut mapped: Vec<(&mut Weights<'a>, Matrix<'a>)> = Vec::new();
    for weights in weights {
        if let Weights::Made(made) = weights {
            *weights = made.place(None).map_err(plan::ReadError::Gpu)?;
        } else if let Some(matrix) = weights.mapped() {
            mapped.push((weights, matrix));
        }
    }
    let mut plan = plan::Plan::new(files);
    plan.apart();
    let planned: Vec<_> = (mapped.iter())
        .map(|(_, matrix)| plan.memory(*matrix))
        .collect();
    let mut placed = plan.read()?;
    for ((weights, _), planned) in mapped.iter_mut().zip(planned) {
        **weights = placed.take(planned);
    }
    Ok(())
}

impl<'a> Weights<'a> {
    /// The weights with `change` added to their products.
    ///
    /// # Panics
    ///
    /// When `change` is for a matrix of another shape.
    #[must_use]
    pub fn changed(self, change: LowRank<'a>) -> Self {
        assert_eq!(
            change.shape(),
            (self.rows(), self.cols()),
            "a change of its shape"
        );
        Self::Changed(Box::new(Changed {
            weights: self,
            change,
        }))
    }

    /// Copies any change to the weights to `gpu`, or leaves it in memory without one; gives the
    /// weights it changes.
    pub(crate) fn place_change(
        &mut self,
        gpu: Option<&'a Gpu>,
    ) -> Result<&mut Weights<'a>, GpuError> {
        match self {
            Self::Changed(changed) => {
                if let Some(gpu) = gpu {
                    changed.change.place(gpu)?;
                }
                changed.weights.place_change(gpu)
            }
            weights => Ok(weights),
        }
    }

    /// The weights and the change to add to their products, where `gpu` holds both; else the weights
    /// whole.
    pub(crate) fn change_on(&self, gpu: &Gpu) -> (&Weights<'a>, Option<&LowRank<'a>>) {
        match self {
            Self::Changed(changed) if self.is_on(gpu) => (&changed.weights, Some(&changed.change)),
            weights => (weights, None),
        }
    }

    /// The weights below any change to them.
    pub(crate) fn unchanged(&self) -> &Weights<'a> {
        match self {
            Self::Changed(changed) => changed.weights.unchanged(),
            weights => weights,
        }
    }

    /// The matrix, while it is still in the model's file.
    #[must_use]
    pub fn mapped(&self) -> Option<Matrix<'a>> {
        match self {
            Self::Mapped(matrix) => Some(*matrix),
            Self::Host(_) | Self::Made(_) | Self::Gpu(..) | Self::Changed(_) => None,
        }
    }

    /// How many outputs a token gets.
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::Host(resident) => resident.matrix().rows(),
            Self::Mapped(matrix) => matrix.rows(),
            Self::Made(made) => made.rows,
            Self::Gpu(_, matrix) => matrix.rows(),
            Self::Changed(changed) => changed.weights.rows(),
        }
    }

    /// How many inputs a token gives.
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::Host(resident) => resident.matrix().cols(),
            Self::Mapped(matrix) => matrix.cols(),
            Self::Made(made) => made.cols,
            Self::Gpu(_, matrix) => matrix.cols(),
            Self::Changed(changed) => changed.weights.cols(),
        }
    }

    /// Writes the products of each token of `x` with every row into `out`, a token's outputs
    /// after another's.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` does not hold one output per row and token, the
    /// weights are still in the model's file, or the GPU fails.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Host(resident) => resident.matrix().apply(x, out),
            Self::Mapped(_) | Self::Made(_) => panic!("weights are placed before they multiply"),
            Self::Gpu(gpu, matrix) => {
                let input = gpu.upload(x).expect("the GPU takes the tokens");
                let mut products = gpu.zeros(out.len()).expect("the GPU holds the products");
                matrix
                    .apply(gpu, &input, &mut products)
                    .expect("the GPU multiplies");
                out.copy_from_slice(&gpu.download(&products).expect("the GPU gives the products"));
            }
            Self::Changed(changed) => {
                changed.weights.apply(x, out);
                changed.change.add_to(x, out);
            }
        }
    }

    /// The matrix that gives the products by itself, when it is in memory.
    #[must_use]
    pub fn resident(&self) -> Option<&Resident> {
        match self {
            Self::Host(resident) => Some(resident),
            Self::Mapped(_) | Self::Made(_) | Self::Gpu(..) | Self::Changed(_) => None,
        }
    }

    /// The matrix that gives the products by itself, when it is in memory.
    #[must_use]
    pub fn in_memory(&self) -> Option<Matrix<'_>> {
        match self {
            Self::Host(resident) => Some(resident.matrix()),
            Self::Mapped(_) | Self::Made(_) | Self::Gpu(..) | Self::Changed(_) => None,
        }
    }

    /// Whether the weights are on `gpu`, with any change to them.
    #[must_use]
    pub fn is_on(&self, gpu: &Gpu) -> bool {
        match self {
            Self::Gpu(on, _) => ptr::eq(*on, gpu),
            Self::Changed(changed) => changed.weights.is_on(gpu) && changed.change.is_on(gpu),
            Self::Host(_) | Self::Mapped(_) | Self::Made(_) => false,
        }
    }

    /// The matrix that gives the products by itself, when it is on `gpu`.
    #[must_use]
    pub fn matrix_on(&self, gpu: &Gpu) -> Option<&GpuMatrix> {
        match self {
            Self::Gpu(on, matrix) if ptr::eq(*on, gpu) => Some(matrix),
            _ => None,
        }
    }

    /// Whether the weights multiply `tokens` tokens on `gpu` in f16, reading tokens given in f16
    /// as they are.
    #[must_use]
    pub fn takes_halves(&self, gpu: &Gpu, tokens: usize) -> bool {
        (self.matrix_on(gpu)).is_some_and(|matrix| matrix.takes_halves(gpu, tokens))
    }

    /// Whether `gpu` holds the weights and multiplies them as floats.
    pub(crate) fn holds_floats(&self, gpu: &Gpu) -> bool {
        let (weights, _) = self.change_on(gpu);
        (weights.matrix_on(gpu)).is_some_and(|matrix| matrix.holds_floats(gpu))
    }

    /// Whether the weights multiply `tokens` tokens on `gpu` from their plain int8 rows.
    #[must_use]
    pub(crate) fn takes_int8(&self, gpu: &Gpu, tokens: usize) -> bool {
        self.rounding_on(gpu, tokens) == Some(Rounding::Plain)
    }

    /// The rounding of the int8 rows that the weights multiply `tokens` tokens from on `gpu`, where
    /// they do so.
    pub(crate) fn rounding_on(&self, gpu: &Gpu, tokens: usize) -> Option<Rounding> {
        let matrix = self.change_on(gpu).0.matrix_on(gpu)?;
        gpu.rounding_of(matrix.kind()?, matrix.cols(), tokens)
    }

    /// The forms in which [`Weights::apply_on_gpu`] reads `tokens` tokens on `gpu`.
    pub(crate) fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        let (weights, change) = self.change_on(gpu);
        let own = weights.matrix_on(gpu);
        let own = own.map_or(Forms::FLOATS, |matrix| matrix.reads(gpu, tokens));
        if change.is_some() {
            own | Forms::FLOATS
        } else {
            own
        }
    }

    /// The products of the tokens of `x`, which are on `gpu`, there: multiplied on `gpu` when the
    /// weights are on it, else where they are.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or the weights are still in the model's file, and as
    /// [`GpuMatrix::apply`] does; when `x` is in f16 alone and the weights are elsewhere.
    pub fn apply_on_gpu<'t>(
        &self,
        gpu: &Gpu,
        x: impl Into<Tokens<'t>>,
    ) -> Result<Buffer<f32>, GpuError> {
        let x = x.into();
        let tokens = x.len() / self.cols();
        assert_eq!(x.len(), tokens * self.cols(), "whole tokens");
        if self.change_on(gpu).1.is_some() {
            let [out] = products::of_each(gpu, [self], x)?;
            return Ok(out);
        }
        match self {
            Self::Gpu(on, matrix) if ptr::eq(*on, gpu) => {
                // SAFETY: `apply` writes every product.
                let mut out = unsafe { gpu.unwritten(tokens * self.rows()) }?;
                matrix.apply(gpu, x, &mut out)?;
                Ok(out)
            }
            weights => {
                let x = x.floats().expect("tokens in f32 for weights off the GPU");
                let mut out = vec![0.0; tokens * weights.rows()];
                weights.apply(&gpu.download(x)?, &mut out);
                gpu.upload(&out)
            }
        }
    }
}
