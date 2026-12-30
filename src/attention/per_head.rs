//! Products of attention heads that each have a matrix of their own.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Gpu, GpuError, GpuMatrix, Roundings, Slice, int8_row_bytes};
use crate::threads::crew;
use crate::weights::Weights;

/// A matrix for each head, all of one shape.
#[derive(Debug)]
pub struct HeadMatrices<'a>(Vec<Weights<'a>>);

/// How the rows of tokens' heads follow each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadOrder {
    /// A token's heads one after another.
    ByToken,
    /// A head's tokens one after another.
    ByHead,
}

/// What the heads' matrices give on a GPU, a row for each head of each token.
#[derive(Debug)]
pub struct HeadProducts {
    pub rows: Buffer<f32>,
    pub order: HeadOrder,
}

impl HeadOrder {
    /// The rows from a head to the next and from a token to the next, of `heads` heads and `tokens` tokens.
    #[must_use]
    pub const fn strides(self, heads: usize, tokens: usize) -> [usize; 2] {
        match self {
            Self::ByToken => [1, heads],
            Self::ByHead => [tokens, 1],
        }
    }
}

impl<'a> HeadMatrices<'a> {
    /// # Panics
    ///
    /// When there is no matrix or they are not of one shape.
    #[must_use]
    pub fn new(matrices: Vec<Weights<'a>>) -> Self {
        let shape = |matrix: &Weights| [matrix.rows(), matrix.cols()];
        let first = matrices.first().map(shape).expect("a matrix for each head");
        assert!(
            matrices.iter().all(|matrix| shape(matrix) == first),
            "matrices of one shape"
        );
        Self(matrices)
    }

    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        self.0.iter_mut()
    }

    fn cols(&self) -> usize {
        self.0[0].cols()
    }

    fn rows(&self) -> usize {
        self.0[0].rows()
    }

    /// Multiplies each head of the tokens of `x`, a token's heads one after another, with its matrix into the same
    /// place of `out`.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` does not hold their products.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        let (heads, cols, rows) = (self.0.len(), self.cols(), self.rows());
        let tokens = x.len() / (heads * cols);
        assert_eq!(x.len(), tokens * heads * cols, "whole tokens");
        assert_eq!(out.len(), tokens * heads * rows, "a row for each head");
        let own = |head: usize| -> Vec<f32> {
            let its = x.chunks_exact(cols).skip(head).step_by(heads);
            its.flatten().copied().collect()
        };
        let products = |(head, matrix): (usize, &Weights)| {
            let own = own(head);
            let Some(matrix) = matrix.resident() else {
                return Err((head, own));
            };
            // A row's products of all tokens follow each other.
            let (matrix, mut products) = (matrix.matrix(), vec![0.0; tokens * rows]);
            matrix.products(0, &matrix.prepare(&own), &mut products);
            Ok(products)
        };
        let all = crew().map(self.0.iter().enumerate().collect(), products);
        for (head, products) in all.into_iter().enumerate() {
            let (products, [row, token]) = match products {
                Ok(products) => (products, [tokens, 1]),
                Err((head, own)) => {
                    let mut products = vec![0.0; tokens * rows];
                    self.0[head].apply(&own, &mut products);
                    (products, [1, rows])
                }
            };
            for t in 0..tokens {
                let to = &mut out[(t * heads + head) * rows..][..rows];
                for (r, to) in to.iter_mut().enumerate() {
                    *to = products[r * row + t * token];
                }
            }
        }
    }

    /// As [`HeadMatrices::apply`] on `gpu`, in the order that it multiplies as many tokens in.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    pub fn apply_on_gpu(&self, gpu: &Gpu, x: &Slice<f32>) -> Result<HeadProducts, GpuError> {
        let (heads, cols, rows) = (self.0.len(), self.cols(), self.rows());
        let tokens = x.len() / (heads * cols);
        assert_eq!(x.len(), tokens * heads * cols, "whole tokens");
        let matrices = self.0.iter().map(|matrix| matrix.matrix_on(gpu));
        let Some(matrices) = matrices.collect::<Option<Vec<&GpuMatrix>>>() else {
            let mut out = vec![0.0; tokens * heads * rows];
            self.apply(&gpu.download(x)?, &mut out);
            return Ok(HeadProducts {
                rows: gpu.upload(&out)?,
                order: HeadOrder::ByToken,
            });
        };
        // SAFETY: each matrix's products write its rows for every token.
        let mut out = unsafe { gpu.unwritten::<f32>(tokens * heads * rows) }?;
        if gpu.multiplies_few(&matrices, tokens) {
            let roundings = Roundings::taken_by(matrices.iter().copied());
            let rounded = roundings.each(|rounding| gpu.rounded(rounding, x, cols))?;
            let (row, to) = (int8_row_bytes(cols), &mut out.slice_mut(..));
            gpu.few_int8_products(&matrices, &rounded, row, tokens, to)?;
            return Ok(HeadProducts {
                rows: out,
                order: HeadOrder::ByToken,
            });
        }
        let form = gpu.form(&matrices, tokens);
        let x = gpu.token_rows(&x.slice(..), cols, tokens * heads, form)?;
        let spans: Vec<(usize, usize)> = (0..heads).map(|head| (head * tokens, tokens)).collect();
        // TODO: pad matrices of 192 columns to 256, as the int8 kernels take whole steps of 128.
        // TODO: have the kernels step over the other heads' rows in place of a list of 4 bytes a row.
        let row = |head: usize, token: usize| u32::try_from(token * heads + head);
        let listed = (0..heads).flat_map(|head| (0..tokens).map(move |token| row(head, token)));
        let listed: Vec<u32> = listed.collect::<Result<_, _>>().expect("rows fit in u32");
        gpu.grouped(&matrices, &spans, &x, Some(&listed), &mut out)?;
        // One token's heads follow each other either way.
        let order = match tokens {
            1 => HeadOrder::ByToken,
            _ => HeadOrder::ByHead,
        };
        Ok(HeadProducts { rows: out, order })
    }
}
