//! Products of attention heads that each have a matrix of their own.

#[cfg(test)]
mod tests;

use std::fmt;

use crate::gpu::{
    Buffer, FEW_TOKENS, FloatHeads, Forms, Gpu, GpuError, GpuMatrix, MatrixTable, Roundings,
    TokenPicks, Tokens, int8_row_bytes,
};
use crate::products;
use crate::threads::crew;
use crate::weights::Weights;

/// A matrix for each head, all of one shape.
#[derive(Debug)]
pub struct HeadMatrices<'a> {
    each: Vec<Weights<'a>>,
    /// Those on a GPU, for one launch to multiply all heads of a few tokens.
    table: Option<HeadTable>,
    /// The same where they are in floats.
    floats: Option<FloatHeads>,
}

/// The heads' matrices as a kernel picks among them.
struct HeadTable {
    matrices: MatrixTable,
    /// The picks by which each head takes its own, for one token, for two, and so on to [`FEW_TOKENS`].
    own: Vec<Buffer<u32>>,
}

impl fmt::Debug for HeadTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeadTable").finish_non_exhaustive()
    }
}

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
        Self {
            each: matrices,
            table: None,
            floats: None,
        }
    }

    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        self.each.iter_mut()
    }

    /// Has one launch on `gpu` multiply all heads of a few tokens from now on, where it holds the matrices and has a
    /// kernel for that.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold their table.
    ///
    /// # Panics
    ///
    /// When the heads do not fit in u32.
    pub fn ready_on(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let matrices = self.each.iter().map(|matrix| matrix.matrix_on(gpu));
        let Some(matrices) = matrices.collect::<Option<Vec<&GpuMatrix>>>() else {
            return Ok(());
        };
        self.floats = gpu.float_heads(&matrices)?;
        if matrices[0].is_in_stq() || !gpu.picks_among(&matrices) {
            return Ok(());
        }
        let heads = u32::try_from(matrices.len()).expect("heads fit in u32");
        let own = (1..=FEW_TOKENS).map(|tokens| {
            let picks: Vec<u32> = (0..tokens).flat_map(|_| 0..heads).collect();
            gpu.upload(&picks)
        });
        let matrices: Vec<Option<&GpuMatrix>> = matrices.into_iter().map(Some).collect();
        self.table = Some(HeadTable {
            matrices: gpu.matrix_table(&matrices)?,
            own: own.collect::<Result<_, _>>()?,
        });
        Ok(())
    }

    fn cols(&self) -> usize {
        self.each[0].cols()
    }

    fn rows(&self) -> usize {
        self.each[0].rows()
    }

    /// Multiplies each head of the tokens of `x`, a token's heads one after another, with its matrix into the same
    /// place of `out`.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` does not hold their products.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        let (heads, cols, rows) = (self.each.len(), self.cols(), self.rows());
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
        let all = crew().map(self.each.iter().enumerate().collect(), products);
        for (head, products) in all.into_iter().enumerate() {
            let (products, [row, token]) = match products {
                Ok(products) => (products, [tokens, 1]),
                Err((head, own)) => {
                    let mut products = vec![0.0; tokens * rows];
                    self.each[head].apply(&own, &mut products);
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

    /// The forms in which its matrices read `tokens` tokens on `gpu`.
    pub(crate) fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        let each: Vec<&Weights> = self.each.iter().collect();
        products::forms(gpu, &each, tokens)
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
    pub fn apply_on_gpu<'t>(
        &self,
        gpu: &Gpu,
        x: impl Into<Tokens<'t>>,
    ) -> Result<HeadProducts, GpuError> {
        let x = x.into();
        let floats = || x.floats().expect("heads in f32");
        let (heads, cols, rows) = (self.each.len(), self.cols(), self.rows());
        let tokens = x.len() / (heads * cols);
        assert_eq!(x.len(), tokens * heads * cols, "whole tokens");
        let matrices = self.each.iter().map(|matrix| matrix.matrix_on(gpu));
        let Some(matrices) = matrices.collect::<Option<Vec<&GpuMatrix>>>() else {
            let mut out = vec![0.0; tokens * heads * rows];
            self.apply(&gpu.download(floats())?, &mut out);
            return Ok(HeadProducts {
                rows: gpu.upload(&out)?,
                order: HeadOrder::ByToken,
            });
        };
        // SAFETY: each matrix's products write its rows for every token.
        let mut out = unsafe { gpu.unwritten::<f32>(tokens * heads * rows) }?;
        let few = (1..=FEW_TOKENS).contains(&tokens);
        if let Some(own) = self.floats.as_ref().filter(|_| few) {
            gpu.float_head_products(own, floats(), &mut out)?;
            return Ok(HeadProducts {
                rows: out,
                order: HeadOrder::ByToken,
            });
        }
        if let Some(table) = self.table.as_ref().filter(|_| few) {
            let roundings = Roundings::taken_by(matrices.iter().copied());
            let rounded = roundings.each(|rounding| x.int8_rows(gpu, cols, rounding))?;
            let own = TokenPicks {
                ids: &table.own[tokens - 1],
                tokens,
                per_row: 1,
                awaited: true,
                in_order: true,
            };
            let rounded = (&rounded, int8_row_bytes(cols));
            gpu.picked_int8_products(&table.matrices, own, rounded, 1, &mut out)?;
            return Ok(HeadProducts {
                rows: out,
                order: HeadOrder::ByToken,
            });
        }
        if gpu.multiplies_few(&matrices, tokens) {
            let roundings = Roundings::taken_by(matrices.iter().copied());
            let rounded = roundings.each(|rounding| x.int8_rows(gpu, cols, rounding))?;
            let (row, to) = (int8_row_bytes(cols), &mut out.slice_mut(..));
            gpu.few_int8_products(&matrices, &rounded, row, tokens, to)?;
            return Ok(HeadProducts {
                rows: out,
                order: HeadOrder::ByToken,
            });
        }
        let form = gpu.form(&matrices, tokens);
        let x = gpu.token_rows(&floats().slice(..), cols, tokens * heads, form)?;
        let spans: Vec<(usize, usize)> = (0..heads).map(|head| (head * tokens, tokens)).collect();
        // TODO: have the int8 tiles take rows of 192 columns, as the kernels of a few tokens do.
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
