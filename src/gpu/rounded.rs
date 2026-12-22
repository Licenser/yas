//! What there is for each rounding of tokens to int8 that matrices multiplied together take.

use super::GpuMatrix;
use crate::quant::Rounding;

/// Something for each rounding that is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EachRounding<T> {
    plain: Option<T>,
    rotated: Option<T>,
}

/// The roundings that are taken.
pub(crate) type Roundings = EachRounding<()>;

impl Roundings {
    /// Those that `matrices` take.
    pub(crate) fn taken_by<'m>(matrices: impl IntoIterator<Item = &'m GpuMatrix>) -> Self {
        Self::among(matrices.into_iter().map(GpuMatrix::rounding))
    }

    /// Those among `roundings`.
    pub(crate) fn among(roundings: impl IntoIterator<Item = Rounding>) -> Self {
        let mut taken = Self {
            plain: None,
            rotated: None,
        };
        for rounding in roundings {
            match rounding {
                Rounding::Plain => taken.plain = Some(()),
                Rounding::Rotated => taken.rotated = Some(()),
            }
        }
        taken
    }

    /// What `make` gives for each.
    ///
    /// # Errors
    ///
    /// The first of `make`'s.
    pub(crate) fn each<T, E>(
        self,
        mut make: impl FnMut(Rounding) -> Result<T, E>,
    ) -> Result<EachRounding<T>, E> {
        let mut of = |taken: Option<()>, rounding| taken.map(|()| make(rounding)).transpose();
        Ok(EachRounding {
            plain: of(self.plain, Rounding::Plain)?,
            rotated: of(self.rotated, Rounding::Rotated)?,
        })
    }
}

impl<T> EachRounding<T> {
    /// What there is for `rounding`.
    ///
    /// # Panics
    ///
    /// When it is not taken.
    pub(crate) fn get(&self, rounding: Rounding) -> &T {
        match rounding {
            Rounding::Plain => self.plain.as_ref(),
            Rounding::Rotated => self.rotated.as_ref(),
        }
        .expect("a rounding that is taken")
    }
}
