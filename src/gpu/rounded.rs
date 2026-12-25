//! What there is for each rounding of tokens to int8 that matrices multiplied together take.

use super::GpuMatrix;
use crate::quant::Rounding;
use std::ops::BitOr;

/// Something for each rounding that is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EachRounding<T> {
    plain: Option<T>,
    rotated: Option<T>,
}

/// The roundings that are taken.
pub(crate) type Roundings = EachRounding<()>;

impl Roundings {
    pub(crate) const NONE: Self = Self {
        plain: None,
        rotated: None,
    };

    /// Those that `matrices` take, of which some may take none.
    pub(crate) fn taken_by<'m>(matrices: impl IntoIterator<Item = &'m GpuMatrix>) -> Self {
        Self::among(matrices.into_iter().filter_map(GpuMatrix::rounding))
    }

    /// Those among `roundings`.
    pub(crate) fn among(roundings: impl IntoIterator<Item = Rounding>) -> Self {
        let mut taken = Self::NONE;
        for rounding in roundings {
            match rounding {
                Rounding::Plain => taken.plain = Some(()),
                Rounding::Rotated => taken.rotated = Some(()),
            }
        }
        taken
    }

    /// Whether more than one is taken.
    pub(crate) fn several(self) -> bool {
        self.plain.is_some() && self.rotated.is_some()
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

impl BitOr for Roundings {
    type Output = Self;

    /// Those that either takes.
    fn bitor(self, other: Self) -> Self {
        Self {
            plain: self.plain.or(other.plain),
            rotated: self.rotated.or(other.rotated),
        }
    }
}

impl<T> EachRounding<T> {
    /// What there is for the plain rounding alone.
    pub(crate) fn plain(plain: Option<T>) -> Self {
        Self {
            plain,
            rotated: None,
        }
    }

    /// What `make` makes of what there is for each.
    pub(crate) fn map<S>(self, make: impl Fn(T) -> S) -> EachRounding<S> {
        EachRounding {
            plain: self.plain.map(&make),
            rotated: self.rotated.map(&make),
        }
    }

    /// What there is for the plain rounding and for the rotated one.
    pub(crate) fn both_mut(&mut self) -> [Option<&mut T>; 2] {
        [self.plain.as_mut(), self.rotated.as_mut()]
    }

    /// What there is for `rounding`, where it is taken.
    pub(crate) fn find(&self, rounding: Rounding) -> Option<&T> {
        match rounding {
            Rounding::Plain => self.plain.as_ref(),
            Rounding::Rotated => self.rotated.as_ref(),
        }
    }

    /// What there is for `rounding`.
    ///
    /// # Panics
    ///
    /// When it is not taken.
    pub(crate) fn get(&self, rounding: Rounding) -> &T {
        self.find(rounding).expect("a rounding that is taken")
    }
}
