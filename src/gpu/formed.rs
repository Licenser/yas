//! Tokens' rows in the forms that the products of them read.

use super::{Buffer, EachRounding, Gpu, GpuError, Roundings, Slice, Tokens, int8_row_bytes};
use crate::quant::Rounding;
use half::f16;
use std::ops::BitOr;

/// The forms in which products read tokens' rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Forms {
    pub floats: bool,
    pub halves: bool,
    pub int8: Roundings,
}

impl Forms {
    pub(crate) const NONE: Self = Self {
        floats: false,
        halves: false,
        int8: Roundings::NONE,
    };

    pub(crate) const FLOATS: Self = Self {
        floats: true,
        ..Self::NONE
    };

    pub(crate) const HALVES: Self = Self {
        halves: true,
        ..Self::NONE
    };

    /// Int8 rows by `rounding`.
    pub(crate) fn int8(rounding: Rounding) -> Self {
        Self {
            int8: Roundings::among([rounding]),
            ..Self::NONE
        }
    }
}

impl BitOr for Forms {
    type Output = Self;

    /// The forms that either reads.
    fn bitor(self, other: Self) -> Self {
        Self {
            floats: self.floats || other.floats,
            halves: self.halves || other.halves,
            int8: self.int8 | other.int8,
        }
    }
}

/// Tokens' rows on a GPU in the forms that what reads them takes.
#[derive(Debug)]
pub struct Formed {
    len: usize,
    pub(crate) floats: Option<Buffer<f32>>,
    pub(crate) halves: Option<Buffer<f16>>,
    pub(crate) int8: EachRounding<Buffer<u8>>,
}

impl Formed {
    /// Room for `tokens` rows of `cols` values in each of `forms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    ///
    /// # Safety
    ///
    /// The rows are written before they are read.
    pub(crate) unsafe fn unwritten(
        gpu: &Gpu,
        tokens: usize,
        cols: usize,
        forms: Forms,
    ) -> Result<Self, GpuError> {
        let len = tokens * cols;
        // SAFETY: the caller writes the rows before reading them.
        unsafe {
            Ok(Self {
                len,
                floats: forms.floats.then(|| gpu.unwritten(len)).transpose()?,
                halves: forms.halves.then(|| gpu.unwritten(len)).transpose()?,
                int8: (forms.int8).each(|_| gpu.unwritten(tokens * int8_row_bytes(cols)))?,
            })
        }
    }

    /// How many values the rows hold.
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// The rows in f32.
    ///
    /// # Panics
    ///
    /// When they were not made in f32.
    #[must_use]
    pub fn floats(&self) -> &Slice<f32> {
        self.floats.as_ref().expect("rows in f32")
    }

    /// The rows as products take them.
    #[must_use]
    pub const fn tokens(&self) -> Tokens<'_> {
        Tokens::Formed(self)
    }
}
