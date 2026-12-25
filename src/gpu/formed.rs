//! Tokens' rows in the forms that the products of them read.

use super::{
    Buffer, Bytes, EachRounding, Gpu, GpuError, INT8_GROUP, Launch, Roundings, Slice, TokenFloats,
    Tokens, int8_row_bytes,
};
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

    /// Whether int8 rows rounded plainly are among them.
    pub(crate) fn plain(self) -> bool {
        self.int8.find(Rounding::Plain).is_some()
    }

    /// The bytes of `tokens` rows of `cols` values in each of the forms.
    pub(crate) fn bytes(self, tokens: usize, cols: usize) -> Bytes {
        let taken = |rounding| usize::from(self.int8.find(rounding).is_some());
        let int8 = taken(Rounding::Plain) + taken(Rounding::Rotated);
        let floats = usize::from(self.floats) * size_of::<f32>();
        let halves = usize::from(self.halves) * size_of::<f16>();
        Bytes(tokens * ((floats + halves) * cols + int8 * int8_row_bytes(cols)))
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

impl From<TokenFloats> for Formed {
    fn from(TokenFloats { floats, rounded }: TokenFloats) -> Self {
        Self {
            len: floats.len(),
            floats: Some(floats),
            halves: None,
            int8: EachRounding::plain(rounded),
        }
    }
}

impl Formed {
    /// Room for `tokens` rows of `cols` values in each of `forms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    ///
    /// # Panics
    ///
    /// When rows to round are not whole int8 groups.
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
        assert!(
            forms.int8 == Roundings::NONE || cols.is_multiple_of(INT8_GROUP),
            "whole groups"
        );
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

    /// Adds the places of the rows to `launch`: in f32, in f16, in int8 rounded plainly and rotated, null
    /// for each form they are not in.
    pub(crate) fn push_to<'a>(&'a mut self, launch: &mut Launch<'a>) {
        let [plain, rotated] = self.int8.both_mut();
        launch.arg(self.floats.as_mut()).arg(self.halves.as_mut());
        launch.arg(plain).arg(rotated);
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

    /// The rows in f32.
    ///
    /// # Panics
    ///
    /// When they were not made in f32.
    #[must_use]
    pub fn into_floats(self) -> Buffer<f32> {
        self.floats.expect("rows in f32")
    }

    /// The rows as products take them.
    #[must_use]
    pub const fn tokens(&self) -> Tokens<'_> {
        Tokens::Formed(self)
    }
}
