//! Where the tokens of a pass stand, by which their heads turn.

use crate::gpu::{Buffer, Gpu, GpuError, Slice};
use crate::lookup::given::Places;
use crate::rows::int;

/// [`Places`] on a GPU.
#[derive(Debug)]
pub enum Standing {
    Line(usize),
    /// A token's time, row and column after another's.
    Each(Buffer<u32>),
}

/// [`Standing`], as heads are prepared by it.
#[derive(Clone, Copy, Debug)]
pub enum At<'s> {
    Line(usize),
    /// So many positions apart, from the first on.
    Spaced {
        first: usize,
        apart: usize,
    },
    /// Every third pair of a head turns by the time, the row or the column.
    Each(&'s Slice<u32>),
}

impl Standing {
    /// `places`, for work on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take them.
    pub fn new(gpu: &Gpu, places: Places) -> Result<Self, GpuError> {
        Ok(match places {
            Places::Line(first) => Self::Line(first),
            Places::Each(places) => Self::Each(gpu.upload(places.as_flattened())?),
        })
    }

    #[must_use]
    pub fn at(&self) -> At<'_> {
        match self {
            Self::Line(first) => At::Line(*first),
            Self::Each(places) => At::Each(places),
        }
    }
}

impl<'s> At<'s> {
    /// The kernels' arguments: where the first of `count` tokens stands, how far apart they stand, and the places of each
    /// where they have their own.
    pub(super) fn arguments(self, count: usize) -> (i32, i32, Option<&'s Slice<u32>>) {
        match self {
            Self::Line(first) => (int(first), 1, None),
            Self::Spaced { first, apart } => (int(first), int(apart), None),
            Self::Each(places) => {
                assert!(places.len() >= 3 * count, "a place for each");
                (0, 1, Some(places))
            }
        }
    }
}
