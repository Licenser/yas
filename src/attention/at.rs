//! Where the tokens of a pass stand, by which their heads turn.

use crate::gpu::{Buffer, Gpu, GpuError, Slice};
use crate::lookup::given::{Given, Places};
use crate::rows::int;
use crate::tokens::Position;

/// How many of a head's pairs, from the first on, turn by its token's time, row and column in turn; the others turn by
/// its time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InTurn(pub usize);

impl InTurn {
    /// That of heads of `pairs` pairs, of which as many turn by the time, the row and the column as the first three of
    /// `sections` say; none where they are not the first ones in turn, or `sections` name more.
    #[must_use]
    pub fn of(sections: &[usize], pairs: usize) -> Option<Self> {
        let (sides, rest) = sections.split_at_checked(3)?;
        let in_turn = sides[1].saturating_mul(3).min(pairs);
        let [rows, columns] = [1, 2].map(|side| (in_turn + 2 - side) / 3);
        let takes = [pairs - rows - columns, rows, columns];
        (sides == takes && rest.iter().all(|&pairs| pairs == 0)).then_some(Self(in_turn))
    }
}

/// Where the tokens of a pass stand, and those that begin the groups which it completes: as [`Places`], or on a GPU.
#[derive(Debug)]
pub struct Stands<P = Places> {
    /// The row of the first token in what the layers keep.
    pub start: Position,
    pub tokens: P,
    pub groups: P,
}

impl Stands {
    /// Those of the `count` tokens from `start` on of a sequence with the rows of `given`, in groups of `ratio`.
    #[must_use]
    pub fn of(given: &Given, start: Position, count: usize, ratio: usize) -> Self {
        let first = start.0 as usize;
        let (done, seen) = (first / ratio, (first + count) / ratio);
        Self {
            start,
            tokens: given.places(first, count, 1),
            groups: given.places(done * ratio, seen - done, ratio),
        }
    }

    /// The same for work on `gpu` with heads that turn by them as `in_turn` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take them.
    pub fn on(self, gpu: &Gpu, in_turn: InTurn) -> Result<Stands<Standing>, GpuError> {
        let standing = |places| Standing::new(gpu, places, in_turn);
        Ok(Stands {
            start: self.start,
            tokens: standing(self.tokens)?,
            groups: standing(self.groups)?,
        })
    }
}

impl Stands<Standing> {
    /// Whether the tokens stand one after another, and so do the groups.
    #[must_use]
    pub const fn in_line(&self) -> bool {
        matches!(
            (&self.tokens, &self.groups),
            (Standing::Line(_), Standing::Line(_))
        )
    }
}

/// [`Places`] on a GPU, for heads whose pairs turn as they say.
#[derive(Debug)]
pub enum Standing {
    Line(usize),
    Each {
        /// A token's time, row and column after another's.
        places: Buffer<u32>,
        in_turn: InTurn,
    },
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
    Each {
        places: &'s Slice<u32>,
        in_turn: InTurn,
    },
}

impl Standing {
    /// `places`, for work on `gpu` with heads that turn by them as `in_turn` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot take them.
    pub fn new(gpu: &Gpu, places: Places, in_turn: InTurn) -> Result<Self, GpuError> {
        Ok(match places {
            Places::Line(first) => Self::Line(first),
            Places::Each(places) => Self::Each {
                places: gpu.upload(places.as_flattened())?,
                in_turn,
            },
        })
    }

    #[must_use]
    pub fn at(&self) -> At<'_> {
        match self {
            Self::Line(first) => At::Line(*first),
            Self::Each { places, in_turn } => At::Each {
                places,
                in_turn: *in_turn,
            },
        }
    }

    /// Those of the tokens past the first `skipped`, for work on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    pub fn past(&self, gpu: &Gpu, skipped: usize) -> Result<Self, GpuError> {
        Ok(match self {
            Self::Line(first) => Self::Line(first + skipped),
            Self::Each { places, in_turn } => Self::Each {
                places: gpu.suffix(places, 3 * skipped)?,
                in_turn: *in_turn,
            },
        })
    }

    /// As [`Standing::at`], those in a line `apart` positions after each other.
    #[must_use]
    pub fn spaced(&self, apart: usize) -> At<'_> {
        match self {
            Self::Line(first) => At::Spaced {
                first: *first,
                apart,
            },
            Self::Each { .. } => self.at(),
        }
    }
}

impl<'s> At<'s> {
    /// The kernels' arguments: where the first of `count` tokens stands, how far apart they stand, and the places of each
    /// where they have their own, with how many pairs turn by them in turn.
    pub(super) fn arguments(self, count: usize) -> (i32, i32, Option<&'s Slice<u32>>, i32) {
        match self {
            Self::Line(first) => (int(first), 1, None, 0),
            Self::Spaced { first, apart } => (int(first), int(apart), None, 0),
            Self::Each { places, in_turn } => {
                assert!(places.len() >= 3 * count, "a place for each");
                (0, 1, Some(places), int(in_turn.0))
            }
        }
    }
}
