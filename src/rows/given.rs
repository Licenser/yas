//! What launches read of a few picks among their arguments, which spares the picks a copy to the GPU.

#[cfg(test)]
mod tests;

use crate::gpu::{DeviceRepr, View};
use crate::quant::Rounding;

/// Most picks a launch takes among its arguments, the kernels' `GIVEN_PICKS`.
pub(crate) const GIVEN_PICKS: usize = 64;

/// What is no pick, the kernels' `NO_PICK`.
const NO_PICK: u8 = 255;

/// The rounding of a row that takes every one its launch writes, the kernels' `EVERY`.
const EVERY: u8 = 2;

/// The weight of each of a launch's rows, and the rounding of those that take one alone, as the kernels' `GivenRows`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GivenRows {
    weights: [f32; GIVEN_PICKS],
    taken: [u8; GIVEN_PICKS],
}

// SAFETY: numbers alone, laid out as the kernels' `GivenRows`.
unsafe impl DeviceRepr for GivenRows {}

impl GivenRows {
    /// Those of `weights`, each row with its rounding of `roundings` where there are some; none where they are too many.
    pub(crate) fn of(
        weights: impl IntoIterator<Item = f32>,
        roundings: impl IntoIterator<Item = Rounding>,
    ) -> Option<Self> {
        let mut rows = Self {
            weights: [0.0; GIVEN_PICKS],
            taken: [EVERY; GIVEN_PICKS],
        };
        fill(&mut rows.weights, weights)?;
        fill(&mut rows.taken, roundings.into_iter().map(|by| by as u8))?;
        Some(rows)
    }
}

/// Each token's picks in the order they add up, as the kernels' `GivenOrder`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GivenOrder {
    picks: [u8; GIVEN_PICKS],
}

// SAFETY: numbers alone, laid out as the kernels' `GivenOrder`.
unsafe impl DeviceRepr for GivenOrder {}

impl GivenOrder {
    /// That of `order`, [`u32::MAX`] for no pick; none where it is too long or names a row past those a place can.
    pub(crate) fn of(order: impl IntoIterator<Item = u32>) -> Option<Self> {
        let mut picks = [NO_PICK; GIVEN_PICKS];
        let mut places = picks.iter_mut();
        for pick in order {
            let place = places.next()?;
            if pick != u32::MAX {
                *place = u8::try_from(pick).ok().filter(|&pick| pick != NO_PICK)?;
            }
        }
        Some(Self { picks })
    }
}

/// Writes `values` to the start of `to`; none where it is too short.
fn fill<T>(to: &mut [T], values: impl IntoIterator<Item = T>) -> Option<()> {
    let mut to = to.iter_mut();
    for value in values {
        *to.next()? = value;
    }
    Some(())
}

/// The weight of each row that a launch activates.
pub(crate) enum RowWeights<'w> {
    /// On the GPU.
    Sent(View<'w, f32>),
    /// Of so many rows, among the launch's arguments.
    Given(&'w GivenRows, usize),
}

impl RowWeights<'_> {
    /// How many rows there are.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Sent(weights) => weights.len(),
            Self::Given(_, rows) => *rows,
        }
    }
}

impl<'w> From<&'w View<'_, f32>> for RowWeights<'w> {
    fn from(weights: &'w View<'_, f32>) -> Self {
        Self::Sent(weights.slice(..))
    }
}

/// The rows of picks that each token adds up, in order.
pub(crate) enum PickOrder<'o> {
    /// On the GPU.
    Sent(View<'o, u32>),
    /// Of so many places, among the launch's arguments.
    Given(&'o GivenOrder, usize),
}

impl PickOrder<'_> {
    /// How many places for picks the tokens have.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Sent(picks) => picks.len(),
            Self::Given(_, places) => *places,
        }
    }
}

impl<'o> From<&'o View<'_, u32>> for PickOrder<'o> {
    fn from(picks: &'o View<'_, u32>) -> Self {
        Self::Sent(picks.slice(..))
    }
}
