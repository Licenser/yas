//! What the GPUs told of their clocks and power while passes ran.

#[cfg(test)]
mod tests;

use crate::gpu::{During, Ordinal, Watch};
use serde::Serialize;
use std::ops::Range;
use std::time::{Duration, Instant};

/// What a GPU told meanwhile.
#[derive(Debug, Serialize)]
pub(super) struct OnGpu {
    gpu: Ordinal,
    #[serde(flatten)]
    during: During,
}

/// The time of passes that `took` so long until their `end`.
pub(super) fn span(end: Instant, took: Duration) -> Range<Instant> {
    end.checked_sub(took).unwrap_or(end)..end
}

/// What each GPU told of the time of passes that `took` so long until their `end`.
pub(super) fn told(watch: &Watch, end: Instant, took: Duration) -> Vec<OnGpu> {
    let told = watch.during(&span(end, took)).into_iter();
    told.map(|(gpu, during)| OnGpu { gpu, during }).collect()
}
