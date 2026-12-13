//! Which of two versions of the code under comparison runs, so that one process times both on one
//! loaded model: the code under comparison takes its B version where [`b`] holds.

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, Ordering};

/// One of the two versions a comparison runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    A,
    B,
}

/// Whether version B runs.
static B: AtomicBool = AtomicBool::new(false);

/// Whether the code under comparison takes its B version.
#[must_use]
pub fn b() -> bool {
    B.load(Ordering::Relaxed)
}

/// Runs `variant` from now on.
pub fn set(variant: Variant) {
    B.store(variant == Variant::B, Ordering::Relaxed);
}

/// `pairs` pairs of one A and one B, each pair starting with the version the pair before ended
/// with, so that a drift over the pairs weighs on both versions alike.
pub fn alternating(pairs: usize) -> impl Iterator<Item = Variant> {
    (0..pairs).flat_map(|pair| match pair % 2 {
        0 => [Variant::A, Variant::B],
        _ => [Variant::B, Variant::A],
    })
}
