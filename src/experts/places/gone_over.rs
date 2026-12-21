//! The bytes each card goes over for the experts a layer picked.

#[cfg(test)]
mod tests;

use crate::experts::{ExpertId, Picked};
use crate::gpu::Bytes;

/// The bytes each of `cards` cards goes over for a layer's `picked` experts, each run by the pass's card `here` where
/// that runs it, else by the first that does; `told` bytes stand for those of `here` where given.
pub(super) fn by_card(
    picked: &[Picked],
    cards: usize,
    here: usize,
    told: Option<Bytes>,
    runs: impl Fn(usize, ExpertId) -> bool,
    needs: impl Fn(ExpertId) -> Bytes,
) -> Vec<Bytes> {
    let mut over = vec![Bytes(0); cards];
    for &Picked { expert, tokens, .. } in picked {
        let first = || (0..cards).find(|&card| runs(card, expert));
        let card = Some(here).filter(|&card| runs(card, expert)).or_else(first);
        if let Some(bytes) = card.and_then(|card| over.get_mut(card)) {
            bytes.0 += tokens.0 as usize * needs(expert).0;
        }
    }
    if let (Some(told), Some(bytes)) = (told, over.get_mut(here)) {
        *bytes = told;
    }
    over
}
