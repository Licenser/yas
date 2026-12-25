//! How often a model's routers picked each of its routed experts over some text.

#[cfg(test)]
mod tests;

use crate::experts::{ExpertId, Picks};
use std::iter;

/// The most picks a layer's counts sum to: those of about 175,000 single tokens.
const REMEMBERED: Picks = Picks(1 << 24);

/// Each layer's picks of each of its routed experts, as Maya records them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    experts: usize,
    picks: Vec<u32>,
}

/// Why bytes are not a profile.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error(
        "{bytes} bytes are not whole layers of {experts} experts' 4-byte counts, so it is of \
         another model"
    )]
    Shape { bytes: usize, experts: usize },
    #[error(
        "it counts {found} layers where the model has {layers}{}, so it is of another model",
        drafter(*.beside)
    )]
    Layers {
        found: usize,
        layers: usize,
        beside: Option<usize>,
    },
}

/// How many layers the drafter `beside` a model adds, as the rest of a sentence.
fn drafter(beside: Option<usize>) -> String {
    let layers = beside.filter(|layers| *layers > 0);
    layers.map_or_else(String::new, |layers| format!(" and its drafter {layers}"))
}

impl Profile {
    /// The profile in `bytes`: for each layer in turn, the picks of each of its `experts` as a
    /// little-endian `u32`.
    ///
    /// # Errors
    ///
    /// [`ProfileError::Shape`] when `bytes` are not whole layers.
    pub fn from_bytes(bytes: &[u8], experts: usize) -> Result<Self, ProfileError> {
        let (counts, rest) = bytes.as_chunks::<4>();
        if experts == 0 || !rest.is_empty() || counts.len() % experts != 0 {
            return Err(ProfileError::Shape {
                bytes: bytes.len(),
                experts,
            });
        }
        let picks = counts.iter().copied().map(u32::from_le_bytes).collect();
        Ok(Self { experts, picks })
    }

    /// The profile with room for the picks of at least `experts` a layer, none of those it did not count.
    #[must_use]
    pub fn widened(self, experts: usize) -> Self {
        if experts <= self.experts {
            return self;
        }
        let none = iter::repeat_n(0, experts - self.experts);
        let picks = self
            .rows()
            .flat_map(|row| row.iter().copied().chain(none.clone()));
        Self {
            experts,
            picks: picks.collect(),
        }
    }

    /// The profile of `rows`, each a layer's picks of each of its `experts`.
    pub(crate) fn of_rows<'r>(experts: usize, rows: impl IntoIterator<Item = &'r [u32]>) -> Self {
        let picks: Vec<u32> = rows.into_iter().flatten().copied().collect();
        debug_assert!(experts > 0 && picks.len().is_multiple_of(experts));
        Self { experts, picks }
    }

    /// Each layer's picks of each of its experts.
    pub(crate) fn rows(&self) -> impl Iterator<Item = &[u32]> {
        self.picks.chunks_exact(self.experts)
    }

    /// How many layers it counts the picks of.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.picks.len() / self.experts
    }

    /// Checks that it counts the picks of a model's `layers`, or those and after them the layers of
    /// the network that drafts for it: `beside` of them, or fewer than the model's while it is not
    /// known which network does.
    ///
    /// # Errors
    ///
    /// [`ProfileError::Layers`] when it counts other layers.
    pub fn fits(&self, layers: usize, beside: Option<usize>) -> Result<(), ProfileError> {
        let found = self.layers();
        let fits = match found.checked_sub(layers) {
            Some(0) => true,
            Some(more) => beside.map_or(more < layers, |beside| more == beside),
            None => false,
        };
        let unfit = || ProfileError::Layers {
            found,
            layers,
            beside,
        };
        fits.then_some(()).ok_or_else(unfit)
    }

    /// Adds `picks`, how often `layer` picked each of its experts, to the layer's counts, halved
    /// until they sum to at most what a layer remembers; the profile grows to hold `layer`, whose
    /// counts past its last expert stay zero.
    pub fn add(&mut self, layer: usize, picks: &[Picks]) {
        let end = (layer + 1) * self.experts;
        if self.picks.len() < end {
            self.picks.resize(end, 0);
        }
        let counts = &mut self.picks[end - self.experts..end];
        let sum = |(count, picks): (&u32, &Picks)| u64::from(*count) + u64::from(picks.0);
        let picks = picks.iter().chain(iter::repeat(&Picks(0)));
        let sums: Vec<u64> = counts.iter().zip(picks).map(sum).collect();
        halve(&sums, REMEMBERED, counts);
    }

    /// The profile with each layer's counts halved until they sum to at most `most`.
    #[must_use]
    pub fn within(mut self, most: Picks) -> Self {
        for counts in self.picks.chunks_exact_mut(self.experts) {
            let sums: Vec<u64> = counts.iter().copied().map(u64::from).collect();
            halve(&sums, most, counts);
        }
        self
    }

    /// `expert`'s share of the picks of `layer`, none in a layer without picks.
    #[must_use]
    pub fn share(&self, layer: usize, expert: ExpertId) -> f64 {
        let Some(picks) = self.picks.chunks_exact(self.experts).nth(layer) else {
            return 0.0;
        };
        let total: f64 = picks.iter().copied().map(f64::from).sum();
        match picks.get(expert.0) {
            Some(&picked) if total > 0.0 => f64::from(picked) / total,
            _ => 0.0,
        }
    }
}

/// Writes into `counts` the `sums`, each halved as often, until they sum to at most `most`.
fn halve(sums: &[u64], most: Picks, counts: &mut [u32]) {
    let left = |halvings: u32| (sums.iter()).map(move |sum| sum.checked_shr(halvings).unwrap_or(0));
    let halvings = (0..=u64::BITS)
        .find(|halvings| left(*halvings).sum::<u64>() <= u64::from(most.0))
        .expect("sums halved 64 times are zero");
    for (count, left) in counts.iter_mut().zip(left(halvings)) {
        *count = u32::try_from(left).expect("a count within `most` fits in u32");
    }
}
