//! How often a model's routers picked each of its routed experts over some text.

#[cfg(test)]
mod tests;

use crate::deepseek41::moe::ExpertId;

/// Each layer's picks of each of its routed experts, as Maya records them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    experts: usize,
    picks: Vec<u32>,
}

/// Why bytes are not a profile.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("{bytes} bytes are not whole layers of {experts} experts' 4-byte counts")]
    Shape { bytes: usize, experts: usize },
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
