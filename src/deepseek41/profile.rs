//! How often a model's routers picked each of its routed experts over some text.

#[cfg(test)]
mod tests;

use crate::deepseek41::moe::ExpertId;
use std::path::{Path, PathBuf};
use std::{fs, io};

/// Each layer's picks of each of its routed experts, as Maya records them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    experts: usize,
    picks: Vec<u32>,
}

/// A profile file that follows a model's picks: those it held when opened, and those since.
#[derive(Debug)]
pub struct Recording {
    path: PathBuf,
    before: Profile,
}

impl Recording {
    /// The recording at `path` of a model of `layers` layers of `experts` experts each, which
    /// adds to the profile there when that counts the same layers and experts.
    #[must_use]
    pub fn open(path: &Path, layers: usize, experts: usize) -> Self {
        let mut before = Profile::empty(layers, experts);
        if let Ok(bytes) = fs::read(path)
            && let Ok(held) = Profile::from_bytes(&bytes, experts)
        {
            before.add(&held);
        }
        Self {
            path: path.to_owned(),
            before,
        }
    }

    /// Writes the picks the file held when opened with those `since` added, whole or not at all.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub fn write(&self, since: &Profile) -> io::Result<()> {
        let mut all = self.before.clone();
        all.add(since);
        let part = self.path.with_extension("part");
        fs::write(&part, all.to_bytes())?;
        fs::rename(part, &self.path)
    }
}

/// Why bytes are not a profile.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("{bytes} bytes are not whole layers of {experts} experts' 4-byte counts")]
    Shape { bytes: usize, experts: usize },
}

impl Profile {
    /// A profile of `layers` layers of `experts` experts each, without a pick.
    #[must_use]
    pub fn empty(layers: usize, experts: usize) -> Self {
        Self {
            experts,
            picks: vec![0; layers * experts],
        }
    }

    /// Counts a pick of `expert` by `layer`; one past the profile's layers or experts counts
    /// nothing.
    pub fn count(&mut self, layer: usize, expert: ExpertId) {
        if expert.0 < self.experts
            && let Some(picks) = self.picks.get_mut(layer * self.experts + expert.0)
        {
            *picks = picks.saturating_add(1);
        }
    }

    /// Adds the picks of `other`, when it counts the same layers and experts; tells whether it does.
    pub fn add(&mut self, other: &Self) -> bool {
        let alike = self.experts == other.experts && self.picks.len() == other.picks.len();
        if alike {
            for (picks, more) in self.picks.iter_mut().zip(&other.picks) {
                *picks = picks.saturating_add(*more);
            }
        }
        alike
    }

    /// The profile as [`Profile::from_bytes`] reads it.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let bytes = self.picks.iter().copied().flat_map(u32::to_le_bytes);
        bytes.collect()
    }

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
