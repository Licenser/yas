//! The profile of experts the engine learns from its answers.

use crate::experts::Picks;
use crate::experts::profile::{Profile, ProfileError};
use crate::model::Model;
use std::path::{Path, PathBuf};
use std::{fs, io};

/// The most picks a shipped layer starts a learned profile with, those of about 1,000 tokens.
pub(super) const START: Picks = Picks(1 << 13);

/// The profile the engine learns from its answers' picks, and the file it keeps it in.
pub struct Learned {
    pub(super) profile: Profile,
    path: PathBuf,
}

/// Why a learned profile was not opened.
#[derive(Debug, thiserror::Error)]
pub enum LearnedError {
    #[error("cannot read the learned profile: {0}")]
    File(#[source] io::Error),
    #[error("the learned profile does not fit the model: {0}")]
    Profile(#[from] ProfileError),
}

impl Learned {
    /// Opens the profile learned in the file at `path`, and gives the profile that places the
    /// experts: the file's, or `shipped` when a new file starts from its counts within `START`.
    ///
    /// # Errors
    ///
    /// [`LearnedError::File`] when the file cannot be read, [`LearnedError::Profile`] when it
    /// holds no profile of layers of `experts` experts.
    pub fn open(
        path: &Path,
        shipped: Option<Profile>,
        experts: usize,
    ) -> Result<(Self, Option<Profile>), LearnedError> {
        let (profile, placing) = match fs::read(path) {
            Ok(bytes) => {
                let found = Profile::from_bytes(&bytes, experts)?;
                tracing::info!("the learned profile {} places the experts", path.display());
                (found.clone(), Some(found))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                tracing::info!("learning a new profile in {}", path.display());
                let start = match &shipped {
                    Some(shipped) => shipped.clone().within(START),
                    None => Profile::from_bytes(&[], experts)?,
                };
                (start, shipped)
            }
            Err(err) => return Err(LearnedError::File(err)),
        };
        let path = path.to_owned();
        Ok((Self { profile, path }, placing))
    }

    /// Adds the picks `model` made since the last call to the profile, writes it to its file, and
    /// has a model that places its experts by a profile follow it.
    pub(super) fn learn(&mut self, model: &mut Model) {
        let picks = model.take_picks();
        if picks.is_empty() {
            return;
        }
        for (layer, picks) in picks.iter().enumerate() {
            self.profile.add(layer, picks);
        }
        if let Err(err) = self.profile.write(&self.path) {
            let path = self.path.display();
            tracing::warn!("cannot write the learned profile {path}: {err}");
        }
        if let Model::DeepSeek(model) = model {
            model.follow(&self.profile);
        }
    }
}
