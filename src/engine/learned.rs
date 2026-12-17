//! The profile of experts the engine learns from its answers.

use super::Desk;
use super::between::Work;
use crate::aside::Aside;
use crate::experts::Picks;
use crate::experts::profile::{Profile, ProfileError};
use crate::model::Model;
use std::path::Path;
use std::sync::mpsc::Receiver;
use std::{fs, io, mem};

/// The most picks a shipped layer starts a learned profile with, those of about 1,000 tokens.
pub(super) const START: Picks = Picks(1 << 13);

/// The profile the engine learns from its answers' picks, and the thread that keeps it in its file.
pub struct Learned {
    pub(super) profile: Profile,
    file: Aside<Profile>,
    /// Whether an answer has ended since the profile took the picks.
    due: bool,
}

/// Why a learned profile was not opened.
#[derive(Debug, thiserror::Error)]
pub enum LearnedError {
    #[error("cannot read the learned profile: {0}")]
    File(#[source] io::Error),
    #[error("the learned profile does not fit the model: {0}")]
    Profile(#[from] ProfileError),
    #[error("cannot start the thread that writes the learned profile: {0}")]
    Thread(#[source] io::Error),
}

impl Learned {
    /// Opens the profile learned in the file at `path`, and gives the profile that places the
    /// experts: the file's, or `shipped` when a new file starts from its counts within `START`.
    ///
    /// # Errors
    ///
    /// [`LearnedError::File`] when the file cannot be read, [`LearnedError::Profile`] when it
    /// holds no profile of layers of `experts` experts, [`LearnedError::Thread`] when the thread
    /// that writes it cannot start.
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
        let keep = move |profiles| keep(&path, &profiles);
        let learned = Self {
            profile,
            file: Aside::start("profile", keep).map_err(LearnedError::Thread)?,
            due: false,
        };
        Ok((learned, placing))
    }

    /// An answer has ended, whose picks are to be learned.
    pub(super) fn answered(&mut self) {
        self.due = true;
    }
}

/// Learns the picks the model made since the last time, and has a model that places its experts by
/// a profile follow it.
impl Work<Desk<'_, '_, '_, '_>> for Learned {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        if !mem::take(&mut self.due) {
            return false;
        }
        let picks = desk.model.take_picks();
        if picks.iter().flatten().any(|picks| *picks != Picks(0)) {
            for (layer, picks) in picks.iter().enumerate() {
                self.profile.add(layer, picks);
            }
            self.file.hand(self.profile.clone());
            if let Model::DeepSeek(model) = desk.model {
                model.follow(&self.profile);
            }
        }
        true
    }

    /// Drops nothing: the model counts on, so the picks are learned with those of the next answer.
    fn give_way(&mut self) {}
}

/// Writes the latest of `profiles` to the file at `path` whenever one comes.
fn keep(path: &Path, profiles: &Receiver<Profile>) {
    while let Ok(profile) = profiles.recv() {
        let latest = profiles.try_iter().last().unwrap_or(profile);
        if let Err(err) = latest.write(path) {
            let path = path.display();
            tracing::warn!("cannot write the learned profile {path}: {err}");
        }
    }
}
