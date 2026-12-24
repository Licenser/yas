//! The profile of experts the engine learns from its answers.

pub(crate) mod file;

use super::Desk;
use super::between::Work;
use crate::aside::Aside;
use crate::experts::Picks;
use crate::experts::profile::Profile;
use crate::probes;
use file::File;
pub use file::{Counted, FileError, name};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::{io, mem};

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
    #[error("cannot use what was learned in {}: {source}", path.display())]
    File { path: PathBuf, source: FileError },
    #[error("cannot start the thread that writes the learned profile: {0}")]
    Thread(#[source] io::Error),
}

impl Learned {
    /// Opens the profile learned in the file of `of` in `folder`, and gives the profile that places the
    /// experts: the file's, or `shipped` when a new file starts from its counts within `START`.
    ///
    /// # Errors
    ///
    /// [`LearnedError::File`] when there is a file that cannot be used or the folder cannot be made,
    /// [`LearnedError::Thread`] when the thread that writes the file cannot start.
    pub fn open(
        folder: &Path,
        of: Counted,
        shipped: Option<Profile>,
    ) -> Result<(Self, Option<Profile>), LearnedError> {
        let experts = of.experts;
        let path = of.path(folder);
        let (file, found) =
            File::open(folder, of).map_err(|source| LearnedError::File { path, source })?;
        let path = file.path().display();
        let (profile, placing) = if let Some(found) = found {
            tracing::info!("what was learned in {path} places the experts");
            (found.clone(), Some(found))
        } else {
            tracing::info!("keeping what yas learns of the model in {path}");
            let start = match &shipped {
                Some(shipped) => shipped.clone().within(START),
                None => Profile::of_rows(experts, []),
            };
            (start, shipped)
        };
        let keep = move |profiles| keep(file, &profiles);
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

/// Learns the picks the model made since the last time.
impl Work<Desk<'_, '_, '_, '_>> for Learned {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        if !mem::take(&mut self.due) {
            return false;
        }
        probes::learn_start();
        let picks = desk.model.places().take_picks();
        if picks.iter().flatten().any(|picks| *picks != Picks(0)) {
            for (layer, picks) in picks.iter().enumerate() {
                self.profile.add(layer, picks);
            }
            self.file.hand(self.profile.clone());
        }
        probes::learn_done();
        true
    }

    /// Drops nothing: the model counts on, so the picks are learned with those of the next answer.
    fn give_way(&mut self) {}
}

/// Writes the latest of `profiles` to `file` whenever one comes.
fn keep(mut file: File, profiles: &Receiver<Profile>) {
    while let Ok(profile) = profiles.recv() {
        let latest = profiles.try_iter().last().unwrap_or(profile);
        if let Err(err) = file.write(&latest) {
            let path = file.path().display();
            tracing::warn!("cannot write what was learned to {path}: {err}");
        }
    }
}
