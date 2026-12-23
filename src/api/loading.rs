//! The model the API answers with, which it tells the load of until the model is ready.

use crate::engine::Engine;
use crate::progress::{LoadProgress, Phase, Snapshot, Tally};
use indicatif::HumanBytes;
use serde::Serialize;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The model the API answers with, one after another: each is loaded, then answers until the load of
/// the next begins.
#[derive(Default)]
pub struct Load(Mutex<Current>);

/// The model being loaded, or that answers.
#[derive(Default)]
struct Current {
    progress: Arc<LoadProgress>,
    engine: Option<Arc<Engine>>,
}

impl Load {
    /// Begins the load of a model, and gives where the thread that loads it tells how far it has come.
    /// The engine of the model before takes no more requests, and ends once it has answered those it has.
    pub fn begin(&self) -> Arc<LoadProgress> {
        let mut current = self.current();
        *current = Current::default();
        Arc::clone(&current.progress)
    }

    /// Hands over the loaded model's engine, which answers from then on.
    pub fn ready(&self, engine: Engine) {
        // Both change under one lock, so a client told that the model is ready is answered.
        let mut current = self.current();
        current.engine = Some(Arc::new(engine));
        current.progress.enter(Phase::Ready);
    }

    /// How far the load has come.
    #[must_use]
    pub fn progress(&self) -> Arc<LoadProgress> {
        Arc::clone(&self.current().progress)
    }

    /// The engine, once the model is loaded.
    pub(super) fn engine(&self) -> Option<Arc<Engine>> {
        self.current().engine.clone()
    }

    fn current(&self) -> MutexGuard<'_, Current> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A load as a page draws it: the step it is at, and the share placed on each side.
#[derive(Debug, Serialize)]
pub(super) struct Shown {
    phase: Phase,
    /// The step in words.
    step: &'static str,
    /// The weights read into memory; none when the load places none there.
    memory: Option<Placed>,
    /// The weights copied onto the GPUs; none when the load places none there.
    gpus: Option<Placed>,
}

/// The share of a side's bytes placed, as a fraction and in words.
#[derive(Debug, Serialize)]
struct Placed {
    fraction: f64,
    text: String,
}

impl From<Snapshot> for Shown {
    fn from(snapshot: Snapshot) -> Self {
        Self {
            phase: snapshot.phase,
            step: snapshot.phase.words(),
            memory: placed(snapshot.memory),
            gpus: placed(snapshot.gpus),
        }
    }
}

/// The share of `tally` placed, once it has bytes to place.
#[expect(
    clippy::cast_precision_loss,
    reason = "a share needs no more than f64's 53 bits"
)]
fn placed(tally: Tally) -> Option<Placed> {
    let (done, total) = (tally.done.0, tally.total.0);
    (total > 0).then(|| Placed {
        fraction: done as f64 / total as f64,
        text: format!(
            "{} of {}",
            HumanBytes(done as u64),
            HumanBytes(total as u64)
        ),
    })
}

#[cfg(test)]
mod tests;
