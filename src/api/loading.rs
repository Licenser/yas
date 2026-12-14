//! The model the API answers with, which it tells the load of until the model is ready.

use crate::engine::Engine;
use crate::progress::{LoadProgress, Phase, Snapshot, Tally};
use indicatif::HumanBytes;
use serde::Serialize;
use std::sync::{Arc, OnceLock};

/// A model being loaded, which the API answers with once its engine is handed over.
#[derive(Default)]
pub struct Load {
    progress: Arc<LoadProgress>,
    engine: OnceLock<Engine>,
}

impl Load {
    /// Where the thread that loads the model tells how far it has come.
    #[must_use]
    pub fn progress(&self) -> &Arc<LoadProgress> {
        &self.progress
    }

    /// Hands over the loaded model's engine, which answers from then on.
    pub fn ready(&self, engine: Engine) {
        // The engine is set before the step reads ready, so a client told so is answered.
        if self.engine.set(engine).is_ok() {
            self.progress.enter(Phase::Ready);
        }
    }

    /// The engine, once the model is loaded.
    pub(super) fn engine(&self) -> Option<&Engine> {
        self.engine.get()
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
            step: step(snapshot.phase),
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

/// What the load is doing in `phase`.
fn step(phase: Phase) -> &'static str {
    match phase {
        Phase::Opening => "opening the model",
        Phase::Reading => "reading the weights",
        Phase::Locking => "locking the weights in memory",
        Phase::Ready => "ready",
        Phase::Failed => "failed",
    }
}

#[cfg(test)]
mod tests;
