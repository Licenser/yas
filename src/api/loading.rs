//! The model the API answers with, which it tells the load of until the model is ready.

use super::ApiError;
use crate::engine::Engine;
use crate::lora;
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
    /// How far its load has come; none before the first load.
    progress: Option<Arc<LoadProgress>>,
    engine: Option<Arc<Engine>>,
    /// The LoRAs the engine's model answers with.
    loras: Vec<lora::Source>,
    /// Why the model last asked for is not the one that answers.
    failure: Option<String>,
}

impl Load {
    /// Begins the load of a model that `progress` tells of, after the load of another failed where there is a
    /// `failure`. The engine of the model before takes no more requests, and ends once it has answered those it has.
    pub fn begin(&self, progress: Arc<LoadProgress>, failure: Option<String>) {
        *self.current() = Current {
            progress: Some(progress),
            engine: None,
            loras: Vec::new(),
            failure,
        };
    }

    /// Hands over the engine of the model loaded with `loras`, which answers from then on.
    pub fn ready(&self, engine: Engine, loras: Vec<lora::Source>) {
        // Both change under one lock, so a client told that the model is ready is answered.
        let mut current = self.current();
        current.engine = Some(Arc::new(engine));
        current.loras = loras;
        current.enter(Phase::Ready);
    }

    /// Tells that the load failed, and why.
    pub fn failed(&self, failure: String) {
        let mut current = self.current();
        current.failure = Some(failure);
        current.enter(Phase::Failed);
    }

    /// The engine, once the model is loaded.
    ///
    /// # Errors
    ///
    /// [`ApiError`] when no model is loaded, or not yet.
    pub(super) fn engine(&self) -> Result<Arc<Engine>, ApiError> {
        let current = self.current();
        let phase = (current.progress.as_ref()).map(|progress| progress.snapshot().phase);
        match (&current.engine, phase) {
            (Some(engine), _) => Ok(Arc::clone(engine)),
            (None, None | Some(Phase::Failed)) => Err(ApiError::NoModel),
            (None, Some(_)) => Err(ApiError::Loading),
        }
    }

    /// The LoRAs the loaded model answers with.
    pub(super) fn loras(&self) -> Vec<lora::Source> {
        self.current().loras.clone()
    }

    /// The load as it stands, once there is one.
    pub(super) fn shown(&self) -> Option<Shown> {
        let current = self.current();
        let progress = current.progress.as_ref()?;
        Some(Shown {
            failure: current.failure.clone(),
            ..progress.snapshot().into()
        })
    }

    fn current(&self) -> MutexGuard<'_, Current> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Current {
    fn enter(&self, phase: Phase) {
        if let Some(progress) = &self.progress {
            progress.enter(phase);
        }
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
    /// Why the model last asked for is not the one loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<String>,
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
            failure: None,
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
