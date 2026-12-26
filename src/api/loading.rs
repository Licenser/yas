//! The model the API answers with, which it tells the load of until the model is ready.

use super::ApiError;
use crate::engine::Engine;
use crate::installed::ModelName;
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
    /// The LoRAs the model is loaded with.
    loras: Vec<lora::Source>,
    /// The name it was installed under, if it was.
    name: Option<ModelName>,
    /// Why the model last asked for is not the one that answers.
    failure: Option<String>,
    /// Whether the server is ending.
    ending: bool,
}

impl Load {
    /// Begins the load of a model with `loras`, installed as `name` if it is, that `progress` tells of, after the load
    /// of another failed where there is a `failure`. The engine of the model before takes no more requests, and ends
    /// once it has answered those it has.
    pub fn begin(
        &self,
        name: Option<ModelName>,
        loras: Vec<lora::Source>,
        progress: Arc<LoadProgress>,
        failure: Option<String>,
    ) {
        *self.current() = Current {
            progress: Some(progress),
            engine: None,
            loras,
            name,
            failure,
            ending: false,
        };
    }

    /// Tells that the server is ending, for which no model answers from then on.
    pub fn end(&self) {
        self.current().ending = true;
    }

    /// Hands over the loaded model's engine, which answers from then on.
    pub fn ready(&self, engine: Engine) {
        // Both change under one lock, so a client told that the model is ready is answered.
        let mut current = self.current();
        current.engine = Some(Arc::new(engine));
        current.enter(Phase::Ready);
    }

    /// Tells that the load failed, and why.
    pub fn failed(&self, failure: String) {
        let mut current = self.current();
        (current.name, current.loras) = (None, Vec::new());
        current.failure = Some(failure);
        current.enter(Phase::Failed);
    }

    /// The engine, once the model is loaded.
    ///
    /// # Errors
    ///
    /// [`ApiError`] when no model is loaded, or not yet, or the server is ending.
    pub(super) fn engine(&self) -> Result<Arc<Engine>, ApiError> {
        let current = self.current();
        if current.ending {
            return Err(ApiError::Ending);
        }
        let phase = (current.progress.as_ref()).map(|progress| progress.snapshot().phase);
        match (&current.engine, phase) {
            (Some(engine), _) => Ok(Arc::clone(engine)),
            (None, None | Some(Phase::Failed)) => Err(ApiError::NoModel),
            (None, Some(_)) => Err(ApiError::Loading),
        }
    }

    /// What tells of the load under way or done last, once there is one.
    pub(super) fn progress(&self) -> Option<Arc<LoadProgress>> {
        self.current().progress.clone()
    }

    /// The name of the model that answers or is being loaded, if it is an installed one, and its LoRAs.
    pub(super) fn model(&self) -> (Option<ModelName>, Vec<lora::Source>) {
        let current = self.current();
        (current.name.clone(), current.loras.clone())
    }

    /// The load as it stands, once there is one.
    pub(super) fn shown(&self) -> Option<Shown> {
        let current = self.current();
        let progress = current.progress.as_ref()?;
        Some(Shown {
            model: current.name.clone(),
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
    /// The model's name, where it is an installed one.
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<ModelName>,
    phase: Phase,
    /// The step in words.
    step: &'static str,
    /// The weights read into memory; none when the load places none there.
    memory: Option<Placed>,
    /// The weights copied onto the GPUs; none when the load places none there.
    gpus: Option<Placed>,
    /// The lookup tables read into memory, during which answers are slower; none when all stay on disk.
    tables: Option<Placed>,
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
            model: None,
            phase: snapshot.phase,
            step: snapshot.phase.words(),
            memory: placed(snapshot.memory),
            gpus: placed(snapshot.on_gpus()),
            tables: placed(snapshot.tables),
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
