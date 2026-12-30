//! What the parts wrote, as the report reads it.

use super::ThoroughError;
use super::parts::Folder;
use crate::gpu::{Ordinal, Way};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use std::path::Path;

/// The card and its machine.
#[derive(Debug, Default, Deserialize)]
pub struct Card {
    pub yas: String,
    pub machine: Map<String, Value>,
    pub gpu: Map<String, Value>,
    pub connected: Map<String, Value>,
    pub trials: Vec<String>,
}

impl Card {
    /// The card's.
    pub fn ordinal(&self) -> Ordinal {
        let told = self.gpu.get("gpu").and_then(Value::as_u64);
        Ordinal(told.and_then(|n| usize::try_from(n).ok()).unwrap_or(0))
    }

    /// The architecture whose kernels it runs, empty where it is not told.
    pub fn architecture(&self) -> &str {
        let told = self.gpu.get("kernels").and_then(Value::as_str);
        told.unwrap_or_default()
    }
}

/// A model's profile, or its speeds alone.
#[derive(Debug, Default, Deserialize)]
pub struct Profiled {
    pub model: Option<Weights>,
    #[serde(default)]
    pub gpus: Vec<Chosen>,
    pub decoding: Vec<Decoded>,
    pub reading: Vec<Reads>,
    #[serde(default)]
    pub kernels: Vec<Passes>,
}

/// What a card's launches had to choose from.
#[derive(Debug, Deserialize)]
pub struct Chosen {
    pub choices: Vec<Raced>,
}

/// A choice whose ways were timed, and the way that its launches take since.
#[derive(Debug, Deserialize)]
pub struct Raced {
    pub choice: String,
    pub ways: Vec<Ran>,
    pub takes: Way,
}

#[derive(Debug, Deserialize)]
pub struct Ran {
    pub way: Way,
}

#[derive(Debug, Deserialize)]
pub struct Weights {
    pub architecture: String,
    pub tensors: Vec<Tensors>,
}

#[derive(Debug, Deserialize)]
pub struct Tensors {
    pub part: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub bytes: f64,
}

#[derive(Debug, Deserialize)]
pub struct Decoded {
    pub question: String,
    pub answer: Vec<u32>,
    pub runs: Vec<Run>,
}

#[derive(Debug, Deserialize)]
pub struct Run {
    pub drafts: bool,
    pub replays: Vec<Replay>,
}

#[derive(Debug, Deserialize)]
pub struct Replay {
    pub step_milliseconds: Vec<f64>,
}

#[derive(Debug, Deserialize)]
pub struct Reads {
    pub tokens: u32,
    pub drafts: bool,
    pub milliseconds: Vec<f64>,
}

#[derive(Debug, Deserialize)]
pub struct Passes {
    pub part: String,
    pub drafts: bool,
    pub tokens: u32,
    pub gpus: Vec<OnGpu>,
}

#[derive(Debug, Deserialize)]
pub struct OnGpu {
    pub work: Vec<Worked>,
}

#[derive(Debug, Deserialize)]
pub struct Worked {
    pub name: String,
    pub milliseconds: f64,
}

/// A speed of the card.
#[derive(Debug, Deserialize)]
pub struct Speed {
    pub of: String,
    pub by: String,
    pub with: Option<u64>,
    pub unit: String,
    pub each: Vec<f64>,
}

/// An operation by itself.
#[derive(Debug, Deserialize)]
pub struct Timed {
    #[serde(default)]
    pub builds: Vec<BuildTimes>,
    /// Why it ended the program that ran it.
    pub broke: Option<String>,
    /// What it was and its sizes.
    #[serde(flatten)]
    pub what: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
pub struct BuildTimes {
    pub build: Build,
    pub took: Option<Took>,
    pub failed: Option<String>,
}

/// The kernels of a run, as [`crate::alone::Build`] names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Build {
    Own,
    OwnInFp8,
    Shared,
    Resized(u8),
    OwnAgain,
}

#[derive(Debug, Deserialize)]
pub struct Took {
    pub ways: Vec<Map<String, Value>>,
    #[serde(default)]
    pub each_way: Vec<InWay>,
    pub milliseconds: Vec<f64>,
    /// None where it is no number, as JSON has no infinity.
    pub differs: Option<f64>,
}

/// What an operation took with one choice of its launches in one way.
#[derive(Debug, Deserialize)]
pub struct InWay {
    pub way: String,
    /// Whether it is the one that yas takes.
    pub taken: bool,
    pub milliseconds: Vec<f64>,
    /// The choice with its sizes.
    #[serde(flatten)]
    pub of: Map<String, Value>,
}

impl Timed {
    /// What it took by `build`.
    pub fn by(&self, build: Build) -> Option<&Took> {
        let of = self.builds.iter().find(|of| of.build == build)?;
        of.took.as_ref()
    }

    /// The operation and the type of its weights.
    pub fn kind(&self) -> (String, String) {
        let text = |name: &str| self.what.get(name).and_then(Value::as_str).unwrap_or("");
        let weights = if self.what.contains_key("type") {
            text("type")
        } else {
            text("net")
        };
        (text("operation").replace('_', " "), weights.to_owned())
    }

    /// Its sizes, as `name number` each.
    pub fn sizes(&self) -> String {
        let named = self
            .what
            .iter()
            .filter(|(name, _)| !["operation", "type", "net"].contains(&name.as_str()));
        let sizes: Vec<String> = named
            .map(|(name, value)| format!("{name} {value}"))
            .collect();
        sizes.join(", ")
    }
}

/// The file called `name`, none where it is not there yet.
pub fn one<T: DeserializeOwned>(
    folder: &Folder,
    name: impl AsRef<Path>,
) -> Result<Option<T>, ThoroughError> {
    let text = folder.read(name)?;
    Ok(text.map(|text| serde_json::from_str(&text)).transpose()?)
}

/// The whole lines of the file called `name`.
pub fn lines<T: DeserializeOwned>(folder: &Folder, name: &str) -> Result<Vec<T>, ThoroughError> {
    let text = folder.read(name)?.unwrap_or_default();
    let whole = &text[..text.rfind('\n').unwrap_or(0)];
    let lines = whole.lines().map(serde_json::from_str);
    Ok(lines.collect::<Result<_, _>>()?)
}
