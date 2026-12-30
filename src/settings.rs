//! Reads a model's settings from its file's metadata, under the names its architecture gives them.

#[cfg(test)]
mod tests;

use crate::model_files::{Metadata, MetadataError, Value};
use crate::rows::Score;

/// The settings that say how experts are scored, by id and by name.
const SCORE_ID: &str = "expert_gating_func";
const SCORE_NAME: &str = "expert_scoring_func";

/// Why metadata does not describe a model this engine runs.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("metadata {} is missing", either(.keys))]
    Missing { keys: Vec<String> },
    #[error("metadata `{key}` {reason}")]
    Invalid { key: String, reason: &'static str },
    #[error("layer {layer}: {reason}")]
    Layer { layer: usize, reason: &'static str },
    #[error("metadata `{key}` holds {found} values, where the model's settings make it {expected}")]
    Count {
        key: String,
        found: usize,
        expected: usize,
    },
    #[error("metadata `{key}` holds {value} at {index}, where {expected}")]
    Value {
        key: String,
        index: usize,
        value: u64,
        expected: &'static str,
    },
}

/// Says in the log which settings of its architecture a file's `metadata` states that nothing read.
pub(crate) fn tell_unread(metadata: &Metadata) {
    let Ok(architecture) = metadata.str("general.architecture") else {
        return;
    };
    let unread = metadata.unread(&format!("{architecture}."));
    if !unread.is_empty() {
        tracing::info!("settings yas does not act on: {}", unread.join(", "));
    }
}

/// The settings of an architecture in a file's metadata.
#[derive(Clone, Copy, Debug)]
pub struct Settings<'a> {
    metadata: &'a Metadata,
    architecture: &'static str,
    older: &'static [(&'static str, &'static str)],
}

impl<'a> Settings<'a> {
    /// The settings `architecture` prefixes in `metadata`, of which older files store some under
    /// another name: `older` holds (name, older name).
    #[must_use]
    pub fn new(
        metadata: &'a Metadata,
        architecture: &'static str,
        older: &'static [(&'static str, &'static str)],
    ) -> Self {
        Self {
            metadata,
            architecture,
            older,
        }
    }

    /// The key files store setting `name` under.
    pub(crate) fn key(&self, name: &str) -> String {
        format!("{}.{name}", self.architecture)
    }

    /// The keys setting `name` may be stored under, its own first.
    fn keys(&self, name: &str) -> impl Iterator<Item = String> {
        let older = self.older.iter().filter(move |(newer, _)| *newer == name);
        std::iter::once(name)
            .chain(older.map(|(_, older)| *older))
            .map(|name| self.key(name))
    }

    /// The key that holds setting `name`, when the metadata has it.
    fn found(&self, name: &str) -> Option<String> {
        self.keys(name).find(|key| self.metadata.get(key).is_some())
    }

    /// The key that holds setting `name`.
    fn require(&self, name: &str) -> Result<String, ConfigError> {
        self.found(name).ok_or_else(|| ConfigError::Missing {
            keys: self.keys(name).collect(),
        })
    }

    /// Whether the metadata has setting `name`.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.found(name).is_some()
    }

    /// Setting `name` as `read` reads it, when the metadata has it.
    pub(crate) fn optional<T>(
        &self,
        name: &str,
        read: impl FnOnce(&Self, &str) -> Result<T, ConfigError>,
    ) -> Result<Option<T>, ConfigError> {
        self.has(name).then(|| read(self, name)).transpose()
    }

    /// Setting `name`, when the metadata has it.
    pub(crate) fn get(&self, name: &str) -> Option<&'a Value> {
        self.metadata.get(&self.found(name)?)
    }

    /// The error that refuses setting `name` for `reason`.
    pub(crate) fn invalid(&self, name: &str, reason: &'static str) -> ConfigError {
        ConfigError::Invalid {
            key: self.found(name).unwrap_or_else(|| self.key(name)),
            reason,
        }
    }

    /// Refuses setting `name` for `reason` unless it `holds`.
    pub(crate) fn check(
        &self,
        name: &str,
        holds: bool,
        reason: &'static str,
    ) -> Result<(), ConfigError> {
        (holds.then_some(())).ok_or_else(|| self.invalid(name, reason))
    }

    /// Refuses setting `name`, as `read` reads it, where the metadata has it and not as the model's
    /// code `honours` it.
    pub(crate) fn honoured<T>(
        &self,
        name: &str,
        read: impl FnOnce(&Self, &str) -> Result<T, ConfigError>,
        honours: impl FnOnce(T) -> bool,
    ) -> Result<(), ConfigError> {
        let stated = self.optional(name, read)?;
        self.check(name, stated.is_none_or(honours), "is unsupported")
    }

    pub(crate) fn integer<T: TryFrom<u64>>(&self, name: &str) -> Result<T, ConfigError> {
        let n = self.metadata.u64(&self.require(name)?)?;
        T::try_from(n).map_err(|_| self.invalid(name, "is too large"))
    }

    pub(crate) fn integers<T: TryFrom<u64>>(&self, name: &str) -> Result<Vec<T>, ConfigError> {
        (self.metadata.u64s(&self.require(name)?)?.into_iter())
            .map(|n| T::try_from(n).map_err(|_| self.invalid(name, "is too large")))
            .collect()
    }

    /// Setting `name` as `count` integers, each at least `least` and in `T`'s range, as `rule` says.
    pub(crate) fn listed<T: TryFrom<u64>>(
        &self,
        name: &str,
        count: usize,
        least: u64,
        rule: &'static str,
    ) -> Result<Vec<T>, ConfigError> {
        let key = self.require(name)?;
        let values = self.metadata.u64s(&key)?;
        if values.len() != count {
            return Err(ConfigError::Count {
                key,
                found: values.len(),
                expected: count,
            });
        }
        let checked = values.iter().enumerate().map(|(index, &value)| {
            let fits = (value >= least).then(|| T::try_from(value).ok()).flatten();
            fits.ok_or_else(|| ConfigError::Value {
                key: key.clone(),
                index,
                value,
                expected: rule,
            })
        });
        checked.collect()
    }

    pub(crate) fn size(&self, name: &str) -> Result<usize, ConfigError> {
        self.integer(name)
    }

    pub(crate) fn sizes(&self, name: &str) -> Result<Vec<usize>, ConfigError> {
        self.integers(name)
    }

    pub(crate) fn float(&self, name: &str) -> Result<f32, ConfigError> {
        Ok(self.metadata.f32(&self.require(name)?)?)
    }

    pub(crate) fn floats(&self, name: &str) -> Result<Vec<f32>, ConfigError> {
        Ok(self.metadata.f32s(&self.require(name)?)?)
    }

    pub(crate) fn string(&self, name: &str) -> Result<&'a str, ConfigError> {
        Ok(self.metadata.str(&self.require(name)?)?)
    }

    pub(crate) fn bool(&self, name: &str) -> Result<bool, ConfigError> {
        Ok(self.metadata.bool(&self.require(name)?)?)
    }

    pub(crate) fn bools(&self, name: &str) -> Result<Vec<bool>, ConfigError> {
        let values = self.metadata.array(&self.require(name)?)?;
        let flag = |value: &Value| match value {
            Value::Bool(flag) => Ok(*flag),
            _ => Err(self.invalid(name, "must be booleans")),
        };
        values.iter().map(flag).collect()
    }

    /// How many experts a layer routes to, and how many each token uses.
    pub(crate) fn routed(&self) -> Result<(usize, usize), ConfigError> {
        let (experts, used) = (self.size("expert_count")?, self.size("expert_used_count")?);
        self.check(
            "expert_used_count",
            0 < used && used <= experts,
            "must be between 1 and the experts",
        )?;
        Ok((experts, used))
    }

    /// Checks that positions turn the heads unscaled.
    pub(crate) fn unscaled_rope(&self) -> Result<(), ConfigError> {
        self.honoured("rope.scaling.type", Self::string, |kind| kind == "none")?;
        self.honoured("rope.scaling.factor", Self::float, is_one)
    }

    /// Checks that the experts' weights are their shares of a token's picks.
    pub(crate) fn weighed_by_share(&self) -> Result<(), ConfigError> {
        self.honoured("expert_weights_scale", Self::float, is_one)?;
        self.honoured("expert_weights_norm", Self::bool, |normalize| normalize)
    }

    /// Checks that the experts are scored by `score`, as far as the file says: whether it does.
    pub(crate) fn scored_by(&self, score: Score) -> Result<bool, ConfigError> {
        let (id, name): (u64, &str) = match score {
            Score::Softmax => (1, "softmax"),
            Score::Sigmoid(_) => (2, "sigmoid"),
            Score::SqrtSoftplus => (4, "sqrtsoftplus"),
        };
        self.honoured(SCORE_ID, Self::integer::<u64>, |stated| stated == id)?;
        self.honoured(SCORE_NAME, Self::string, |stated| stated == name)?;
        Ok(self.has(SCORE_ID) || self.has(SCORE_NAME))
    }

    /// The error that names the settings that may say how experts are scored.
    pub(crate) fn unscored(&self) -> ConfigError {
        ConfigError::Missing {
            keys: [SCORE_ID, SCORE_NAME].map(|name| self.key(name)).to_vec(),
        }
    }
}

fn is_one(value: f32) -> bool {
    value.to_bits() == 1.0_f32.to_bits()
}

/// `keys` as one may name a setting stored under any of them.
fn either(keys: &[String]) -> String {
    let quoted: Vec<String> = keys.iter().map(|key| format!("`{key}`")).collect();
    quoted.join(" or ")
}
