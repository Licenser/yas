//! What of a request has no effect. A value yas cannot read refuses the request; a field without an
//! effect is told to its client as a warning beside the answer.

#[cfg(test)]
mod tests;

use super::{
    ChatCompletionRequest, Level, ReasoningBudget, ReasoningEffort, Thinking, TopLogprobs,
};
use crate::prompt::form::Stage;
use serde::de::{DeserializeOwned, Error, IgnoredAny};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;

/// A field of a request that has no effect, and why, under names like those of an error's. A
/// completion holds a list of them as an extra field, which clients pass over as they do others
/// that servers add, where a header would hardly be seen and an error would cost the answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Warning {
    /// The field, by its place in the request.
    pub param: String,
    pub message: String,
}

/// The names of fields yas does not read, where they are set.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(from = "BTreeMap<String, Option<IgnoredAny>>")]
pub(super) struct UnreadFields(Vec<String>);

impl From<BTreeMap<String, Option<IgnoredAny>>> for UnreadFields {
    fn from(fields: BTreeMap<String, Option<IgnoredAny>>) -> Self {
        let set = fields.into_iter().filter(|(_, value)| value.is_some());
        Self(set.map(|(name, _)| name).collect())
    }
}

impl UnreadFields {
    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }
}

/// What a request gives the chat template a list of, and the fields set in it that the template is
/// not given.
#[derive(Debug)]
pub struct Given<T> {
    items: Vec<T>,
    /// Each by its place in an item.
    unread: BTreeSet<String>,
}

impl<T> Given<T> {
    pub(super) fn unread(&self) -> impl Iterator<Item = &str> {
        self.unread.iter().map(String::as_str)
    }
}

impl<T> Deref for Given<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.items
    }
}

impl<'de, T: DeserializeOwned + Serialize> Deserialize<'de> for Given<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let sent = Vec::<Value>::deserialize(deserializer)?;
        let mut unread = BTreeSet::new();
        let mut items = Vec::with_capacity(sent.len());
        for sent in &sent {
            let item = T::deserialize(sent).map_err(D::Error::custom)?;
            let given = serde_json::to_value(&item).map_err(D::Error::custom)?;
            missing(sent, &given, "", &mut unread);
            items.push(item);
        }
        Ok(Self { items, unread })
    }
}

/// Adds to `unread` the place, from `place` on, of each field set in `sent` that `given` lacks.
fn missing(sent: &Value, given: &Value, place: &str, unread: &mut BTreeSet<String>) {
    match (sent, given) {
        (Value::Object(sent), Value::Object(given)) => {
            for (name, sent) in sent.iter().filter(|(_, sent)| !sent.is_null()) {
                let place = format!("{place}.{name}");
                match given.get(name) {
                    Some(given) => missing(sent, given, &place, unread),
                    None => {
                        unread.insert(place);
                    }
                }
            }
        }
        (Value::Array(sent), Value::Array(given)) => {
            for (sent, given) in sent.iter().zip(given) {
                missing(sent, given, &format!("{place}[]"), unread);
            }
        }
        _ => {}
    }
}

impl ChatCompletionRequest {
    /// What of the request has no effect on an answer that begins at `start`, by a model that tells
    /// `levels` of reasoning apart and can be kept from it where it `turns_off`.
    #[must_use]
    pub fn warnings(&self, levels: &[Level], turns_off: bool, start: Stage) -> Vec<Warning> {
        let warning = |param: &str, message: String| Warning {
            param: param.to_owned(),
            message,
        };
        let unread = self.unread().into_iter().map(|param| Warning {
            param,
            message: "yas does not read this field".into(),
        });
        let scored = (self.top_logprobs)
            .filter(|top| self.scored().is_none() && *top != TopLogprobs::default())
            .map(|_| warning("top_logprobs", "it needs `logprobs` to be true".into()));
        let budget = (self.reasoning_budget_tokens.and_then(ReasoningBudget::get))
            .filter(|_| start == Stage::Text)
            .map(|_| {
                warning(
                    "reasoning_budget_tokens",
                    "the answer has no reasoning".into(),
                )
            });
        let switch = self.switch(turns_off, start);
        let reasoning = match switch {
            Some((param, why)) => Some(warning(param, why.into())),
            None => (self.degree(levels)).map(|why| warning("reasoning_effort", why)),
        };
        (unread.chain(scored).chain(budget).chain(reasoning)).collect()
    }

    /// The field that asks for reasoning or none in vain, and why: the answer begins at `start`
    /// otherwise, or is free to reason as the model never `turns_off`.
    fn switch(&self, turns_off: bool, start: Stage) -> Option<(&'static str, &'static str)> {
        let switch = (self.chat_template_kwargs.as_ref()).and_then(|kwargs| kwargs.enable_thinking);
        let param = match (switch, self.reasoning_effort) {
            (Some(_), _) => "chat_template_kwargs.enable_thinking",
            (None, Some(_)) => "reasoning_effort",
            (None, None) => return None,
        };
        match (self.thinking(), start) {
            (Some(Thinking::On), Stage::Text) => {
                Some((param, "the model's chat template opens no reasoning"))
            }
            (Some(Thinking::Off), Stage::Reasoning) => Some((
                param,
                "the model's chat template opens its reasoning all the same",
            )),
            (Some(Thinking::Off), Stage::Begun) if !turns_off => Some((
                param,
                "the model's chat template cannot turn its thinking off",
            )),
            _ => None,
        }
    }

    /// Why the effort asked for is not the one the model reads, of the `levels` it tells apart.
    fn degree(&self, levels: &[Level]) -> Option<String> {
        let asked = (self.reasoning_effort).filter(|&effort| effort != ReasoningEffort::None)?;
        if self.thinking() == Some(Thinking::Off) {
            return Some("`chat_template_kwargs.enable_thinking` turns thinking off".into());
        }
        if levels.is_empty() {
            return Some("the model thinks alike at every effort".into());
        }
        let level = levels.iter().find(|level| level.reads.contains(&asked))?;
        let name = serde_json::to_value(level.effort).ok()?;
        (level.effort != asked).then(|| format!("the model reads it as {name}"))
    }
}
