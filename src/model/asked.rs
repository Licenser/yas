//! Everything the command line asks of a model, in one value, and what a model answers to it.

#[cfg(test)]
pub(super) mod tests;

use crate::drafting::{Breaker, Limits};
use crate::engine::Slots;
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, Ordinal};
use crate::lora;
use crate::payoff::Rule;
use std::fmt;
use std::path::PathBuf;

/// Everything the command line asks of a model.
#[derive(Clone, Debug)]
pub struct Asked {
    /// Files that add tensors to the model's.
    pub tables: Vec<PathBuf>,
    /// The LoRAs the model takes on, all for every request.
    pub loras: Vec<lora::Source>,
    /// The cards to use, the first running the blocks and holding the hottest experts; the roomiest
    /// alone when none is named.
    pub cards: Vec<Ordinal>,
    /// A profile to place the experts by.
    pub expert_profile: Option<PathBuf>,
    /// The file a profile is learned in, which places the experts once it is there.
    pub learned_profile: Option<PathBuf>,
    /// The most host memory for experts that are on a card as well, which make way for hotter ones;
    /// as much as a few passes need if none.
    pub expert_ram: Option<Bytes>,
    /// The host memory to leave free, for which the coldest experts stay on disk; a share of what is
    /// free if none.
    pub free_memory: Option<Bytes>,
    /// What steers an answer's picks toward the experts on the cards.
    pub expert_bonus: Option<ExpertBonus>,
    pub drafts: Option<Drafts>,
    /// How many conversations the cards keep at once.
    pub slots: Slots,
    /// The most host memory for conversations that left the cards, as much as they leave free if none.
    pub cache_ram: Option<Bytes>,
}

/// The drafts a model is asked to decode with.
#[derive(Clone, Debug, PartialEq)]
pub struct Drafts {
    pub from: DraftSource,
    /// How many of the drafts a step reads.
    pub rule: Option<Rule>,
    /// The card of the network that drafts.
    pub card: Option<Ordinal>,
    /// When a network whose drafts fail rests.
    pub out: Option<Limits>,
}

/// Where the network that drafts for a model comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftSource {
    /// A drafter's file.
    File(PathBuf),
    /// The model's own file.
    Own,
}

/// Whether a model acts on a thing asked of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Answer {
    Acts,
    /// It cannot, and why.
    Cannot(&'static str),
}

/// A model's answer to each option that not every model can act on.
#[derive(Clone, Copy, Debug)]
pub(super) struct Answers {
    pub drafter: Answer,
    pub draft_card: Answer,
    pub drafter_out: Answer,
    pub own_drafts: Answer,
}

/// What the start says of an option given that the model does not act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Note {
    pub option: &'static str,
    pub why: &'static str,
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { option, why } = self;
        write!(f, "{option} does nothing: {why}")
    }
}

impl Answer {
    /// The `value` given with `option`, where the model acts on it; `notes` gets what it does not.
    fn keep<T>(self, option: &'static str, value: Option<T>, notes: &mut Vec<Note>) -> Option<T> {
        let value = value?;
        match self {
            Self::Acts => Some(value),
            Self::Cannot(why) => {
                notes.push(Note { option, why });
                None
            }
        }
    }
}

impl Asked {
    /// What a model that gives `answers` acts on, and what the start says of the rest.
    pub(super) fn within(self, answers: Answers) -> (Self, Vec<Note>) {
        let mut notes = Vec::new();
        let drafts = self.drafts.and_then(|drafts| {
            let (answer, option) = match &drafts.from {
                DraftSource::File(_) => (answers.drafter, "--drafter"),
                DraftSource::Own => (answers.own_drafts, "--own-drafts"),
            };
            let Drafts {
                from,
                rule,
                card,
                out,
            } = answer.keep(option, Some(drafts), &mut notes)?;
            Some(Drafts {
                from,
                rule,
                card: (answers.draft_card).keep("--draft-card", card, &mut notes),
                out: (answers.drafter_out).keep("--drafter-out", out, &mut notes),
            })
        });
        (Self { drafts, ..self }, notes)
    }
}

impl Drafts {
    /// The rule the drafts are read by, the tuned one unless given, and the breaker that rests the
    /// network that drafts, which needs a rule that tells whether drafts pay.
    pub(super) fn read_by(&self) -> Result<(Rule, Option<Breaker>), Unjudged> {
        let rule = self.rule.unwrap_or(Rule::Tuned);
        if self.out.is_some() && !rule.judges() {
            return Err(Unjudged);
        }
        Ok((rule, self.out.map(Breaker::new)))
    }
}

/// A drafter is to rest, but its drafts are read by a rule that does not tell whether they pay.
#[derive(Debug, thiserror::Error)]
#[error("--drafter-out needs a rule that tells whether drafts pay: tuned or gated:<kept>:<chance>")]
pub struct Unjudged;
