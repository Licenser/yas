//! Everything the command line asks of a model, in one value, and what a model answers to it.

#[cfg(test)]
pub(super) mod tests;

use crate::deepseek41::model::draft::{Breaker, Limits, Verify};
use crate::engine::Slots;
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, Ordinal};
use crate::payoff::Rule;
use std::fmt;
use std::path::PathBuf;

/// Host memory for experts that make way for hotter ones, where they can, unless told otherwise.
pub(super) const EXPERT_RAM: Bytes = Bytes::gib(1);

/// Everything the command line asks of a model.
#[derive(Clone, Debug)]
pub struct Asked {
    /// Files that add tensors to the model's.
    pub tables: Vec<PathBuf>,
    /// The cards to use, the first running the blocks; the roomiest alone when none is named.
    pub cards: Vec<Ordinal>,
    /// A profile to place the experts by.
    pub expert_profile: Option<PathBuf>,
    /// The file a profile is learned in, which places the experts once it is there.
    pub learned_profile: Option<PathBuf>,
    /// Host memory for experts that are on a card as well, which make way for hotter ones.
    pub expert_ram: Option<Bytes>,
    /// What steers an answer's picks toward the experts on the first card.
    pub expert_bonus: Option<ExpertBonus>,
    pub drafts: Option<Drafts>,
    /// How many conversations the cards keep at once.
    pub slots: Slots,
    /// Host memory for conversations that left the cards.
    pub cache_ram: Bytes,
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
    /// It does a part of it, told here.
    Partly(&'static str),
    /// It cannot, and why.
    Cannot(&'static str),
}

/// A model's answer to each option that not every model can act on.
#[derive(Clone, Copy, Debug)]
pub(super) struct Answers {
    /// The cards after the first.
    pub more_cards: Answer,
    pub expert_profile: Answer,
    pub learned_profile: Answer,
    pub expert_ram: Answer,
    pub expert_bonus: Answer,
    pub drafter: Answer,
    pub draft_card: Answer,
    pub drafter_out: Answer,
    pub own_drafts: Answer,
}

/// What the start says of an option given that the model does not act on in full.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Note {
    pub option: &'static str,
    /// Whether the model acts on a part of it.
    pub partly: bool,
    pub why: &'static str,
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            option,
            partly,
            why,
        } = self;
        let does = if *partly { "" } else { " does nothing" };
        write!(f, "{option}{does}: {why}")
    }
}

impl Answer {
    /// The `value` given with `option`, where the model acts on it; `notes` gets what it does not.
    fn keep<T>(self, option: &'static str, value: Option<T>, notes: &mut Vec<Note>) -> Option<T> {
        let value = value?;
        let mut note = |partly, why| {
            notes.push(Note {
                option,
                partly,
                why,
            });
        };
        match self {
            Self::Acts => Some(value),
            Self::Partly(why) => {
                note(true, why);
                Some(value)
            }
            Self::Cannot(why) => {
                note(false, why);
                None
            }
        }
    }
}

impl Asked {
    /// What a model that gives `answers` acts on, and what the start says of the rest.
    pub(super) fn within(self, answers: Answers) -> (Self, Vec<Note>) {
        let Self {
            tables,
            mut cards,
            expert_profile,
            learned_profile,
            expert_ram,
            expert_bonus,
            drafts,
            slots,
            cache_ram,
        } = self;
        let mut notes = Vec::new();
        let more = (cards.len() > 1).then_some(());
        let more = (answers.more_cards).keep("--gpu beyond its first card", more, &mut notes);
        if more.is_none() {
            cards.truncate(1);
        }
        // No memory for experts asks nothing of a model.
        let ram = expert_ram.filter(|ram| *ram > Bytes(0));
        let drafts = drafts.and_then(|drafts| {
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
        let asked = Self {
            tables,
            cards,
            expert_profile: (answers.expert_profile).keep(
                "--expert-profile",
                expert_profile,
                &mut notes,
            ),
            learned_profile: (answers.learned_profile).keep(
                "--learned-profile",
                learned_profile,
                &mut notes,
            ),
            expert_ram: match answers.expert_ram.keep("--expert-ram", ram, &mut notes) {
                Some(ram) => Some(ram),
                None if matches!(answers.expert_ram, Answer::Cannot(_)) => None,
                None => Some(expert_ram.unwrap_or(EXPERT_RAM)),
            },
            expert_bonus: (answers.expert_bonus).keep("--expert-bonus", expert_bonus, &mut notes),
            drafts,
            slots,
            cache_ram,
        };
        (asked, notes)
    }

    /// Whether a profile places the experts at this start.
    pub(super) fn places_by_profile(&self) -> bool {
        self.expert_profile.is_some() || (self.learned_profile.as_ref()).is_some_and(|p| p.exists())
    }
}

impl Drafts {
    /// The rule the drafts are read by, and the breaker that rests the network that drafts, which
    /// needs a gated rule: with one that is the default, else the tuned rule.
    pub(super) fn read_by(&self) -> Result<(Rule, Option<Breaker>), Ungated> {
        let gated = || Rule::Set((Verify::DEFAULT.parse()).expect("the default is a rule"));
        let default = || self.out.map_or(Rule::Tuned, |_| gated());
        let rule = self.rule.unwrap_or_else(default);
        let breaker = |limits| match rule {
            Rule::Set(verify) => Breaker::new(limits, verify).ok_or(Ungated),
            Rule::Tuned => Err(Ungated),
        };
        Ok((rule, self.out.map(breaker).transpose()?))
    }
}

/// A drafter is to rest, but its drafts are read by a rule that does not tell when they fail.
#[derive(Debug, thiserror::Error)]
#[error("--drafter-out needs a gated rule: --drafts gated:<kept>:<chance>")]
pub struct Ungated;
