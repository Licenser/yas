//! Everything the command line asks of a model, in one value, and what a model answers to it.

#[cfg(test)]
pub(super) mod tests;

use crate::attention::kept::Precision;
use crate::engine::Slots;
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, Ordinal};
use crate::lora;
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
    /// The folder of the files in which yas keeps what it learns of each model; it learns nothing if none.
    pub profiles: Option<PathBuf>,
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
    /// How keys and values are kept, as the model does by default if none.
    pub cache_precision: Option<Precision>,
    /// Whether the cards may multiply f16 and BF16 matrices in f16 for fewer tokens than they do by default.
    pub f16_products: bool,
    /// The memory of a running `share-weights` that keeps the weights.
    #[cfg(feature = "share-weights")]
    pub shared_weights: Option<PathBuf>,
}

/// The drafts a model is asked to decode with.
#[derive(Clone, Debug, PartialEq)]
pub struct Drafts {
    pub from: DraftSource,
    /// Whether the experts of the network that drafts keep the precision of its file on cards that
    /// do not hold all weights too.
    pub full_precision: bool,
    /// The card of the network that drafts.
    pub card: Option<Ordinal>,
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
    pub own_drafts: Answer,
    pub cache_precision: Answer,
    pub f16_products: Answer,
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
            let drafts = answer.keep(option, Some(drafts), &mut notes)?;
            let card = (answers.draft_card).keep("--draft-card", drafts.card, &mut notes);
            Some(Drafts { card, ..drafts })
        });
        let precision = answers.cache_precision;
        let products = (answers.f16_products).keep(
            "--f16-products",
            self.f16_products.then_some(()),
            &mut notes,
        );
        let asked = Self {
            drafts,
            f16_products: products.is_some(),
            cache_precision: precision.keep("--cache-precision", self.cache_precision, &mut notes),
            ..self
        };
        (asked, notes)
    }
}
