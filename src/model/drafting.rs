//! Decoding with drafts, for the engine's models.

use super::{Model, Sequence};
use crate::deepseek41::model::draft::Drafter;
use crate::drafting::dflash2::Dflash2;
use crate::drafting::{self, DraftCounts, DraftTook, Pass};
use crate::gpu::{Bytes, GpuError};
use crate::grammar::Grammar;
use crate::logits::{Logits, Needs};
use crate::payoff::{Chooser, Phase};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::{glm, hy, nemochonk, qwen4};

/// A network beside a model that drafts for it.
pub enum Network<'a> {
    DeepSeek(Box<Drafter<'a>>),
    Dflash2(Box<Dflash2<'a>>),
    Hy(Box<hy::draft::Drafter<'a>>),
}

/// A conversation's decoding with the drafts of what drafts for its model.
pub enum Drafting<'d, 'a> {
    DeepSeek(drafting::Drafting<&'d Drafter<'a>>),
    Qwen4(drafting::Drafting<qwen4::draft::NextToken>),
    Dflash2(drafting::Drafting<&'d Dflash2<'a>>),
    NemoChonk(drafting::Drafting<nemochonk::draft::NextToken>),
    Glm(drafting::Drafting<glm::draft::NextToken>),
    Hy(drafting::Drafting<&'d hy::draft::Drafter<'a>>),
}

/// A drafting in host memory.
pub enum SavedDrafting<'d, 'a> {
    DeepSeek(drafting::SavedDrafting<&'d Drafter<'a>>),
    Qwen4(drafting::SavedDrafting<qwen4::draft::NextToken>),
    Dflash2(drafting::SavedDrafting<&'d Dflash2<'a>>),
    NemoChonk(drafting::SavedDrafting<nemochonk::draft::NextToken>),
    Glm(drafting::SavedDrafting<glm::draft::NextToken>),
    Hy(drafting::SavedDrafting<&'d hy::draft::Drafter<'a>>),
}

/// Does the same with the drafting of either model.
macro_rules! of {
    ($drafting:expr, $it:ident => $does:expr) => {
        match $drafting {
            Self::DeepSeek($it) => $does,
            Self::Qwen4($it) => $does,
            Self::Dflash2($it) => $does,
            Self::NemoChonk($it) => $does,
            Self::Glm($it) => $does,
            Self::Hy($it) => $does,
        }
    };
}

/// Does the same with the drafting of either model beside its model and sequence.
macro_rules! beside {
    ($drafting:expr, $model:ident, $sequence:ident, $it:ident => $does:expr) => {
        match ($drafting, $model, $sequence) {
            (Self::DeepSeek($it), Model::DeepSeek($model), Sequence::DeepSeek($sequence)) => $does,
            (Self::Qwen4($it), Model::Qwen4($model), Sequence::Qwen4($sequence)) => $does,
            (Self::Dflash2($it), Model::Qwen4($model), Sequence::Qwen4($sequence)) => $does,
            (Self::NemoChonk($it), Model::NemoChonk($model), Sequence::NemoChonk($sequence)) => {
                $does
            }
            (Self::Glm($it), Model::Glm($model), Sequence::Glm($sequence)) => $does,
            (Self::Hy($it), Model::Hy($model), Sequence::Hy($sequence)) => $does,
            _ => panic!("a drafting of another model"),
        }
    };
}

impl<'d, 'a> Drafting<'d, 'a> {
    /// The drafting of `model`, whose steps read the drafts `chooser` picks, for conversations of up to
    /// `context` tokens: by `drafter`, or by the next-token layer the model holds.
    #[must_use]
    pub fn of(
        model: &Model,
        drafter: Option<&'d Network<'a>>,
        chooser: Chooser,
        context: TokenCount,
    ) -> Option<Self> {
        // TODO: draft copies of the text for models without a drafter too.
        match model {
            Model::DeepSeek(_) => match drafter? {
                Network::DeepSeek(it) => Some(Self::DeepSeek(drafting::Drafting::new(
                    it, chooser, context,
                ))),
                Network::Dflash2(_) | Network::Hy(_) => None,
            },
            Model::Qwen4(_) if let Some(Network::Dflash2(it)) = drafter => {
                Some(Self::Dflash2(drafting::Drafting::new(it, chooser, context)))
            }
            Model::Qwen4(model) => model.drafts().then(|| {
                let own = qwen4::draft::NextToken;
                Self::Qwen4(drafting::Drafting::new(own, chooser, context))
            }),
            Model::NemoChonk(model) => model.drafts().then(|| {
                let own = nemochonk::draft::NextToken;
                Self::NemoChonk(drafting::Drafting::new(own, chooser, context))
            }),
            Model::Glm(model) => model.drafts().then(|| {
                let own = glm::draft::NextToken;
                Self::Glm(drafting::Drafting::new(own, chooser, context))
            }),
            // TODO: draft with the next-token layer of Hy4.1 Flash's files that have one.
            Model::Hy(_) => match drafter? {
                Network::Hy(it) => Some(Self::Hy(drafting::Drafting::new(it, chooser, context))),
                Network::DeepSeek(_) | Network::Dflash2(_) => None,
            },
        }
    }
}

impl Drafting<'_, '_> {
    /// As [`drafting::Drafting::fresh`].
    #[must_use]
    pub fn fresh(&self) -> Self {
        match self {
            Self::DeepSeek(drafting) => Self::DeepSeek(drafting.fresh()),
            Self::Qwen4(drafting) => Self::Qwen4(drafting.fresh()),
            Self::Dflash2(drafting) => Self::Dflash2(drafting.fresh()),
            Self::NemoChonk(drafting) => Self::NemoChonk(drafting.fresh()),
            Self::Glm(drafting) => Self::Glm(drafting.fresh()),
            Self::Hy(drafting) => Self::Hy(drafting.fresh()),
        }
    }

    /// As [`drafting::Drafting::counts`].
    #[must_use]
    pub const fn counts(&self) -> DraftCounts {
        of!(self, drafting => drafting.counts())
    }

    /// As [`drafting::Drafting::pass`].
    #[must_use]
    pub fn pass(&self) -> Option<Pass> {
        of!(self, drafting => drafting.pass())
    }

    /// As [`drafting::Drafting::took`].
    #[must_use]
    pub fn took(&self) -> Option<DraftTook> {
        of!(self, drafting => drafting.took())
    }

    /// As [`drafting::Drafting::mark`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the mark.
    pub fn mark(&mut self) -> Result<(), GpuError> {
        of!(self, drafting => drafting.mark())
    }

    /// As [`drafting::Drafting::rewind`].
    ///
    /// # Panics
    ///
    /// When the GPU cannot copy the mark back.
    pub fn rewind(&mut self, to: Position) {
        of!(self, drafting => drafting.rewind(to));
    }

    /// As [`drafting::Drafting::read`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `model` or `sequence` is another than its own.
    pub fn read(
        &mut self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
    ) -> Result<Vec<f32>, GpuError> {
        beside!(self, model, sequence, drafting => drafting.read(model, sequence, tokens))
    }

    /// As [`drafting::Drafting::next`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `model` or `sequence` is another than its own.
    pub fn next(
        &mut self,
        model: &Model,
        sequence: &mut Sequence,
        token: TokenId,
        phase: Phase,
        needs: Needs,
        grammar: Option<&mut Grammar>,
    ) -> Result<Logits, GpuError> {
        beside!(self, model, sequence, drafting => {
            drafting.next(model, sequence, token, phase, needs, grammar)
        })
    }

    /// As [`drafting::Drafting::settle`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot copy the states back.
    ///
    /// # Panics
    ///
    /// When `model` or `sequence` is another than its own.
    pub fn settle(&mut self, model: &Model, sequence: &mut Sequence) -> Result<(), GpuError> {
        beside!(self, model, sequence, drafting => drafting.settle(model, sequence))
    }
}

impl<'d, 'a> Drafting<'d, 'a> {
    /// As [`drafting::Drafting::save`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy what the drafter keeps.
    pub fn save(&mut self) -> Result<SavedDrafting<'d, 'a>, GpuError> {
        match self {
            Self::DeepSeek(drafting) => drafting.save().map(SavedDrafting::DeepSeek),
            Self::Qwen4(drafting) => drafting.save().map(SavedDrafting::Qwen4),
            Self::Dflash2(drafting) => drafting.save().map(SavedDrafting::Dflash2),
            Self::NemoChonk(drafting) => drafting.save().map(SavedDrafting::NemoChonk),
            Self::Glm(drafting) => drafting.save().map(SavedDrafting::Glm),
            Self::Hy(drafting) => drafting.save().map(SavedDrafting::Hy),
        }
    }
}

impl<'d, 'a> SavedDrafting<'d, 'a> {
    /// As [`drafting::SavedDrafting::bytes`].
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        of!(self, saved => saved.bytes())
    }

    /// As [`drafting::SavedDrafting::restore`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(self) -> Result<Drafting<'d, 'a>, GpuError> {
        match self {
            Self::DeepSeek(saved) => saved.restore().map(Drafting::DeepSeek),
            Self::Qwen4(saved) => saved.restore().map(Drafting::Qwen4),
            Self::Dflash2(saved) => saved.restore().map(Drafting::Dflash2),
            Self::NemoChonk(saved) => saved.restore().map(Drafting::NemoChonk),
            Self::Glm(saved) => saved.restore().map(Drafting::Glm),
            Self::Hy(saved) => saved.restore().map(Drafting::Hy),
        }
    }
}
