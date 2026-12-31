//! The models the engine serves, each behind the same calls.

pub mod asked;
mod cards;
#[cfg(test)]
pub(crate) mod fixture;
pub mod load;

mod drafting;
#[cfg(test)]
mod tests;

use crate::deepseek41;
use crate::experts::places::Places;
use crate::glm;
use crate::gpu::{Bytes, GpuError};
use crate::hy;
use crate::logits::{Logits, Needs};
use crate::lookup::given::Given;
use crate::lookup::remembered::Lookups;
use crate::nemochonk;
pub use crate::pass::Zeros;
use crate::qwen4;
use crate::stats::ExpertCount;
use crate::tokens::{Position, TokenCount, TokenId};
pub use drafting::{Drafting, Network, SavedDrafting};
use std::ops::Range;

/// A loaded model of one of the architectures yas runs.
pub enum Model<'a> {
    DeepSeek(Box<deepseek41::model::Model<'a>>),
    Qwen4(Box<qwen4::model::Model<'a>>),
    NemoChonk(Box<nemochonk::model::Model<'a>>),
    Glm(Box<glm::model::Model<'a>>),
    Hy(Box<hy::model::Model<'a>>),
}

/// What a sequence of a [`Model`] carries from pass to pass.
pub enum Sequence {
    DeepSeek(Box<deepseek41::model::Sequence>),
    Qwen4(Box<qwen4::model::Sequence>),
    NemoChonk(Box<nemochonk::model::Sequence>),
    Glm(Box<glm::memory::Sequence>),
    Hy(Box<hy::memory::Sequence>),
}

/// A sequence copied to host memory, with its marks, to go on with later.
pub enum Saved {
    DeepSeek(deepseek41::model::Saved),
    Qwen4(qwen4::model::Saved),
    NemoChonk(nemochonk::model::Saved),
    Glm(glm::memory::Saved),
    Hy(hy::memory::Saved),
}

impl Sequence {
    /// Has the tokens of later passes enter as the rows of `given` at its positions, and as their embeddings at
    /// all others.
    pub fn give(&mut self, given: Given) {
        match self {
            Self::DeepSeek(sequence) => sequence.give(given),
            Self::Qwen4(sequence) => sequence.give(given),
            Self::NemoChonk(sequence) => sequence.give(given),
            Self::Glm(sequence) => sequence.give(given),
            Self::Hy(sequence) => sequence.give(given),
        }
    }

    /// The rows that some of its tokens enter as.
    #[must_use]
    pub fn given(&self) -> &Given {
        match self {
            Self::DeepSeek(sequence) => sequence.given(),
            Self::Qwen4(sequence) => sequence.given(),
            Self::NemoChonk(sequence) => sequence.given(),
            Self::Glm(sequence) => sequence.given(),
            Self::Hy(sequence) => sequence.given(),
        }
    }

    /// The position of its next token.
    #[must_use]
    pub fn next(&self) -> Position {
        match self {
            Self::DeepSeek(sequence) => sequence.next(),
            Self::Qwen4(sequence) => sequence.next(),
            Self::NemoChonk(sequence) => sequence.next(),
            Self::Glm(sequence) => sequence.next(),
            Self::Hy(sequence) => sequence.next(),
        }
    }

    /// The most tokens of a pass it takes back inside: a step's token and its drafts.
    #[must_use]
    pub fn back(&self) -> usize {
        match self {
            Self::DeepSeek(sequence) => sequence.back(),
            Self::Qwen4(sequence) => sequence.back(),
            Self::NemoChonk(sequence) => sequence.back(),
            Self::Glm(sequence) => sequence.back(),
            Self::Hy(sequence) => sequence.back(),
        }
    }

    /// Whether its copy in host memory is under way or done, as [`Model::save_piece`] began it.
    #[must_use]
    pub fn saving(&self) -> bool {
        match self {
            Self::DeepSeek(sequence) => sequence.saving(),
            Self::Qwen4(sequence) => sequence.saving(),
            Self::NemoChonk(sequence) => sequence.saving(),
            Self::Glm(sequence) => sequence.saving(),
            Self::Hy(sequence) => sequence.saving(),
        }
    }

    /// Host memory that its copy takes.
    #[must_use]
    pub fn copied(&self) -> Bytes {
        match self {
            Self::DeepSeek(sequence) => sequence.copied(),
            Self::Qwen4(sequence) => sequence.copied(),
            Self::NemoChonk(sequence) => sequence.copied(),
            Self::Glm(sequence) => sequence.copied(),
            Self::Hy(sequence) => sequence.copied(),
        }
    }

    /// Host memory that a whole copy of it takes, with its marks.
    #[must_use]
    pub fn copy_bytes(&mut self) -> Bytes {
        match self {
            Self::DeepSeek(sequence) => sequence.copy_bytes(),
            Self::Qwen4(sequence) => sequence.copy_bytes(),
            Self::NemoChonk(sequence) => sequence.copy_bytes(),
            Self::Glm(sequence) => sequence.copy_bytes(),
            Self::Hy(sequence) => sequence.copy_bytes(),
        }
    }

    /// Lets go of its copy in host memory.
    pub fn drop_copy(&mut self) {
        match self {
            Self::DeepSeek(sequence) => sequence.drop_copy(),
            Self::Qwen4(sequence) => sequence.drop_copy(),
            Self::NemoChonk(sequence) => sequence.drop_copy(),
            Self::Glm(sequence) => sequence.drop_copy(),
            Self::Hy(sequence) => sequence.drop_copy(),
        }
    }
}

impl Saved {
    /// Where the sequence can go back to, earliest first.
    #[must_use]
    pub fn marks(&self) -> Vec<Position> {
        match self {
            Self::DeepSeek(saved) | Self::Hy(saved) => saved.marks(),
            Self::Qwen4(saved) => saved.marks(),
            Self::NemoChonk(saved) | Self::Glm(saved) => saved.marks(),
        }
    }

    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        match self {
            Self::DeepSeek(saved) | Self::Hy(saved) => saved.bytes(),
            Self::Qwen4(saved) => saved.bytes(),
            Self::NemoChonk(saved) | Self::Glm(saved) => saved.bytes(),
        }
    }
}

impl<'a> Model<'a> {
    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        match self {
            Self::DeepSeek(model) => Sequence::DeepSeek(Box::new(model.sequence())),
            Self::Qwen4(model) => Sequence::Qwen4(Box::new(model.sequence())),
            Self::NemoChonk(model) => Sequence::NemoChonk(Box::new(model.sequence())),
            Self::Glm(model) => Sequence::Glm(Box::new(model.sequence())),
            Self::Hy(model) => Sequence::Hy(Box::new(model.sequence())),
        }
    }

    /// The most tokens a sequence holds, prompt and answer together.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        match self {
            Self::DeepSeek(model) => model.context(),
            Self::Qwen4(model) => model.context(),
            Self::NemoChonk(model) => model.context(),
            Self::Glm(model) => model.context(),
            Self::Hy(model) => model.context(),
        }
    }

    /// Lends the experts what a step of a new conversation leaves of the GPU's memory, filled with copies of the
    /// hottest; gives how many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn fill_unused(&self) -> Result<ExpertCount, GpuError> {
        match self {
            Self::DeepSeek(model) => model.fill_unused(),
            Self::Qwen4(model) => model.fill_unused(),
            Self::NemoChonk(model) => model.fill_unused(),
            Self::Glm(model) => model.fill_unused(),
            Self::Hy(model) => model.fill_unused(),
        }
    }

    /// Drops the work that passes of a few tokens captured, which the next ones capture anew.
    pub fn drop_captures(&self) {
        match self {
            Self::DeepSeek(model) => {
                if let Some(captured) = model.captured() {
                    captured.clear();
                }
            }
            Self::Qwen4(model) => model.captured().clear(),
            Self::NemoChonk(model) => model.captured().clear(),
            Self::Glm(model) => {
                if let Some(captured) = model.captured() {
                    captured.clear();
                }
            }
            Self::Hy(model) => {
                if let Some(captured) = model.captured() {
                    captured.clear();
                }
            }
        }
    }

    /// Runs launches of a pass of `tokens` tokens that a pass so long is timed by alone, on zeros.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn read_zeros(&self, tokens: TokenCount) -> Result<Zeros, GpuError> {
        match self {
            Self::Qwen4(model) => model.read_zeros(tokens.0 as usize),
            Self::DeepSeek(_) | Self::NemoChonk(_) | Self::Glm(_) | Self::Hy(_) => {
                Ok(Zeros::NoReads)
            }
        }
    }

    /// Feeds `tokens` to `sequence` and gives the logits after the last of them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work; the sequence is then of no use.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model, and as the model's own `forward` does.
    pub fn forward(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
    ) -> Result<Vec<f32>, GpuError> {
        let logits = self.forward_for(tokens, sequence, Needs::All)?;
        Ok(logits.into_all())
    }

    /// [`Model::forward`], the logits as far as `needs` says.
    ///
    /// # Errors
    ///
    /// As [`Model::forward`].
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_for(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        needs: Needs,
    ) -> Result<Logits, GpuError> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                Ok(model.forward_for(tokens, sequence, needs))
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                model.forward_for(tokens, sequence, needs)
            }
            (Self::NemoChonk(model), Sequence::NemoChonk(sequence)) => {
                model.forward_for(tokens, sequence, needs)
            }
            (Self::Glm(model), Sequence::Glm(sequence)) => {
                model.forward_for(tokens, sequence, needs)
            }
            (Self::Hy(model), Sequence::Hy(sequence)) => model.forward_for(tokens, sequence, needs),
            _ => panic!("a sequence of another model"),
        }
    }

    /// Marks where `sequence` stands between two passes, to go back to.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the mark; the sequence goes on without it.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    pub fn mark(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                sequence.mark(model.gpu()).map(drop)
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                model.settle_states(sequence)?;
                sequence.mark(Some(model.gpu())).map(drop)
            }
            (Self::NemoChonk(model), Sequence::NemoChonk(sequence)) => {
                model.settle_states(sequence)?;
                sequence.mark(Some(model.gpu())).map(drop)
            }
            (Self::Glm(model), Sequence::Glm(sequence)) => sequence.mark(model.gpu()).map(drop),
            (Self::Hy(model), Sequence::Hy(sequence)) => sequence.mark(model.gpu()).map(drop),
            _ => panic!("a sequence of another model"),
        }
    }

    /// Takes `sequence` back to its last mark at or before `to`, and gives the mark's position;
    /// `None`, the sequence left as it is, when it has no such mark.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the mark back; the sequence is then of no use.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    pub fn rewind(
        &self,
        sequence: &mut Sequence,
        to: Position,
    ) -> Result<Option<Position>, GpuError> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                sequence.rewind(model.gpu(), to)
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                sequence.rewind(Some(model.gpu()), to)
            }
            (Self::NemoChonk(model), Sequence::NemoChonk(sequence)) => {
                sequence.rewind(Some(model.gpu()), to)
            }
            (Self::Glm(model), Sequence::Glm(sequence)) => sequence.rewind(model.gpu(), to),
            (Self::Hy(model), Sequence::Hy(sequence)) => sequence.rewind(model.gpu(), to),
            _ => panic!("a sequence of another model"),
        }
    }

    /// Where `sequence` can go back to, earliest first.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    #[must_use]
    pub fn marks(&self, sequence: &Sequence) -> Vec<Position> {
        match (self, sequence) {
            (Self::DeepSeek(_), Sequence::DeepSeek(sequence)) => sequence.marks(),
            (Self::Qwen4(_), Sequence::Qwen4(sequence)) => sequence.marks(),
            (Self::NemoChonk(_), Sequence::NemoChonk(sequence)) => sequence.marks(),
            (Self::Glm(_), Sequence::Glm(sequence)) => sequence.marks(),
            (Self::Hy(_), Sequence::Hy(sequence)) => sequence.marks(),
            _ => panic!("a sequence of another model"),
        }
    }

    /// GPU memory `sequence` holds, its marks' included.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    #[must_use]
    pub fn holds(&self, sequence: &Sequence) -> Bytes {
        match (self, sequence) {
            (Self::DeepSeek(_), Sequence::DeepSeek(sequence)) => sequence.bytes(),
            (Self::Qwen4(_), Sequence::Qwen4(sequence)) => sequence.bytes(),
            (Self::NemoChonk(_), Sequence::NemoChonk(sequence)) => sequence.bytes(),
            (Self::Glm(_), Sequence::Glm(sequence)) => sequence.bytes(),
            (Self::Hy(_), Sequence::Hy(sequence)) => sequence.bytes(),
            _ => panic!("a sequence of another model"),
        }
    }

    /// GPU memory lacking for `sequence` to read the positions `reads`, and a step's drafts after
    /// them, beside all that lies there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    pub fn lacks(
        &self,
        sequence: &mut Sequence,
        reads: &Range<Position>,
    ) -> Result<Bytes, GpuError> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => model.lacks(sequence, reads),
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => model.lacks(sequence, reads),
            (Self::NemoChonk(model), Sequence::NemoChonk(sequence)) => model.lacks(sequence, reads),
            (Self::Glm(model), Sequence::Glm(sequence)) => model.lacks(sequence, reads),
            (Self::Hy(model), Sequence::Hy(sequence)) => model.lacks(sequence, reads),
            _ => panic!("a sequence of another model"),
        }
    }

    /// Brings the copy of `sequence` in host memory at most `most` bytes nearer to what it holds, and gives how
    /// many; `None` where it is up to date. What the last copy holds already is not copied again.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    pub fn save_piece(
        &self,
        sequence: &mut Sequence,
        most: Bytes,
    ) -> Result<Option<Bytes>, GpuError> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                sequence.save_piece(model.gpu(), most)
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                model.settle_states(sequence)?;
                sequence.save_piece(Some(model.gpu()), most)
            }
            (Self::NemoChonk(model), Sequence::NemoChonk(sequence)) => {
                model.settle_states(sequence)?;
                sequence.save_piece(Some(model.gpu()), most)
            }
            (Self::Glm(model), Sequence::Glm(sequence)) => sequence.save_piece(model.gpu(), most),
            (Self::Hy(model), Sequence::Hy(sequence)) => sequence.save_piece(model.gpu(), most),
            _ => panic!("a sequence of another model"),
        }
    }

    /// The copy of `sequence` in host memory, with the parts it lacks; `sequence` keeps none.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    pub fn saved(&self, sequence: &mut Sequence) -> Result<Saved, GpuError> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                sequence.save(model.gpu()).map(Saved::DeepSeek)
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                model.settle_states(sequence)?;
                sequence.save(Some(model.gpu())).map(Saved::Qwen4)
            }
            (Self::NemoChonk(model), Sequence::NemoChonk(sequence)) => {
                model.settle_states(sequence)?;
                sequence.save(Some(model.gpu())).map(Saved::NemoChonk)
            }
            (Self::Glm(model), Sequence::Glm(sequence)) => {
                sequence.save(model.gpu()).map(Saved::Glm)
            }
            (Self::Hy(model), Sequence::Hy(sequence)) => sequence.save(model.gpu()).map(Saved::Hy),
            _ => panic!("a sequence of another model"),
        }
    }

    /// The sequence `saved` holds, back where the model runs it; `saved` stays its copy.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    ///
    /// # Panics
    ///
    /// When `saved` is of another model.
    pub fn restore(&self, saved: Saved) -> Result<Sequence, GpuError> {
        Ok(match (self, saved) {
            (Self::DeepSeek(model), Saved::DeepSeek(saved)) => {
                Sequence::DeepSeek(Box::new(model.restore(saved)?))
            }
            (Self::Qwen4(model), Saved::Qwen4(saved)) => {
                Sequence::Qwen4(Box::new(model.restore(saved)?))
            }
            (Self::NemoChonk(model), Saved::NemoChonk(saved)) => {
                Sequence::NemoChonk(Box::new(model.restore(saved)?))
            }
            (Self::Glm(model), Saved::Glm(saved)) => Sequence::Glm(Box::new(model.restore(saved)?)),
            (Self::Hy(model), Saved::Hy(saved)) => Sequence::Hy(Box::new(model.restore(saved)?)),
            _ => panic!("a sequence of another model"),
        })
    }

    /// Where its routed experts lie, and those of the networks beside it.
    #[must_use]
    pub fn places(&self) -> &Places<'a> {
        match self {
            Self::DeepSeek(model) => model.places(),
            Self::Qwen4(model) => model.places(),
            Self::NemoChonk(model) => model.places(),
            Self::Glm(model) => model.places(),
            Self::Hy(model) => model.places(),
        }
    }

    /// The tables it looks its n-grams' rows up in, where it has some.
    #[must_use]
    pub fn lookups(&self) -> Option<Lookups<'_>> {
        match self {
            Self::DeepSeek(model) => model.lookups(),
            Self::Qwen4(model) => Some(model.lookups()),
            Self::Hy(model) => Some(model.lookups()),
            Self::NemoChonk(_) | Self::Glm(_) => None,
        }
    }
}
