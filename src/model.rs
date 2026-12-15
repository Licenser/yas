//! The models the engine serves, each behind the same calls.

use crate::deepseek41;
use crate::deepseek41::moe::Picks;
use crate::gpu::{Bytes, GpuError};
use crate::qwen4;
use crate::tokens::{Position, TokenCount, TokenId};

/// A loaded model of one of the architectures yas runs.
pub enum Model<'a> {
    DeepSeek(Box<deepseek41::model::Model<'a>>),
    Qwen4(Box<qwen4::model::Model<'a>>),
}

/// What a sequence of a [`Model`] carries from pass to pass.
pub enum Sequence {
    DeepSeek(deepseek41::model::Sequence),
    Qwen4(qwen4::model::Sequence),
}

impl Model<'_> {
    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        match self {
            Self::DeepSeek(model) => Sequence::DeepSeek(model.sequence()),
            Self::Qwen4(model) => Sequence::Qwen4(model.sequence()),
        }
    }

    /// Feeds `tokens` to `sequence` and gives the logits after the last of them.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model, as the model's own `forward` does, or when the GPU
    /// cannot do the work.
    pub fn forward(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Vec<f32> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                model.forward(tokens, sequence)
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => (model.forward(tokens, sequence))
                .unwrap_or_else(|err| panic!("the GPU cannot run the pass: {err}")),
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
                model.mark(sequence).map(|_| ())
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => model.mark(sequence),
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
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => model.rewind(sequence, to),
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => model.rewind(sequence, to),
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
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => model.marks(sequence),
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => model.marks(sequence),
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
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => model.holds(sequence),
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => model.holds(sequence),
            _ => panic!("a sequence of another model"),
        }
    }

    /// GPU memory other sequences may hold while `sequence` reads up to `tokens` tokens.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    #[must_use]
    pub fn room(&self, sequence: &Sequence, tokens: TokenCount) -> Bytes {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(_)) => model.room(),
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => model.room(sequence, tokens),
            _ => panic!("a sequence of another model"),
        }
    }

    /// How many marks a sequence keeps, its latest.
    #[must_use]
    pub fn marks_kept(&self) -> usize {
        match self {
            Self::DeepSeek(_) => deepseek41::model::MARKS,
            Self::Qwen4(_) => qwen4::model::MARKS,
        }
    }

    /// How often each layer picked each of its experts since the last call, of a model that
    /// counts its picks.
    #[must_use]
    pub fn take_picks(&self) -> Vec<Vec<Picks>> {
        match self {
            Self::DeepSeek(model) => model.take_picks(),
            Self::Qwen4(_) => Vec::new(),
        }
    }

    /// Each layer's experts' shares of its picks since the model was loaded, of a model that
    /// counts its picks.
    #[must_use]
    pub fn picked(&self) -> Vec<Vec<f64>> {
        match self {
            Self::DeepSeek(model) => model.picked(),
            Self::Qwen4(_) => Vec::new(),
        }
    }
}
