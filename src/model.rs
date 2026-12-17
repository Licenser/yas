//! The models the engine serves, each behind the same calls.

pub mod asked;
pub mod load;

use crate::deepseek41;
use crate::deepseek41::model::Place;
use crate::experts::{Picks, PlaceId};
use crate::gpu::{Bytes, Gpu, GpuError};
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

/// A sequence copied to host memory, with its marks, to go on with later.
pub enum Saved {
    DeepSeek(deepseek41::model::Saved),
    Qwen4(qwen4::model::Saved),
}

/// A copy of a sequence to host memory under way, which may lack parts of it.
pub struct Saving(Saved);

impl Saving {
    /// Host memory it takes so far.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        self.0.bytes()
    }
}

/// A copy that lacks nothing.
impl From<Saved> for Saving {
    fn from(saved: Saved) -> Self {
        Self(saved)
    }
}

impl Saved {
    /// Where the sequence can go back to, earliest first.
    #[must_use]
    pub fn marks(&self) -> Vec<Position> {
        match self {
            Self::DeepSeek(saved) => saved.marks(),
            Self::Qwen4(saved) => saved.marks(),
        }
    }

    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        match self {
            Self::DeepSeek(saved) => saved.bytes(),
            Self::Qwen4(saved) => saved.bytes(),
        }
    }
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

    /// The start of a copy of `sequence` in host memory, with its marks: [`Model::save_part`] adds
    /// its parts and [`Model::saved`] ends it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    pub fn saving(&self, sequence: &Sequence) -> Result<Saving, GpuError> {
        Ok(Saving(match (self, sequence) {
            (Self::DeepSeek(_), Sequence::DeepSeek(sequence)) => Saved::DeepSeek(sequence.saving()),
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                Saved::Qwen4(model.saving(sequence)?)
            }
            _ => panic!("a sequence of another model"),
        }))
    }

    /// Copies the next part of `sequence`, about a layer's, to `saving`, a copy of it as it still
    /// is, and gives whether one was left.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    ///
    /// # Panics
    ///
    /// When `sequence` or `saving` is of another model.
    pub fn save_part(&self, sequence: &Sequence, saving: &mut Saving) -> Result<bool, GpuError> {
        match (self, sequence, &mut saving.0) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence), Saved::DeepSeek(saved)) => {
                model.save_part(sequence, saved)
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence), Saved::Qwen4(saved)) => {
                model.save_part(sequence, saved)
            }
            _ => panic!("a sequence of another model"),
        }
    }

    /// The copy of `sequence` that `saving` began, with the parts it lacks.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy them.
    ///
    /// # Panics
    ///
    /// When `sequence` or `saving` is of another model.
    pub fn saved(&self, sequence: &Sequence, mut saving: Saving) -> Result<Saved, GpuError> {
        while self.save_part(sequence, &mut saving)? {}
        Ok(saving.0)
    }

    /// The sequence `saved` holds, back where the model runs it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    ///
    /// # Panics
    ///
    /// When `saved` is of another model.
    pub fn restore(&self, saved: &Saved) -> Result<Sequence, GpuError> {
        Ok(match (self, saved) {
            (Self::DeepSeek(model), Saved::DeepSeek(saved)) => {
                Sequence::DeepSeek(model.restore(saved)?)
            }
            (Self::Qwen4(model), Saved::Qwen4(saved)) => Sequence::Qwen4(model.restore(saved)?),
            _ => panic!("a sequence of another model"),
        })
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
            Self::Qwen4(model) => model.take_picks(),
        }
    }

    /// Each layer's experts' shares of its picks since the model was loaded, of a model that
    /// counts its picks.
    #[must_use]
    pub fn picked(&self) -> Vec<Vec<f64>> {
        match self {
            Self::DeepSeek(model) => model.picked(),
            Self::Qwen4(model) => model.picked(),
        }
    }

    /// Where a single token runs the experts of each layer whose picks the model counts; `gpus` are
    /// those it was loaded on.
    #[must_use]
    pub fn places(&self, gpus: &[Gpu]) -> Vec<Vec<PlaceId>> {
        let host = PlaceId(gpus.len());
        match self {
            Self::DeepSeek(model) => {
                let place = |place: &Place| match place {
                    Place::Gpu => PlaceId(0),
                    Place::Cache(gpu) => PlaceId(*gpu),
                    Place::Host => host,
                };
                let layers = model.places(gpus);
                (layers.iter())
                    .map(|layer| layer.iter().map(place).collect())
                    .collect()
            }
            Self::Qwen4(model) => model.places(host),
        }
    }

    /// Each layer's experts' shares of its picks by the profile that places them, with one.
    #[must_use]
    pub fn shares(&self) -> Option<Vec<Vec<f64>>> {
        match self {
            Self::DeepSeek(model) => model.shares().map(<[_]>::to_vec),
            Self::Qwen4(_) => None,
        }
    }
}
