//! The models the engine serves, each behind the same calls.

pub mod asked;
pub mod load;

mod drafting;

use crate::deepseek41;
use crate::deepseek41::model::Place;
use crate::experts::{Picks, PlaceId};
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::qwen4;
use crate::tokens::{Position, TokenId};
pub use drafting::{Drafting, SavedDrafting};
use std::ops::Range;

/// A loaded model of one of the architectures yas runs.
pub enum Model<'a> {
    DeepSeek(Box<deepseek41::model::Model<'a>>),
    Qwen4(Box<qwen4::model::Model<'a>>),
}

/// What a sequence of a [`Model`] carries from pass to pass.
pub enum Sequence {
    DeepSeek(Box<deepseek41::model::Sequence>),
    Qwen4(Box<qwen4::model::Sequence>),
}

/// A sequence copied to host memory, with its marks, to go on with later.
pub enum Saved {
    DeepSeek(deepseek41::model::Saved),
    Qwen4(qwen4::model::Saved),
}

impl Sequence {
    /// Whether its copy in host memory is under way or done, as [`Model::save_part`] began it.
    #[must_use]
    pub fn saving(&self) -> bool {
        match self {
            Self::DeepSeek(sequence) => sequence.saving(),
            Self::Qwen4(sequence) => sequence.saving(),
        }
    }

    /// Host memory that its copy takes.
    #[must_use]
    pub fn copied(&self) -> Bytes {
        match self {
            Self::DeepSeek(sequence) => sequence.copied(),
            Self::Qwen4(sequence) => sequence.copied(),
        }
    }

    /// Host memory that a whole copy of it takes, with its marks.
    #[must_use]
    pub fn copy_bytes(&mut self) -> Bytes {
        match self {
            Self::DeepSeek(sequence) => sequence.copy_bytes(),
            Self::Qwen4(sequence) => sequence.copy_bytes(),
        }
    }

    /// Lets go of its copy in host memory.
    pub fn drop_copy(&mut self) {
        match self {
            Self::DeepSeek(sequence) => sequence.drop_copy(),
            Self::Qwen4(sequence) => sequence.drop_copy(),
        }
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
            Self::DeepSeek(model) => Sequence::DeepSeek(Box::new(model.sequence())),
            Self::Qwen4(model) => Sequence::Qwen4(Box::new(model.sequence())),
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
                sequence.mark(model.gpu()).map(drop)
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                sequence.mark(Some(model.gpu())).map(drop)
            }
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
            _ => panic!("a sequence of another model"),
        }
    }

    /// Brings the copy of `sequence` in host memory a part nearer to what it holds, about a layer's,
    /// and gives whether one was left; of rows that only grow, those added since the last copy.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    ///
    /// # Panics
    ///
    /// When `sequence` is of another model.
    pub fn save_part(&self, sequence: &mut Sequence) -> Result<bool, GpuError> {
        match (self, sequence) {
            (Self::DeepSeek(model), Sequence::DeepSeek(sequence)) => {
                sequence.save_part(model.gpu())
            }
            (Self::Qwen4(model), Sequence::Qwen4(sequence)) => {
                sequence.save_part(Some(model.gpu()))
            }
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
                sequence.save(Some(model.gpu())).map(Saved::Qwen4)
            }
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
            _ => panic!("a sequence of another model"),
        })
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
