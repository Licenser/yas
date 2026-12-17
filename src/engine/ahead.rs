//! Copies the conversations on the GPU to host memory ahead of the prompt that has them leave it.

use super::between::Work;
use super::{Conversation, Desk};
use crate::gpu::Bytes;
use crate::model::{Model, Saving};

/// A conversation on the GPU that waits for its next prompt.
pub(super) struct Resting<'d, 'a> {
    pub(super) conversation: Conversation<'d, 'a>,
    /// The GPU memory it holds.
    pub(super) held: Bytes,
    pub(super) ahead: Ahead,
}

/// The copy of a resting conversation's sequence, made between answers.
pub(super) enum Ahead {
    /// None yet.
    Due,
    /// Begun, its parts maybe not all copied.
    Begun(Saving),
    /// None to be made: there is nothing to copy, or it took more than the room, or the GPU failed.
    Off,
}

impl<'d, 'a> Resting<'d, 'a> {
    /// `conversation`, as it waits from now on.
    pub(super) fn new(conversation: Conversation<'d, 'a>, held: Bytes) -> Self {
        let ahead = if conversation.read.is_empty() {
            Ahead::Off
        } else {
            Ahead::Due
        };
        Self {
            conversation,
            held,
            ahead,
        }
    }

    /// Copies the next part of its sequence in `model`, beginning a copy where `free` host
    /// memory has room for what it holds, and gives whether there was one to copy.
    fn copy_part(&mut self, model: &Model, free: Bytes) -> bool {
        let sequence = &self.conversation.sequence;
        let copied = match &mut self.ahead {
            Ahead::Off => return false,
            Ahead::Due => {
                if self.conversation.bytes(self.held) > free {
                    return false;
                }
                model.saving(sequence).map(|saving| {
                    self.ahead = Ahead::Begun(saving);
                    true
                })
            }
            Ahead::Begun(saving) => model.save_part(sequence, saving),
        };
        copied.unwrap_or_else(|err| {
            tracing::warn!("cannot copy a conversation ahead of time: {err}");
            self.ahead = Ahead::Off;
            false
        })
    }
}

/// Copies the conversations that rest on the GPU, the first to leave it first, where the host
/// memory for saved ones has room beside those it holds.
pub(super) struct Copying;

impl Work<Desk<'_, '_, '_, '_>> for Copying {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let idle = &mut desk.idle;
        if idle.outdated.pop().is_some() {
            return true;
        }
        let free = Bytes(idle.room.0.saturating_sub(idle.taken().0));
        let mut resting = idle.gpu.iter_mut();
        let Some(copied) = resting.position(|resting| resting.copy_part(desk.model, free)) else {
            return false;
        };
        if idle.taken() > idle.room {
            idle.gpu[copied].ahead = Ahead::Off;
        }
        true
    }

    /// Drops nothing: a conversation that rests on keeps its unfinished copy, which goes on after
    /// the answer, or on the prompt's time where it has to leave. The prompt's own conversation
    /// hands its copy over as out of date.
    fn give_way(&mut self) {}
}
