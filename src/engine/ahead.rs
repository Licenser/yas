//! Copies the conversations on the GPU to host memory ahead of the prompt that has them leave it.

use super::between::Work;
use super::{Conversation, Desk};
use crate::gpu::Bytes;
use crate::model::Model;

/// A conversation on the GPU that waits for its next prompt.
pub(super) struct Resting<'d, 'a> {
    pub(super) conversation: Conversation<'d, 'a>,
    /// The GPU memory it holds.
    pub(super) held: Bytes,
    /// Whether its sequence is copied between answers: there is something to copy, and the GPU has
    /// not failed to.
    copies: bool,
}

impl<'d, 'a> Resting<'d, 'a> {
    /// `conversation`, as it waits from now on.
    pub(super) fn new(conversation: Conversation<'d, 'a>, held: Bytes) -> Self {
        Self {
            copies: !conversation.read.is_empty(),
            conversation,
            held,
        }
    }

    /// Copies the next part of its sequence in `model`, beginning a copy where `free` host
    /// memory has room for what that takes more than the one it has, and gives whether there was one
    /// to copy.
    fn copy_part(&mut self, model: &Model, free: Bytes) -> bool {
        if !self.copies {
            return false;
        }
        let sequence = &mut self.conversation.sequence;
        if !sequence.saving() {
            let whole = sequence.copy_bytes();
            if whole.0.saturating_sub(sequence.copied().0) > free.0 {
                return false;
            }
        }
        let copied = model.save_piece(sequence, Bytes(usize::MAX));
        let copied = copied.unwrap_or_else(|err| {
            tracing::warn!("cannot copy a conversation ahead of time: {err}");
            sequence.drop_copy();
            self.copies = false;
            None
        });
        copied.is_some()
    }
}

/// Copies the conversations that rest on the GPU, the first to leave it first, where the host
/// memory for saved ones has room beside those it holds.
pub(super) struct Copying;

impl Work<Desk<'_, '_, '_, '_>> for Copying {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let idle = &mut desk.idle;
        let free = Bytes(idle.room().0.saturating_sub(idle.taken().0));
        let mut resting = idle.gpu.iter_mut();
        resting.any(|resting| resting.copy_part(desk.model, free))
    }

    /// Drops nothing: the copy of a conversation goes on after the answer from what it has, or on
    /// the prompt's time where the conversation has to leave.
    fn give_way(&mut self) {}
}
