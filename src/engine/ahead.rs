//! Copies the conversations on the GPU to host memory ahead of the prompt that has them leave it.

#[cfg(test)]
mod tests;

use super::between::Work;
use super::{Conversation, Desk};
use crate::gpu::Bytes;
use crate::model::Model;
use std::time::{Duration, Instant};

/// How long a piece of a copy may take, which a request that comes meanwhile waits for.
const WAIT: Duration = Duration::from_millis(2);

/// The bytes of the first piece, which take less than [`WAIT`] at a gigabyte a second.
const FIRST: Bytes = Bytes::mib(1);

/// The fewest bytes of a piece: of fewer, most of the time is the call's.
const LEAST: Bytes = Bytes(1 << 16);

/// The bytes of a piece are a multiple of this, so that numbers of any size fill it.
const NUMBERS: usize = 1 << 6;

/// How many bytes of a copy go between two looks for a job, by the time the pieces before took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pace {
    piece: Bytes,
}

impl Pace {
    /// Learns from a piece of `copied` bytes that took `time`: the next has as many as take [`WAIT`] at that rate, at
    /// most twice as many as this one. One of fewer bytes than it could have had never lets the next have more, and
    /// tells nothing where it had few.
    fn took(&mut self, copied: Bytes, time: Duration) {
        let short = copied < self.piece;
        if short && copied < LEAST {
            return;
        }
        let fit = copied.0 as u128 * WAIT.as_nanos() / time.as_nanos().max(1);
        let most = if short {
            self.piece.0
        } else {
            copied.0.saturating_mul(2)
        };
        let fit = usize::try_from(fit).map_or(most, |fit| fit.clamp(LEAST.0, most));
        self.piece = Bytes(fit / NUMBERS * NUMBERS);
    }
}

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

    /// Whether a copy of its sequence is yet to begin.
    fn begins(&self) -> bool {
        self.copies && !self.conversation.sequence.saving()
    }

    /// Copies at most `most` bytes more of its sequence in `model`, beginning a copy where `free` host memory has
    /// room for what that takes more than the one it has, and gives how many; `None` where there were none.
    fn copy_piece(&mut self, model: &Model, free: Bytes, most: Bytes) -> Option<Bytes> {
        if !self.copies {
            return None;
        }
        let sequence = &mut self.conversation.sequence;
        if !sequence.saving() {
            let whole = sequence.copy_bytes();
            if whole.0.saturating_sub(sequence.copied().0) > free.0 {
                return None;
            }
        }
        model.save_piece(sequence, most).unwrap_or_else(|err| {
            tracing::warn!("cannot copy a conversation ahead of time: {err}");
            sequence.drop_copy();
            self.copies = false;
            None
        })
    }
}

/// Copies the conversations that rest on the GPU, the first to leave it first, where the host
/// memory for saved ones has room beside those it holds.
pub(super) struct Copying {
    pub(super) pace: Pace,
}

impl Copying {
    /// Copies whose pace is yet to be learned.
    pub(super) const fn new() -> Self {
        Self {
            pace: Pace { piece: FIRST },
        }
    }
}

/// Copies at most `most` bytes more of a conversation that rests in `desk`, and gives how many; `None` where there is
/// nothing to copy, or no room for it.
pub(super) fn copy_piece(desk: &mut Desk, most: Bytes) -> Option<Bytes> {
    let idle = &mut desk.idle;
    // The system is asked for its memory once a copy, as that takes longer than a small piece.
    let free = if idle.gpu.iter().any(Resting::begins) {
        Bytes(idle.room().0.saturating_sub(idle.taken().0))
    } else {
        Bytes(0)
    };
    let mut resting = idle.gpu.iter_mut();
    resting.find_map(|resting| resting.copy_piece(desk.model, free, most))
}

impl Work<Desk<'_, '_, '_, '_>> for Copying {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let began = Instant::now();
        let copied = copy_piece(desk, self.pace.piece);
        if let Some(copied) = copied {
            self.pace.took(copied, began.elapsed());
        }
        copied.is_some()
    }

    /// Drops nothing: the copy of a conversation goes on after the answer from what it has, or on
    /// the prompt's time where the conversation has to leave.
    fn give_way(&mut self) {}
}
