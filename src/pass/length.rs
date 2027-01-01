//! How long a pass on a GPU may be beside what its sequence keeps there, for any model that tells
//! what the two take.

#[cfg(test)]
mod tests;

use crate::experts::limits::PREFETCH_TOKENS;
use crate::experts::places::{Beside, Places};
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::sequence::{Parts, STEP, Sequence};
use crate::tokens::Position;
use std::ops::{Range, RangeInclusive};

/// The context a GPU keeps room for beside the experts it holds for good.
pub(crate) const LEAST_CONTEXT: usize = 32_768;

/// The passes that read such a context: each copies experts over, but longer ones leave fewer experts
/// on the GPU for good, which slows answers.
const READ_IN: usize = 2;

/// The tokens of a pass that a GPU may have room for which runs a model that reads up to `context`:
/// from those of the shortest that copies experts ahead.
pub(crate) fn passes(context: usize) -> RangeInclusive<usize> {
    let most = LEAST_CONTEXT.min(context).div_ceil(READ_IN);
    PREFETCH_TOKENS.min(most)..=most
}

/// GPU memory a pass takes besides its tokens' buffers: the pool's chunks they leave part-used,
/// small buffers, a run's scores of the index, and the streamed experts' copies in flight.
pub(crate) const SLACK: Bytes = Bytes::mib(512);

/// What a model's passes and sequences take of the GPU that runs its layers beside its weights, and
/// how long its passes are there.
#[derive(Clone, Copy, Debug)]
pub struct Lengths<P, K> {
    /// The bytes of a pass's buffers by its count of tokens.
    pass: P,
    /// The bytes a sequence keeps by its count of tokens.
    kept: K,
    /// The most tokens of a pass.
    most: usize,
    /// What a pass and the sequence have together.
    room: Bytes,
}

impl<P, K> Lengths<P, K>
where
    P: Fn(usize) -> Bytes,
    K: Fn(usize) -> Bytes,
{
    /// The lengths of passes whose buffers take `pass` of their tokens beside the `kept` of the
    /// sequence's, in room for a pass of `tokens` that reads a whole sequence, or one of `least` tokens;
    /// the longest is the first of a sequence that fills that.
    pub fn new(tokens: usize, least: usize, pass: P, kept: K) -> Self {
        let held = tokens.max(least);
        let mut lengths = Self {
            pass,
            kept,
            most: held,
            room: Bytes(0),
        };
        lengths.room = lengths.needs(tokens, held);
        lengths.most = lengths.longest(0, held);
        lengths
    }

    /// What a pass and the sequence have together.
    pub fn room(&self) -> Bytes {
        self.room
    }

    /// The lengths in the `free` bytes that loading the model left on the GPU.
    pub fn within(mut self, free: Bytes) -> Self {
        self.room = free;
        self
    }

    /// The bytes a pass of `tokens` takes beside what its sequence keeps.
    pub fn pass_bytes(&self, tokens: usize) -> Bytes {
        Bytes((self.pass)(tokens).0 + SLACK.0)
    }

    /// The bytes of a pass of `tokens` and of a sequence that holds `held` after it.
    fn needs(&self, tokens: usize, held: usize) -> Bytes {
        Bytes(self.pass_bytes(tokens).0 + (self.kept)(held).0)
    }

    /// Whether a pass of `tokens` after `held` tokens of a sequence fits beside what it leaves.
    fn fits(&self, held: usize, tokens: usize) -> bool {
        self.needs(tokens, held + tokens) <= self.room
    }

    /// The bytes that a pass of `tokens` tokens leaves unused while a sequence holds up to `held`; one
    /// of fewer than [`PREFETCH_TOKENS`] counts as the longest of those.
    pub fn unused(&self, tokens: usize, held: usize) -> Bytes {
        let needs = self.needs(counted(tokens), held);
        Bytes(self.room.0.saturating_sub(needs.0))
    }

    /// The tokens of the next pass of a sequence, `held` fed and `left` to feed: as many as fit, at
    /// most as many as a pass takes; none when not even one does.
    pub fn longest(&self, held: usize, left: usize) -> usize {
        largest(self.most.min(left), |tokens| self.fits(held, tokens))
    }

    /// How many passes of as many tokens as fit read `left` tokens after `held`; none when a token
    /// does not fit.
    fn count(&self, mut held: usize, mut left: usize) -> Option<usize> {
        let mut count = 0;
        while left > 0 {
            let tokens = self.longest(held, left);
            if tokens == 0 {
                return None;
            }
            held += tokens;
            left -= tokens;
            count += 1;
        }
        Some(count)
    }

    /// The tokens of the next pass of a sequence, `held` fed and `left` to feed: an even share among
    /// the fewest passes that read them, or all that fit where the rest needs as many after it. A
    /// short pass costs about what a long one does.
    pub fn even(&self, held: usize, left: usize) -> usize {
        let most = self.longest(held, left);
        if most == left {
            return most;
        }
        let Some(count) = self.count(held, left) else {
            return most;
        };
        let share = left.div_ceil(count);
        // Later passes hold fewer tokens beside more kept: the share stands when they read the rest.
        let rest = self.count(held + share, left - share);
        if rest.is_some_and(|rest| rest < count) {
            share
        } else {
            most
        }
    }

    /// The lengths in no more than the `free` bytes that a GPU has now and those that a sequence `holds`.
    fn beside(mut self, free: Bytes, holds: Bytes) -> Self {
        self.room = self.room.min(Bytes(free.0 + holds.0));
        self
    }

    /// The tokens of the next pass of `sequence` on `gpu`, `left` to feed: [`Lengths::even`] in the memory that is free
    /// now, with what `places` lent, as the graphs of steps and others take memory after the load; at least a step's, which
    /// runs in what the ones before it left.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell, or work queued on it before failed.
    // TODO: count rows twice that grow by a copy, which lie beside those they grow from (OpenCL).
    pub fn next_pass<S: Parts>(
        self,
        (gpu, places): (&Gpu, &Places),
        sequence: &Sequence<S>,
        left: usize,
    ) -> Result<usize, GpuError> {
        let held = sequence.next().0 as usize;
        if left <= STEP {
            return Ok(self.even(held, left));
        }
        let free = Bytes(gpu.available()?.0 + places.loan().0);
        let next = self.beside(free, sequence.bytes()).even(held, left);
        Ok(next.max(STEP))
    }

    /// The most tokens a sequence holds, at most `most`.
    // TODO: leave room for the graphs of steps, which are made after this is asked.
    pub fn context(&self, most: usize) -> usize {
        largest(most, |tokens| tokens == 0 || self.fits(tokens - 1, 1))
    }

    /// What the sequences on `gpu` leave of the room for experts, `beside` a pass of `sequence` and
    /// what it grows by for that and the step after it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell.
    pub fn free_beside<S: Parts>(
        &self,
        gpu: &Gpu,
        sequence: &mut Sequence<S>,
        Beside { pass, lent }: Beside,
    ) -> Result<Bytes, GpuError> {
        let end = Position::after(sequence.next().0 as usize + pass);
        let takes = sequence.takes(end, self.pass_bytes(counted(pass)), false);
        let free = Bytes((gpu.available()?.0 + lent.0).saturating_sub(takes.0));
        Ok(free.min(self.unused(pass, sequence.room_to(end))))
    }

    /// The memory `gpu` lacks for `sequence` to read the positions `reads`, its next pass one of
    /// `next` tokens, once `places` gave back what it needs of their loan.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell, or work queued on it before failed.
    pub fn lacks<S: Parts>(
        &self,
        (gpu, places): (&Gpu, &Places),
        sequence: &mut Sequence<S>,
        reads: &Range<Position>,
        next: usize,
    ) -> Result<Bytes, GpuError> {
        let again = reads.start.0 as usize + next < reads.end.0 as usize;
        let needs = sequence.needs(reads, self.pass_bytes(next), again);
        loop {
            let lacks = gpu.lacks(needs)?;
            if lacks == Bytes(0) || !places.give_back(lacks)? {
                return Ok(lacks);
            }
        }
    }
}

/// The tokens that the memory of a pass of `tokens` is counted for: short passes take turns too
/// quickly for the experts' loan to follow each.
fn counted(tokens: usize) -> usize {
    tokens.max(PREFETCH_TOKENS - 1)
}

/// The largest count up to `most` that `fits`, which holds up to some count and fails after it.
pub(crate) fn largest(most: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut fit, mut over) = (0, most + 1);
    while over - fit > 1 {
        let mid = fit + (over - fit) / 2;
        if fits(mid) {
            fit = mid;
        } else {
            over = mid;
        }
    }
    fit
}
