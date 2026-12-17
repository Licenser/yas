//! How long a pass on a GPU may be beside what its sequence keeps there, for any model that tells
//! what the two take.

#[cfg(test)]
mod tests;

use crate::experts::limits::PREFETCH_TOKENS;
use crate::gpu::Bytes;

/// GPU memory a pass takes besides its tokens' buffers: the pool's chunks they leave part-used,
/// small buffers, and the streamed experts' copies in flight.
const SLACK: Bytes = Bytes::mib(512);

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
    /// The lengths of passes of at most `most` tokens, whose buffers take `pass` of their tokens
    /// beside the `kept` of the sequence's, in room for the longest pass that reads a whole
    /// sequence, or for one of `least` tokens.
    pub fn new(most: usize, least: usize, pass: P, kept: K) -> Self {
        let mut lengths = Self {
            pass,
            kept,
            most,
            room: Bytes(0),
        };
        lengths.room = lengths.needs(most, most.max(least));
        lengths
    }

    /// What a pass and the sequence have together.
    pub fn room(&self) -> Bytes {
        self.room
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

    /// The bytes that passes of fewer than [`PREFETCH_TOKENS`] tokens leave unused while a sequence
    /// holds up to `tokens`.
    pub fn unused(&self, tokens: usize) -> Bytes {
        let needs = self.needs(PREFETCH_TOKENS - 1, tokens);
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

    /// The most tokens a sequence holds, at most `most`.
    pub fn context(&self, most: usize) -> usize {
        largest(most, |tokens| tokens == 0 || self.fits(tokens - 1, 1))
    }
}

/// The largest count up to `most` that `fits`, which holds up to some count and fails after it.
fn largest(most: usize, fits: impl Fn(usize) -> bool) -> usize {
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
