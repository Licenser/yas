//! The sizes and limits that experts are run, copied and moved by: each weighs the link, the host's
//! cores and the cards against one another.

use crate::experts::Picks;
use crate::gpu::Bytes;

/// The most tokens of a step, a token and its drafts; their experts off the GPUs run on the host.
pub(crate) const STEP_TOKENS: usize = 8;

/// The picks one in a pass of up to [`STEP_TOKENS`] counts as: its miss costs about as much as these.
pub(crate) const DECODED: Picks = Picks(16);

/// The tokens of an expert that take the host as long as its copy takes the link, until both were
/// timed.
pub(super) const HOST_TOKENS: usize = 4;

/// Passes of up to this many tokens send all their rows to the host while their routes come back.
pub(super) const EARLY_TOKENS: usize = 8;

/// Tokens of a pass from which it takes all the memory that holds copies between long passes for its own, as
/// nearly all of a layer's experts run; a shorter prompt takes that of the coldest.
// TODO: find the crossing on the card at hand; an A40's seemed to lie higher.
pub(crate) const PREFETCH_TOKENS: usize = 1024;

/// The share of a layer's streamed experts that the memory for copies ahead of it holds, the hottest
/// first, and that are copied there until layers told how many the link has time for; the others its
/// routes pick are copied once they are known.
pub(crate) const AHEAD_SHARE: Share = Share { part: 1, whole: 2 };

/// The most experts on their way over kept copies that a pass of several tokens adds to: more hold
/// up the GPU's other copies for longer than they save.
pub(crate) const MOST_ARRIVING: usize = 16;

/// The coldest copies of a size that memory is to hold too: as many as a pass replaces.
pub(crate) const READY: usize = MOST_ARRIVING;

/// Passes of a few tokens over which the weight of an expert's picks halves.
pub(crate) const HALVED_OVER: f64 = yas_plan::heat::HALVED_OVER;

/// Picks that an expert of average heat gets in the steps over which the weight of its picks in steps halves.
pub(crate) const PICKS_HALVED: f64 = 1.0;

/// Tokens of the conversation that the experts' places count on a loan beside.
pub(crate) const LENT_AHEAD: usize = 8192;

/// The most memory lent to kept copies that goes back at once, but for an expert larger than that.
pub(crate) const LENT_PIECE: Bytes = Bytes::mib(256);

/// Copies between long passes after which a pass leaves the rest to the next: the driver's queue holds
/// about a thousand, and a pass that queues more waits for the first.
pub(crate) const AT_ONCE: usize = 512;

/// GPU memory the routed experts leave free on a GPU that runs only experts, for their tokens and a drafter's passes;
/// between long passes copies of the hottest take what is unused of it.
// TODO: leave less for good where long passes are shorter, once a drafter's room on that GPU is counted apart.
pub(crate) const SPARE: Bytes = Bytes::gib(2);

/// A share of a count, `part` of every `whole`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Share {
    pub(crate) part: usize,
    pub(crate) whole: usize,
}

impl Share {
    /// The share of `count`, rounded up.
    pub(crate) const fn of(self, count: usize) -> usize {
        (count * self.part).div_ceil(self.whole)
    }

    /// The share the rest of the whole makes.
    pub(crate) const fn rest(self) -> Self {
        Self {
            part: self.whole - self.part,
            whole: self.whole,
        }
    }
}
