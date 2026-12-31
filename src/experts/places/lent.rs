//! What the memory that long passes and conversations leave unused holds between them: which experts are
//! copied into which piece of it, and which pieces go back. The places carry it out on the card.

#[cfg(test)]
mod tests;

use crate::experts::Owner;
use crate::experts::limits::{LENT_PIECE, PREFETCH_TOKENS, STEP_TOKENS};
use crate::gpu::Bytes;
use std::cmp::Reverse;
use std::collections::VecDeque;

/// A memory that holds copies between long passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Memory {
    /// A piece of a conversation's memory, by its place among those lent.
    Piece(usize),
    /// One of long passes, by the order copies fill them in.
    Long(usize),
}

/// The experts to come into a memory, the hottest first.
pub(super) type Fill = (Memory, Vec<Owner>);

/// How a loan changes to become what a conversation leaves unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Change {
    pub(super) back: Bytes,
    pub(super) more: Bytes,
}

/// Copies still to come between long passes, some a pass.
#[derive(Debug)]
struct Filling {
    /// The bytes still to lend them.
    more: usize,
    /// The bytes of the largest, which fits every piece lent.
    largest: usize,
    /// Their experts, the hottest first.
    hottest: VecDeque<Owner>,
}

impl Filling {
    /// Whether they are lent more memory.
    fn borrows(&self) -> bool {
        self.more > 0 && self.more >= self.largest
    }

    /// Takes the hottest that fit into `room` one after another, of those that still may come.
    fn take(
        &mut self,
        mut room: usize,
        may_come: &impl Fn(Owner) -> bool,
        bytes: &impl Fn(Owner) -> Bytes,
    ) -> Vec<Owner> {
        let mut taken = Vec::new();
        while let Some(&expert) = self.hottest.front() {
            if may_come(expert) {
                let size = bytes(expert).0;
                if size > room {
                    break;
                }
                room -= size;
                taken.push(expert);
            }
            self.hottest.pop_front();
        }
        taken
    }
}

/// The memory that holds copies between long passes.
#[derive(Debug)]
pub(super) struct Lent {
    /// The bytes of long passes' memories, in the order copies fill them; none on a card that runs only experts.
    long: Vec<Bytes>,
    /// The bytes of each piece of a conversation's memory lent to experts.
    pieces: Vec<Bytes>,
    /// The sequence's room the loan was counted beside, unless that was to grow.
    beside: Option<usize>,
    /// How many of the memories of long passes hold copies, there or on their way; all once none are
    /// left to come.
    filled: usize,
    /// The copies still to come.
    filling: Option<Filling>,
    /// The copies after which a pass leaves the rest to the next.
    at_once: usize,
}

impl Lent {
    /// The memories of long passes, of `long` bytes, empty, and nothing lent beside them.
    pub(super) fn new(long: Vec<Bytes>, at_once: usize) -> Self {
        Self {
            long,
            pieces: Vec::new(),
            beside: None,
            filled: 0,
            filling: None,
            at_once,
        }
    }

    /// The bytes that conversations lent.
    pub(super) fn loan(&self) -> Bytes {
        Bytes(self.pieces.iter().map(|piece| piece.0).sum())
    }

    /// The bytes that hold copies between long passes.
    pub(super) fn bytes(&self) -> Bytes {
        Bytes(self.long.iter().map(|size| size.0).sum::<usize>() + self.loan().0)
    }

    /// Whether copies are still to come.
    pub(super) fn fills(&self) -> bool {
        self.filling.is_some()
    }

    /// Whether the loan is counted anew before a pass of `tokens` tokens beside a conversation of `room`,
    /// which is none where it is to grow: before each long pass, and once the room changed.
    pub(super) fn counts_anew(&mut self, tokens: usize, room: Option<usize>) -> bool {
        if tokens < PREFETCH_TOKENS && room.is_some() && self.beside == room {
            return false;
        }
        self.beside = room.filter(|_| tokens <= STEP_TOKENS);
        true
    }

    /// Has the loan counted anew before the next pass.
    pub(super) fn forget_room(&mut self) {
        self.beside = None;
    }

    /// How the loan becomes the `unused` bytes.
    pub(super) fn change(&self, unused: Bytes) -> Change {
        let lent = self.loan().0;
        Change {
            back: Bytes(lent.saturating_sub(unused.0)),
            more: Bytes(unused.0.saturating_sub(lent)),
        }
    }

    /// Plans copies of the `hottest` experts, each with its bytes, into `more` bytes lent to them and into
    /// the memories of long passes, unless those are full; a loan beside full ones grows by whole pieces.
    pub(super) fn plan(&mut self, more: Bytes, hottest: impl FnOnce() -> Vec<(Owner, Bytes)>) {
        self.filling = None;
        if self.filled == self.long.len() && more < LENT_PIECE {
            return;
        }
        let hottest = hottest();
        let sizes = hottest.iter().map(|(_, bytes)| bytes.0);
        let (all, largest) = sizes.fold((0, 0), |(all, most), size| (all + size, most.max(size)));
        self.filling = (all > 0).then(|| Filling {
            more: more.0.min(all),
            largest,
            hottest: hottest.into_iter().map(|(expert, _)| expert).collect(),
        });
    }

    /// The next of the copies to come, memory by memory: what is lent comes first, as the hottest stay there
    /// the longest. Those that no longer `may_come` are left out, the others take their `bytes`; `lend`
    /// lends as many bytes as asked for and gives how many those are, or none where it cannot.
    pub(super) fn next(
        &mut self,
        may_come: impl Fn(Owner) -> bool,
        bytes: impl Fn(Owner) -> Bytes,
        mut lend: impl FnMut(Bytes) -> Option<Bytes>,
    ) -> Vec<Fill> {
        let Some(mut filling) = self.filling.take() else {
            return Vec::new();
        };
        let (mut each, mut count) = (Vec::new(), 0);
        while count < self.at_once && !filling.hottest.is_empty() {
            let Some((memory, room)) = self.open(&mut filling, &mut lend) else {
                break;
            };
            let experts = filling.take(room.0, &may_come, &bytes);
            count += experts.len();
            each.push((memory, experts));
        }
        if filling.hottest.is_empty() {
            self.filled = self.long.len();
        } else if filling.borrows() || self.filled < self.long.len() {
            self.filling = Some(filling);
        }
        each
    }

    /// Every memory that the copies still to come would fill, with the experts they would be of, as
    /// [`Lent::next`] gives them; none are to come any more.
    pub(super) fn rest(
        &mut self,
        may_come: impl Fn(Owner) -> bool,
        bytes: impl Fn(Owner) -> Bytes,
        mut lend: impl FnMut(Bytes) -> Option<Bytes>,
    ) -> Vec<Fill> {
        let Some(mut filling) = self.filling.take() else {
            return Vec::new();
        };
        let mut each = Vec::new();
        while !filling.hottest.is_empty() {
            let Some((memory, room)) = self.open(&mut filling, &mut lend) else {
                break;
            };
            each.push((memory, filling.take(room.0, &may_come, &bytes)));
        }
        self.filled = self.long.len();
        each
    }

    /// The next memory for the copies of `filling`, and its bytes: a piece that `lend` lends them, or else
    /// one of long passes.
    fn open(
        &mut self,
        filling: &mut Filling,
        lend: &mut impl FnMut(Bytes) -> Option<Bytes>,
    ) -> Option<(Memory, Bytes)> {
        if filling.borrows() {
            let piece = Bytes(filling.more.min(LENT_PIECE.0.max(filling.largest)));
            let size = lend(piece);
            filling.more = size.map_or(0, |size| filling.more - size.0);
            if let Some(size) = size {
                self.pieces.push(size);
                return Some((Memory::Piece(self.pieces.len() - 1), size));
            }
        }
        let next = self.filled;
        let size = *self.long.get(next)?;
        self.filled += 1;
        Some((Memory::Long(next), size))
    }

    /// Has a pass take back the memories of long passes from the one at `from` on, for copies of its own; gives
    /// whether others may lie there, which the loan then plans anew once the pass is done.
    pub(super) fn clear(&mut self, from: usize) -> bool {
        let lie = self.filled > from;
        if lie || from == 0 {
            self.filling = None;
            self.beside = None;
        }
        self.filled = self.filled.min(from);
        lie
    }

    /// Lends the copies to come no more memory.
    pub(super) fn lend_no_more(&mut self) {
        if let Some(filling) = &mut self.filling {
            filling.more = 0;
        }
    }

    /// The pieces that go back to free at least `bytes`, or all where that is less, by their places from the
    /// last on: those whose experts, by the pieces' `heats`, are the coldest together.
    pub(super) fn give_back(&mut self, bytes: Bytes, heats: &[impl Ord]) -> Vec<usize> {
        let mut coldest: Vec<usize> = (0..self.pieces.len()).collect();
        coldest.sort_by_key(|&at| (&heats[at], Reverse(at)));
        let mut lacking = bytes.0;
        let mut back = Vec::new();
        for at in coldest {
            if lacking == 0 {
                break;
            }
            lacking = lacking.saturating_sub(self.pieces[at].0);
            back.push(at);
        }
        self.remove(back)
    }

    /// The pieces that go back as they hold no expert, by their places from the last on, where `pieces` and
    /// `long` tell which memories hold some; copies fill long passes' from the one after the last that does.
    pub(super) fn give_back_empty(&mut self, pieces: &[bool], long: &[bool]) -> Vec<usize> {
        self.filled = long
            .iter()
            .rposition(|&holds| holds)
            .map_or(0, |last| last + 1);
        self.remove((0..pieces.len()).filter(|&at| !pieces[at]).collect())
    }

    /// Lends the pieces at `places` no more; gives them from the last on, for the others to stay in place.
    fn remove(&mut self, mut places: Vec<usize>) -> Vec<usize> {
        places.sort_unstable_by_key(|&at| Reverse(at));
        for &at in &places {
            self.pieces.remove(at);
        }
        places
    }
}
