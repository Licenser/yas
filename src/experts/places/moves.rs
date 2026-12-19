//! Moves experts between the cards and memory, for whoever chose the moves: each call keeps every record
//! of where the experts lie.

use super::State;
use crate::experts::card::{Backed, Copied, Place};
use crate::experts::costs::After;
use crate::experts::routed::{Home, Routed, copy_layers};
use crate::experts::{Expert, ExpertId, Owner};
use crate::gpu::{Bytes, GpuError, Lane, Slot};
use std::collections::BTreeMap;
use std::mem;
use std::sync::Arc;
use yas_plan::live::{down_of, up_of};

/// An expert on its way back to memory.
#[derive(Debug)]
pub(super) struct Returning {
    pub(super) expert: Owner,
    pub(super) home: Home,
    /// Reached once it is there.
    pub(super) copied: Copied,
}

impl<'a> State<'a> {
    /// Lets go of the copy of `expert` in use on card `c`; gives its place there.
    pub(super) fn free_slot(&mut self, c: usize, expert: Owner) -> Place {
        let before = self.card_with(expert);
        let place = self.cards[c].free(expert);
        self.tell_move(expert, before);
        place
    }

    /// Queues the copy of `expert` from memory to `place` on card `c`, for [`Card::expect`]; gives it.
    ///
    /// [`Card::expect`]: crate::experts::card::Card::expect
    pub(super) fn copy_in(
        &mut self,
        c: usize,
        expert: Owner,
        place: Place,
    ) -> Result<(Owner, Expert<'a>), GpuError> {
        let slot = self.hold_in(c, expert, place);
        let copy = self.queue_in(c, expert, &slot, After::WorkWhenTimed)?;
        self.count_picked(expert, up_of(c));
        Ok((expert, copy))
    }

    /// Has card `c` hold `expert` in `place`, its copy on the way from now on; gives the slot to queue it into.
    pub(super) fn hold_in(&mut self, c: usize, expert: Owner, place: Place) -> Slot {
        let before = self.card_with(expert);
        let slot = self.cards[c].hold(expert, place);
        self.tell_move(expert, before);
        // Its copy on a later card makes way from now on.
        self.list(expert);
        slot
    }

    /// Queues the copy of `expert` from memory into `slot` of card `c`, which holds it already, after the work
    /// `after` says; gives it.
    pub(super) fn queue_in(
        &mut self,
        c: usize,
        expert: Owner,
        slot: &Slot,
        after: After,
    ) -> Result<Expert<'a>, GpuError> {
        let (row, id) = expert;
        let (routed, needs) = (Arc::clone(&self.layer(row).routed), self.needs(expert));
        let matrices = routed.in_memory(id).expect("an expert in memory");
        let gpu = self.cards[c].gpu;
        // SAFETY: the expert's place in memory stays its own while its copy is on its way, and no more
        // work is queued that reads a copy let go of.
        let fill = || unsafe { slot.fill(gpu, matrices.iter()) };
        let up = &mut self.cards[c].link.up;
        let copy = up.time_after_work(gpu, after, needs, fill)?;
        up.learn()?;
        Ok(routed.copy(gpu, id, copy))
    }

    /// Gives up the place of `expert` in memory.
    pub(super) fn free_home(&mut self, expert: Owner) -> Home {
        let (row, id) = expert;
        let layer = self.layers[row].as_mut().expect("a layer that joined");
        layer.backed[id.0] = Backed::No;
        self.list(expert);
        self.layer(row).routed.leave(id)
    }

    /// Queues the copy of `expert`, which card `c` runs, back to `home`, its place in memory once the
    /// copy is there.
    pub(super) fn copy_back(
        &mut self,
        c: usize,
        expert: Owner,
        home: Home,
    ) -> Result<(), GpuError> {
        let returning = self.send_back(c, expert, home, After::WorkWhenTimed)?;
        self.count_picked(expert, down_of(c));
        self.returning.push(returning);
        Ok(())
    }

    /// As [`State::copy_back`], for the caller to [take in](State::take_back) once the copy is there.
    pub(super) fn send_back(
        &mut self,
        c: usize,
        expert: Owner,
        home: Home,
        after: After,
    ) -> Result<Returning, GpuError> {
        let (row, id) = expert;
        let card = &self.cards[c];
        let copy = card.copies(row).get(id).expect("a copy in use");
        let layer = self.layer(row);
        let (routed, needs) = (&layer.routed, layer.needs(id));
        // SAFETY: nothing reads a place that was given up, neither a copy on its way nor the host; the
        // copy on the card stays until memory holds the expert.
        let queue = || unsafe { routed.copy_home(card.gpu, copy, id, &home) };
        (card.link.down).time_after_work(card.gpu, after, needs, queue)?;
        let returning = Returning {
            expert,
            home,
            copied: Copied::queued(card.gpu)?,
        };
        self.cards[c].link.down.learn()?;
        Ok(returning)
    }

    /// Has memory hold the expert of `returning`, whose copy is there.
    pub(super) fn take_back(&mut self, returning: Returning) {
        self.house_one(returning.expert, returning.home);
    }

    /// Has memory hold `expert` in `home`, where its bytes lie.
    pub(super) fn house_one(&mut self, expert: Owner, home: Home) {
        let (row, id) = expert;
        let pool = self.disk.as_mut().and_then(|disk| disk.pool.as_mut());
        let layer = self.layers[row].as_mut().expect("a layer that joined");
        match pool.filter(|pool| pool.holds(expert)) {
            // A step read it into the executor's places meanwhile, which take back theirs.
            Some(pool) => pool.rehomed(expert, layer.routed.rehome(id, home)),
            None => layer.routed.settle(id, home),
        }
        layer.backed[id.0] = Backed::Yes;
        self.list(expert);
    }

    /// Queues copies of the experts of each of `each`, by the rows of their layers, into a memory of
    /// those that [`Streaming::memories`] gives from `lent` and `filled` on.
    ///
    /// [`Streaming::memories`]: super::Streaming::memories
    pub(super) fn fill(
        &mut self,
        (lent, filled): (usize, usize),
        each: Vec<BTreeMap<usize, Vec<ExpertId>>>,
    ) -> Result<(), GpuError> {
        let Some(streaming) = &mut self.streaming else {
            return Ok(());
        };
        let (c, layers) = (streaming.card, &self.layers);
        let gpu = self.cards[c].gpu;
        let mut copies = Vec::new();
        for (memory, ids) in streaming.memories(lent, filled).zip(each) {
            let from: Vec<(&Routed, Vec<ExpertId>)> = (ids.iter())
                .map(|(&row, ids)| {
                    let layer = layers[row].as_ref().expect("a layer that joined");
                    (&*layer.routed, ids.clone())
                })
                .collect();
            let experts = ids
                .iter()
                .flat_map(|(&row, ids)| ids.iter().map(move |&id| (row, id)));
            let bytes = Bytes(experts.map(|expert| Self::apart(layers, expert).0).sum());
            let up = &self.cards[c].link.up;
            let copy = || copy_layers(gpu, &from, memory);
            let on_card = up.time(gpu, Lane::Copies, bytes, copy)?;
            for (mut layer, (row, ids)) in on_card.into_iter().zip(ids) {
                for id in ids {
                    let copy = layer.take(id).expect("a copy of each expert named");
                    copies.push(((row, id), copy));
                }
            }
        }
        self.cards[c].link.up.learn()?;
        for (expert, copy) in &copies {
            let before = self.card_with(*expert);
            self.cards[c].lend(*expert, copy);
            self.tell_move(*expert, before);
        }
        self.cards[c].expect(copies, true)
    }

    /// Puts the copies that are done in use, and makes the places of the experts back in memory
    /// theirs.
    pub(super) fn arrive(&mut self) -> Result<(), GpuError> {
        for c in 0..self.cards.len() {
            for expert in self.cards[c].arrive()? {
                self.list(expert);
            }
        }
        for mut returning in mem::take(&mut self.returning) {
            if returning.copied.done()? {
                self.take_back(returning);
            } else {
                self.returning.push(returning);
            }
        }
        Ok(())
    }
}
