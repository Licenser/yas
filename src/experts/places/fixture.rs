//! Places that hold experts as a test wants them.

use super::Places;
use crate::experts::heat::Heat;
use crate::experts::placement::Seat;
use crate::experts::{ExpertId, Owner, Picks, PlaceId};
use crate::gguf::Gguf;
use crate::weights::plan::Plan;

impl<'a> Places<'a> {
    /// Where each layer's experts lie for good: the first card with a slot for them, or memory.
    pub(crate) fn for_good(&self) -> Vec<Vec<PlaceId>> {
        let state = self.state();
        let place = |expert: Owner| {
            let mut cards = state.cards.iter();
            let card = cards.position(|card| card.runs_for_good(expert));
            PlaceId(card.unwrap_or(state.cards.len()))
        };
        state.by_row(|row, layer| {
            let ids = (0..layer.routed.count()).map(ExpertId);
            ids.map(|id| place((row, id))).collect()
        })
    }

    /// Whether steps go by a plan.
    pub(crate) fn by_plan(&self) -> bool {
        self.state().planned.is_some()
    }

    /// The experts that lie on disk alone.
    pub(crate) fn on_disk(&self) -> Vec<Owner> {
        let state = self.state();
        let alone = |&(row, id): &Owner| {
            state.card_with((row, id)).is_none() && state.layer(row).routed.space(id).is_none()
        };
        state.experts().filter(alone).collect()
    }

    /// Runs `pass`, of few tokens, until no more copies are to come between long passes.
    pub(crate) fn fill(&self, mut pass: impl FnMut()) {
        pass();
        while self.fills() {
            for card in &self.state().cards {
                card.gpu.synchronize().unwrap();
            }
            pass();
        }
    }

    /// Whether copies are on their way into the memory between long passes, or still to come.
    pub(crate) fn fills(&self) -> bool {
        let state = self.state();
        let streaming = state.streaming.as_ref();
        state.filling() || streaming.is_some_and(|streaming| streaming.filling.is_some())
    }

    /// Runs `text` until the experts it picks are the hottest and none of them lies for good in a
    /// place after that of a colder one; gives where every expert lies.
    pub(crate) fn follow(&self, text: impl Fn()) -> Vec<Vec<PlaceId>> {
        for _ in 0..60 {
            let _ = self.take_picks();
            text();
            let (picks, lie) = (self.take_picks(), self.for_good());
            let state = self.state();
            let experts: Vec<(bool, Heat, PlaceId)> = (state.experts())
                .map(|(row, id)| {
                    let picked = picks[row][id.0] != Picks(0);
                    (picked, state.heats.of((row, id)), lie[row][id.0])
                })
                .collect();
            let astray = |&(picked, heat, place): &(bool, Heat, PlaceId)| {
                let mut others = experts.iter();
                let behind = |&(picked, other, before): &(bool, Heat, PlaceId)| {
                    other < heat && before < place || other > heat && !picked
                };
                picked && others.any(behind)
            };
            if !experts.iter().any(astray) {
                return lie;
            }
            for card in &state.cards {
                card.gpu.synchronize().unwrap();
            }
        }
        panic!("the experts lie in {:?}", self.for_good());
    }

    /// Puts every expert that joined where `seat` says, those of `gguf` read with one plan.
    pub(in crate::experts) fn lay(&self, gguf: &'a Gguf, seat: impl Fn(Owner) -> Seat) {
        let mut plan = Plan::new(gguf);
        let placing = {
            let state = self.state();
            let order: Vec<Owner> = state.experts().collect();
            let seats: Vec<Seat> = order.iter().map(|&expert| seat(expert)).collect();
            state.plan(&order, &seats, gguf, &mut plan).unwrap()
        };
        let mut read = plan.read().unwrap();
        self.settle(placing, &mut read).unwrap();
    }
}
