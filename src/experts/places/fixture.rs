//! Places that hold experts as a test wants them.

use super::{Moves, Places};
use crate::experts::card::Backed;
use crate::experts::placement::Seat;
use crate::experts::{ExpertId, Owner, PlaceId};
use crate::model_files::ModelFiles;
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

    /// Whether plans alone move experts in steps, as an answer has it.
    pub(crate) fn moves_by_plans(&self) -> bool {
        self.state().moves == Moves::Plans
    }

    /// The experts that lie on disk alone.
    pub(crate) fn on_disk(&self) -> Vec<Owner> {
        let state = self.state();
        let alone = |&(row, id): &Owner| {
            state.card_with((row, id)).is_none() && state.layer(row).routed.space(id).is_none()
        };
        state.experts().filter(alone).collect()
    }

    /// How many experts lie on disk for want of a place: those there alone but one for each that a card and
    /// memory both hold, or will once its copy is back.
    pub(crate) fn lacking(&self) -> usize {
        let on_disk = self.on_disk().len();
        let state = self.state();
        let twice = |&expert: &Owner| {
            state.backed(expert) != Backed::No && state.card_with(expert).is_some()
        };
        on_disk - state.experts().filter(twice).count()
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
        state.filling() || streaming.is_some_and(|streaming| streaming.lent.fills())
    }

    /// Puts every expert that joined where `seat` says, those of `gguf` read with one plan.
    pub(in crate::experts) fn lay(&self, gguf: &'a ModelFiles, seat: impl Fn(Owner) -> Seat) {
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
