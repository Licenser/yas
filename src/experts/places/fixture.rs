//! Places that hold experts as a test wants them.

use super::Places;
use crate::experts::Owner;
use crate::experts::placement::Seat;
use crate::gguf::Gguf;
use crate::weights::plan::{Plan, Readers};

impl<'a> Places<'a> {
    /// Puts every expert that joined where `seat` says, those of `gguf` read with one plan.
    pub(in crate::experts) fn lay(&self, gguf: &'a Gguf, seat: impl Fn(Owner) -> Seat) {
        let mut plan = Plan::new(gguf);
        let placing = {
            let state = self.state();
            let order: Vec<Owner> = state.experts().collect();
            let seats: Vec<Seat> = order.iter().map(|&expert| seat(expert)).collect();
            state.plan(&order, &seats, gguf, &mut plan).unwrap()
        };
        let readers = Readers::default();
        let mut read = plan.read(readers).unwrap();
        self.settle(placing, &mut read, readers).unwrap();
    }
}
