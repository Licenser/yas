//! Tells the board what somebody looks at, between answers.

use super::Desk;
use super::between::Work;
use crate::experts::PlaceId;
use crate::gpu::Gpu;
use crate::stats::{Board, GpuMemory, Placement, Wanted};
use std::sync::Arc;

/// What tells the board of the GPUs' memory and of where the experts are, while somebody looks.
pub struct Teller<'g> {
    pub(super) board: Arc<Board>,
    gpus: &'g [Gpu],
    /// Where each layer's experts are, from the slice that asks the model until the next.
    places: Option<Vec<Vec<PlaceId>>>,
}

impl<'g> Teller<'g> {
    /// Tells `board` of `gpus`, those the model was loaded on, and the model's experts.
    #[must_use]
    pub fn new(board: Arc<Board>, gpus: &'g [Gpu]) -> Self {
        Self {
            board,
            gpus,
            places: None,
        }
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Teller<'_> {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        match self.board.wanted() {
            None => return false,
            Some(Wanted::Memory) => {
                let told = self.gpus.iter().map(GpuMemory::of);
                self.board.gpus(told.filter_map(Result::ok).collect());
            }
            Some(Wanted::Experts) => match self.places.take() {
                None => self.places = Some(desk.model.places(self.gpus)),
                Some(places) => {
                    let placement = Placement::of(desk.model, self.gpus, places);
                    self.board.placement(placement);
                }
            },
        }
        true
    }

    /// Drops a map half collected: the answer picks experts and may move them, so its halves would
    /// be of two moments. The board wants it anew after the answer.
    fn give_way(&mut self) {
        self.places = None;
    }
}
