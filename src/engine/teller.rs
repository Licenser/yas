//! Tells the board what somebody looks at: all of it between answers, and the experts during one too.

use super::Desk;
use super::between::Work;
use crate::experts::PlaceId;
use crate::experts::places::Places;
use crate::gpu::Gpu;
use crate::stats::{Board, GpuMemory, Placement, Wanted};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long the experts stand as told during an answer before they are told again.
pub(super) const STANDS: Duration = Duration::from_secs(1);

/// What tells the board of the GPUs' memory and the conversations', of where the experts are and
/// of how fast they go between places and by which plan, while somebody looks.
pub struct Teller<'g> {
    pub(super) board: Arc<Board>,
    gpus: &'g [Gpu],
    /// Where each layer's experts are, from the slice that asks the model until the next.
    places: Option<Vec<Vec<PlaceId>>>,
    /// When an answer under way last told of them.
    told: Option<Instant>,
}

impl<'g> Teller<'g> {
    /// Tells `board` of `gpus`, those the model was loaded on, and the model's experts.
    #[must_use]
    pub fn new(board: Arc<Board>, gpus: &'g [Gpu]) -> Self {
        Self {
            board,
            gpus,
            places: None,
            told: None,
        }
    }

    /// Tells of the experts of `places` in the midst of an answer, `now`, while somebody looks.
    pub(super) fn during(&mut self, places: &Places, now: Instant) {
        let stand = self.told.is_some_and(|told| now - told < STANDS);
        if !stand && self.board.watches_experts() {
            self.board.placement(Placement::of(places, places.places()));
            self.told = Some(now);
        }
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Teller<'_> {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        match self.board.wanted() {
            None => return false,
            Some(Wanted::Memory) => {
                self.board.conversations(desk.idle.held());
                let told = self.gpus.iter().map(GpuMemory::of);
                self.board.gpus(told.filter_map(Result::ok).collect());
            }
            Some(Wanted::Lanes) => self.board.lanes(desk.model.places().lanes()),
            Some(Wanted::Plan) => self.board.plan(desk.model.places().planning()),
            Some(Wanted::Experts) => match self.places.take() {
                None => self.places = Some(desk.model.places().places()),
                Some(places) => {
                    let placement = Placement::of(desk.model.places(), places);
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
