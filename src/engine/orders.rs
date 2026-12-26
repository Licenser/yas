//! Times the orders in which a few tokens' experts are queued, so that passes take the sooner one.

use super::Desk;
use super::between::Work;

/// Whether orders are still timed.
pub(super) struct Orders(bool);

impl Orders {
    /// Has the orders timed for the passes that answers run.
    pub(super) fn new() -> Self {
        Self(true)
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Orders {
    /// Times one order; once one fails, passes keep to what is known.
    fn slice(&mut self, desk: &mut Desk) -> bool {
        self.0
            && desk.model.time_order().unwrap_or_else(|err| {
                tracing::warn!("cannot time the orders of experts between answers: {err}");
                self.0 = false;
                false
            })
    }

    /// Drops nothing: each time stands by itself.
    fn give_way(&mut self) {}
}
