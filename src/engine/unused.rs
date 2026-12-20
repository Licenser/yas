//! Times the ways experts go between places that the last answer left unused.

use super::Desk;
use super::between::Work;
use crate::experts::places::unused;

/// The ways to time, until one cannot be.
pub(super) struct Unused(Option<unused::Unused>);

impl Unused {
    /// Has every way timed that the load left without a speed.
    pub(super) fn new() -> Self {
        Self(Some(unused::Unused::default()))
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Unused {
    /// Times one way, or sees whether a read is done; once one fails, the others keep the speeds they
    /// have.
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let Some(unused) = &mut self.0 else {
            return false;
        };
        unused.slice(desk.model.places()).unwrap_or_else(|err| {
            tracing::warn!("cannot time the ways experts go between answers: {err}");
            self.0 = None;
            false
        })
    }

    fn give_way(&mut self) {
        if let Some(unused) = &mut self.0 {
            unused.give_way();
        }
    }
}
