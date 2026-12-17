//! Times the products of matrices that the answers made, so that each GPU takes the sooner way.

use super::Desk;
use super::between::Work;
use crate::gpu::Gpu;

/// The GPUs that still time their products.
pub(super) struct Products<'g>(Vec<&'g Gpu>);

impl<'g> Products<'g> {
    /// Has each of `cards` time its products.
    pub(super) fn new(cards: &'g [Gpu]) -> Self {
        Self(cards.iter().collect())
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Products<'_> {
    /// Times a product on one GPU; one that fails to keeps to the ways it knows.
    fn slice(&mut self, _: &mut Desk) -> bool {
        let mut timed = false;
        self.0.retain(|gpu| {
            if timed {
                return true;
            }
            let done = gpu.time_products();
            if let Err(err) = &done {
                let ordinal = gpu.ordinal();
                tracing::warn!("GPU {ordinal} cannot time its products between answers: {err}");
            }
            timed = done.as_ref().is_ok_and(|done| *done);
            done.is_ok()
        });
        timed
    }

    /// Drops nothing: each time stands by itself.
    fn give_way(&mut self) {}
}
