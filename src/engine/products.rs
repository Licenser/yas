//! Times the products of matrices that the answers made and the reads of their streams, so that each GPU takes the
//! soonest way.

use super::Desk;
use super::between::Work;
use crate::gpu::Gpu;

/// The GPUs that still time their products, and whether the model still times its reads.
pub(super) struct Products<'g> {
    cards: Vec<&'g Gpu>,
    reads: bool,
}

impl<'g> Products<'g> {
    /// Has each of `cards` time its products, and the model its reads.
    pub(super) fn new(cards: &'g [Gpu]) -> Self {
        Self {
            cards: cards.iter().collect(),
            reads: true,
        }
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Products<'_> {
    /// Times a product on one GPU, or a read; one that fails to keeps to the ways it knows.
    fn slice(&mut self, desk: &mut Desk) -> bool {
        let mut timed = false;
        self.cards.retain(|gpu| {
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
        if timed || !self.reads {
            return timed;
        }
        desk.model.time_reads().unwrap_or_else(|err| {
            tracing::warn!("cannot time the reads of streams between answers: {err}");
            self.reads = false;
            false
        })
    }

    /// Drops nothing: each time stands by itself.
    fn give_way(&mut self) {}
}
