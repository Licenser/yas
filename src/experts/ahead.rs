//! The copies of a layer's experts ahead of it, which go over while the pass's thread waits for the
//! layer before: in pieces, as whatever is queued on the link after them waits for them.

use crate::experts::card::Card;
use crate::experts::costs::{Copying, Link, Spare};
use crate::experts::heat::ReadHeats;
use crate::experts::limits::AHEAD_SHARE;
use crate::experts::routed::{Coming, Routed};
use crate::experts::{Copies, ExpertId, Run};
use crate::gpu::{Bytes, CopyMemory, Gpu, GpuError, Lane, Marker};
use crate::probes;
use crate::stats::ExpertCount;
use crate::tokens::TokenCount;
use std::collections::VecDeque;
use std::hint;
use std::sync::Arc;
use std::time::Instant;

/// The most bytes queued at once: soon over for what waits behind them, and long beside queueing
/// them.
const PIECE: Bytes = Bytes::mib(2);

/// The most pieces on their way: one being copied, and one for the link to go on with.
const UNDER_WAY: usize = 2;

/// A run of a layer whose experts go over ahead of it.
#[derive(Debug)]
pub(super) struct Next<'a> {
    pub(super) run: Run,
    pub(super) routed: Arc<Routed<'a>>,
    /// How many of its experts a token picks.
    pub(super) used: ExpertCount,
}

/// Copies of a layer's hottest experts that no card holds, ahead of the layer.
#[derive(Debug)]
pub(super) struct Ahead<'a> {
    layer: Next<'a>,
    coming: Coming,
    /// What the experts take of their memory.
    bytes: Bytes,
    /// When the first could go over.
    from: Instant,
    /// The ends of the pieces on their way.
    under_way: VecDeque<Marker>,
    queued: Vec<Copying>,
}

/// The hottest experts of a layer by the read heats that memory holds and no card runs, to copy ahead of it in a read.
pub(super) struct Hottest<'s, 'a> {
    pub(super) layer: Next<'a>,
    pub(super) cards: &'s [Card<'a>],
    pub(super) reads: &'s ReadHeats,
    /// The tokens the read heats' prior weighs.
    pub(super) weight: TokenCount,
    /// The tokens of the read that run through the layer.
    pub(super) tokens: usize,
    /// What tells which are worth it, or a share of the experts where that is unknown.
    pub(super) spare: Option<&'s Spare>,
}

impl<'a> Hottest<'_, 'a> {
    /// Those to copy into memory of `size`, the hottest first, as long as `spare` takes them.
    pub(super) fn chosen(&self, size: Bytes) -> Vec<ExpertId> {
        let Next { run, routed, used } = &self.layer;
        let off = |&id: &ExpertId| {
            routed.space(id).is_some() && !self.cards.iter().any(|card| card.runs((run.owner, id)))
        };
        let rate = |id: ExpertId| self.reads.rate((run.owner, id), self.weight);
        let mut rated: Vec<(f64, ExpertId)> = (0..routed.count())
            .map(ExpertId)
            .filter(off)
            .map(|id| (rate(id), id))
            .collect();
        rated.sort_by(|(one, _), (other, _)| other.total_cmp(one));
        let mut ids: Vec<ExpertId> = rated.into_iter().map(|(_, id)| id).collect();
        let chances = self.spare.map(|spare| {
            let chances = (self.reads).chances(run.owner, self.weight, *used, self.tokens);
            (spare, chances)
        });
        if chances.is_none() {
            ids.truncate(AHEAD_SHARE.of(ids.len()));
        }
        let taken = ids.iter().scan(0, |end, &id| {
            *end += routed.apart(id).0;
            let worth =
                |(spare, chances): &(&Spare, Vec<f64>)| spare.takes(Bytes(*end), chances[id.0]);
            Some(*end <= size.0 && chances.as_ref().is_none_or(worth))
        });
        ids.truncate(taken.take_while(|&taken| taken).count());
        ids
    }

    /// The copies of those chosen, laid out in `memory` of `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub(super) fn laid(self, gpu: &Gpu, memory: &mut CopyMemory) -> Result<Ahead<'a>, GpuError> {
        let ids = self.chosen(memory.size());
        let Next { run, routed, .. } = &self.layer;
        let bytes = Bytes(ids.iter().map(|&id| routed.apart(id).0).sum());
        probes::copied_ahead(run.row, bytes);
        let coming = Coming::laid(gpu, &[(&**routed, ids)], memory)?;
        Ok(Ahead {
            layer: self.layer,
            coming,
            bytes,
            from: Instant::now(),
            under_way: VecDeque::new(),
            queued: Vec::new(),
        })
    }
}

impl Ahead<'_> {
    /// The run they go over ahead of.
    pub(super) fn run(&self) -> Run {
        self.layer.run
    }

    /// Whether all are queued.
    pub(super) fn is_queued(&self) -> bool {
        self.coming.is_queued()
    }

    /// What they take of their memory.
    pub(super) fn bytes(&self) -> Bytes {
        self.bytes
    }

    /// Queues those left into `memory` of `gpu`, where they are laid out.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue them.
    pub(super) fn rest(&mut self, gpu: &Gpu, memory: &mut CopyMemory) -> Result<(), GpuError> {
        if self.is_queued() {
            return Ok(());
        }
        let all = Bytes(usize::MAX);
        self.timed(gpu, |ahead| ahead.coming.queue(gpu, memory, all))
    }

    /// Times the copies of as many bytes as `queue` gives, which it queues on `gpu`.
    fn timed(
        &mut self,
        gpu: &Gpu,
        queue: impl FnOnce(&mut Self) -> Result<Bytes, GpuError>,
    ) -> Result<(), GpuError> {
        let at = Instant::now();
        let (bytes, timed) = gpu.time(Lane::Copies, || queue(self))?;
        self.queued.push(Copying { bytes, at, timed });
        Ok(())
    }

    /// Has `link`, which they go over, learn of those queued since the last call.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell what copies took.
    pub(super) fn tell(&mut self, link: &mut Link) -> Result<(), GpuError> {
        link.queued(Bytes(0), self.from);
        (self.queued.drain(..)).try_for_each(|copies| link.learn(Some(copies)))
    }

    /// The copies in `memory` of `gpu`, once all are queued.
    pub(super) fn copies<'g>(self, gpu: &'g Gpu, memory: &CopyMemory) -> Copies<'g> {
        let layers = [&*self.layer.routed];
        (self.coming.copies(gpu, &layers, memory)).remove(0)
    }
}

/// Copies ahead of a layer that waits hand to `gpu`, into `memory`: laid out in the first wait, so
/// that work with nothing to wait for goes on at once.
pub(super) struct Handing<'s, 'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) memory: &'s mut CopyMemory,
    pub(super) hottest: Option<Hottest<'s, 'a>>,
    pub(super) ahead: Option<Ahead<'a>>,
}

impl Handing<'_, '_> {
    /// Hands them over piece by piece until `landed`, or until all are queued.
    ///
    /// # Errors
    ///
    /// Those of `landed`, and [`GpuError::Driver`] when the GPU cannot hold or queue them.
    pub(super) fn until(
        &mut self,
        landed: impl Fn() -> Result<bool, GpuError>,
    ) -> Result<(), GpuError> {
        if landed()? {
            return Ok(());
        }
        let Self { gpu, memory, .. } = self;
        if let Some(hottest) = self.hottest.take() {
            self.ahead = Some(hottest.laid(gpu, memory)?);
        }
        let Some(ahead) = self.ahead.as_mut().filter(|ahead| !ahead.is_queued()) else {
            return Ok(());
        };
        ahead.timed(gpu, |ahead| {
            let mut bytes = Bytes(0);
            while !ahead.is_queued() && !landed()? {
                if ahead.under_way.len() < UNDER_WAY {
                    bytes.0 += ahead.coming.queue(gpu, memory, PIECE)?.0;
                    ahead.under_way.push_back(gpu.mark_copies()?);
                } else if ahead.under_way[0].reached()? {
                    ahead.under_way.pop_front();
                } else {
                    hint::spin_loop();
                }
            }
            Ok(bytes)
        })
    }
}
