//! Which way a few tokens' streams are read, after the write that waits for the read where one does.

use super::{Kernels, PERSIST_TOKENS, Persistent, Projections, ReadShape, Sharing};
use crate::gpu::{Begun, Choice, GpuError, GpuMatrix, Way, Written};
use crate::quant::WeightType;
use crate::tokens::TokenCount;

/// Reads that go the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reading {
    pub(super) shape: ReadShape,
    /// The type of the up projection.
    pub(super) up: WeightType,
    pub(super) write: Option<Written>,
    /// The type of the router that the tokens' route waits for.
    pub(super) router: Option<WeightType>,
}

/// What a read goes with.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReadWith<'m> {
    /// The write that waits for it.
    pub(crate) write: Option<Written>,
    /// The router that the GPU routes its tokens by, to so many experts each.
    pub(crate) router: Option<(&'m GpuMatrix, usize)>,
}

impl Reading {
    /// Reads through `by` of `copies` streams of `dim` values, `with` what they go with.
    pub(super) fn of(by: Projections, dim: usize, copies: usize, with: ReadWith) -> Option<Self> {
        Some(Self {
            shape: ReadShape::through(by, dim, copies)?,
            up: by.up.kind()?,
            write: with.write,
            router: with.router.and_then(|(router, _)| router.kind()),
        })
    }
}

/// How the blocks of a read in one launch share out its down projection in `way`, where it is one of those.
pub(super) const fn sharing(way: Way) -> Option<Sharing> {
    match way {
        Way::ByRows => Some(Sharing::Rows),
        Way::ByColumns => Some(Sharing::Columns),
        _ => None,
    }
}

impl Kernels<'_> {
    /// The kernel that reads `tokens` tokens' streams as `reading` says, with their write, and shares out the down
    /// projection by `sharing`, where there is one.
    pub(super) fn at_once(
        &self,
        reading: Reading,
        tokens: usize,
        sharing: Sharing,
    ) -> Option<Persistent<'_>> {
        let Reading {
            shape, up, write, ..
        } = reading;
        let (one, few, columns) = if let Some(write) = write {
            let reads = self.write_reads_through(up, shape)?;
            if matches!(write, Written::Parts(picks) if picks != reads.picks) {
                return None;
            }
            (Some(&reads.one), &reads.few, reads.columns.as_ref())
        } else {
            let reads = self.reads_through(up, shape)?;
            (reads.one.as_ref(), &reads.few, reads.columns.as_ref())
        };
        let by_rows = match tokens {
            1 => one?,
            2..=PERSIST_TOKENS => few,
            _ => return None,
        };
        let function = match sharing {
            Sharing::Rows => by_rows,
            Sharing::Columns => &columns?.kernel,
        };
        Some(Persistent {
            function,
            shape,
            sharing,
        })
    }

    /// Whether `tokens` tokens' streams can be read through `by` as `reading` says in `way`, but for [`Way::Routed`].
    fn reads_in(&self, by: Projections, reading: Reading, tokens: usize, way: Way) -> bool {
        match sharing(way) {
            Some(sharing) => {
                (self.at_once(reading, tokens, sharing)).is_some_and(|read| self.persists(by, read))
            }
            None => way == Way::Apart && reading.write.is_some(),
        }
    }

    /// The way that `tokens` tokens' streams are read through `by` as `reading` says until the ways are timed, routed
    /// after the read: the one that the backend names, or else one that there is a kernel for.
    pub(super) fn begun_way(
        &self,
        by: Projections,
        reading: Reading,
        tokens: usize,
    ) -> Option<Way> {
        let named = self.named_way(reading, TokenCount::of(tokens));
        let ways = [named, Way::ByRows, Way::ByColumns, Way::Apart];
        ways.into_iter()
            .find(|&way| self.reads_in(by, reading, tokens, way))
    }

    /// The way that the backend names for `tokens` tokens' reads as `reading` says.
    fn named_way(&self, reading: Reading, tokens: TokenCount) -> Way {
        let Reading {
            shape, up, write, ..
        } = reading;
        let reached = |from: Option<TokenCount>| from.is_some_and(|from| tokens >= from);
        let sharing = |columns: Option<TokenCount>| {
            if reached(columns) {
                Way::ByColumns
            } else {
                Way::ByRows
            }
        };
        let Some(write) = write else {
            let reads = self.reads_through(up, shape);
            let columns = reads.and_then(|reads| reads.columns.as_ref());
            return sharing(columns.map(|columns| columns.from));
        };
        let Some(reads) = self.write_reads_through(up, shape) else {
            return Way::Apart;
        };
        let from = match write {
            Written::Summed => reads.summed,
            Written::Parts(_) => reads.parts,
        };
        if reached(from) {
            sharing(reads.columns.as_ref().map(|columns| columns.from))
        } else {
            Way::Apart
        }
    }

    /// Begins the read of `tokens` tokens' `copies` streams of `dim` values through `by`, `with` what it goes with, in
    /// the way it goes, up to [`Gpu::end`](crate::gpu::Gpu::end), which comes once the tokens are routed; `None` where
    /// no kernel reads them at once. A write waits from before the products that make it, which may add it to the
    /// streams themselves.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot time it in a trial.
    pub(crate) fn begin_read(
        &self,
        by: Projections,
        (dim, copies): (usize, usize),
        tokens: usize,
        with: ReadWith,
    ) -> Result<Option<Begun>, GpuError> {
        // TODO: add the write in the reads through BF16 too, which have no kernels for it.
        let begun = Reading::of(by, dim, copies, with)
            .and_then(|reading| Some((reading, self.begun_way(by, reading, tokens)?)));
        let Some((reading, begun)) = begun else {
            return Ok(None);
        };
        let routes = tokens == 1
            && (with.router)
                .is_some_and(|(router, used)| self.routes_in_read(by, router, dim, copies, used));
        let begun = match begun {
            Way::ByRows | Way::ByColumns if reading.write.is_some() || !routes => begun,
            _ if routes => Way::Routed,
            _ => begun,
        };
        let Reading {
            shape,
            up,
            write,
            router,
        } = reading;
        let choice = Choice::StreamRead {
            shape,
            up,
            write,
            router,
        };
        let runs = |way| match way {
            Way::Routed => routes,
            _ => self.reads_in(by, reading, tokens, way),
        };
        self.gpu.begin(choice, tokens, begun, runs).map(Some)
    }
}
