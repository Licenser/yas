//! Which way a few tokens' streams are read, after the write that waits for the read where one does.

use super::{Kernels, PERSIST_TOKENS, Persistent, Projections, ReadShape, Sharing, TWO_TOKENS};
use crate::backend::ClusterReads;
use crate::gpu::{Begun, Choice, Function, GpuError, GpuMatrix, Way, Written};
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
        Way::ByRowsInTwos => Some(Sharing::RowsInTwos),
        Way::ByColumns => Some(Sharing::Columns),
        _ => None,
    }
}

/// Whether a read goes in `way` in one launch, or in the two of a read in clusters, its route after it.
pub(crate) const fn is_at_once(way: Way) -> bool {
    sharing(way).is_some() || matches!(way, Way::InCluster)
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
        let (one, two, few, columns) = if let Some(write) = write {
            let reads = self.write_reads_through(up, shape)?;
            if matches!(write, Written::Parts(picks) if picks != reads.picks) {
                return None;
            }
            let columns = reads.columns.as_ref();
            (Some(&reads.one), reads.two.as_ref(), &reads.few, columns)
        } else {
            let reads = self.reads_through(up, shape)?;
            let columns = reads.columns.as_ref();
            (reads.one.as_ref(), reads.two.as_ref(), &reads.few, columns)
        };
        let function = match (sharing, tokens) {
            (Sharing::Rows, 1) => one?,
            (Sharing::Rows, 2..=PERSIST_TOKENS) => few,
            (Sharing::RowsInTwos, 2) if !shape.floats() => two.unwrap_or(few),
            (Sharing::RowsInTwos, 3..=PERSIST_TOKENS) if !shape.floats() => few,
            (Sharing::Columns, 1..=PERSIST_TOKENS) => &columns?.kernel,
            _ => return None,
        };
        Some(Persistent {
            function,
            shape,
            sharing,
        })
    }

    /// The kernels that read streams as `reading` says in clusters, with their write, where there are some.
    pub(super) fn in_clusters(&self, reading: Reading) -> Option<&ClusterReads<Function>> {
        let Reading {
            shape, up, write, ..
        } = reading;
        let held =
            (self.cluster_reads.iter()).find(|(read, kind, _)| (*read, *kind) == (shape, up));
        held.map(|(.., reads)| reads)
            .filter(|reads| !matches!(write, Some(Written::Parts(picks)) if picks != reads.picks))
    }

    /// Whether `tokens` tokens' streams can be read through `by` as `reading` says in `way`, but for [`Way::Routed`].
    fn reads_in(&self, by: Projections, reading: Reading, tokens: usize, way: Way) -> bool {
        match (way, sharing(way)) {
            (_, Some(sharing)) => {
                (self.at_once(reading, tokens, sharing)).is_some_and(|read| self.persists(by, read))
            }
            (Way::InCluster, None) => {
                tokens <= PERSIST_TOKENS
                    && self.in_clusters(reading).is_some()
                    && self.multiplies(by, reading.shape)
            }
            _ => way == Way::Apart,
        }
    }

    /// Whether `tokens` tokens' streams, with no write before, can be read through `by` in one launch.
    pub(super) fn reads_at_once(&self, by: Projections, reading: Reading, tokens: usize) -> bool {
        let mut ways = [Way::ByRows, Way::ByColumns].into_iter();
        ways.any(|way| self.reads_in(by, reading, tokens, way))
    }

    /// The way that `tokens` tokens' streams are read through `by` as `reading` says until the ways are timed, routed
    /// after the read: the one that the backend names, or else one that there is a kernel for.
    pub(super) fn begun_way(&self, by: Projections, reading: Reading, tokens: usize) -> Way {
        let named = self.named_way(reading, TokenCount::of(tokens));
        let ways = [named, Way::ByRows, Way::ByColumns, Way::InCluster];
        (ways.into_iter())
            .find(|&way| self.reads_in(by, reading, tokens, way))
            .unwrap_or(Way::Apart)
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
            } else if tokens == TWO_TOKENS && !shape.floats() {
                Way::ByRowsInTwos
            } else {
                Way::ByRows
            }
        };
        let Some(write) = write else {
            let Some(reads) = self
                .reads_through(up, shape)
                .filter(|reads| tokens >= reads.begins)
            else {
                return Way::Apart;
            };
            return sharing(reads.columns.as_ref().map(|columns| columns.from));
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
    /// the way it goes, up to [`Gpu::end`](crate::gpu::Gpu::end), which comes once the tokens are routed; `None` for
    /// projections whose rows have no type. A write waits from before the products that make it, which may add it to the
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
        let Some(reading) = Reading::of(by, dim, copies, with) else {
            return Ok(None);
        };
        let begun = self.begun_way(by, reading, tokens);
        let routes = (with.router).is_some_and(|(router, used)| {
            self.routes_in_read(by, router, dim, copies, tokens, used)
        });
        let begun = match begun {
            Way::Apart if routes => Way::Routed,
            Way::Apart => begun,
            _ if routes && reading.write.is_none() => Way::Routed,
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
