//! Which way a few tokens' streams are read, after the write that waits for the read where one does. All ways give the
//! same floats.

use super::{Kernels, PERSIST_TOKENS, Persistent, Projections, ReadShape, Sharing};
use crate::quant::WeightType;
use crate::tokens::TokenCount;

/// A way to read streams, after the write that waits for the read where one does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
    /// The write in a launch before the read's.
    Apart,
    /// All in one launch.
    AtOnce(Sharing),
}

impl Way {
    /// All of them.
    const ALL: [Self; 3] = [
        Self::AtOnce(Sharing::Rows),
        Self::AtOnce(Sharing::Columns),
        Self::Apart,
    ];
}

/// Reads that the same kernels do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reading {
    pub(super) shape: ReadShape,
    /// The type of the up projection.
    pub(super) up: WeightType,
    pub(super) write: Option<Written>,
}

/// The output of a block that a read waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Written {
    Summed,
    /// In parts, with so many picked experts a token.
    Parts(usize),
}

impl Reading {
    /// Reads through `by` of `copies` streams of `dim` values after `write`.
    pub(super) fn of(
        by: Projections,
        dim: usize,
        copies: usize,
        write: Option<Written>,
    ) -> Option<Self> {
        Some(Self {
            shape: ReadShape::through(by, dim, copies)?,
            up: by.up.kind()?,
            write,
        })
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
        let Reading { shape, up, write } = reading;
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

    /// The way that `tokens` tokens' streams are read through `by` as `reading` says: the backend's, or another
    /// where the GPU cannot run that; `None` where no kernel reads them at once.
    pub(super) fn way(&self, by: Projections, reading: Reading, tokens: usize) -> Option<Way> {
        let runs = |way: &Way| match *way {
            Way::Apart => reading.write.is_some(),
            Way::AtOnce(sharing) => {
                (self.at_once(reading, tokens, sharing)).is_some_and(|read| self.persists(by, read))
            }
        };
        ([self.begun_way(reading, tokens)]
            .into_iter()
            .chain(Way::ALL))
        .find(runs)
    }

    /// The way that the backend names for `tokens` tokens' reads as `reading` says.
    fn begun_way(&self, reading: Reading, tokens: usize) -> Way {
        let Reading { shape, up, write } = reading;
        let tokens = TokenCount::of(tokens);
        let reached = |from: Option<TokenCount>| from.is_some_and(|from| tokens >= from);
        let sharing = |columns: Option<TokenCount>| {
            if reached(columns) {
                Sharing::Columns
            } else {
                Sharing::Rows
            }
        };
        let Some(write) = write else {
            let reads = self.reads_through(up, shape);
            let columns = reads.and_then(|reads| reads.columns.as_ref());
            return Way::AtOnce(sharing(columns.map(|columns| columns.from)));
        };
        let Some(reads) = self.write_reads_through(up, shape) else {
            return Way::Apart;
        };
        let from = match write {
            Written::Summed => reads.summed,
            Written::Parts(_) => reads.parts,
        };
        if reached(from) {
            Way::AtOnce(sharing(reads.columns.as_ref().map(|columns| columns.from)))
        } else {
            Way::Apart
        }
    }
}
