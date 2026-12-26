//! Which way a few tokens' streams are read the soonest, after the write that waits for the read where one does. All
//! ways give the same floats, so they are timed between answers.

#[cfg(test)]
mod tests;

use super::{
    BlockOutput, Kernels, MoeParts, PERSIST_TOKENS, Persistent, Projections, ReadShape,
    SharedGates, Sharing, Source, Write,
};
use crate::gpu::{GpuError, Slice, int8_row_bytes};
use crate::quant::WeightType;
use crate::quickest::{Compared, Quickest, Run};
use crate::stats::Milliseconds;
use crate::tokens::TokenCount;
use serde::Serialize;
use std::collections::BTreeSet;
use std::sync::{MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// The fewest reads a time is taken over.
const READS: usize = 8;

/// What a way takes that there is no kernel for: longer than any read.
const NEVER: Duration = Duration::from_secs(1);

/// A way to read streams, after the write that waits for the read where one does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    /// The write in a launch before the read's.
    Apart,
    /// All in one launch.
    AtOnce(Sharing),
}

impl Way {
    /// All of them, as [`Quickest`] numbers them.
    const ALL: [Self; 3] = [
        Self::AtOnce(Sharing::Rows),
        Self::AtOnce(Sharing::Columns),
        Self::Apart,
    ];
}

/// Reads that are timed together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Reading {
    #[serde(flatten)]
    pub(super) shape: ReadShape,
    /// The type of the up projection.
    pub(super) up: WeightType,
    pub(super) write: Option<Written>,
}

/// The output of a block that a read waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Written {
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

/// Reads of `tokens` tokens' streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct StreamRead {
    #[serde(flatten)]
    pub reading: Reading,
    pub tokens: TokenCount,
}

/// What is known of the ways of the reads that passes took.
// TODO: keep it in the settings for the next start, as `config::kept` does the forms of tiles.
#[derive(Debug, Default)]
pub(super) struct Ways(Vec<Known>);

#[derive(Debug)]
struct Known {
    reading: Reading,
    /// The ways that the GPU has kernels for.
    ways: Vec<Way>,
    /// The counts of tokens that passes read since they were last looked at.
    asked: BTreeSet<usize>,
    quickest: Quickest<{ Way::ALL.len() }>,
}

/// A way of reading `tokens` tokens' streams that is to be timed.
#[derive(Clone, Copy, Debug)]
struct Trial {
    /// The place of its reading among those known.
    known: usize,
    reading: Reading,
    tokens: usize,
    way: Way,
    run: Run,
}

impl Ways {
    /// The soonest of the `ways` of `reading` for `tokens` tokens, once it is known, which it is to be.
    fn soonest(
        &mut self,
        reading: Reading,
        tokens: usize,
        ways: impl FnOnce() -> Vec<Way>,
    ) -> Option<Way> {
        let at = self.0.iter().position(|known| known.reading == reading);
        let at = at.unwrap_or_else(|| {
            self.0.push(Known {
                reading,
                ways: ways(),
                asked: BTreeSet::new(),
                quickest: Quickest::default(),
            });
            self.0.len() - 1
        });
        let known = &mut self.0[at];
        if known.ways.len() < 2 {
            return known.ways.first().copied();
        }
        known.asked.insert(tokens);
        let way = known.quickest.quickest(tokens)?;
        Some(Way::ALL[way])
    }

    /// The next way to time of the reads that passes took since the last look.
    fn due(&mut self) -> Option<Trial> {
        for (at, known) in self.0.iter_mut().enumerate() {
            while let Some(&tokens) = known.asked.first() {
                let run = known.quickest.pick(tokens);
                let way = Way::ALL[run.way];
                if !run.timed {
                    known.asked.remove(&tokens);
                } else if known.ways.contains(&way) {
                    return Some(Trial {
                        known: at,
                        reading: known.reading,
                        tokens,
                        way,
                        run,
                    });
                } else {
                    known.quickest.learn(run, NEVER);
                }
            }
        }
        None
    }

    /// Learns that a read of `trial` took `time`.
    fn learn(&mut self, trial: &Trial, time: Duration) {
        self.0[trial.known].quickest.learn(trial.run, time);
    }

    /// The latest times of the ways that there are kernels for, of every read that was timed.
    fn compared(&self) -> Vec<Compared<StreamRead, Way>> {
        let read = |known: &Known, tokens| StreamRead {
            reading: known.reading,
            tokens: TokenCount::of(tokens),
        };
        let never = Milliseconds(NEVER.as_secs_f64() * 1e3);
        let mut compared: Vec<_> = (self.0.iter())
            .flat_map(|known| {
                (known.quickest).compared(Way::ALL, move |tokens| read(known, tokens))
            })
            .collect();
        for Compared { ways, .. } in &mut compared {
            ways.retain(|way| !way.milliseconds.contains(&never));
        }
        compared.retain(|compared| !compared.ways.is_empty());
        compared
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

    /// The way that `tokens` tokens' streams are read through `by` as `reading` says: the soonest as timed, and until
    /// then the backend's; `None` where no kernel reads them at once.
    pub(super) fn way(&self, by: Projections, reading: Reading, tokens: usize) -> Option<Way> {
        let runs = |way: &Way| match *way {
            Way::Apart => reading.write.is_some(),
            Way::AtOnce(sharing) => {
                (self.at_once(reading, tokens, sharing)).is_some_and(|read| self.persists(by, read))
            }
        };
        let begun = self.begun_way(reading, tokens);
        let summed = reading.write == Some(Written::Summed);
        // A token's write, and a summed output's, may go with the products that make it, which no time here has.
        // TODO: time the write in those products against the one in the read.
        let timed = if tokens > PERSIST_TOKENS || (begun == Way::Apart && (tokens == 1 || summed)) {
            None
        } else {
            let times = |way: &Way| runs(way) && !(summed && *way == Way::Apart);
            let ways = || Way::ALL.into_iter().filter(times).collect();
            self.ways().soonest(reading, tokens, ways)
        };
        (timed.into_iter().chain([begun]).chain(Way::ALL)).find(runs)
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

    /// Times one way of the few tokens' reads that passes took through some of `reads`, each by its norm's weight and
    /// its projections, where the times known do not tell the soonest; gives whether there was one to time.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the streams or do the work.
    ///
    /// # Panics
    ///
    /// When a [`crate::gpu::Gpu::untracked`] guard lives.
    pub(crate) fn time_reads<'m>(
        &self,
        reads: impl Iterator<Item = (&'m Slice<f32>, Projections<'m>)>,
    ) -> Result<bool, GpuError> {
        let Some(trial) = self.ways().due() else {
            return Ok(false);
        };
        let ReadShape { dim, copies, .. } = trial.reading.shape;
        let reads: Vec<_> = reads
            .filter(|(_, by)| {
                let settled = Reading {
                    write: None,
                    ..trial.reading
                };
                Reading::of(*by, dim, copies, None) == Some(settled)
            })
            .collect();
        let time = if reads.is_empty() {
            NEVER
        } else {
            self.time_trial(&trial, &reads)?
        };
        let Trial {
            reading,
            tokens,
            way,
            ..
        } = trial;
        tracing::debug!(?reading, tokens, ?way, ?time, "timed a read of streams");
        self.ways().learn(&trial, time);
        Ok(true)
    }

    /// The time that a read of `trial` through one of `reads` takes among others.
    fn time_trial(
        &self,
        trial: &Trial,
        reads: &[(&Slice<f32>, Projections)],
    ) -> Result<Duration, GpuError> {
        let &Trial {
            reading,
            tokens,
            way,
            ..
        } = trial;
        let ReadShape { dim, copies, .. } = reading.shape;
        self.gpu.synchronize()?;
        // SAFETY: nothing else is queued, and the guard drops after the last use of what the reads give.
        let _untracked = unsafe { self.gpu.untracked() };
        let zeros = |len| self.gpu.zeroed::<f32>(len);
        let picks = match reading.write {
            Some(Written::Parts(picks)) => picks,
            _ => 0,
        };
        let (mut streams, out) = (zeros(tokens * copies * dim)?, zeros(tokens * dim)?);
        let (gates, picked) = (zeros(tokens)?, zeros(tokens * picks.max(1) * dim)?);
        let injections = zeros(tokens * copies)?;
        let mut rows = self.gpu.zeroed::<u8>(tokens * int8_row_bytes(dim))?;
        let parts = MoeParts {
            shared: &out,
            gates: SharedGates::Made(&gates),
            picked: &picked,
        };
        let write = |out| Write {
            out,
            projected: &injections,
            rank: 0,
        };
        self.gpu.synchronize()?;
        let count = reads.len().max(READS);
        let began = Instant::now();
        for (norm, by) in reads.iter().cycle().take(count) {
            let output = match reading.write {
                None => None,
                Some(Written::Summed) => Some(BlockOutput::Summed(&out)),
                Some(Written::Parts(_)) => Some(BlockOutput::Parts(parts)),
            };
            let (read, source) = match (way, output) {
                (Way::AtOnce(sharing), output) => {
                    let source = match output {
                        Some(output) => Source::Writing(&mut streams, write(output)),
                        None => Source::Settled(&streams),
                    };
                    (self.at_once(reading, tokens, sharing), source)
                }
                (Way::Apart, output) => {
                    match output {
                        Some(BlockOutput::Summed(out)) => {
                            self.hyper_write(&mut streams, out, &injections, 0, copies)?;
                        }
                        Some(BlockOutput::Parts(parts)) => {
                            self.hyper_write_parts(&mut streams, &parts, &injections, 0, copies)?;
                        }
                        None => {}
                    }
                    let settled = Reading {
                        write: None,
                        ..reading
                    };
                    let read = match self.way(*by, settled, tokens) {
                        Some(Way::AtOnce(sharing)) => self.at_once(settled, tokens, sharing),
                        _ => None,
                    };
                    (read, Source::Settled(&streams))
                }
            };
            let Some(read) = read else {
                return Ok(NEVER);
            };
            self.read_by(read, source, norm, *by, 1e-6, Some(&mut *rows))?;
        }
        self.gpu.synchronize()?;
        let count = u32::try_from(count).expect("a few reads");
        Ok(began.elapsed() / count)
    }

    /// The latest times of the ways to read a few tokens' streams, of every read that was timed.
    pub(crate) fn compared_reads(&self) -> Vec<Compared<StreamRead, Way>> {
        self.ways().compared()
    }

    /// What is known of the ways of the reads.
    fn ways(&self) -> MutexGuard<'_, Ways> {
        self.ways.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
