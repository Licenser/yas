//! What a card takes for the work of a token, timed on stand-ins for a model's weights before these are read, so that they
//! can go where they run the soonest.

#[cfg(test)]
mod tests;

use super::Operation;
use crate::gpu::basics::Holds;
use crate::gpu::{Bytes, Gpu, GpuError, Lane};
use crate::model_files::NumberFormat;
use crate::threads::crew;
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::fmt;
use std::time::{Duration, Instant};

/// What work takes whose time grows evenly with its size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Price {
    /// The microseconds that it takes however small it is.
    pub start: f64,
    /// Those that each GiB of weights adds.
    pub each_gib: f64,
}

impl Price {
    /// That of work which took `times` with so many bytes of weights, the fewer first.
    fn through([few, many]: [(Bytes, Duration); 2]) -> Self {
        let micros = |time: Duration| time.as_secs_f64() * 1e6;
        let more = gib(many.0) - gib(few.0);
        let each_gib = ((micros(many.1) - micros(few.1)) / more).max(0.0);
        let start = (micros(few.1) - each_gib * gib(few.0)).max(0.0);
        Self { start, each_gib }
    }

    /// What `runs` runs over `bytes` of weights in all take.
    #[must_use]
    pub fn takes(&self, runs: usize, bytes: Bytes) -> Duration {
        #[expect(clippy::cast_precision_loss, reason = "far fewer than 2^52")]
        let micros = self.start * runs as f64 + self.each_gib * gib(bytes);
        Duration::from_secs_f64(micros / 1e6)
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "a card holds far less than 2^52 bytes"
)]
fn gib(bytes: Bytes) -> f64 {
    bytes.0 as f64 / f64::from(1 << 30)
}

/// The products whose prices tell what a request takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Product {
    /// Of a token with a matrix that every token multiplies.
    Dense(NumberFormat),
    /// The same of the tokens of a prompt, whose bytes are those of the weights once for each.
    DenseRead(NumberFormat),
    /// Of a token with the experts that it picks of a layer, each with all its matrices of these sizes.
    Picked {
        kind: NumberFormat,
        hidden: usize,
        dim: usize,
    },
    /// Of a token with experts in memory, by the CPU.
    OnHost(NumberFormat),
}

impl fmt::Display for Product {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dense(kind) => write!(f, "a matrix in {kind}"),
            Self::DenseRead(kind) => write!(f, "a matrix in {kind} by {READ} tokens"),
            Self::Picked { kind, hidden, dim } => {
                write!(f, "experts of {hidden} by {dim} in {kind}")
            }
            Self::OnHost(kind) => write!(f, "experts in {kind}"),
        }
    }
}

/// The tokens of a prompt that a product is timed with.
pub const READ: u32 = 512;

/// The bytes of the matrices that stand in for a model's: more than the caches of any card hold, or of any CPU, and for
/// a prompt, whose work is the products and not the reads, a few.
const PAST_CACHES: usize = 128 << 20;
const PAST_CPU_CACHES: usize = 512 << 20;
const OF_A_READ: usize = 16 << 20;

/// The columns of a stand-in for a dense matrix, a multiple of every type's blocks, and the rows of the smallest.
const COLUMNS: usize = 4096;
const FEWEST_ROWS: usize = 2048;

/// The picks of a token that a product with experts is timed with.
const PICKS: [usize; 2] = [1, 8];

impl Product {
    /// The operations that it is timed by, with few weights and with many.
    fn stand_ins(self) -> [Vec<Operation>; 2] {
        let dense = |kind, tokens, most: usize| {
            let product = |rows| Operation::Product {
                kind,
                rows,
                columns: COLUMNS,
                tokens,
            };
            let row = product(FEWEST_ROWS).weights().0 / FEWEST_ROWS / tokens;
            let rows = (most / row)
                .next_multiple_of(FEWEST_ROWS)
                .max(4 * FEWEST_ROWS);
            [FEWEST_ROWS, rows].map(|rows| vec![product(rows)])
        };
        match self {
            Self::Dense(kind) => dense(kind, 1, PAST_CACHES),
            Self::DenseRead(kind) => dense(kind, READ as usize, OF_A_READ),
            Self::OnHost(kind) => dense(kind, 1, PAST_CPU_CACHES),
            Self::Picked { kind, hidden, dim } => PICKS.map(|picks| {
                let matrices = [(true, hidden, dim), (false, dim, hidden)];
                let of = |(first, rows, columns)| Operation::Picks {
                    kind,
                    rows,
                    columns,
                    picks,
                    first,
                    tokens: 1,
                };
                matrices.map(of).to_vec()
            }),
        }
    }

    /// What it takes where an operation takes what `time` says.
    fn timed<E>(self, time: impl Fn(Operation) -> Result<Duration, E>) -> Result<Price, E> {
        let [few, many] = self.stand_ins().map(|operations| {
            let bytes = operations.iter().map(|one| one.weights().0).sum();
            let times = operations.into_iter().map(&time);
            Ok((Bytes(bytes), times.sum::<Result<Duration, E>>()?))
        });
        Ok(Price::through([few?, many?]))
    }

    /// What it takes on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the GPU has no kernel for it, [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn timed_on(self, gpu: &Gpu) -> Result<Price, GpuError> {
        self.timed(|operation| soonest(gpu, operation))
    }

    /// How much longer than its work the host waits for a token's row that it gives `gpu` for the experts of one pick and
    /// gets back, none for a product without experts.
    ///
    /// # Errors
    ///
    /// Those of [`Self::timed_on`].
    pub fn trip_to(self, gpu: &Gpu) -> Result<Option<Duration>, GpuError> {
        let Self::Picked { dim, .. } = self else {
            return Ok(None);
        };
        let one = || self.stand_ins().into_iter().next().unwrap_or_default();
        let ran = one().into_iter().map(|operation| soonest(gpu, operation));
        let ran = ran.sum::<Result<Duration, GpuError>>()?;
        let drawn: Vec<_> = one().into_iter().map(Operation::drawn).collect();
        let placed = drawn.iter().map(|drawn| drawn.placed(gpu));
        let mut placed = placed.collect::<Result<Vec<_>, _>>()?;
        let mut trip = || {
            let began = Instant::now();
            let row = gpu.upload_filled(dim, |row| row.fill(1.0))?;
            placed.iter_mut().try_for_each(|one| (one.run)(None))?;
            gpu.queue_download(&row)?.read()?;
            Ok::<_, GpuError>(began.elapsed())
        };
        let times = (0..TRIPS).map(|_| trip()).collect::<Result<_, _>>()?;
        Ok(Some(median(times).saturating_sub(ran)))
    }

    /// The product with the same experts in memory, where it is one with experts.
    #[must_use]
    pub fn on_host(self) -> Option<Self> {
        match self {
            Self::Picked { kind, .. } | Self::OnHost(kind) => Some(Self::OnHost(kind)),
            Self::Dense(_) | Self::DenseRead(_) => None,
        }
    }

    /// What it takes on the CPU.
    #[must_use]
    pub fn timed_on_host(self) -> Price {
        // As in a pass, whose jobs follow each other closely.
        let _awake = crew().awake();
        let time = |operation: Operation| Ok(quickest(operation.drawn().on_host(ROWS)));
        let Ok(price) = self.timed::<Infallible>(time);
        price
    }
}

/// How often a product runs before it is timed, which loads its kernels and wakes the card.
const BEFORE: u32 = 4;

/// How long the products of a row take together, about, how many these are at most, and how many rows are timed.
const A_ROW: Duration = Duration::from_millis(5);
const MOST_IN_A_ROW: u32 = 16;
const ROWS: usize = 5;

/// How many trips to a card are timed.
const TRIPS: usize = 20;

/// How long the host takes at most to queue a product.
const QUEUED_IN: Duration = Duration::from_micros(100);

/// What `operation` takes on `gpu` at the least, as what else goes on only makes it longer.
fn soonest(gpu: &Gpu, operation: Operation) -> Result<Duration, GpuError> {
    let mut placed = operation.drawn().placed(gpu)?;
    // Without a kernel to hold the card, its time has the host's launches in it where these take longer.
    let holds = Holds::new(gpu).ok();
    let mut row = |count: u32| {
        if let Some(holds) = &holds {
            holds.hold(QUEUED_IN * count)?;
        }
        let queue = || (0..count).try_for_each(|_| (placed.run)(None));
        let ((), work) = gpu.time(Lane::Work, queue)?;
        gpu.synchronize()?;
        Ok::<_, GpuError>(work.took()?.expect("work that is done") / count)
    };
    row(BEFORE)?;
    let once = row(1)?.max(Duration::from_nanos(1));
    let fit = (A_ROW.as_nanos() / once.as_nanos()).clamp(1, u128::from(MOST_IN_A_ROW));
    let count = u32::try_from(fit).unwrap_or(MOST_IN_A_ROW);
    let times = (0..ROWS).map(|_| row(count)).collect::<Result<_, _>>()?;
    Ok(quickest(times))
}

/// The shortest of `times`.
fn quickest(times: Vec<Duration>) -> Duration {
    times.into_iter().min().unwrap_or_default()
}

/// The one in the middle of `times`.
fn median(mut times: Vec<Duration>) -> Duration {
    times.sort_unstable();
    times.get(times.len() / 2).copied().unwrap_or_default()
}
