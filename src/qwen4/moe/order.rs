//! In which order a capture queues a few tokens' shared expert and the routing beside it. Both orders give the
//! same floats, so they are timed between answers.

#[cfg(test)]
mod tests;

use super::Moe;
use crate::experts::places::Places;
use crate::gpu::{Formed, GpuError, Graph, TokenFloats};
use crate::quickest::{Compared, Quickest, Run};
use crate::qwen4::kernels::Kernels;
use crate::tokens::TokenCount;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;
use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Most layers a timed launch runs, each with experts of its own.
const LAYERS: usize = 16;

/// How many launches in a row are timed.
const LAUNCHES: u32 = 3;

/// When the shared expert starts, as [`Quickest`] numbers the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    /// With the router.
    WithRouter = 0,
    /// Once the router is done, with the route, which is queued first.
    WithRoute = 1,
}

impl Order {
    /// The order that is `way` of the two.
    fn of(way: usize) -> Self {
        if way == Self::WithRoute as usize {
            Self::WithRoute
        } else {
            Self::WithRouter
        }
    }
}

/// The experts of `tokens` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ExpertsOf {
    pub tokens: TokenCount,
}

/// Which order is the sooner for each count of tokens, as far as timed.
// TODO: keep it in the settings for the next start, as `config::kept` does the forms of tiles.
#[derive(Debug, Default)]
pub struct Orders(Mutex<Known>);

#[derive(Debug, Default)]
struct Known {
    ways: Quickest<2>,
    /// The counts of tokens passes ran since they were last looked at.
    asked: BTreeSet<usize>,
}

/// An order that is to be timed for `tokens` tokens.
#[derive(Clone, Copy, Debug)]
pub struct Trial {
    pub tokens: usize,
    pub order: Order,
    run: Run,
}

impl Orders {
    /// The order a pass of `tokens` tokens takes: the sooner one, or before both were timed the first.
    #[must_use]
    pub fn of(&self, tokens: usize) -> Order {
        let mut known = self.known();
        known.asked.insert(tokens);
        known
            .ways
            .quickest(tokens)
            .map_or(Order::WithRouter, Order::of)
    }

    /// The next order to time for a count of tokens that passes ran since the last look.
    pub fn due(&self) -> Option<Trial> {
        let mut known = self.known();
        while let Some(&tokens) = known.asked.first() {
            let run = known.ways.pick(tokens);
            if run.timed {
                let order = Order::of(run.way);
                return Some(Trial { tokens, order, run });
            }
            known.asked.remove(&tokens);
        }
        None
    }

    /// Learns that `trial` took `time`, or that it cannot be timed now.
    pub fn learn(&self, trial: Trial, time: Option<Duration>) {
        let mut known = self.known();
        match time {
            Some(time) => known.ways.learn(trial.run, time),
            None => known.asked.clear(),
        }
    }

    /// The latest times of both orders, for every count of tokens that was timed.
    pub fn compared(&self) -> Vec<Compared<ExpertsOf, Order>> {
        let of = |tokens| ExpertsOf {
            tokens: TokenCount::of(tokens),
        };
        let orders = [Order::WithRouter, Order::WithRoute];
        self.known().ways.compared(orders, of).collect()
    }

    fn known(&self) -> MutexGuard<'_, Known> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Times the next order that is due with those of `moes` whose experts all lie on the GPU of `kernels`, and gives
/// whether it did.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot do the work.
///
/// # Panics
///
/// When a [`Gpu::untracked`](crate::gpu::Gpu::untracked) guard lives.
pub fn time_next<'m, 'a: 'm>(
    kernels: &Kernels,
    places: &Places<'a>,
    moes: impl Iterator<Item = &'m Moe<'a>>,
) -> Result<bool, GpuError> {
    let Some(trial) = kernels.orders.due() else {
        return Ok(false);
    };
    let time = time(kernels, places, moes, trial)?;
    kernels.orders.learn(trial, time);
    let Trial { tokens, order, .. } = trial;
    tracing::debug!("the experts of {tokens} tokens took {time:?} in the order {order:?}");
    Ok(time.is_some())
}

/// The time a launch of layers takes in the order of `trial`, unless none of `moes` is whole on the GPU.
fn time<'m, 'a: 'm>(
    kernels: &Kernels,
    places: &Places<'a>,
    moes: impl Iterator<Item = &'m Moe<'a>>,
    trial: Trial,
) -> Result<Option<Duration>, GpuError> {
    let gpu = kernels.gpu;
    let timing = places.timing(gpu);
    let whole = moes.filter(|moe| timing.holds(&moe.routed));
    let moes: Vec<_> = whole.take(LAYERS).collect();
    let Some(first) = moes.first() else {
        return Ok(None);
    };
    let mut rng = StdRng::seed_from_u64(0);
    let values = trial.tokens * first.routed.width();
    let values: Vec<f32> = (0..values).map(|_| rng.random_range(-1.0..1.0)).collect();
    gpu.synchronize()?;
    // SAFETY: nothing else is queued, and the guard drops after the last use of the rows and the graph.
    let _untracked = unsafe { gpu.untracked() };
    let x = Formed::from(TokenFloats::new(gpu.upload(&values)?, None));
    let mut graph = Graph::default();
    let start = |moe: &&Moe<'a>| moe.start_timed(kernels, &timing, &x, trial.order);
    let layers = || moes.iter().map(start).collect::<Result<Vec<_>, _>>();
    let _started = gpu.capture(&mut graph, layers)?;
    gpu.launch(&mut graph)?;
    gpu.synchronize()?;
    let began = Instant::now();
    for _ in 0..LAUNCHES {
        gpu.launch(&mut graph)?;
    }
    gpu.synchronize()?;
    Ok(Some(began.elapsed() / LAUNCHES))
}
