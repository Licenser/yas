//! What a card takes for operations by themselves, on weights and tokens drawn at random, by each build of its kernels
//! and in each way that yas can run them: for `yas profile --thorough`, whose runs tell without a model for each type
//! of weights which are the sooner ones.

mod operations;
pub mod prices;
#[cfg(test)]
mod tests;

pub use operations::Operation;

use crate::backend::TileForm;
use crate::gpu::basics::Holds;
#[cfg(feature = "resized-kernels")]
use crate::gpu::{Architecture, Sizes};
use crate::gpu::{
    ChoiceFor, Gpu, GpuError, Lane, Ordinal, OwnKernels, Ranked, Tiled, TimedChoice, Way, Worked,
};
use crate::quickest::Compared;
use crate::stats::Milliseconds;
use operations::Placed;
use serde::Serialize;
use std::time::Duration;
use std::{iter, mem};

/// Which kernels a card runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Build {
    /// Those that yas runs, in the formats that no option allows.
    Own,
    /// The same with `--with-scissors=f16,fp8`.
    OwnInFp8,
    /// Those of the cards before it, as with `--no-ada` or `--no-blackwell`.
    Shared,
    /// Its own built with other sizes, with the same options as `OwnInFp8`.
    #[cfg(feature = "resized-kernels")]
    Resized(Sizes),
    /// The same as `Own` once more: what the two differ by is chance.
    OwnAgain,
}

impl Build {
    /// Those that differ on `gpu`, the one that the others are compared with first.
    #[must_use]
    pub fn of(gpu: &Gpu) -> Vec<Self> {
        let mut all = vec![Self::Own];
        if gpu.without_fp8().is_none() {
            all.push(Self::OwnInFp8);
        }
        if gpu.opt_out().is_some() {
            all.push(Self::Shared);
        }
        #[cfg(feature = "resized-kernels")]
        if gpu.architecture() == Architecture::Blackwell {
            all.extend(Sizes::ALL.map(Self::Resized));
        }
        if all.len() > 1 {
            all.push(Self::OwnAgain);
        }
        all
    }

    /// The build whose results it is to give.
    const fn like(self) -> Self {
        match self {
            Self::Own | Self::OwnInFp8 | Self::Shared | Self::OwnAgain => Self::Own,
            #[cfg(feature = "resized-kernels")]
            Self::Resized(_) => Self::OwnInFp8,
        }
    }

    /// Whether operations are timed in each way of its launches, and not only in those that it takes.
    const fn tells_ways(self) -> bool {
        matches!(self, Self::Own | Self::Shared)
    }

    /// The GPU `ordinal` with these kernels.
    fn open(self, ordinal: Ordinal) -> Result<Gpu, GpuError> {
        let yas = OwnKernels::default();
        let shared = OwnKernels {
            ada: false,
            blackwell: false,
            rdna4: false,
        };
        let gpu = match self {
            Self::Own | Self::OwnInFp8 | Self::OwnAgain => Gpu::running(ordinal, yas, &[]),
            Self::Shared => Gpu::running(ordinal, shared, &[]),
            #[cfg(feature = "resized-kernels")]
            Self::Resized(sizes) => Gpu::resized(ordinal, sizes),
        }?;
        let rounds = self.like() != Self::Own || self == Self::OwnInFp8;
        Ok(gpu.with_f16_products(rounds).with_fp8_products(rounds))
    }
}

/// What an operation took by each build.
#[derive(Debug, Serialize)]
pub struct Timed {
    #[serde(flatten)]
    pub operation: Operation,
    pub builds: Vec<BuildTimes>,
}

/// What an operation took by one build.
#[derive(Debug, Serialize)]
pub struct BuildTimes {
    pub build: Build,
    #[serde(flatten)]
    pub ran: Ran,
}

/// How an operation ran.
#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Ran {
    Took(Box<Took>),
    /// Why it did not.
    Failed(String),
}

/// What an operation took, and in which ways.
#[derive(Debug, Default, Serialize)]
pub struct Took {
    /// Each way of its launches that were timed first with this operation.
    pub ways: Vec<TimedChoice>,
    /// What it took in each of those, by yas's own build and by the shared kernels.
    pub each_way: Vec<InWay>,
    /// The forms of its tiles, timed first with this operation.
    pub tiles: Vec<Compared<Tiled, TileForm>>,
    /// Its kernels one after the other, in the soonest ways.
    pub kernels: Vec<Worked>,
    /// How often it ran in a row for each of `milliseconds`.
    pub in_a_row: u32,
    /// What it took in the soonest ways, a run of those in a row, each time that these were timed.
    pub milliseconds: Vec<Milliseconds>,
    /// The largest difference of a result from that of yas's build with the same options, or with none for that one, as a
    /// part of the largest result.
    pub differs: Option<f64>,
}

/// What an operation took with the launches of one choice in one of their ways and all others in the soonest.
#[derive(Debug, Serialize)]
pub struct InWay {
    #[serde(flatten)]
    pub of: ChoiceFor,
    pub way: Way,
    /// Whether it is the one that yas takes.
    pub taken: bool,
    pub milliseconds: Vec<Milliseconds>,
}

/// How often each build runs an operation in turn with the others.
const ROUNDS: usize = 6;

/// How often an operation runs in each way of its launches, in turn with the others.
const TURNS_OF_WAYS: usize = 3;

/// How long the runs in a row take together, about, and how many these are at most: few in the tests, which compare
/// results.
const TOGETHER: Duration = Duration::from_millis(1);
const MOST_IN_A_ROW: u32 = if cfg!(test) { 2 } else { 32 };

/// The most passes that time the ways of an operation.
const MOST_PASSES: usize = 256;

/// How long the host takes at most to queue an operation, which the GPU is held for.
const QUEUED_IN: Duration = Duration::from_micros(100);

/// A card opened with each of several builds of its kernels.
pub struct Alone {
    cards: Vec<(Build, Gpu)>,
}

impl Alone {
    /// The GPU `ordinal` with each of `builds`.
    ///
    /// # Errors
    ///
    /// As [`Gpu::new`].
    pub fn open(ordinal: Ordinal, builds: &[Build]) -> Result<Self, GpuError> {
        let open = |&build: &Build| Ok((build, build.open(ordinal)?));
        let cards = builds.iter().map(open).collect::<Result<_, GpuError>>()?;
        Ok(Self { cards })
    }

    /// Times `operation` by each build, these in turn.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the card does no more work.
    pub fn time(&self, operation: Operation) -> Result<Timed, GpuError> {
        let drawn = operation.drawn();
        let mut runs = Vec::new();
        for (build, gpu) in &self.cards {
            let mut results = Vec::new();
            let run = (drawn.placed(gpu)).and_then(|placed| {
                let mut run = Run::new(gpu, placed, &mut results)?;
                if build.tells_ways() {
                    run.time_each_way()?;
                }
                Ok(run)
            });
            runs.push((*build, gpu, run, results));
        }
        for round in 0..ROUNDS {
            let mut turn: Vec<_> = runs.iter_mut().collect();
            if round % 2 == 1 {
                turn.reverse();
            }
            for (_, _, run, _) in turn {
                if let Ok(running) = run
                    && let Err(error) = running.time()
                {
                    *run = Err(error);
                }
            }
        }
        let given: Vec<(Build, Vec<f32>)> = (runs.iter_mut())
            .map(|(build, _, _, results)| (*build, mem::take(results)))
            .collect();
        let of = |wanted: Build| given.iter().find(|(build, _)| *build == wanted);
        let mut builds = Vec::new();
        for (build, gpu, run, _) in runs {
            let ran = match run {
                Ok(run) => Ran::Took(Box::new(Took {
                    differs: (of(build).zip(of(build.like())))
                        .map(|((_, own), (_, like))| difference(like, own)),
                    ..run.took
                })),
                Err(error) => {
                    gpu.drop_trial();
                    gpu.synchronize()?;
                    Ran::Failed(error.to_string())
                }
            };
            builds.push(BuildTimes { build, ran });
        }
        Ok(Timed { operation, builds })
    }
}

/// The largest difference of one of `results` from the same of `first`, as a part of the largest there.
fn difference(first: &[f32], results: &[f32]) -> f64 {
    if first.len() != results.len() {
        return f64::INFINITY;
    }
    let largest = first
        .iter()
        .fold(0.0_f64, |most, x| most.max(f64::from(x.abs())));
    let apart = (first.iter().zip(results))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs());
    let most = apart.fold(0.0_f64, |most, x| {
        if x.is_nan() {
            f64::INFINITY
        } else {
            most.max(x)
        }
    });
    if most == 0.0 { 0.0 } else { most / largest }
}

/// An operation on a card, and what it took so far.
struct Run<'g> {
    gpu: &'g Gpu,
    holds: Holds<'g>,
    placed: Placed<'g>,
    took: Took,
}

impl<'g> Run<'g> {
    /// `placed` on `gpu`, its ways timed, with what it gives in `results`.
    fn new(gpu: &'g Gpu, placed: Placed<'g>, results: &mut Vec<f32>) -> Result<Self, GpuError> {
        let (ways, tiles) = (gpu.compared_choices().len(), gpu.compared_tiles().len());
        placed.expect_tiles(gpu);
        while gpu.time_tiles()? {}
        let mut run = Self {
            gpu,
            holds: Holds::new(gpu)?,
            placed,
            took: Took::default(),
        };
        // The first run loads the kernels, and the second tells about how long one takes.
        run.in_a_row(1)?;
        let once = run.in_a_row(1)?;
        let fit = TOGETHER.as_secs_f64() / once.as_secs_f64().max(1e-7);
        run.took.in_a_row = (1..MOST_IN_A_ROW)
            .find(|&n| f64::from(n) >= fit)
            .unwrap_or(MOST_IN_A_ROW);
        run.time_ways()?;
        run.took.ways = gpu.compared_choices().split_off(ways);
        run.took.tiles = gpu.compared_tiles().split_off(tiles);
        run.took.kernels = run.kernels()?;
        (run.placed.run)(Some(results))?;
        Ok(run)
    }

    /// Times it once more.
    fn time(&mut self) -> Result<(), GpuError> {
        let count = self.took.in_a_row;
        let took = self.in_a_row(count)? / count;
        self.took.milliseconds.push(took.into());
        Ok(())
    }

    /// What `count` runs in a row take, all queued before the first starts.
    fn in_a_row(&mut self, count: u32) -> Result<Duration, GpuError> {
        let Self {
            gpu, holds, placed, ..
        } = self;
        // SAFETY: the runs use the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        holds.hold(QUEUED_IN * count)?;
        let ((), work) = gpu.time(Lane::Work, || {
            (0..count).try_for_each(|_| (placed.run)(None))
        })?;
        gpu.synchronize()?;
        Ok(work.took()?.expect("work that is done"))
    }

    /// Times each way of its launches that is not timed yet.
    fn time_ways(&mut self) -> Result<(), GpuError> {
        let count = self.took.in_a_row;
        for _ in 0..MOST_PASSES {
            self.gpu.begin_pass();
            let ran = self.in_a_row(count);
            let left = self.gpu.end_pass(ran.is_ok())?;
            ran?;
            if left == 0 {
                break;
            }
        }
        self.gpu.end_trial();
        Ok(())
    }

    /// Times it with the launches of each choice timed first with it in each of their ways, these in turn.
    fn time_each_way(&mut self) -> Result<(), GpuError> {
        let (gpu, count, known) = (self.gpu, self.took.in_a_row, self.gpu.known_choices());
        let mut each = Vec::new();
        for timed in &self.took.ways {
            let of = timed.compared.of;
            let all = known.get(&of.choice).into_iter().flatten();
            for ranked in all.filter(|ranked| ranked.tokens == of.tokens) {
                each.extend(timed.compared.ways.iter().map(|times| {
                    let in_way = InWay {
                        of,
                        way: times.way,
                        taken: times.way == timed.takes,
                        milliseconds: Vec::new(),
                    };
                    (ranked, in_way)
                }));
            }
        }
        for turn in 0..TURNS_OF_WAYS {
            let mut all: Vec<_> = each.iter_mut().collect();
            if turn % 2 == 1 {
                all.reverse();
            }
            for (ranked, in_way) in all {
                let choice = in_way.of.choice;
                gpu.know_choices([(choice, vec![led_by(ranked, in_way.way)])]);
                let took = self.in_a_row(count);
                gpu.know_choices([(choice, vec![(*ranked).clone()])]);
                in_way.milliseconds.push((took? / count).into());
            }
        }
        self.took.each_way = each.into_iter().map(|(_, in_way)| in_way).collect();
        Ok(())
    }

    /// What each of its kernels takes.
    fn kernels(&mut self) -> Result<Vec<Worked>, GpuError> {
        self.gpu.time_work(true);
        let ran = (self.placed.run)(None);
        let worked = self.gpu.take_worked();
        self.gpu.time_work(false);
        ran?;
        Ok(worked?.work)
    }
}

/// `ranked` as if `way` were the soonest.
fn led_by(ranked: &Ranked, way: Way) -> Ranked {
    let others = ranked.ways.iter().copied().filter(|&other| other != way);
    Ranked {
        ways: iter::once(way).chain(others).collect(),
        ..ranked.clone()
    }
}
