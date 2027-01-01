//! How fast GPUs are clocked, what they draw and what holds their clocks down, asked of them while they work.

#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
use super::cuda::nvml;
#[cfg(feature = "amd")]
use super::hip::sysfs;
use super::{Gpu, Ordinal};
use crate::threads;
use serde::Serialize;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// The shortest pause between two rounds of questions, which bounds how late a renewed value is seen.
const PAUSE: Duration = Duration::from_millis(5);

/// How many times as long as its questions a pause is at least, as some drivers take milliseconds to answer.
const PAUSES: u32 = 9;

/// How often drivers renew what they tell at the latest: NVIDIA's 620 did every 100 ms, however often it was asked.
const RENEWED: Duration = Duration::from_millis(100);

/// The rate of a clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Megahertz(pub u32);

/// A power.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Watts(pub f64);

/// A temperature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Celsius(pub u32);

/// A part of a whole, which is 1.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Share(pub f64);

/// What holds a GPU's clocks down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// The power limit in force, the card's own or one that someone set.
    PowerLimit,
    /// The GPU or its memory is as warm as it may be.
    Heat,
    /// So much heat that the hardware halves the clocks or more.
    HeatSlowdown,
    /// The power supply asks for less, so that the hardware halves the clocks or more.
    PowerBrake,
    /// The hardware halves the clocks or more, for heat, the power supply or a power far too high.
    Slowdown,
    BoardLimit,
    /// The voltage that the chip may have for long.
    Reliability,
    /// Clocks that someone set.
    ClocksSet,
    /// Another GPU of a group that boosts together.
    SyncBoost,
    Display,
    /// Nothing runs on the GPU.
    Idle,
}

impl Reason {
    pub(super) const ALL: [Self; 11] = [
        Self::PowerLimit,
        Self::Heat,
        Self::HeatSlowdown,
        Self::PowerBrake,
        Self::Slowdown,
        Self::BoardLimit,
        Self::Reliability,
        Self::ClocksSet,
        Self::SyncBoost,
        Self::Display,
        Self::Idle,
    ];
}

/// Whether each of [`Reason::ALL`] holds the clocks down, none where the GPU does not tell.
pub(super) type Held = [Option<bool>; Reason::ALL.len()];

/// The bounds of a GPU's clocks and power, none where it does not tell them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Limits {
    #[serde(rename = "most_sm_mhz")]
    pub(super) sm: Option<Megahertz>,
    #[serde(rename = "most_memory_mhz")]
    pub(super) memory: Option<Megahertz>,
    /// The limit in force.
    #[serde(rename = "power_limit_watts")]
    pub(super) power: Option<Watts>,
    /// The limit that the card starts with.
    #[serde(rename = "default_power_limit_watts")]
    pub(super) default_power: Option<Watts>,
}

/// How a GPU is connected, none where it does not tell, and what else runs on it.
#[cfg(feature = "warps")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Connected {
    /// The generation and the lanes of the fastest PCI Express link that it can have in this machine.
    pub(super) most_pcie_generation: Option<u32>,
    pub(super) most_pcie_lanes: Option<u32>,
    /// The programs that compute or draw on it, this one among them.
    pub(super) programs: Option<usize>,
}

/// What a GPU tells beside its power, none where it does not.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Values {
    /// The clock of the multiprocessors.
    pub(super) sm: Option<Megahertz>,
    pub(super) memory: Option<Megahertz>,
    pub(super) temperature: Option<Celsius>,
    pub(super) held: Held,
}

/// What a GPU told once it had renewed its values.
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// When it was asked before, and had yet to renew them.
    after: Instant,
    /// When all of them were there.
    at: Instant,
    power: Option<Watts>,
    values: Values,
}

/// The share of the samples in which each reason held the clocks down, none for one that the GPU does not tell of.
pub type HeldBy = BTreeMap<Reason, Option<Share>>;

/// What a GPU told of a span of time.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct During {
    /// How many times it renewed its values for time within the span: what they are the values of.
    samples: usize,
    /// The mean clock of the multiprocessors.
    #[serde(rename = "sm_mhz")]
    sm: Option<Megahertz>,
    #[serde(rename = "least_sm_mhz")]
    least_sm: Option<Megahertz>,
    /// The mean clock of the memory.
    #[serde(rename = "memory_mhz")]
    memory: Option<Megahertz>,
    /// The mean power.
    #[serde(rename = "watts")]
    power: Option<Watts>,
    /// The highest temperature.
    #[serde(rename = "celsius")]
    temperature: Option<Celsius>,
    /// The reasons that held the clocks down in some of the samples.
    held_by: Option<HeldBy>,
}

impl During {
    /// What `readings`, the earliest first, tell of `span`: a reading tells of the time since the one before it.
    fn of(readings: &[Reading], span: Range<Instant>) -> Self {
        let from = readings.partition_point(|reading| reading.after < span.start);
        let to = readings.partition_point(|reading| reading.at <= span.end);
        let counted = readings.get(from..to).and_then(|within| within.get(1..));
        let Some(counted) = counted.filter(|counted| !counted.is_empty()) else {
            return Self::default();
        };
        let sm = || counted.iter().filter_map(|reading| reading.values.sm);
        let memory = counted.iter().filter_map(|reading| reading.values.memory);
        let power = counted.iter().filter_map(|reading| reading.power);
        let shares = Reason::ALL.into_iter().filter_map(|reason| {
            let held = (counted.iter()).filter_map(|reading| reading.values.held[reason as usize]);
            let share = mean(held.map(|held| f64::from(u8::from(held)))).map(Share);
            (share != Some(Share(0.0))).then_some((reason, share))
        });
        let told = (counted.iter()).any(|reading| reading.values.held.iter().any(Option::is_some));
        Self {
            samples: counted.len(),
            sm: mean_clock(sm()),
            least_sm: sm().min(),
            memory: mean_clock(memory),
            power: mean(power.map(|Watts(watts)| watts)).map(Watts),
            temperature: (counted.iter())
                .filter_map(|reading| reading.values.temperature)
                .max(),
            held_by: told.then(|| shares.collect()),
        }
    }
}

/// The mean of `values`, none without any.
fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (count, sum) = values.fold((0_u32, 0.0), |(count, sum), value| (count + 1, sum + value));
    (count > 0).then(|| sum / f64::from(count))
}

fn mean_clock(clocks: impl Iterator<Item = Megahertz>) -> Option<Megahertz> {
    let mean = mean(clocks.map(|Megahertz(clock)| f64::from(clock)))?;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(Megahertz(mean.round() as u32))
}

/// Whether a GPU that told `last` of its power and now tells `power` has renewed its values, last read so long `ago`.
fn renewed(last: Option<Watts>, power: Option<Watts>, ago: Duration) -> bool {
    power != last || (power.is_none() && ago >= RENEWED)
}

/// What a GPU's values are asked of.
pub(super) enum Teller {
    #[cfg(feature = "cuda")]
    Nvml(nvml::Device),
    #[cfg(feature = "amd")]
    Sysfs(sysfs::Device),
}

/// `$does` with what `$teller` holds.
macro_rules! ask {
    ($teller:expr, $device:ident => $does:expr) => {
        match *$teller {
            #[cfg(feature = "cuda")]
            Teller::Nvml(ref $device) => $does,
            #[cfg(feature = "amd")]
            Teller::Sysfs(ref $device) => $does,
        }
    };
}

impl Teller {
    fn limits(&self) -> Limits {
        ask!(self, device => device.limits())
    }

    #[cfg(feature = "warps")]
    pub(super) fn connected(&self) -> Connected {
        ask!(self, device => device.connected())
    }

    fn power(&self) -> Option<Watts> {
        ask!(self, device => device.power())
    }

    fn values(&self) -> Values {
        ask!(self, device => device.values())
    }
}

/// A GPU that is asked, and what it told so far.
struct Watched {
    gpu: Ordinal,
    limits: Limits,
    readings: Mutex<Vec<Reading>>,
}

/// Asks GPUs on a thread of its own, beside the engine's, until it is dropped.
pub struct Watch {
    gpus: Vec<Arc<Watched>>,
    /// What ends the thread once it is gone, and the thread, where a GPU tells anything.
    asking: Option<(Sender<()>, JoinHandle<()>)>,
}

impl Watch {
    /// Watches `gpus` from now on.
    ///
    /// # Panics
    ///
    /// When the system cannot start a thread.
    #[must_use]
    pub fn on(gpus: &[Gpu]) -> Self {
        let (mut watched, mut asked) = (Vec::new(), Vec::new());
        for gpu in gpus {
            let teller = gpu.teller();
            let gpu = Arc::new(Watched {
                gpu: gpu.ordinal(),
                limits: teller.as_ref().map_or_default(Teller::limits),
                readings: Mutex::default(),
            });
            asked.extend(teller.map(|teller| (teller, Arc::clone(&gpu))));
            watched.push(gpu);
        }
        let asking = (!asked.is_empty()).then(|| {
            let (end, ended) = channel();
            let asking = move || {
                threads::leave_engine_threads();
                watch(&asked, &ended);
            };
            let thread = thread::Builder::new().name("gpu-clocks".to_owned());
            (end, thread.spawn(asking).expect("the thread starts"))
        });
        Self {
            gpus: watched,
            asking,
        }
    }

    /// The bounds of the GPU `ordinal`, none of which are known where it is not watched.
    #[must_use]
    pub fn limits(&self, ordinal: Ordinal) -> Limits {
        let of = self.gpus.iter().find(|watched| watched.gpu == ordinal);
        of.map_or_default(|watched| watched.limits)
    }

    /// What each GPU told of `span`, which is over.
    #[must_use]
    pub fn during(&self, span: &Range<Instant>) -> Vec<(Ordinal, During)> {
        let of = |watched: &Arc<Watched>| {
            let readings = (watched.readings.lock()).unwrap_or_else(PoisonError::into_inner);
            (watched.gpu, During::of(&readings, span.clone()))
        };
        self.gpus.iter().map(of).collect()
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        if let Some((end, thread)) = self.asking.take() {
            drop(end);
            thread.join().ok();
        }
    }
}

/// Asks each GPU for its power again and again until `ended`, and for all it tells once that is renewed.
fn watch(asked: &[(Teller, Arc<Watched>)], ended: &Receiver<()>) {
    let start = Instant::now();
    let mut last = vec![(start, start, None); asked.len()];
    loop {
        let round = Instant::now();
        for ((teller, watched), (after, read, last)) in asked.iter().zip(&mut last) {
            let now = Instant::now();
            let power = teller.power();
            if renewed(*last, power, now - *read) {
                let values = teller.values();
                let reading = Reading {
                    after: *after,
                    at: Instant::now(),
                    power,
                    values,
                };
                let mut readings =
                    (watched.readings.lock()).unwrap_or_else(PoisonError::into_inner);
                readings.push(reading);
                (*read, *last) = (now, power);
            }
            *after = now;
        }
        let pause = PAUSE.max(round.elapsed() * PAUSES);
        if ended.recv_timeout(pause) != Err(RecvTimeoutError::Timeout) {
            return;
        }
    }
}
