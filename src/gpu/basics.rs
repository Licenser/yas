//! What a card does by itself, in kernels without work of yas's: how fast it reads memory, computes, copies and launches,
//! for `yas profile --thorough` to set beside the times of the kernels that yas runs.

#[cfg(test)]
mod tests;

use super::{Architecture, Function, Gpu, GpuError, Graph, Lane, LaunchConfig, TimedWork};
use crate::kernels::Entry;
#[cfg(feature = "amd")]
use crate::kernels::rdna4;
#[cfg(feature = "cuda")]
use crate::kernels::{ada, blackwell};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::Serialize;
use std::iter::repeat_with;
use std::time::{Duration, Instant};

/// A speed of a card, measured several times.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Speed {
    /// What was measured.
    pub of: &'static str,
    /// How it was done, by the kernel's name or as told.
    pub by: String,
    /// The bytes, launches or blocks that it was measured with, where it depends on them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub with: Option<usize>,
    pub unit: &'static str,
    pub each: Vec<f64>,
}

/// How often each speed is measured.
const TIMES: usize = 5;

/// More clocks than any card has in a second.
const CLOCKS_A_SECOND: f64 = 4e9;

/// Keeps a card busy while the host queues work, so that the card alone tells how long that takes.
pub(crate) struct Holds<'g> {
    gpu: &'g Gpu,
    hold: Function,
}

impl<'g> Holds<'g> {
    /// For `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load the kernel.
    pub(crate) fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let hold = gpu.function(Kernels::of(gpu.architecture())?.hold)?;
        Ok(Self { gpu, hold })
    }

    /// Holds what is queued next for `time`, or somewhat longer.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot start the kernel.
    pub(crate) fn hold(&self, time: Duration) -> Result<(), GpuError> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let clocks = (time.as_secs_f64() * CLOCKS_A_SECOND) as u64;
        let mut launch = self.gpu.launcher(&self.hold);
        launch.arg(&clocks);
        // SAFETY: the kernel reads and writes no memory.
        unsafe { launch.launch(grid(1, 1)) }
    }
}

/// `blocks` blocks of `threads` threads.
const fn grid(blocks: u32, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The threads of the kernels' blocks: their `READERS` and `COMPUTERS`.
const READERS: u32 = 256;
const COMPUTERS: u32 = 1024;

/// How often a thread runs each instruction that a kernel counts: the kernels' `CHAINS` times `TURNS`.
const COMPUTED: u32 = 8 * 4096;

/// The kernels that measure the cards of an architecture.
struct Kernels {
    hold: Entry,
    /// One without work, and where the cards have them, one that starts beside the kernel before it.
    nothing: Entry,
    nothing_ahead: Option<Entry>,
    clusters: Option<Clusters>,
    /// Those that count instructions, each with how many of them it runs in the place of one.
    instructions: Vec<(Entry, u32)>,
    /// Reads by the L1 and past it.
    reads: [Entry; 2],
    chase: Entry,
    /// Copies into shared memory.
    staging: Vec<Entry>,
}

/// The kernels that measure clusters: one without work, one that waits and one that reads.
struct Clusters {
    nothing: Entry,
    waits: Entry,
    reads: Entry,
}

/// The kernels of `$architecture` that every one has, where so many instructions make a product of int8 by 32 columns, and
/// so many each of the others on the tensor cores.
macro_rules! of_each {
    ($architecture:ident, $by_32:literal, $others:literal) => {{
        use crate::kernels::$architecture::basics;
        Kernels {
            hold: basics::HOLD,
            nothing: basics::NOTHING,
            nothing_ahead: None,
            clusters: None,
            instructions: vec![
                (basics::ADDS, 1),
                (basics::MULTIPLIES_AND_ADDS, 1),
                (basics::LOGIC, 1),
                (basics::DOTS, 1),
                (basics::MULTIPLIES_AND_ADDS_FLOATS, 1),
                (basics::SHUFFLES, 1),
                (basics::LOADS_SHARED, 1),
                (basics::LOADS_FRAGMENTS, 1),
                (basics::MULTIPLIES_INT8_BY_32, $by_32),
                (basics::MULTIPLIES_INT8_BY_16, $others),
                (basics::MULTIPLIES_HALVES, $others),
                (basics::MULTIPLIES_HALVES_IN_HALF, $others),
            ],
            reads: [basics::READ_BY_L1, basics::READ_PAST_L1],
            chase: basics::CHASE,
            staging: vec![basics::STAGE_BY_THREADS],
        }
    }};
}

impl Kernels {
    /// Those for cards of `architecture`.
    #[cfg_attr(
        not(feature = "arc"),
        allow(
            clippy::unnecessary_wraps,
            reason = "builds with OpenCL's cards have some without"
        )
    )]
    fn of(architecture: Architecture) -> Result<Self, GpuError> {
        Ok(match architecture {
            #[cfg(feature = "cuda")]
            Architecture::Turing => of_each!(turing, 4, 2),
            #[cfg(feature = "cuda")]
            Architecture::Ampere => of_each!(ampere, 1, 1),
            #[cfg(feature = "cuda")]
            Architecture::Ada => {
                let mut kernels = of_each!(ampere, 1, 1);
                (kernels.instructions).push((ada::basics::MULTIPLIES_FP8, 1));
                kernels
            }
            #[cfg(feature = "cuda")]
            Architecture::Blackwell => {
                use blackwell::basics;
                let mut kernels = of_each!(blackwell, 1, 1);
                (kernels.instructions).extend([
                    (basics::MULTIPLIES_FP8, 1),
                    (basics::MULTIPLIES_MXFP8, 1),
                    (basics::MULTIPLIES_MXFP4, 1),
                ]);
                kernels.staging.push(basics::STAGE_IN_BULK);
                Self {
                    nothing_ahead: Some(basics::NOTHING_AHEAD),
                    clusters: Some(Clusters {
                        nothing: basics::NOTHING_IN_CLUSTER,
                        waits: basics::CLUSTER_WAITS,
                        reads: basics::CLUSTER_READS,
                    }),
                    ..kernels
                }
            }
            // `WMMA` takes 16 columns an instruction.
            #[cfg(feature = "amd")]
            Architecture::Rdna3 => of_each!(rdna3, 2, 1),
            #[cfg(feature = "amd")]
            Architecture::Rdna4 => {
                let mut kernels = of_each!(rdna3, 2, 1);
                (kernels.instructions).push((rdna4::basics::MULTIPLIES_FP8, 1));
                kernels
            }
            // TODO: measure the basic speeds of OpenCL's cards too, once `yas profile --thorough` runs on them.
            #[cfg(feature = "arc")]
            Architecture::OpenCl | Architecture::Xe2 => {
                return Err(GpuError::NotOnOpenCl("measuring a card's basic speeds"));
            }
        })
    }
}

/// Launches in a row, and rounds in a cluster.
const LAUNCHES: u32 = 256;
const ROUNDS: i32 = 2048;

/// What measures the speeds of a card.
pub struct Basics<'g> {
    gpu: &'g Gpu,
    holds: Holds<'g>,
    kernels: Kernels,
}

impl<'g> Basics<'g> {
    /// Of `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load the kernels, and [`GpuError::NotOnOpenCl`] on one of OpenCL's.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        Ok(Self {
            gpu,
            holds: Holds::new(gpu)?,
            kernels: Kernels::of(gpu.architecture())?,
        })
    }

    /// Measures every speed with buffers of up to `most` bytes, and gives each to `tell`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn measure(&self, most: usize, mut tell: impl FnMut(Speed)) -> Result<(), GpuError> {
        self.launches(&mut tell)?;
        self.instructions(&mut tell)?;
        self.memory(most, &mut tell)?;
        self.waits(most, &mut tell)?;
        self.staging(most, &mut tell)?;
        if let Some(clusters) = &self.kernels.clusters {
            self.clusters(clusters, &mut tell)?;
        }
        self.copies(most, &mut tell)
    }

    /// The seconds that the card takes for what `queue` queues, which it starts once all is queued.
    fn seconds(
        &self,
        held: Duration,
        queue: impl FnOnce() -> Result<(), GpuError>,
    ) -> Result<f64, GpuError> {
        self.holds.hold(held)?;
        let ((), work) = self.gpu.time(Lane::Work, queue)?;
        self.took(&work)
    }

    /// The seconds of `work`, once it is done.
    fn took(&self, work: &TimedWork) -> Result<f64, GpuError> {
        self.gpu.synchronize()?;
        self.gpu.wait_for_copies()?;
        self.gpu.synchronize()?;
        Ok(work.took()?.expect("work that is done").as_secs_f64())
    }

    /// What launches without work take: of the host's time, of the card's, and until the host knows of its end.
    fn launches(&self, tell: &mut impl FnMut(Speed)) -> Result<(), GpuError> {
        type Launched<'a> = Box<dyn Fn() -> Result<(), GpuError> + 'a>;
        let gpu = self.gpu;
        let load = |entry: Option<Entry>| entry.map(|entry| gpu.function(entry)).transpose();
        let plain = gpu.function(self.kernels.nothing)?;
        let ahead = load(self.kernels.nothing_ahead)?;
        let clustered = load(self.kernels.clusters.as_ref().map(|of| of.nothing))?;
        let blocks = gpu.cluster(gpu.multiprocessors());
        // SAFETY: none of the kernels reads or writes memory.
        let one = || unsafe { gpu.launcher(&plain).launch(grid(1, READERS)) };
        let mut kinds: Vec<(&str, Launched)> = vec![("a kernel", Box::new(one))];
        if let Some(ahead) = &ahead {
            // SAFETY: as above.
            let launch = move || unsafe { gpu.dependent_launcher(ahead).launch(grid(1, READERS)) };
            let by = "a kernel that starts beside the one before";
            kinds.push((by, Box::new(launch)));
        }
        if let Some(clustered) = &clustered {
            let launch = move || {
                let mut launch = gpu.clustered_behind(clustered, blocks);
                // SAFETY: as above.
                unsafe { launch.launch(grid(blocks, READERS)) }
            };
            kinds.push(("a kernel in clusters", Box::new(launch)));
        }
        // SAFETY: the kernels touch no memory.
        let _untracked = unsafe { gpu.untracked() };
        for (by, launch) in kinds {
            let row = || (0..LAUNCHES).try_for_each(|_| launch());
            row()?;
            gpu.synchronize()?;
            let mut host = Vec::new();
            let mut card = Vec::new();
            let mut trip = Vec::new();
            for _ in 0..TIMES {
                let queued = |host: &mut Vec<f64>| {
                    let started = Instant::now();
                    row()?;
                    host.push(started.elapsed().as_secs_f64() * 1e6 / f64::from(LAUNCHES));
                    Ok(())
                };
                let took = self.seconds(Duration::from_millis(5), || queued(&mut host))?;
                card.push(took * 1e6 / f64::from(LAUNCHES));
                let started = Instant::now();
                launch()?;
                gpu.synchronize()?;
                trip.push(started.elapsed().as_secs_f64() * 1e6);
            }
            let told = [
                ("the host's time for a launch", host),
                ("the card's time for a launch without work", card),
                ("a launch until the host knows of its end", trip),
            ];
            for (of, each) in told {
                tell(speed(of, by, None, "microseconds", each));
            }
        }
        let mut graph = Graph::default();
        if gpu.captures() {
            let captured = gpu.capture(&mut graph, || (0..LAUNCHES).try_for_each(|_| one()));
            captured?;
            gpu.launch(&mut graph)?;
            let each = repeat_with(|| {
                let took = self.seconds(Duration::from_millis(5), || {
                    gpu.launch(&mut graph).map(drop)
                })?;
                Ok(took * 1e6 / f64::from(LAUNCHES))
            });
            let each = each.take(TIMES).collect::<Result<_, GpuError>>()?;
            let of = "the card's time for a launch without work";
            tell(speed(of, "a kernel in a graph", None, "microseconds", each));
        }
        Ok(())
    }

    /// The warps' instructions that a multiprocessor runs in a clock, of each kind, and the clock meanwhile.
    fn instructions(&self, tell: &mut impl FnMut(Speed)) -> Result<(), GpuError> {
        let blocks = self.gpu.multiprocessors();
        for &(entry, instructions) in &self.kernels.instructions {
            let kernel = self.gpu.function(entry)?;
            // Codes and floats of a common size, so that no sum overflows.
            let (a, b, zero) = (0x3000_3000_u32, 0x2c00_2c00_u32, 0_u32);
            let mut clocks = self.gpu.zeroed::<u64>(blocks as usize)?;
            let mut kept = self.gpu.zeroed::<u32>((blocks * COMPUTERS) as usize)?;
            let [mut rates, mut hertz] = [(); 2].map(|()| Vec::new());
            for _ in 0..=TIMES {
                let took = self.seconds(Duration::from_micros(100), || {
                    let mut launch = self.gpu.launcher(&kernel);
                    launch.arg(&a).arg(&b).arg(&zero);
                    launch.arg(&mut clocks).arg(&mut kept);
                    // SAFETY: each block writes its number of clocks and each thread a value, for which there is room.
                    unsafe { launch.launch(grid(blocks, COMPUTERS)) }
                })?;
                let clocks = mean(&self.gpu.download(&clocks)?);
                rates.push(f64::from(COMPUTED * instructions * (COMPUTERS / 32)) / clocks);
                hertz.push(clocks / took / 1e6);
            }
            let by = entry.name.to_string_lossy();
            let mut told = |of, unit, each: Vec<f64>| {
                // The first run loads the kernel.
                tell(speed(of, &by, None, unit, each[1..].to_vec()));
            };
            told(
                "instructions of a warp",
                "a clock and multiprocessor",
                rates,
            );
            told("the clock while a kernel runs", "megahertz", hertz);
        }
        Ok(())
    }

    /// The bytes a second that all multiprocessors read, each from memory of its own, by how much they read in all.
    fn memory(&self, most: usize, tell: &mut impl FnMut(Speed)) -> Result<(), GpuError> {
        /// Bytes that are read in each measurement, in rounds where the memory has fewer.
        const READ: usize = 4 << 30;
        let blocks = self.gpu.multiprocessors() as usize;
        let of_each = [16, 32, 48, 64, 96, 128, 192, 256].map(|kib| (kib << 10) * blocks);
        let of_all = (20..=30).map(|power| 1_usize << power);
        let [by_l1, past_l1] = self.kernels.reads;
        for (entry, sizes) in [(by_l1, of_each.to_vec()), (past_l1, of_all.collect())] {
            let kernel = self.gpu.function(entry)?;
            for bytes in sizes.into_iter().filter(|&bytes| bytes <= most) {
                // Whole turns of a block's threads, each of 16 bytes.
                let turn = READERS as usize * 16;
                let each = (bytes / blocks).next_multiple_of(turn);
                let from = self.gpu.zeroed::<u8>(each * blocks)?;
                let mut found = self.gpu.zeroed::<u32>(1)?;
                let rounds = (READ / (each * blocks)).clamp(1, 1 << 16);
                let (runs, turns) = (int(each / 16), int(rounds));
                let rate = || {
                    let took = self.seconds(Duration::from_micros(100), || {
                        let mut launch = self.gpu.launcher(&kernel);
                        launch.arg(&from).arg(&runs).arg(&turns).arg(&mut found);
                        // SAFETY: each block reads its part of the memory.
                        unsafe { launch.launch(grid(int(blocks).cast_unsigned(), READERS)) }
                    })?;
                    Ok(gigabytes(each * blocks * rounds) / took)
                };
                let rates = repeat_with(rate).take(TIMES);
                let rates = rates.collect::<Result<_, GpuError>>()?;
                let by = entry.name.to_string_lossy();
                tell(speed(
                    "reads of all multiprocessors",
                    &by,
                    Some(each * blocks),
                    "GB/s",
                    rates,
                ));
            }
        }
        Ok(())
    }

    /// The clocks from a load past the L1 to the next that needs its value, by how much memory they go over.
    fn waits(&self, most: usize, tell: &mut impl FnMut(Speed)) -> Result<(), GpuError> {
        /// Bytes from one place that a load may take to the next, a line of the L2.
        const APART: usize = 128;
        let kernel = self.gpu.function(self.kernels.chase)?;
        for power in (16..=28).step_by(2) {
            let places = (1_usize << power) / APART;
            if places * APART > most {
                break;
            }
            let from = self.gpu.upload(&ring(places, APART / 16))?;
            let mut told = self.gpu.zeroed::<u64>(2)?;
            let steps = 8192;
            // The first launch goes round all places before, and each goes on from where the last one ended.
            let mut before = int(places);
            let clocks = || {
                let mut launch = self.gpu.launcher(&kernel);
                launch.arg(&from).arg(&before).arg(&steps).arg(&mut told);
                // SAFETY: each load goes to a place in the memory, and the clocks have room.
                unsafe { launch.launch(grid(1, 1)) }?;
                before = 0;
                Ok(mean(&self.gpu.download(&told)?[..1]) / f64::from(steps))
            };
            let each = repeat_with(clocks).take(TIMES);
            let each = each.collect::<Result<_, GpuError>>()?;
            let (of, by) = ("a load that waits for the one before", "chase");
            tell(speed(of, by, Some(places * APART), "clocks", each));
        }
        Ok(())
    }

    /// The bytes a second that all multiprocessors copy into shared memory, a tile ahead, by the bytes of a tile.
    fn staging(&self, most: usize, tell: &mut impl FnMut(Speed)) -> Result<(), GpuError> {
        let blocks = self.gpu.multiprocessors() as usize;
        let from = self.gpu.zeroed::<u8>(most.min(1 << 30))?;
        for &entry in &self.kernels.staging {
            let kernel = self.gpu.function(entry)?;
            for bytes in [1, 2, 4, 8, 16].map(|kib| kib << 10) {
                let tiles = from.len() / blocks / bytes;
                let (tile, count) = (int(bytes), int(tiles));
                let rate = || {
                    let took = self.seconds(Duration::from_micros(100), || {
                        let mut launch = self.gpu.launcher(&kernel);
                        launch.arg(&from).arg(&tile).arg(&count);
                        // SAFETY: each block reads its tiles of the memory.
                        unsafe { launch.launch(grid(int(blocks).cast_unsigned(), READERS)) }
                    })?;
                    Ok(gigabytes(blocks * tiles * bytes) / took)
                };
                let rates = repeat_with(rate).take(TIMES);
                let rates = rates.collect::<Result<_, GpuError>>()?;
                let by = entry.name.to_string_lossy();
                let of = "copies of all multiprocessors into shared memory";
                tell(speed(of, &by, Some(bytes), "GB/s", rates));
            }
        }
        Ok(())
    }

    /// The clocks in which a cluster's blocks wait for each other, and the loads a clock from each other's memory.
    fn clusters(&self, of: &Clusters, tell: &mut impl FnMut(Speed)) -> Result<(), GpuError> {
        let [waits, reads] = [of.waits, of.reads].map(|entry| self.gpu.function(entry));
        let kernels = [(waits?, "cluster_waits"), (reads?, "cluster_reads")];
        for blocks in [2, 4, 8] {
            if self.gpu.cluster(blocks) != blocks {
                continue;
            }
            let clusters = (self.gpu.multiprocessors() / blocks).max(1);
            let config = LaunchConfig {
                grid_dim: (blocks, clusters, 1),
                ..grid(blocks, READERS)
            };
            for (kernel, by) in &kernels {
                let mut clocks = self.gpu.zeroed::<u64>((blocks * clusters) as usize)?;
                let round = || {
                    let mut launch = self.gpu.clustered_behind(kernel, blocks);
                    launch.arg(&ROUNDS).arg(&mut clocks);
                    // SAFETY: each block writes its number of clocks, for which there is room.
                    unsafe { launch.launch(config) }?;
                    Ok(mean(&self.gpu.download(&clocks)?) / f64::from(ROUNDS))
                };
                let each = repeat_with(round).take(TIMES);
                let each = each.collect::<Result<_, GpuError>>()?;
                let of = "a round of a cluster's blocks";
                tell(speed(of, by, Some(blocks as usize), "clocks", each));
            }
        }
        Ok(())
    }

    /// The bytes a second that go between locked host memory and the card, by the bytes of a copy.
    fn copies(&self, most: usize, tell: &mut impl FnMut(Speed)) -> Result<(), GpuError> {
        let gpu = self.gpu;
        let most = most.min(256 << 20);
        let mut host = gpu.pinned(most)?;
        let host = host.bytes()?;
        let card = gpu.zeroed::<u8>(most)?;
        gpu.synchronize()?;
        for bytes in [4 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20] {
            if bytes > most {
                break;
            }
            let (at, _held) = card.device_ptr(&gpu.copies);
            let [mut up, mut down] = [(); 2].map(|()| Vec::new());
            for _ in 0..TIMES {
                let part = &mut host[..bytes];
                // SAFETY: both hold the bytes, and each copy ends before the next begins.
                let ((), work) =
                    gpu.time(Lane::Copies, || unsafe { gpu.copies.upload_raw(at, part) })?;
                up.push(gigabytes(bytes) / self.took(&work)?);
                // SAFETY: as above.
                let ((), work) = gpu.time(Lane::Copies, || unsafe {
                    gpu.copies.download_raw(part, at)
                })?;
                down.push(gigabytes(bytes) / self.took(&work)?);
            }
            for (by, each) in [("to the card", up), ("from the card", down)] {
                tell(speed("a copy", by, Some(bytes), "GB/s", each));
            }
        }
        Ok(())
    }
}

fn speed(
    of: &'static str,
    by: &str,
    with: Option<usize>,
    unit: &'static str,
    each: Vec<f64>,
) -> Speed {
    Speed {
        of,
        by: by.to_owned(),
        with,
        unit,
        each,
    }
}

/// Places of `apart` times 16 bytes, each of which names in its first word the 16 bytes that the next one starts at, once
/// round all of them in an order drawn at random.
fn ring(places: usize, apart: usize) -> Vec<u32> {
    let mut order: Vec<usize> = (1..places).collect();
    order.shuffle(&mut StdRng::seed_from_u64(0));
    let mut next = vec![0; places * apart * 4];
    let mut at = 0;
    for to in order.into_iter().chain([0]) {
        next[at * apart * 4] = int(to * apart).cast_unsigned();
        at = to;
    }
    next
}

/// As a kernel takes it.
fn int(n: usize) -> i32 {
    i32::try_from(n).expect("sizes fit in i32")
}

#[allow(clippy::cast_precision_loss)]
fn gigabytes(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

#[allow(clippy::cast_precision_loss)]
fn mean(clocks: &[u64]) -> f64 {
    clocks.iter().sum::<u64>() as f64 / clocks.len() as f64
}
