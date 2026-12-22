use super::{Pace, Took, typical};
use crate::model_files::{Location, Order};
use crate::progress::ReadSpeed;
use crate::timings::count;
use crate::weights::plan::cursor::{Chunk, Cursor, Piece, Sizes};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::TestRunner;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const ALIGN: usize = 4096;
const MIB: usize = 1 << 20;

/// The layers of a model of some 80 GiB.
const LAYERS: usize = 400;

/// A machine that loads a model, its times in seconds.
#[derive(Clone, Debug)]
struct Machine {
    /// What a read takes to start, and a byte of it with one reader and with any number.
    start: f64,
    alone: f64,
    together: f64,
    /// From how many readers on they get into each other's way, and by how much more each does.
    crowd: usize,
    crowding: f64,
    /// What bringing a read to its places takes to start, and a byte of it for each place.
    bring: f64,
    places: Vec<f64>,
    /// How much times stray.
    strays: f64,
}

fn machine() -> impl Strategy<Value = Machine> {
    let tens =
        |low: f64, high: f64| (low.log10()..high.log10()).prop_map(|power| 10_f64.powf(power));
    (
        (tens(2e-5, 1e-2), tens(0.1, 3.0), 1.0_f64..8.0),
        (1_usize..24, 0.0_f64..0.1),
        (tens(1e-5, 1e-3), vec(tens(0.03, 1.0), 1..4)),
        0.0_f64..0.2,
    )
        .prop_map(
            |((start, alone, streams), (crowd, crowding), (bring, places), strays)| Machine {
                start,
                alone: alone * 1e-9,
                together: alone * 1e-9 / streams,
                crowd,
                crowding,
                bring,
                places: places.into_iter().map(|place| place * 1e-9).collect(),
                strays,
            },
        )
}

/// Matrices of a model of some `layers`: large ones that follow each other, some left out.
fn model(layers: usize, seed: u64) -> Vec<Piece> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut at = 0;
    let mut pieces = Vec::new();
    for _ in 0..layers {
        for _ in 0..8 {
            let len = [64 << 10, 4 * MIB, 40 * MIB][rng.random_range(0..3)];
            if rng.random_range(0..5) > 0 {
                let from = Location { file: 0, at };
                let order = Order::Blocks;
                pieces.push(Piece { from, len, order });
            }
            at += len as u64;
        }
    }
    pieces
}

/// Who says how the files are read.
trait Says {
    fn chunk(&self) -> usize;
    fn readers(&self) -> usize;
    fn next(&self) -> Sizes;
    fn learn(&mut self, took: Took, now: f64);
}

impl Says for Pace {
    fn chunk(&self) -> usize {
        Pace::chunk(self)
    }

    fn readers(&self) -> usize {
        Pace::readers(self)
    }

    fn next(&self) -> Sizes {
        Pace::next(self)
    }

    fn learn(&mut self, took: Took, now: f64) {
        Pace::learn(self, took, now);
    }
}

/// So many readers with reads of these sizes throughout.
#[derive(Clone, Copy, Debug)]
struct Fixed(usize, Sizes);

impl Says for Fixed {
    fn chunk(&self) -> usize {
        self.1.chunk
    }

    fn readers(&self) -> usize {
        self.0
    }

    fn next(&self) -> Sizes {
        self.1
    }

    fn learn(&mut self, _: Took, _: f64) {}
}

/// The seconds it takes to load `pieces` as `says`, with `most` bytes of buffers, half of it on each
/// of `machines`.
fn load(
    machines: &[Machine; 2],
    pieces: &[Piece],
    says: &mut impl Says,
    most: usize,
    seed: u64,
) -> f64 {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cursor = Cursor::new(pieces.to_vec(), ALIGN);
    let half = cursor.left() / 2;
    let mut free = [0.0_f64; 4];
    let mut lanes: Vec<Lane> = Vec::new();
    let mut now = 0.0_f64;
    loop {
        let machine = &machines[usize::from(cursor.left() < half)];
        let reads = |lane: &&Lane| !matches!(lane.does, Does::Brings(_));
        while lanes.iter().filter(reads).count() < says.readers()
            && (lanes.is_empty() || (lanes.len() + 1) * says.chunk() <= most)
        {
            let Some(chunk) = cursor.next(says.next()) else {
                break;
            };
            cursor.take(&chunk);
            let stray = 1.0 + rng.random_range(0.0..=1.0) * machine.strays;
            let left = count(chunk.len) * stray;
            let does = Does::Starts(now + machine.start * stray);
            lanes.push(Lane {
                began: now,
                chunk,
                left,
                does,
            });
        }
        let reading = lanes
            .iter()
            .filter(|lane| matches!(lane.does, Does::Reads))
            .count();
        let crowd = (count(reading) - count(machine.crowd)).max(0.0) * machine.crowding;
        let byte = machine
            .alone
            .max(machine.together * count(reading) * (1.0 + crowd));
        let ends = |lane: &Lane| match lane.does {
            Does::Starts(at) | Does::Brings(at) => at,
            Does::Reads => now + lane.left * byte,
        };
        let next = (0..lanes.len()).min_by(|&a, &b| ends(&lanes[a]).total_cmp(&ends(&lanes[b])));
        let Some(next) = next else { return now };
        let at = ends(&lanes[next]).max(now);
        for lane in &mut lanes {
            if matches!(lane.does, Does::Reads) {
                lane.left -= (at - now) / byte;
            }
        }
        now = at;
        let lane = &mut lanes[next];
        match lane.does {
            Does::Starts(_) => lane.does = Does::Reads,
            Does::Reads => {
                let mut done = now;
                for part in &lane.chunk.parts {
                    let place = part.piece % machine.places.len();
                    free[place] = free[place].max(now) + machine.places[place] * count(part.len);
                    done = done.max(free[place]);
                }
                lane.does = Does::Brings(done + machine.bring);
                let brought = lane.chunk.parts.iter().map(|part| part.len).sum();
                let took = Took {
                    len: lane.chunk.len,
                    brought,
                    read: now - lane.began,
                };
                says.learn(took, now);
            }
            Does::Brings(_) => {
                lanes.swap_remove(next);
            }
        }
    }
}

/// What a reader does with the read it makes.
struct Lane {
    began: f64,
    chunk: Chunk,
    left: f64,
    does: Does,
}

enum Does {
    Starts(f64),
    Reads,
    Brings(f64),
}

fn bytes(pieces: &[Piece]) -> usize {
    pieces.iter().map(|piece| piece.len).sum()
}

/// How many times as long as with the best fixed pace, picked afterwards, loads of `machines` take,
/// the half of each on one machine and the half on the next, from the least to the most.
fn beside_the_best(loads: &[[Machine; 2]]) -> Vec<f64> {
    let mut ratios: Vec<f64> = (loads.iter().zip(0..))
        .map(|(machines, seed)| {
            let pieces = model(LAYERS, seed);
            let most = bytes(&pieces) / 32;
            let chunks = [8 * MIB, 64 * MIB];
            let fixed = (chunks.iter()).flat_map(|&chunk| [1, 2, 4, 8, 16].map(|n| (chunk, n)));
            let fixed = fixed.map(|(chunk, readers)| {
                let sizes = Sizes { chunk, gap: MIB };
                load(machines, &pieces, &mut Fixed(readers, sizes), most, seed)
            });
            let best = fixed.min_by(f64::total_cmp).unwrap();
            let mut pace = Pace::new(Sizes::FIRST, 1, most, ALIGN);
            load(machines, &pieces, &mut pace, most, seed) / best
        })
        .collect();
    ratios.sort_by(f64::total_cmp);
    ratios
}

/// `count` machines, the same in each run.
fn machines(count: usize) -> Vec<Machine> {
    let mut runner = TestRunner::deterministic();
    let machine = machine();
    (0..count)
        .map(|_| machine.new_tree(&mut runner).unwrap().current())
        .collect()
}

/// On machines of all kinds a load takes about as long as with the sizes and the number of readers
/// that turn out the best for it, though it starts with one reader and knows nothing.
#[test]
fn loads_come_near_the_best_fixed_pace() {
    let loads: Vec<_> = machines(24)
        .into_iter()
        .map(|machine| [machine.clone(), machine])
        .collect();
    let ratios = beside_the_best(&loads);
    assert!(ratios[12] < 1.05, "{ratios:?}");
    assert!(ratios[23] < 1.4, "{ratios:?}");
}

/// The same where the disk becomes another on the way, as where a part of the files is cached.
#[test]
fn a_load_follows_a_disk_that_changes() {
    let loads: Vec<_> = machines(24)
        .chunks(2)
        .map(|two| [two[0].clone(), two[1].clone()])
        .collect();
    let ratios = beside_the_best(&loads);
    assert!(ratios[6] < 1.1, "{ratios:?}");
    assert!(ratios[11] < 1.5, "{ratios:?}");
}

/// Each number of readers a load tried tells how fast it read: the bytes a second of the reads
/// that ended while that many read side by side.
#[test]
fn each_number_of_readers_tried_tells_how_fast_it_read() {
    let mut pace = Pace::new(Sizes::FIRST, 1, 1 << 30, ALIGN);
    assert_eq!(pace.speeds(), []);
    // A disk that reads a byte in a nanosecond, each reader beside the others.
    let mut now = 0.0;
    for _ in 0..400 {
        let len = pace.next().chunk;
        now += 1e-9 * count(len) / count(pace.readers());
        pace.learn(
            Took {
                len,
                brought: len,
                read: 1e-9 * count(len),
            },
            now,
        );
    }
    let speeds = pace.speeds();
    assert!(speeds.len() > 1, "{speeds:?}");
    for ReadSpeed { readers, speed } in speeds {
        let wanted = count(readers) * 1e9;
        assert!(
            (speed.bytes_per_second.0 / wanted - 1.0).abs() < 1e-6,
            "{readers}: {speed:?}"
        );
    }
}

proptest! {
    /// Whatever the reads take, they are whole aligned bytes, and their buffers fit what they may
    /// take unless a single one of the first length does not.
    #[test]
    fn reads_fit_the_buffers(
        most in 0_usize..1 << 30,
        took in vec((0.0_f64..1.0, 0.0_f64..1e-8, 0.0_f64..0.1), 0..400),
    ) {
        let mut pace = Pace::new(Sizes::FIRST, 1, most, ALIGN);
        let mut now = 0.0;
        for (start, byte, after) in took {
            let len = pace.next().chunk;
            prop_assert!(len > 0 && len.is_multiple_of(ALIGN) && len <= pace.chunk());
            prop_assert!(pace.readers() > 0);
            let first = pace.readers() == 1 && pace.chunk() == Sizes::FIRST.chunk;
            prop_assert!(first || pace.readers() * pace.chunk() <= most, "{:?}", pace);
            now += after;
            pace.learn(Took { len, brought: len, read: start + byte * count(len) }, now);
        }
    }

    /// A few reads that took far longer do not change what starting one and a byte of it take.
    #[test]
    fn a_few_slow_reads_change_nothing(
        (start, rise) in (0.0_f64..1.0, 0.001_f64..1.0),
        lens in vec(1_usize..1000, 20..32),
        slow in vec((0_usize..20, 1.0_f64..1e4), 0..3),
    ) {
        prop_assume!(lens.iter().any(|len| len != &lens[0]));
        let mut points: Vec<_> = lens.iter().map(|&len| (len, start + rise * count(len))).collect();
        for (at, more) in slow {
            points[at].1 += more;
        }
        let line = typical(&points).unwrap();
        prop_assert!((line.rise - rise).abs() < 1e-6, "{:?}", line);
        prop_assert!((line.start - start).abs() < 1e-3, "{:?}", line);
    }
}

/// Once a load knows how fast it reads, it goes on knowing it, also as its reads grow longer.
#[test]
fn a_load_keeps_a_speed_as_its_reads_grow() {
    let mut pace = Pace::new(Sizes::FIRST, 1, 1 << 30, ALIGN);
    let (mut now, mut known) = (0.0, false);
    for _ in 0..400 {
        let len = pace.next().chunk;
        // A disk that takes as long to start as to read 10 MB.
        let read = 0.01 + 1e-9 * count(len);
        now += read / count(pace.readers());
        let took = Took {
            len,
            brought: len,
            read,
        };
        pace.learn(took, now);
        let speeds = pace.speeds();
        assert!(!known || !speeds.is_empty());
        known = !speeds.is_empty();
    }
    assert!(known && pace.chunk() > Sizes::FIRST.chunk);
}
