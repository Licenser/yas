use super::{Quickest, Race, Run, class};
use crate::stats::Milliseconds;
use crate::timings::{Timings, count};
use proptest::array::uniform3;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

/// The ways of a made-up machine, each what it takes to start and for each unit of work, in
/// microseconds.
#[derive(Clone, Copy, Debug)]
struct Machine {
    ways: [(f64, f64); 3],
    /// How far times stray, as a share.
    noise: f64,
}

/// The largest work, in units.
const LARGEST: usize = 1024;

impl Machine {
    fn time(self, way: usize, size: usize) -> f64 {
        let (start, unit) = self.ways[way];
        start + unit * count(size)
    }

    /// The time a run of `size` by `way` takes, now and then many times as long as usual.
    fn run(self, way: usize, size: usize, rng: &mut StdRng) -> f64 {
        let stray = 1.0 + self.noise * (rng.random::<f64>() * 2.0 - 1.0);
        let spike = if rng.random_bool(0.01) { 4.0 } else { 1.0 };
        self.time(way, size) * stray * spike
    }

    /// What a few runs it cannot know to be slow may take.
    fn few(self) -> f64 {
        let slowest = (0..3).map(|way| self.time(way, LARGEST));
        4.0 * slowest.fold(0.0, f64::max)
    }

    /// The least time of work of `sizes` by any fixed setting: one way below a size and another
    /// from there on.
    fn best(self, sizes: &[usize]) -> f64 {
        let mut sorted = sizes.to_vec();
        sorted.sort_unstable();
        let total = |way: usize, sizes: &[usize]| -> f64 {
            sizes.iter().map(|size| self.time(way, *size)).sum()
        };
        let froms = (0..=32).map(|part| sorted.len() * part / 32);
        let settings = froms.flat_map(|from| (0..9).map(move |pair| (from, pair / 3, pair % 3)));
        settings
            .map(|(from, below, above)| {
                total(below, &sorted[..from]) + total(above, &sorted[from..])
            })
            .fold(f64::INFINITY, f64::min)
    }
}

fn machines() -> impl Strategy<Value = Machine> {
    let way =
        (0.0..2.0, -2.0..0.0).prop_map(|(start, unit)| (10_f64.powf(start), 10_f64.powf(unit)));
    (uniform3(way), 0.0..0.3).prop_map(|(ways, noise)| Machine { ways, noise })
}

/// `count` sizes of work, as many small as large.
fn sizes(count: usize, rng: &mut StdRng) -> Vec<usize> {
    let powers = f64::from(LARGEST.ilog2());
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let size = |share: f64| (share * powers).exp2() as usize;
    (0..count).map(|_| size(rng.random())).collect()
}

/// What a learner's picks for work of `sizes` took, apart from noise and spikes, and how many it
/// timed, its times known only `late` runs later.
fn follow(
    quickest: &mut Quickest<3>,
    machine: Machine,
    sizes: &[usize],
    late: usize,
    rng: &mut StdRng,
) -> (f64, usize) {
    let (mut time, mut timed) = (0.0, 0);
    let mut under_way: VecDeque<(Run, f64)> = VecDeque::new();
    for &size in sizes {
        let run = quickest.pick(size);
        time += machine.time(run.way, size);
        let took = machine.run(run.way, size, rng);
        under_way.push_back((run, took));
        timed += usize::from(run.timed);
        if under_way.len() > late {
            let (run, took) = under_way.pop_front().unwrap();
            if run.timed {
                quickest.learn(run, Duration::from_secs_f64(took / 1e6));
            }
        }
    }
    (time, timed)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// On a machine it is told nothing of, work takes about as long as by the best fixed setting
    /// picked afterwards, and few runs are timed, however late their times are known.
    #[test]
    fn it_matches_the_best_setting_of_any_machine(
        machine in machines(),
        late in 0_usize..40,
        seed in any::<u64>(),
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        let sizes = sizes(60_000, &mut rng);
        let (found, timed) = follow(&mut Quickest::default(), machine, &sizes, late, &mut rng);
        let best = machine.best(&sizes);
        let most = best * 1.05 + machine.few();
        prop_assert!(found < most, "{found} us, {best} by the best setting");
        prop_assert!(timed < sizes.len() / 20, "{timed} runs timed");
    }

    /// What it learned does not hold it back once its ways take something else, as when another
    /// program takes a share of the machine.
    #[test]
    fn it_follows_a_machine_that_changes(
        before in machines(),
        change in uniform3((-0.5..0.5, -0.5..0.5)),
        seed in any::<u64>(),
    ) {
        let mut after = before;
        for (way, change) in after.ways.iter_mut().zip(change) {
            way.0 *= 10_f64.powf(change.0);
            way.1 *= 10_f64.powf(change.1);
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let sizes = sizes(60_000, &mut rng);
        let mut quickest = Quickest::default();
        follow(&mut quickest, before, &sizes, 0, &mut rng);
        follow(&mut quickest, after, &sizes, 0, &mut rng);
        let (found, _) = follow(&mut quickest, after, &sizes, 0, &mut rng);
        let best = after.best(&sizes);
        prop_assert!(found < best * 1.05, "{found} us, {best} by the best setting");
    }

    /// A class holds sizes less than a quarter apart, and the classes follow the sizes' order.
    #[test]
    fn classes_hold_sizes_alike(size in 0_usize..1 << 40, more in 0_usize..1 << 40) {
        let larger = size + more;
        prop_assert!(class(size) <= class(larger));
        if class(size) == class(larger) {
            prop_assert!(more == 0 || 4 * more < larger, "{size} and {larger}");
        }
        prop_assert!(class(size + 1) <= class(size) + 1);
    }
}

proptest! {
    /// Every way that was timed is told with its latest times in the order they were taken, beside the first size
    /// of those alike, and nothing else is.
    #[test]
    fn the_latest_times_of_each_way_are_told(
        sizes in prop::collection::vec(1_usize..64, 1..200),
        times in prop::collection::vec(1_u32..1_000, 200),
    ) {
        let mut quickest = Quickest::<2>::default();
        let mut first = BTreeMap::new();
        let mut taken: BTreeMap<_, Vec<Milliseconds>> = BTreeMap::new();
        for (size, micros) in sizes.into_iter().zip(times) {
            let first = *first.entry(class(size)).or_insert(size);
            let run = quickest.pick(size);
            if run.timed {
                let time = Duration::from_micros(micros.into());
                quickest.learn(run, time);
                let of = taken.entry((first, run.way)).or_default();
                of.push(Milliseconds(time.as_secs_f64() * 1e3));
                of.drain(..of.len().saturating_sub(5));
            }
        }
        let told: BTreeMap<_, _> = (quickest.compared([0, 1], |size| size))
            .flat_map(|told| told.ways.into_iter().map(move |way| ((told.of, way.way), way.milliseconds)))
            .collect();
        prop_assert_eq!(told, taken);
    }
}

/// One slow run of the quickest way does not send the next ones another way.
#[test]
fn a_slow_run_does_not_throw_it() {
    let mut quickest = Quickest::<2>::default();
    let mut slow = false;
    let mut others = 0;
    for at in 0..5_000 {
        let run = quickest.pick(1);
        others += usize::from(run.way == 1 && !run.timed);
        // The first timed run of the quicker way after the start is slow.
        let spike = run.way == 0 && at > 100 && !slow && run.timed;
        slow |= spike;
        let micros = if spike {
            1_000
        } else {
            10 + 5 * run.way as u64
        };
        if run.timed {
            quickest.learn(run, Duration::from_micros(micros));
        }
    }
    assert!(slow, "a slow run was timed");
    assert_eq!(others, 0, "runs by the slower way");
}

/// A way far behind is tried more seldom than one that is near.
#[test]
fn a_way_far_behind_is_tried_seldom() {
    let mut quickest = Quickest::<3>::default();
    let mut tried = [0; 3];
    for _ in 0..20_000 {
        let run = quickest.pick(1);
        if run.timed {
            tried[run.way] += 1;
            quickest.learn(run, Duration::from_micros([10, 11, 1_000][run.way]));
        }
    }
    assert!(tried[1] > 50 && tried[2] < 5, "{tried:?}");
}

/// Each way of a race goes as often as the others and has all its times told, and a way alone does not go at all.
#[test]
fn ways_race_alike() {
    for ways in 1..5 {
        let mut runs = vec![0; ways];
        let race = Race::of(ways, Duration::ZERO, |way| runs[way] += 1);
        assert!(race.quickest < ways);
        assert_eq!(race.times.len(), ways);
        let held = race.times.iter().map(Timings::held);
        if ways == 1 {
            assert_eq!((runs[0], held.max()), (0, Some(0)));
        } else {
            assert!(runs.iter().all(|run| *run == runs[0]), "{runs:?}");
            assert!(held.clone().min() > Some(0) && held.clone().min() == held.max());
        }
    }
}
