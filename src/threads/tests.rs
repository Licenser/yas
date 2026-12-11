use super::{Cpu, Crew, ThreadsError, first_of_each_core};
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn cpus(ids: &[usize]) -> Vec<Cpu> {
    ids.iter().copied().map(Cpu).collect()
}

#[test]
fn keeps_one_cpu_per_core_but_the_first_core() {
    let lists = ["0,24", "1,25", "2,26", "0,24", "1,25", "2,26"];
    assert_eq!(first_of_each_core(lists).unwrap(), cpus(&[1, 2]));
}

#[test]
fn reads_ranges_and_single_cpus() {
    assert_eq!(
        first_of_each_core(["0-1", "0-1", "2-3", "2-3"]).unwrap(),
        cpus(&[2])
    );
    assert_eq!(first_of_each_core(["0", "1", "2"]).unwrap(), cpus(&[1, 2]));
    assert_eq!(first_of_each_core(["0-0", "3-3"]).unwrap(), cpus(&[3]));
}

#[test]
fn rejects_malformed_lists() {
    for list in ["", "a", "1-", "3-1", "1,,2"] {
        assert!(
            matches!(first_of_each_core([list]), Err(ThreadsError::Siblings(_))),
            "{list:?}"
        );
    }
}

/// Splits CPUs `0..n` into cores of consecutive or interleaved siblings.
fn topology() -> impl Strategy<Value = Vec<Vec<usize>>> {
    (1_usize..16, 1_usize..3, any::<bool>()).prop_map(|(cores, smt, interleaved)| {
        (0..cores)
            .map(|core| {
                (0..smt)
                    .map(|thread| {
                        if interleaved {
                            thread * cores + core
                        } else {
                            core * smt + thread
                        }
                    })
                    .collect()
            })
            .collect()
    })
}

proptest! {
    /// Each core but CPU 0's yields its lowest CPU once, in order, whatever order CPUs are listed in.
    #[test]
    fn one_cpu_per_core(cores in topology(), order in vec(any::<u32>(), 64)) {
        let mut listed: Vec<(usize, String)> = cores
            .iter()
            .flat_map(|siblings| {
                let list = siblings.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
                siblings.iter().map(move |&cpu| (cpu, list.clone()))
            })
            .collect();
        listed.sort_by_key(|(cpu, _)| order[*cpu % order.len()]);
        let mut expected: Vec<usize> = cores
            .iter()
            .filter(|siblings| !siblings.contains(&0))
            .map(|siblings| *siblings.iter().min().unwrap())
            .collect();
        expected.sort_unstable();
        let got = first_of_each_core(listed.iter().map(|(_, list)| list.as_str())).unwrap();
        prop_assert_eq!(got, cpus(&expected));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Each item of each job runs once, on a crew of any size, kept awake or asleep, and each job
    /// is done when its call returns.
    #[test]
    fn each_item_runs_once(
        workers in 0_usize..4,
        counts in vec(0_usize..200, 1..5),
        awake in any::<bool>(),
    ) {
        let crew = Crew::new(&cpus(&(1..=workers).collect::<Vec<_>>()));
        let _awake = awake.then(|| crew.awake());
        for count in counts {
            let runs: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
            crew.for_each((0..count).collect(), |i| {
                runs[i].fetch_add(1, Ordering::Relaxed);
            });
            prop_assert!(runs.iter().all(|runs| runs.load(Ordering::Relaxed) == 1));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A map gives each item's value in the items' order, whichever thread ran it.
    #[test]
    fn maps_keep_the_items_order(workers in 0_usize..4, items in vec(any::<u32>(), 0..300)) {
        let crew = Crew::new(&cpus(&(1..=workers).collect::<Vec<_>>()));
        let doubled = crew.map(items.clone(), |item| u64::from(item) * 2);
        prop_assert_eq!(doubled, items.iter().map(|&item| u64::from(item) * 2).collect::<Vec<_>>());
    }
}

/// A task that panics panics the call that ran it, once the job's other tasks are done.
#[test]
#[should_panic(expected = "a task of the crew panicked")]
fn a_task_that_panics_panics_its_call() {
    let crew = Crew::new(&cpus(&[1, 2]));
    crew.for_each((0..64).collect(), |i: usize| assert_ne!(i, 40));
}
