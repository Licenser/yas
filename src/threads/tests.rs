use super::{Cpu, Crew, ENGINE_CPU, ThreadsError, first_of_each_core};
use proptest::collection::vec;
use proptest::prelude::*;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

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

    /// No worker is pinned to the core of the engine thread's CPU, so the thread that runs the
    /// passes never shares a core with a worker that looks for jobs.
    #[test]
    fn no_worker_shares_the_engine_threads_core(cores in topology()) {
        let lists: Vec<String> = cores
            .iter()
            .map(|siblings| siblings.iter().map(ToString::to_string).collect::<Vec<_>>().join(","))
            .collect();
        let workers = first_of_each_core(lists.iter().map(String::as_str)).unwrap();
        let core = cores.iter().find(|siblings| siblings.contains(&ENGINE_CPU.0)).unwrap();
        prop_assert!(workers.iter().all(|cpu| !core.contains(&cpu.0)));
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Each item runs once and `beside` once, its value given back, on a crew of any size.
    #[test]
    fn beside_runs_once_with_the_job(workers in 0_usize..4, count in 0_usize..200) {
        let crew = Crew::new(&cpus(&(1..=workers).collect::<Vec<_>>()));
        let runs: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
        let besides = AtomicUsize::new(0);
        let value = crew.for_each_beside(
            (0..count).collect(),
            |i| {
                runs[i].fetch_add(1, Ordering::Relaxed);
            },
            || besides.fetch_add(1, Ordering::Relaxed) + 7,
        );
        prop_assert_eq!(value, 7);
        prop_assert_eq!(besides.load(Ordering::Relaxed), 1);
        prop_assert!(runs.iter().all(|runs| runs.load(Ordering::Relaxed) == 1));
    }
}

/// `crew` once a worker of it has run a task, as a worker takes the jobs opened after it starts.
fn started(crew: Crew) -> Crew {
    let caller = thread::current().id();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !crew
        .map((0..64).collect(), |_: u32| thread::current().id() != caller)
        .contains(&true)
    {
        assert!(Instant::now() < deadline, "a worker starts");
    }
    crew
}

/// The crew runs the job's tasks while the calling thread is still in `beside`.
#[test]
fn the_crew_works_while_beside_runs() {
    let crew = started(Crew::new(&cpus(&[1])));
    let done = AtomicUsize::new(0);
    let seen = crew.for_each_beside(
        (0..8).collect(),
        |_: usize| {
            done.fetch_add(1, Ordering::SeqCst);
        },
        || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while done.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
                std::hint::spin_loop();
            }
            done.load(Ordering::SeqCst)
        },
    );
    assert!(seen > 0, "a task ran before beside returned");
}

/// A panic in `beside` leaves the call only once the crew's threads are out of the job, and the
/// crew takes jobs after.
#[test]
fn a_panic_beside_waits_for_the_crew() {
    let crew = started(Crew::new(&cpus(&[1, 2])));
    let (started, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let call = panic::catch_unwind(AssertUnwindSafe(|| {
        crew.for_each_beside(
            (0..16).collect(),
            |_: usize| {
                started.fetch_add(1, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(1));
                finished.fetch_add(1, Ordering::SeqCst);
            },
            || {
                let deadline = Instant::now() + Duration::from_secs(5);
                while started.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
                    std::hint::spin_loop();
                }
                panic!("beside");
            },
        );
    }));
    assert!(call.is_err(), "the panic leaves the call");
    assert_eq!(
        started.load(Ordering::SeqCst),
        finished.load(Ordering::SeqCst),
        "no task runs on"
    );
    assert_eq!(crew.map(vec![1, 2], |i: u32| i * 2), [2, 4]);
}

/// A job asked from `beside` runs each of its items once, on the calling thread, as the crew is busy
/// with the job beside.
#[test]
fn a_job_asked_beside_runs_on_the_calling_thread() {
    let crew = Crew::new(&cpus(&[1]));
    let caller = thread::current().id();
    let outer: Vec<AtomicUsize> = (0..8).map(|_| AtomicUsize::new(0)).collect();
    let inner = crew.for_each_beside(
        (0..8).collect(),
        |i: usize| {
            outer[i].fetch_add(1, Ordering::Relaxed);
        },
        || crew.map((0..8).collect(), |i: u32| (i, thread::current().id())),
    );
    assert_eq!(inner, (0..8).map(|i| (i, caller)).collect::<Vec<_>>());
    assert!(outer.iter().all(|runs| runs.load(Ordering::Relaxed) == 1));
}
