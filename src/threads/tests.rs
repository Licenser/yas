use super::{
    Cpu, Cpus, Crew, Told, engine, interrupted, keep_engine_core, leave_engine_core,
    leave_engine_threads,
};
use proptest::collection::vec;
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::fs;
use std::iter;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn cpus(ids: &[usize]) -> Vec<Cpu> {
    ids.iter().copied().map(Cpu).collect()
}

fn cpus_of(cores: &[core_affinity::CoreId]) -> Vec<Cpu> {
    cores.iter().map(|core| Cpu(core.id)).collect()
}

fn told(cpu: usize, core: usize, speed: usize) -> Told {
    let (cpu, core) = (Cpu(cpu), Cpu(core));
    Told {
        cpu,
        core,
        speed,
        interrupted: false,
    }
}

/// The engine thread keeps the first of cores alike, and the fastest where they differ.
#[test]
fn the_engine_thread_keeps_the_fastest_core() {
    let alike = [0, 1, 2].map(|core| told(core, core, 1024));
    let engine = |told: &[Told]| Cpus::among(told, 8).unwrap();
    assert_eq!(engine(&alike).engine, Cpu(0));
    assert_eq!(engine(&alike).crew, cpus(&[1, 2]));
    let differing = [told(0, 0, 400), told(1, 1, 1024), told(2, 2, 1024)];
    assert_eq!(engine(&differing).engine, Cpu(1));
    assert_eq!(engine(&differing).crew, cpus(&[2, 0]));
}

/// A thread keeps off the CPU that a GPU interrupts where its core has another, and the engine thread off such a core
/// where another is as fast; the crew has a thread on each core all the same.
#[test]
fn threads_keep_off_the_cpus_that_gpus_interrupt() {
    let of = |cpu, core, interrupted| Told {
        interrupted,
        ..told(cpu, core, 1024)
    };
    let among = |told: &[Told]| Cpus::among(told, 8).unwrap();
    let siblings = [(0, 0, true), (1, 1, false), (2, 0, false), (3, 1, false)];
    let siblings = among(&siblings.map(|(cpu, core, interrupted)| of(cpu, core, interrupted)));
    assert_eq!((siblings.engine, siblings.crew), (Cpu(1), cpus(&[2])));
    let single = among(&[of(0, 0, true), of(1, 1, false), of(2, 2, true)]);
    assert_eq!((single.engine, single.crew), (Cpu(1), cpus(&[0, 2])));
}

/// The CPUs that serve a GPU's interrupts are those told of its messages, not those of other devices, and none where
/// the system tells nothing.
#[test]
fn a_gpu_tells_the_cpus_it_interrupts() {
    let folder = tempfile::tempdir().unwrap();
    let (devices, interrupts) = (folder.path().join("devices"), folder.path().join("irq"));
    assert!(interrupted(&devices, &interrupts).is_empty());
    let served = [
        ("gpu", "0x030200", 40, "17"),
        ("gpu", "0x030200", 41, "19-20"),
        ("disk", "0x010802", 42, "3"),
    ];
    for (device, class, irq, cpus) in served {
        let device = devices.join(device);
        fs::create_dir_all(device.join("msi_irqs")).unwrap();
        fs::write(device.join("class"), format!("{class}\n")).unwrap();
        fs::write(device.join("msi_irqs").join(irq.to_string()), "msi\n").unwrap();
        let of = interrupts.join(irq.to_string());
        fs::create_dir_all(&of).unwrap();
        fs::write(of.join("effective_affinity_list"), format!("{cpus}\n")).unwrap();
    }
    // One whose interrupt has no folder.
    fs::write(devices.join("gpu/msi_irqs/43"), "msi\n").unwrap();
    assert_eq!(
        interrupted(&devices, &interrupts),
        cpus(&[17, 19, 20]).into_iter().collect()
    );
}

/// This machine tells its CPUs, and the engine's are among those the process may use.
#[test]
fn the_machine_tells_its_cpus() {
    let Cpus { engine, crew, .. } = Cpus::of_machine().unwrap();
    let allowed: Vec<usize> = (core_affinity::get_core_ids().unwrap().iter())
        .map(|core| core.id)
        .collect();
    assert!(allowed.contains(&engine.0) && crew.iter().all(|cpu| allowed.contains(&cpu.0)));
}

/// A thread that the engine thread starts runs on the crew's cores once it has left the engine's, where
/// there are any, and on all of their CPUs where it asks for them.
#[test]
fn a_thread_the_engine_starts_leaves_its_core() {
    let allowed = || cpus_of(&core_affinity::get_core_ids().unwrap());
    let started = thread::spawn(move || {
        keep_engine_core();
        let left = [leave_engine_core, leave_engine_threads].map(|leave| {
            let left = thread::spawn(move || {
                leave();
                allowed()
            });
            left.join().unwrap()
        });
        (allowed(), left)
    });
    let (kept, left) = started.join().unwrap();
    let engine = engine();
    assert_eq!(kept, engine.cpu.into_iter().collect::<Vec<_>>());
    for (mut left, of) in left.into_iter().zip([&engine.others, &engine.elsewhere]) {
        let mut of = of.clone();
        left.sort();
        of.sort();
        assert!(of.is_empty() || left == of);
    }
}

/// The CPUs of up to 16 cores of one or two siblings, numbered together or apart, some of them
/// faster, some CPUs interrupted by a GPU, of which the process may use any.
fn topology() -> impl Strategy<Value = Vec<Told>> {
    let shape = (1_usize..16, 1_usize..3, any::<bool>());
    let of = vec((any::<bool>(), 1_usize..3, any::<bool>()), 32);
    (shape, of, any::<u32>()).prop_map(|(shape, of, order)| {
        let (cores, smt, interleaved) = shape;
        let number = |core: usize, thread: usize| {
            if interleaved {
                thread * cores + core
            } else {
                core * smt + thread
            }
        };
        let all = (0..cores).flat_map(|core| (0..smt).map(move |thread| (core, thread)));
        let all = all.map(|(core, thread)| Told {
            interrupted: of[number(core, thread)].2,
            ..told(number(core, thread), number(core, 0), of[core].1)
        });
        let mut told: Vec<Told> = all.filter(|told| of[told.cpu.0].0).collect();
        told.sort_by_key(|told| told.cpu.0.wrapping_mul(order as usize | 1) % 37);
        told
    })
}

proptest! {
    /// Whichever CPUs the process may use, in whatever order they are told, the engine's threads
    /// take one it may use of each of its cores, no core twice, up to the most it may keep busy.
    #[test]
    fn one_cpu_per_core_the_process_may_use(told in topology(), most in 1_usize..20) {
        let cores: BTreeSet<Cpu> = told.iter().map(|told| told.core).collect();
        let Some(Cpus {
            engine,
            crew,
            elsewhere,
        }) = Cpus::among(&told, most)
        else {
            prop_assert!(told.is_empty());
            return Ok(());
        };
        let of = |cpu: &Cpu| told.iter().find(|told| told.cpu == *cpu).copied();
        let taken: Vec<Told> = iter::once(&engine).chain(&crew).filter_map(of).collect();
        prop_assert_eq!(taken.len(), 1 + crew.len(), "only CPUs the process may use");
        prop_assert_eq!(taken.len(), cores.len().min(most));
        let on: BTreeSet<Cpu> = taken.iter().map(|told| told.core).collect();
        prop_assert_eq!(on.len(), taken.len(), "a core each");
        for (told_first, next) in taken.iter().zip(&taken[1..]) {
            prop_assert!(told_first.speed >= next.speed, "the fastest first");
        }
        for taken in &taken {
            let its = told.iter().filter(|told| told.core == taken.core);
            let first = its.min_by_key(|told| (told.interrupted, told.cpu));
            prop_assert_eq!(first, Some(taken), "the lowest that no GPU interrupts");
        }
        let apart = told.iter().filter(|told| told.core != taken[0].core).map(|told| told.cpu);
        prop_assert_eq!(elsewhere, apart.collect::<Vec<_>>(), "all but the engine's core");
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Each item is dropped once, on a crew of any size, also where a task panics.
    #[test]
    fn items_are_dropped_once(workers in 0_usize..4, count in 0_usize..200, panics in 0_usize..400) {
        let crew = Crew::new(&cpus(&(1..=workers).collect::<Vec<_>>()));
        let held = Arc::new(());
        let items = (0..count).map(|i| (i, Arc::clone(&held))).collect();
        let job = panic::catch_unwind(AssertUnwindSafe(|| {
            crew.for_each(items, |(i, _item): (usize, Arc<()>)| assert_ne!(i, panics));
        }));
        prop_assert_eq!(job.is_err(), panics < count);
        prop_assert_eq!(Arc::strong_count(&held), 1);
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
