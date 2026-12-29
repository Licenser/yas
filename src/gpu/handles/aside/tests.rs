use super::{Lane, Lanes, Stretch};
use proptest::prelude::*;
use proptest::sample::Index;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::mem;

const STREAMS: usize = 3;

/// What a pass queues.
#[derive(Clone, Debug)]
enum Step {
    /// A kernel.
    Kernel,
    /// Work to run beside what is queued from then on.
    Fork(Vec<Step>),
    /// Work that waits for none before it and joins none of it, for which what is queued from then on waits.
    Beside(Vec<Step>),
    /// What is queued from then on waits for one of the forks.
    Join(Index),
    /// What is queued from then on waits for all work, or in [`Step::Beside`] for all since that began.
    JoinAll,
}

/// Work forked off that the queue has yet to wait for.
struct Forked {
    stretch: Option<Stretch>,
    /// The kernels that its end comes after.
    end: BTreeSet<usize>,
    /// The work it forked off and left open, which can be joined once it is.
    within: Vec<Forked>,
}

/// The kernels queued, numbered in turn, and what they come after.
#[derive(Default)]
struct Pass {
    kernels: usize,
    /// Whether every stream takes forks, not one beside the queue's own.
    all: bool,
    /// Those that the next kernel on each stream comes after.
    on: [BTreeSet<usize>; STREAMS],
    /// Those that the next kernel has to come after.
    before: BTreeSet<usize>,
    /// How many kernels there were when the work began that waits for none before it.
    since: usize,
    /// How much work was forking when that began, whose forks it leaves open.
    outer: usize,
    /// The forks open, by the work that queued them: the innermost last.
    forks: Vec<Vec<Forked>>,
}

/// Has the later kernels of a stream come after those before the next of another, in `on`.
fn waits(on: &mut [BTreeSet<usize>; STREAMS]) -> impl FnMut(Lane, Lane) -> Result<(), Infallible> {
    move |lane, earlier| {
        let before = on[earlier.index()].clone();
        on[lane.index()].extend(before);
        Ok(())
    }
}

impl Pass {
    /// Runs `steps`, which may join forks from before them and leave their own open.
    fn run(&mut self, lanes: &Lanes<STREAMS>, steps: Vec<Step>) {
        for step in steps {
            match step {
                Step::Kernel => {
                    let before = &mut self.on[lanes.now().index()];
                    assert!(self.before.is_subset(before), "a kernel too early");
                    before.insert(self.kernels);
                    self.before.insert(self.kernels);
                    self.kernels += 1;
                }
                Step::Fork(steps) => {
                    let fork = self.fork(lanes, steps, true);
                    self.open().push(fork);
                }
                Step::Beside(steps) => {
                    let fork = self.fork(lanes, steps, false);
                    self.join(lanes, fork);
                }
                Step::Join(which) => {
                    let open = self.forks[self.outer..].iter_mut();
                    let mut open = open.filter(|forks| !forks.is_empty());
                    if let Some(forks) = open.next_back() {
                        let fork = forks.swap_remove(which.index(forks.len()));
                        self.join(lanes, fork);
                    }
                }
                Step::JoinAll => {
                    let Ok(()) = lanes.rejoin(waits(&mut self.on));
                    self.before.extend(self.since..self.kernels);
                }
            }
        }
    }

    /// Runs `steps` aside where a stream is free, `after` the work so far or waiting for none.
    fn fork(&mut self, lanes: &Lanes<STREAMS>, steps: Vec<Step>, after: bool) -> Forked {
        let most = if self.all { STREAMS - 1 } else { 1 };
        let free = lanes.apart().count() < most;
        let (start, since, outer) = (self.before.clone(), self.since, self.outer);
        let stretch = if after {
            let Ok(stretch) = lanes.step_aside(waits(&mut self.on));
            stretch
        } else {
            lanes.step_beside()
        };
        assert_eq!(stretch.is_some(), free, "aside where a stream is free");
        if !after && free {
            self.before.clear();
            (self.since, self.outer) = (self.kernels, self.forks.len());
        }
        let on = lanes.now();
        self.forks.push(Vec::new());
        self.run(lanes, steps);
        let within = self.forks.pop().unwrap_or_default();
        assert_eq!(lanes.now(), on, "the work's own forks ended");
        if let Some(stretch) = stretch {
            lanes.end(stretch);
            assert_ne!(lanes.now(), on, "the work after it runs beside it");
        }
        (self.since, self.outer) = (since, outer);
        Forked {
            stretch,
            end: mem::replace(&mut self.before, start),
            within,
        }
    }

    /// The open forks of the work that runs.
    fn open(&mut self) -> &mut Vec<Forked> {
        self.forks.last_mut().expect("the pass's own forks")
    }

    fn join(&mut self, lanes: &Lanes<STREAMS>, fork: Forked) {
        if let Some(stretch) = fork.stretch {
            let Ok(()) = lanes.rejoin_stretch(stretch, waits(&mut self.on));
        }
        self.before.extend(fork.end);
        self.open().extend(fork.within);
    }
}

/// Steps with forks in each other up to `depth` deep.
fn steps(depth: usize) -> BoxedStrategy<Vec<Step>> {
    let step = prop_oneof![
        4 => Just(Step::Kernel),
        2 => any::<Index>().prop_map(Step::Join),
        1 => Just(Step::JoinAll),
    ];
    if depth == 0 {
        return prop::collection::vec(step, 1..6).boxed();
    }
    let step = prop_oneof![
        3 => step,
        2 => steps(depth - 1).prop_map(Step::Fork),
        1 => steps(depth - 1).prop_map(Step::Beside),
    ];
    prop::collection::vec(step, 1..16).boxed()
}

proptest! {
    /// A kernel comes after the work before its fork where that waits, after the forks joined before it, and after
    /// all once all are joined; a fork runs aside whenever a stream is free, and once a pass has ended every stream is.
    #[test]
    fn work_aside_keeps_the_order_the_forks_ask_for(
        passes in prop::collection::vec((any::<bool>(), steps(3)), 1..4),
    ) {
        let lanes = Lanes::<STREAMS>::new(false);
        let mut pass = Pass {
            forks: vec![Vec::new()],
            ..Pass::default()
        };
        for (all, steps) in passes {
            lanes.take_all(all);
            pass.all = all;
            pass.run(&lanes, steps);
            while let Some(fork) = pass.open().pop() {
                pass.join(&lanes, fork);
            }
            prop_assert_eq!(lanes.apart().count(), 0);
            pass.run(&lanes, vec![Step::Kernel]);
            prop_assert_eq!(pass.before.len(), pass.kernels);
        }
    }
}
