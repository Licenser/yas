use super::{Freed, Kept};
use crate::gpu::Bytes;
use proptest::prelude::*;
use proptest::sample::Index;
use std::collections::{BTreeMap, BTreeSet};
use std::mem;

/// What a pass does with the memory of captured work.
#[derive(Clone, Debug)]
enum Step {
    /// A kernel reads a buffer that lives and writes a new one of so many bytes.
    Kernel(Index, usize),
    /// A new buffer of so many bytes that is written ahead of the work captured.
    Upload(usize),
    /// A buffer that lives is dropped.
    Free(Index),
    /// Work that runs beside what is captured from then on.
    Fork(Vec<Step>),
    /// What is captured from then on waits for one of the forks.
    Join(Index),
    /// Nothing captured waits for one of the forks.
    Leave(Index),
}

/// The kernels captured, numbered in turn, and the memory they use.
#[derive(Default)]
struct Pass {
    kept: Kept,
    kernels: usize,
    /// Those launched already.
    launched: usize,
    /// Those the next kernel comes after.
    before: BTreeSet<usize>,
    /// The forks that nothing waits for yet, by the kernels that their ends come after.
    forks: Vec<BTreeSet<usize>>,
    /// The buffers that live.
    live: Vec<(Bytes, u64)>,
    /// The kernels that used the memory at each address.
    users: BTreeMap<u64, BTreeSet<usize>>,
}

impl Pass {
    /// Runs `steps`, which may join forks from before them and leave their own open.
    fn run(&mut self, steps: Vec<Step>) {
        for step in steps {
            match step {
                Step::Kernel(reads, bytes) => {
                    let kernel = self.kernels;
                    self.kernels += 1;
                    if !self.live.is_empty() {
                        let (_, at) = *reads.get(&self.live);
                        self.users.entry(at).or_default().insert(kernel);
                    }
                    let taken = self.kept.take(Bytes(bytes));
                    let at = self.given(taken, bytes);
                    let used = self.users.entry(at).or_default();
                    assert!(used.is_subset(&self.before), "memory still in use");
                    used.insert(kernel);
                    self.before.insert(kernel);
                }
                Step::Upload(bytes) => {
                    let taken = self.kept.take_ahead(Bytes(bytes));
                    let at = self.given(taken, bytes);
                    let used = self.users.entry(at).or_default();
                    let ahead = used.iter().all(|&kernel| kernel < self.launched);
                    assert!(ahead, "memory the capture uses");
                }
                Step::Free(which) if !self.live.is_empty() => {
                    let (bytes, at) = self.live.swap_remove(which.index(self.live.len()));
                    self.kept.keep(bytes, at);
                }
                Step::Fork(steps) => {
                    let start = self.before.clone();
                    self.kept.set_aside();
                    self.run(steps);
                    self.forks.push(mem::replace(&mut self.before, start));
                }
                Step::Join(which) if !self.forks.is_empty() => {
                    let fork = self.forks.swap_remove(which.index(self.forks.len()));
                    self.join(fork);
                }
                Step::Leave(which) if !self.forks.is_empty() => {
                    self.forks.swap_remove(which.index(self.forks.len()));
                    self.kept.leave();
                    self.kept.rejoin();
                }
                Step::Free(_) | Step::Join(_) | Step::Leave(_) => {}
            }
        }
    }

    fn join(&mut self, fork: BTreeSet<usize>) {
        self.before.extend(fork);
        self.kept.rejoin();
    }

    /// A buffer of `bytes` in the memory `taken`, or in memory of its own.
    fn given(&mut self, taken: Option<u64>, bytes: usize) -> u64 {
        let at = taken.unwrap_or(self.users.len() as u64);
        self.users.entry(at).or_default();
        self.live.push((Bytes(bytes), at));
        at
    }

    /// Runs `steps` as one capture and launches it, then `since` in turn and `beside` beside the capture's end.
    fn capture(&mut self, steps: Vec<Step>, since: Vec<Index>, beside: Vec<Step>) {
        let done = self.kernels;
        self.kept.hold();
        self.run(steps);
        while let Some(fork) = self.forks.pop() {
            self.join(fork);
        }
        let freed = self.kept.held();
        self.kept.run(freed);
        self.run(since.into_iter().map(Step::Free).collect());
        self.before = (0..done).collect();
        self.kept.set_aside();
        self.run(beside);
        while let Some(fork) = self.forks.pop() {
            self.join(fork);
        }
        self.kept.rejoin();
        self.kept.ran();
        self.launched = self.kernels;
        self.before = (0..self.kernels).collect();
    }
}

/// Steps with forks in each other up to `depth` deep.
fn steps(depth: usize) -> BoxedStrategy<Vec<Step>> {
    let bytes = || 1_usize..3;
    let step = prop_oneof![
        4 => (any::<Index>(), bytes()).prop_map(|(reads, bytes)| Step::Kernel(reads, bytes)),
        1 => bytes().prop_map(Step::Upload),
        4 => any::<Index>().prop_map(Step::Free),
        1 => any::<Index>().prop_map(Step::Join),
        1 => any::<Index>().prop_map(Step::Leave),
    ];
    if depth == 0 {
        return prop::collection::vec(step, 1..8).boxed();
    }
    let step = prop_oneof![5 => step, 1 => steps(depth - 1).prop_map(Step::Fork)];
    prop::collection::vec(step, 1..24).boxed()
}

proptest! {
    /// Passes of two kinds that take turns, as a model's and its drafts' do, find all their memory in
    /// what was freed before once each kind has run, and nothing kept is freed.
    #[test]
    fn passes_of_two_kinds_in_turn_take_the_memory_of_those_before(
        kinds in prop::array::uniform2(prop::collection::vec(1_usize..5, 0..12)),
    ) {
        let (mut kept, mut made) = (Kept::default(), 0);
        for (turn, sizes) in kinds.iter().cycle().take(8).enumerate() {
            let unused = kept.turn().into_values().flatten().count();
            prop_assert_eq!(unused, 0, "memory freed at turn {}", turn);
            let before = made;
            let mut live = Vec::new();
            for &bytes in sizes {
                let at = kept.take(Bytes(bytes)).unwrap_or_else(|| {
                    made += 1;
                    made
                });
                live.push((Bytes(bytes), at));
            }
            prop_assert!(turn < kinds.len() || made == before, "memory made at turn {turn}");
            for (bytes, at) in live {
                kept.keep(bytes, at);
            }
        }
    }

    /// A kernel takes no memory that work it does not wait for uses, and an upload none that the capture it
    /// goes ahead of uses, nor what runs beside a launched capture any that this uses; after the launches, all memory
    /// freed is there for the next work.
    #[test]
    fn work_takes_memory_that_only_work_before_it_used(
        captures in prop::collection::vec((steps(2), any::<Vec<Index>>(), steps(0)), 1..4),
    ) {
        let mut pass = Pass::default();
        for (steps, since, beside) in captures {
            pass.capture(steps, since, beside);
        }
        let freed = pass.kept.drain().into_iter().flat_map(Freed::into_values).flatten();
        let mut memory: Vec<u64> = freed.chain(pass.live.iter().map(|&(_, at)| at)).collect();
        memory.sort_unstable();
        prop_assert_eq!(memory, (0..pass.users.len() as u64).collect::<Vec<_>>());
    }
}
