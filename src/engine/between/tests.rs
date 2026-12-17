use super::{Work, next};
use crate::engine::queue::{Entry, queue};
use proptest::collection::vec;
use proptest::prelude::*;
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, TrySendError, channel};
use std::thread;

/// What happened between answers, in turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// A slice of the work with this number.
    Slice(usize),
    /// The job with this number was taken.
    Job(usize),
}

/// The clients of an engine: they send jobs while its work runs, and have gone once it is done.
struct Clients {
    jobs: Option<Entry<usize>>,
    sent: usize,
    /// The slices all works have left.
    left: usize,
    steps: Vec<Step>,
}

/// A work that knows how many jobs come in each slice it has left, and the jobs it gave way to.
struct Sending {
    number: usize,
    slices: VecDeque<usize>,
    gave_way: usize,
}

impl Work<Clients> for Sending {
    fn slice(&mut self, clients: &mut Clients) -> bool {
        let Some(jobs) = self.slices.pop_front() else {
            return false;
        };
        clients.steps.push(Step::Slice(self.number));
        for _ in 0..jobs {
            let entry = clients.jobs.as_ref().unwrap();
            entry.offer(clients.sent).unwrap();
            clients.sent += 1;
        }
        clients.left -= 1;
        if clients.left == 0 {
            clients.jobs = None;
        }
        true
    }

    fn give_way(&mut self) {
        self.gave_way += 1;
    }
}

proptest! {
    /// Whatever jobs come in whatever slice, each is taken before another slice starts, in the
    /// order they came; the works go in their order, and each gives way to every job.
    #[test]
    fn a_job_goes_before_the_next_slice_of_any_work(
        coming in vec(vec(0..3usize, 0..6), 0..5),
    ) {
        let (entry, queue) = queue(2);
        let left = coming.iter().map(Vec::len).sum();
        let mut clients = Clients {
            jobs: (left > 0).then_some(entry),
            sent: 0,
            left,
            steps: Vec::new(),
        };
        let mut works: Vec<Sending> = (coming.iter().enumerate())
            .map(|(number, slices)| Sending {
                number,
                slices: slices.iter().copied().collect(),
                gave_way: 0,
            })
            .collect();
        loop {
            let mut list: Vec<&mut dyn Work<Clients>> = Vec::new();
            for work in &mut works {
                list.push(work);
            }
            let Some(job) = next(&queue, &mut list, &mut clients) else {
                break;
            };
            clients.steps.push(Step::Job(job));
        }
        let mut jobs = 0..;
        let mut want = Vec::new();
        for (number, slices) in coming.iter().enumerate() {
            for &sent in slices {
                want.push(Step::Slice(number));
                want.extend(jobs.by_ref().take(sent).map(Step::Job));
            }
        }
        prop_assert_eq!(clients.steps, want);
        prop_assert!(works.iter().all(|work| work.gave_way == clients.sent));
    }
}

/// With no slice left the engine waits for a job: a queue without room hands one over only to an
/// engine that waits. Once every handle has gone there is none, with work left or not.
#[test]
fn the_engine_waits_for_a_job_once_its_work_is_done() {
    let (entry, queue) = queue(0);
    thread::scope(|scope| {
        scope.spawn(move || {
            while let Err(TrySendError::Full(_)) = entry.offer(7) {
                thread::yield_now();
            }
        });
        assert_eq!(next::<_, ()>(&queue, &mut [], &mut ()), Some(7));
        assert_eq!(next::<_, ()>(&queue, &mut [], &mut ()), None);
    });
    let mut work = Sending {
        number: 0,
        slices: VecDeque::from([0]),
        gave_way: 0,
    };
    let mut clients = Clients {
        jobs: None,
        sent: 0,
        left: 1,
        steps: Vec::new(),
    };
    assert_eq!(next(&queue, &mut [&mut work], &mut clients), None);
    assert_eq!(clients.steps, []);
}

/// Work that a look gives a slice to do, and that tells when it was asked for one.
struct Looked {
    looks: Receiver<()>,
    asked: Sender<bool>,
}

impl Work<()> for Looked {
    fn slice(&mut self, (): &mut ()) -> bool {
        let found = self.looks.try_recv().is_ok();
        self.asked.send(found).unwrap();
        found
    }

    fn give_way(&mut self) {}
}

/// A look wakes an engine that waits, so its work is asked again; the engine then waits on. With a
/// job taken a look takes no place in the queue.
#[test]
fn a_look_wakes_an_engine_that_waits_and_takes_no_jobs_place() {
    let (entry, queue) = queue(1);
    entry.wake();
    entry.offer(1).unwrap();
    let (look, looks) = channel();
    let (asked, asks) = channel();
    let mut work = Looked { looks, asked };
    assert_eq!(next(&queue, &mut [&mut work], &mut ()), Some(1));
    entry.wake();
    entry.offer(2).unwrap();
    assert_eq!(next(&queue, &mut [&mut work], &mut ()), Some(2));
    thread::scope(|scope| {
        scope.spawn(move || {
            assert_eq!(asks.recv(), Ok(false));
            look.send(()).unwrap();
            entry.wake();
            // The slice the look gave, then none left.
            assert_eq!(asks.recv(), Ok(true));
            assert_eq!(asks.recv(), Ok(false));
            while let Err(TrySendError::Full(_)) = entry.offer(3) {
                thread::yield_now();
            }
            while asks.recv().is_ok() {}
        });
        assert_eq!(next(&queue, &mut [&mut work], &mut ()), Some(3));
        drop(work);
    });
}
