//! What copies beside a step and experts left to the host add to the time it takes, learned from steps as they
//! come: how those of a batch differ, each from the others of as many tokens. What a copy adds includes the copies
//! of guessed experts that it leaves no time for. And whether those guesses pay, by steps with them and without.

#[cfg(test)]
mod tests;

use crate::experts::costs::Rate;
use crate::gpu::Bytes;
use crate::stats::{Milliseconds, Took};
use crate::timings::{Timings, count};
use crate::tokens::TokenCount;
use std::collections::BTreeMap;
use std::mem;
use std::time::Duration;

/// How many steps are compared at a time: fewer hardly tell the two apart, more hide that they change.
const BATCH: usize = 64;

/// How many times as long as usual a step may take to count: one that took longer stalled.
const STALLED: f64 = 2.0;

/// How many batches in a row may tell nothing before what those before told is forgotten, so that it is learned anew.
const SILENT: usize = 3;

/// The share of the differences in one kind of work that the other must leave unexplained.
const APART: f64 = 1e-3;

/// How many steps in a row guess, or leave it out, in a batch that tries both.
const RUN: usize = 8;

/// The most batches between two that try both.
const RARELY: u32 = 64;

/// A step, from its start to its logits.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stepped {
    pub(super) tokens: TokenCount,
    pub(super) took: Duration,
    /// The bytes of the experts copied to cards and back since the step before.
    pub(super) copied: Bytes,
    /// The bytes that the host goes over to run the experts that no card held, those copied ahead for just their layer too.
    pub(super) on_host: Bytes,
    /// Whether its layers asked the next ones' routers early, for copies ahead of them.
    pub(super) guessed: bool,
}

/// What each byte of either adds to a step, in seconds.
#[derive(Debug, Default)]
pub(super) struct Added {
    batch: Vec<Stepped>,
    /// How many batches told nothing since one did.
    silent: usize,
    copied: Rate,
    on_host: Rate,
    guesses: Guesses,
}

/// Whether steps guess the next layers' experts: as was quicker when a batch last tried both.
#[derive(Debug)]
struct Guesses {
    /// The seconds that guesses added to a step in the latest batches that tried both, fewer than none where they save some.
    added: Timings<1, 5>,
    pay: bool,
    /// The batches until the next that tries both, and how many there were after the last.
    until: u32,
    waited: u32,
}

impl Default for Guesses {
    fn default() -> Self {
        Self {
            added: Timings::default(),
            pay: true,
            until: 0,
            waited: 0,
        }
    }
}

impl Guesses {
    /// Whether the step at `at` of a batch guesses: of one that tries both, half of the steps at first, then a quarter goes
    /// the slower way.
    const fn asked(&self, at: usize) -> bool {
        let run = at / RUN;
        match (self.until, self.waited) {
            (0, 0) => run.is_multiple_of(2),
            (0, _) => self.pay != (run % 4 == 1),
            _ => self.pay,
        }
    }

    /// Learns what guesses `added` to the steps of a batch, if it told. Batches try both the more rarely the longer one way
    /// stays the quicker, and soon again once one tells otherwise.
    fn push(&mut self, added: Option<f64>) {
        if self.until > 0 {
            self.until -= 1;
            return;
        }
        let Some(added) = added else {
            return;
        };
        self.added.push(added);
        let pay = self.added.typical().is_some_and(|added| added < 0.0);
        self.waited = if pay == self.pay && pay == (added < 0.0) {
            (2 * self.waited).clamp(1, RARELY)
        } else {
            1
        };
        (self.pay, self.until) = (pay, self.waited);
    }
}

impl Added {
    /// Learns from a step.
    pub(super) fn push(&mut self, step: Stepped) {
        self.batch.push(step);
        if self.batch.len() < BATCH {
            return;
        }
        let (work, guesses) = added(&mem::take(&mut self.batch));
        self.guesses.push(guesses);
        if let Some([copied, on_host]) = work {
            self.copied.push(copied);
            self.on_host.push(on_host);
            self.silent = 0;
        } else {
            self.silent += 1;
            if self.silent == SILENT {
                (self.silent, self.copied, self.on_host) = Default::default();
            }
        }
    }

    /// Whether guesses made steps quicker when last tried; taken to before the first trial.
    pub(super) const fn guesses_pay(&self) -> bool {
        self.guesses.pay
    }

    /// Whether the next step is to guess its layers' experts ahead.
    pub(super) fn guesses(&self) -> bool {
        self.guesses.asked(self.batch.len())
    }

    /// The steps of the batch so far.
    #[cfg(test)]
    pub(super) fn batch(&self) -> &[Stepped] {
        &self.batch
    }

    /// What a MiB copied adds, once enough steps told.
    pub(super) fn copied(&self) -> Option<Took> {
        of_mib(&self.copied)
    }

    /// What a MiB that the host goes over adds, once enough steps told.
    pub(super) fn on_host(&self) -> Option<Took> {
        of_mib(&self.on_host)
    }
}

/// The time of a MiB at `rate`.
fn of_mib(rate: &Rate) -> Option<Took> {
    let Took {
        milliseconds: Milliseconds(byte),
        timed,
    } = rate.took()?;
    Some(Took {
        milliseconds: Milliseconds(byte * count(Bytes::mib(1).0)),
        timed,
    })
}

/// The places of what steps differ by in their sums of products.
const TOOK: usize = 0;
const COPIED: usize = 1;
const ON_HOST: usize = 2;
const GUESSED: usize = 3;

/// The sums of the products of each two of the steps' differences.
type Products = [[f64; 4]; 4];

/// The seconds that each byte copied and each run by the host add to `steps`, and those that guesses do, by the least
/// squares of their differences from the mean of those of as many tokens; none where the steps do not tell them apart.
fn added(steps: &[Stepped]) -> (Option<[f64; 2]>, Option<f64>) {
    let mut alike: BTreeMap<TokenCount, Vec<[f64; 4]>> = BTreeMap::new();
    for step in steps {
        let its = [
            step.took.as_secs_f64(),
            count(step.copied.0),
            count(step.on_host.0),
            f64::from(u8::from(step.guessed)),
        ];
        alike.entry(step.tokens).or_default().push(its);
    }
    let mut products = Products::default();
    for steps in alike.values_mut() {
        steps.sort_by(|a, b| a[TOOK].total_cmp(&b[TOOK]));
        let usual = steps[(steps.len() - 1) / 2][TOOK];
        steps.retain(|step| step[TOOK] <= STALLED * usual);
        let mean: [f64; 4] = std::array::from_fn(|of| {
            steps.iter().map(|step| step[of]).sum::<f64>() / count(steps.len())
        });
        for step in steps {
            for (a, products) in products.iter_mut().enumerate() {
                for (b, product) in products.iter_mut().enumerate() {
                    *product += (step[a] - mean[a]) * (step[b] - mean[b]);
                }
            }
        }
    }
    let of_work = without(products, GUESSED, products);
    let [by_copied, by_host] = [COPIED, ON_HOST].map(|work| of_work[TOOK][work]);
    let [copied, on_host] = [COPIED, ON_HOST].map(|work| of_work[work][work]);
    let both = of_work[COPIED][ON_HOST];
    let apart = copied * on_host - both * both;
    let work = (apart > APART * copied * on_host).then(|| {
        let copy = (by_copied * on_host - by_host * both) / apart;
        let host = (by_host * copied - by_copied * both) / apart;
        [copy, host].map(|seconds| seconds.max(0.0))
    });
    let of_guesses = without(without(products, COPIED, products), ON_HOST, products);
    let alone = of_guesses[GUESSED][GUESSED];
    let guesses =
        (alone > APART * products[GUESSED][GUESSED]).then(|| of_guesses[TOOK][GUESSED] / alone);
    (work, guesses)
}

/// What `products` leave once all that goes with `of` is taken out, where they still hold more than little of its own in
/// `whole`.
fn without(products: Products, of: usize, whole: Products) -> Products {
    let own = products[of][of];
    if own <= APART * whole[of][of] {
        return products;
    }
    std::array::from_fn(|a| {
        std::array::from_fn(|b| products[a][b] - products[a][of] * products[of][b] / own)
    })
}
