//! What copies beside a step and experts left to the host add to the time it takes, learned from steps as they
//! come: how those of a batch differ, each from the others of as many tokens. What a copy adds includes the copies
//! of guessed experts that it leaves no time for.

#[cfg(test)]
mod tests;

use crate::experts::costs::Rate;
use crate::gpu::Bytes;
use crate::stats::{Milliseconds, Took};
use crate::timings::count;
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

/// A step, from its start to its logits.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stepped {
    pub(super) tokens: TokenCount,
    pub(super) took: Duration,
    /// The bytes of the experts copied to cards and back since the step before.
    pub(super) copied: Bytes,
    /// The bytes that the host goes over to run the experts that no card held, those copied ahead for just their layer too.
    pub(super) on_host: Bytes,
}

/// What each byte of either adds to a step, in seconds.
#[derive(Debug, Default)]
pub(super) struct Added {
    batch: Vec<Stepped>,
    /// How many batches told nothing since one did.
    silent: usize,
    copied: Rate,
    on_host: Rate,
}

impl Added {
    /// Learns from a step.
    pub(super) fn push(&mut self, step: Stepped) {
        self.batch.push(step);
        if self.batch.len() < BATCH {
            return;
        }
        if let Some([copied, on_host]) = added(&mem::take(&mut self.batch)) {
            self.copied.push(copied);
            self.on_host.push(on_host);
            self.silent = 0;
        } else {
            self.silent += 1;
            if self.silent == SILENT {
                *self = Self::default();
            }
        }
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

/// The seconds that each byte copied and each run by the host add to `steps`, by the least squares of their
/// differences from the mean of those of as many tokens; none where the steps do not tell the two apart.
fn added(steps: &[Stepped]) -> Option<[f64; 2]> {
    let mut alike: BTreeMap<TokenCount, Vec<[f64; 3]>> = BTreeMap::new();
    for step in steps {
        let its = [
            step.took.as_secs_f64(),
            count(step.copied.0),
            count(step.on_host.0),
        ];
        alike.entry(step.tokens).or_default().push(its);
    }
    // Of the time, the bytes copied and those on the host: the sums of the products of their differences.
    let mut products = [[0.0; 3]; 3];
    for steps in alike.values_mut() {
        steps.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let usual = steps[(steps.len() - 1) / 2][0];
        steps.retain(|step| step[0] <= STALLED * usual);
        let mean =
            [0, 1, 2].map(|of| steps.iter().map(|step| step[of]).sum::<f64>() / count(steps.len()));
        for step in steps {
            for (a, products) in products.iter_mut().enumerate() {
                for (b, product) in products.iter_mut().enumerate() {
                    *product += (step[a] - mean[a]) * (step[b] - mean[b]);
                }
            }
        }
    }
    let [[_, by_copied, by_host], [_, copied, both], [_, _, on_host]] = products;
    let apart = copied * on_host - both * both;
    (apart > APART * copied * on_host).then(|| {
        let copy = (by_copied * on_host - by_host * both) / apart;
        let host = (by_host * copied - by_copied * both) / apart;
        [copy, host].map(|seconds| seconds.max(0.0))
    })
}
