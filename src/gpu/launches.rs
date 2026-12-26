//! How a launch multiplies a few tokens the sooner, of one matrix or of several reading the same: spread
//! over the GPU, or a warp to each row. Both give the same floats, so they are timed between passes.

#[cfg(test)]
mod tests;

use super::{Buffer, Gpu, GpuError, GpuMatrix, Kind, Slice, Sums, int8_row_bytes};
use crate::quickest::{Compared, Quickest, Run};
use crate::tokens::TokenCount;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::{Arc, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// The way that spreads a product over the GPU, as [`Quickest`] numbers the two.
const SPREAD: usize = 1;

/// A way that a launch multiplies a few tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FewWay {
    /// A warp to each row.
    WarpARow,
    /// Spread over the GPU.
    Spread,
}

impl FewWay {
    /// Both, as [`Quickest`] numbers them.
    const ALL: [Self; 2] = [Self::WarpARow, Self::Spread];
}

/// A launch that multiplies `tokens` tokens with matrices of one type and width.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FewTokens {
    pub launched: Launched,
    #[serde(rename = "type")]
    pub kind: Kind,
    /// The rows of each matrix.
    pub rows: Vec<i32>,
    pub columns: i32,
    pub tokens: TokenCount,
}

/// The fewest launches a time is taken over.
const LAUNCHES: usize = 8;

/// The most launches of a shape that are timed: enough that, as in a pass, the GPU's caches hold
/// none of a launch's matrices yet.
const KEPT: usize = 64;

/// Whose kernels a launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Launched {
    /// Those of a matrix alone.
    Alone,
    /// Those of several matrices.
    Together,
}

/// A matrix by its memory, which may be freed, and its place there.
type Kept = (Weak<Slice<u8>>, Range<usize>);

/// What is known of the launches that passes multiplied a few tokens with.
// TODO: keep it in the settings for the next start, as `config::kept` does the forms of tiles.
#[derive(Default)]
pub(super) struct Launches(Vec<Shape>);

/// What is known of the launches of one kind, of matrices of one type and width, with the same rows.
struct Shape {
    launched: Launched,
    kind: Kind,
    cols: i32,
    /// The rows of each matrix of a launch.
    rows: Vec<i32>,
    /// Those to time, each by its matrices.
    launches: Vec<Vec<Kept>>,
    /// The counts of tokens passes multiplied since they were last looked at.
    asked: BTreeSet<usize>,
    /// Which way is the sooner, by the count of tokens.
    // TODO: time blocks of other sizes.
    // TODO: time rows whose first chunk loads while the tokens are staged: up to 1.5 us a launch less or 4.7 more, by
    // weight type and card.
    // TODO: time Q6_K rows whose neighbouring lanes each load half of their bytes: a 2080 Ti's product of 417 MB takes
    // 64 us less of 936 at 4 tokens, one of 512 columns 1.7 more.
    ways: Quickest<2>,
}

/// A way of multiplying `tokens` tokens that is to be timed on `launches`, all of one shape.
struct Trial {
    /// The place of their shape among those known.
    shape: usize,
    launched: Launched,
    launches: Vec<Vec<GpuMatrix>>,
    tokens: usize,
    run: Run,
}

impl Launches {
    /// Whether a pass had better spread a launch of `matrices` with `tokens` tokens, as far as known.
    fn spreads(
        &mut self,
        launched: Launched,
        matrices: &[&GpuMatrix],
        tokens: usize,
    ) -> Option<bool> {
        let first = matrices.first()?;
        let rows = || matrices.iter().map(|matrix| matrix.rows);
        let alike = |shape: &Shape| {
            (shape.launched, shape.kind, shape.cols) == (launched, first.kind, first.cols)
                && shape.rows.iter().copied().eq(rows())
        };
        let at = self.0.iter().position(alike).unwrap_or_else(|| {
            self.0.push(Shape {
                launched,
                kind: first.kind,
                cols: first.cols,
                rows: rows().collect(),
                launches: Vec::new(),
                asked: BTreeSet::new(),
                ways: Quickest::default(),
            });
            self.0.len() - 1
        });
        let shape = &mut self.0[at];
        shape.asked.insert(tokens);
        let quickest = shape.ways.quickest(tokens);
        if quickest.is_none() || shape.launches.is_empty() {
            shape.meet(matrices);
        }
        quickest.map(|way| way == SPREAD)
    }

    /// The next way to time of those that passes took, or might have taken, since the last look.
    fn due(&mut self) -> Option<Trial> {
        for (at, shape) in self.0.iter_mut().enumerate() {
            while let Some(&tokens) = shape.asked.first() {
                let launches = shape.live();
                let run = (!launches.is_empty()).then(|| shape.ways.pick(tokens));
                if let Some(run) = run.filter(|run| run.timed) {
                    return Some(Trial {
                        shape: at,
                        launched: shape.launched,
                        launches,
                        tokens,
                        run,
                    });
                }
                shape.asked.remove(&tokens);
            }
        }
        None
    }

    /// Learns that a launch of `trial` took `time`.
    fn learn(&mut self, trial: &Trial, time: Duration) {
        self.0[trial.shape].ways.learn(trial.run, time);
    }

    /// The latest times of both ways, of every launch that was timed.
    fn compared(&self) -> Vec<Compared<FewTokens, FewWay>> {
        let of = |shape: &Shape, tokens| FewTokens {
            launched: shape.launched,
            kind: shape.kind,
            rows: shape.rows.clone(),
            columns: shape.cols,
            tokens: TokenCount::of(tokens),
        };
        (self.0.iter())
            .flat_map(|shape| (shape.ways).compared(FewWay::ALL, move |tokens| of(shape, tokens)))
            .collect()
    }
}

impl Shape {
    /// Keeps the launch of `matrices` to time, where it is a further one.
    fn meet(&mut self, matrices: &[&GpuMatrix]) {
        let same = |((memory, at), matrix): (&Kept, &&GpuMatrix)| {
            *at == matrix.at && memory.as_ptr() == Arc::as_ptr(&matrix.memory)
        };
        let held = |launch: &Vec<Kept>| launch.iter().zip(matrices).all(same);
        if self.launches.len() < KEPT && !self.launches.iter().any(held) {
            let kept = |matrix: &&GpuMatrix| (Arc::downgrade(&matrix.memory), matrix.at.clone());
            self.launches.push(matrices.iter().map(kept).collect());
        }
    }

    /// The launches to time whose matrices' memory is still held, the others forgotten.
    fn live(&mut self) -> Vec<Vec<GpuMatrix>> {
        let held = |(memory, _): &Kept| memory.strong_count() > 0;
        self.launches.retain(|launch| launch.iter().all(held));
        let matrix = |((memory, at), &rows): (&Kept, &i32)| {
            Some(GpuMatrix {
                kind: self.kind,
                rows,
                cols: self.cols,
                memory: memory.upgrade()?,
                at: at.clone(),
                column_parts: 1,
            })
        };
        let launches = self.launches.iter();
        let live = |launch: &Vec<Kept>| launch.iter().zip(&self.rows).map(matrix).collect();
        launches.filter_map(live).collect()
    }
}

impl Gpu {
    /// Whether a launch that spreads `matrix` alone gives `tokens` tokens' products sooner than a warp
    /// to each row does: as timed, and until then as on the GPUs the architecture's count is from.
    pub(super) fn spreads_alone(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        // A single token is read once either way, from caches or from shared memory.
        tokens > 1
            && self.spreads(Sums::Single, matrix, tokens)
            && (self.launches().spreads(Launched::Alone, &[matrix], tokens))
                .unwrap_or_else(|| tokens > self.backend().kept_tokens())
    }

    /// [`Gpu::spreads_alone`] for a launch of `matrices` that all read the same `tokens` tokens.
    pub(super) fn spreads_together(&self, matrices: &[&GpuMatrix], tokens: usize) -> bool {
        tokens > 1
            && self.one_row_spread(matrices, tokens).is_some()
            && (self
                .launches()
                .spreads(Launched::Together, matrices, tokens))
            .unwrap_or_else(|| tokens > self.backend().kept_tokens())
    }

    /// Times one way of multiplying a few tokens with the matrices of a launch that passes took, where
    /// the times known do not tell the sooner one, and gives whether there was one to time.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the products or do the work.
    ///
    /// # Panics
    ///
    /// When a [`Gpu::untracked`] guard lives.
    pub fn time_products(&self) -> Result<bool, GpuError> {
        let Some(trial) = self.launches().due() else {
            return Ok(false);
        };
        let time = self.time_trial(&trial)?;
        self.launches().learn(&trial, time);
        Ok(true)
    }

    /// The latest times of the ways of multiplying a few tokens, of every launch that was timed.
    #[must_use]
    pub fn compared_products(&self) -> Vec<Compared<FewTokens, FewWay>> {
        self.launches().compared()
    }

    /// The time a launch of `trial` takes among others.
    fn time_trial(&self, trial: &Trial) -> Result<Duration, GpuError> {
        let Trial {
            launched,
            launches,
            tokens,
            run,
            ..
        } = trial;
        let first = &launches[0];
        let cols = first[0].cols();
        let kernels = self.int8_of(&first[0]).expect("matrices that spread");
        self.synchronize()?;
        // SAFETY: nothing else is queued, and the guard drops after the last use of the products.
        let _untracked = unsafe { self.untracked() };
        let rounded = self.zeroed::<u8>(tokens * int8_row_bytes(cols))?;
        let mut outs: Vec<Buffer<f32>> = Vec::with_capacity(first.len());
        for matrix in first {
            // SAFETY: the products are written and never read.
            outs.push(unsafe { self.unwritten(tokens * matrix.rows()) }?);
        }
        self.synchronize()?;
        let count = launches.len().max(LAUNCHES);
        let spreads = run.way == SPREAD;
        let began = Instant::now();
        for launch in launches.iter().cycle().take(count) {
            match launched {
                Launched::Alone => {
                    let x = (&*rounded, *tokens);
                    launch[0].few_in_int8(self, kernels, x, spreads, &mut outs[0])?;
                }
                Launched::Together => {
                    let on: Vec<&GpuMatrix> = launch.iter().collect();
                    let mut each: Vec<&mut Slice<f32>> =
                        outs.iter_mut().map(|out| &mut **out).collect();
                    self.one_row_products_by(spreads, &on, &rounded, *tokens, &mut each)?;
                }
            }
        }
        self.synchronize()?;
        let count = u32::try_from(count).expect("a few launches");
        Ok(began.elapsed() / count)
    }

    /// What is known of the launches that multiplied a few tokens.
    fn launches(&self) -> MutexGuard<'_, Launches> {
        self.launches.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
