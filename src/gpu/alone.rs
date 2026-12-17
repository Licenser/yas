//! How a matrix alone multiplies a few tokens the sooner: spread over the GPU, or with a warp to each
//! row. Both give the same floats, so they are timed between passes, on the matrices passes took.

#[cfg(test)]
mod tests;

use super::{Gpu, GpuError, GpuMatrix, Sums, int8_row_bytes};
use crate::quant::WeightType;
use crate::quickest::{Quickest, Run};
use cudarc::driver::CudaSlice;
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::{Arc, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// The way that spreads a product over the GPU, as [`Quickest`] numbers the two.
const SPREAD: usize = 1;

/// The fewest launches a time is taken over.
const LAUNCHES: usize = 8;

/// The most matrices of a shape that are timed: enough that, as in a pass, the GPU's caches hold
/// none of a launch's matrix yet.
const MATRICES: usize = 64;

/// What is known of the matrices that passes multiplied alone with a few tokens.
#[derive(Default)]
pub(super) struct Alone(Vec<Shape>);

/// What is known of those of one type and shape.
struct Shape {
    kind: WeightType,
    rows: i32,
    cols: i32,
    /// Those to time, each by its memory, which may be freed, and its place there.
    matrices: Vec<(Weak<CudaSlice<u8>>, Range<usize>)>,
    /// The counts of tokens passes multiplied since they were last looked at.
    asked: BTreeSet<usize>,
    /// Which way is the sooner, by the count of tokens.
    ways: Quickest<2>,
}

/// A way of multiplying `tokens` tokens that is to be timed on `matrices`, all of one shape.
struct Trial {
    /// The place of their shape among those known.
    shape: usize,
    matrices: Vec<GpuMatrix>,
    tokens: usize,
    run: Run,
}

impl Alone {
    /// Whether a pass had better spread the product of `matrix` with `tokens` tokens, as far as known.
    fn spreads(&mut self, matrix: &GpuMatrix, tokens: usize) -> Option<bool> {
        let alike = |shape: &Shape| {
            (shape.kind, shape.rows, shape.cols) == (matrix.kind, matrix.rows, matrix.cols)
        };
        let at = self.0.iter().position(alike).unwrap_or_else(|| {
            self.0.push(Shape {
                kind: matrix.kind,
                rows: matrix.rows,
                cols: matrix.cols,
                matrices: Vec::new(),
                asked: BTreeSet::new(),
                ways: Quickest::default(),
            });
            self.0.len() - 1
        });
        let shape = &mut self.0[at];
        shape.asked.insert(tokens);
        let quickest = shape.ways.quickest(tokens);
        if quickest.is_none() || shape.matrices.is_empty() {
            shape.meet(matrix);
        }
        quickest.map(|way| way == SPREAD)
    }

    /// The next way to time of those that passes took, or might have taken, since the last look.
    fn due(&mut self) -> Option<Trial> {
        for (at, shape) in self.0.iter_mut().enumerate() {
            while let Some(&tokens) = shape.asked.first() {
                let matrices = shape.live();
                let run = (!matrices.is_empty()).then(|| shape.ways.pick(tokens));
                if let Some(run) = run.filter(|run| run.timed) {
                    return Some(Trial {
                        shape: at,
                        matrices,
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
}

impl Shape {
    /// Keeps `matrix` to time, where it is a further one.
    fn meet(&mut self, matrix: &GpuMatrix) {
        let held = |(memory, at): &(Weak<CudaSlice<u8>>, Range<usize>)| {
            *at == matrix.at && memory.as_ptr() == Arc::as_ptr(&matrix.memory)
        };
        if self.matrices.len() < MATRICES && !self.matrices.iter().any(held) {
            let memory = Arc::downgrade(&matrix.memory);
            self.matrices.push((memory, matrix.at.clone()));
        }
    }

    /// The matrices to time whose memory is still held, the others forgotten.
    fn live(&mut self) -> Vec<GpuMatrix> {
        self.matrices
            .retain(|(memory, _)| memory.strong_count() > 0);
        let held = self.matrices.iter();
        held.filter_map(|(memory, at)| {
            Some(GpuMatrix {
                kind: self.kind,
                rows: self.rows,
                cols: self.cols,
                memory: memory.upgrade()?,
                at: at.clone(),
                column_parts: 1,
            })
        })
        .collect()
    }
}

impl Gpu {
    /// Whether a launch that spreads `matrix` alone gives `tokens` tokens' products sooner than a warp
    /// to each row does: as timed, and until then as on the GPUs the architecture's count is from.
    pub(super) fn spreads_alone(&self, matrix: &GpuMatrix, tokens: usize) -> bool {
        // A single token is read once either way, from caches or from shared memory.
        tokens > 1
            && self.spreads(Sums::Single, matrix, tokens)
            && (self.alone().spreads(matrix, tokens))
                .unwrap_or_else(|| tokens > self.backend().kept_tokens())
    }

    /// Times one way of multiplying a few tokens with matrices that passes multiplied alone, where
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
        let Some(trial) = self.alone().due() else {
            return Ok(false);
        };
        let time = self.time_trial(&trial)?;
        self.alone().learn(&trial, time);
        Ok(true)
    }

    /// The time a launch of `trial` takes among others.
    fn time_trial(&self, trial: &Trial) -> Result<Duration, GpuError> {
        let Trial {
            matrices,
            tokens,
            run,
            ..
        } = trial;
        let (rows, cols) = (matrices[0].rows(), matrices[0].cols());
        let kernels = (self.int8_for(matrices[0].kind, cols)).expect("matrices that spread");
        self.synchronize()?;
        // SAFETY: nothing else is queued, and the guard drops after the last use of the products.
        let _untracked = unsafe { self.untracked() };
        let rounded = self.zeroed::<u8>(tokens * int8_row_bytes(cols))?;
        // SAFETY: the products are written and never read.
        let mut out = unsafe { self.unwritten::<f32>(tokens * rows) }?;
        self.synchronize()?;
        let launches = matrices.len().max(LAUNCHES);
        let began = Instant::now();
        for matrix in matrices.iter().cycle().take(launches) {
            let spreads = run.way == SPREAD;
            matrix.few_in_int8(self, kernels, (&rounded, *tokens), spreads, &mut out)?;
        }
        self.synchronize()?;
        let launches = u32::try_from(launches).expect("a few launches");
        Ok(began.elapsed() / launches)
    }

    /// What is known of the matrices multiplied alone.
    fn alone(&self) -> MutexGuard<'_, Alone> {
        self.alone.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
