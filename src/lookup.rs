//! The rows of a matrix in memory that tokens name, as of embeddings and tables of n-grams: read
//! from disk ahead, decoded by the crew, and brought to a GPU.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Gpu, GpuError, Lane};
use crate::matrix::Matrix;
use crate::probes;
use crate::threads::crew;
use rayon::{ScopeFifo, ThreadPool, ThreadPoolBuilder};
use std::sync::LazyLock;

/// Threads that read rows ahead, more than the CPU has cores, as they wait for the disk.
const READERS: usize = 64;

/// The most rows one read-ahead job reads in turn.
const ROWS_A_READ: usize = 64;

/// Jobs of a look-up for each thread of the crew, so that none waits long for the last.
const JOBS_A_THREAD: usize = 16;

/// The threads that read rows ahead of the layers, on the CPUs of the thread that first asks for
/// them.
static READ_AHEAD: LazyLock<ThreadPool> = LazyLock::new(|| {
    let builder = ThreadPoolBuilder::new().num_threads(READERS);
    builder
        .thread_name(|i| format!("read-rows-{i}"))
        // The thread that runs the layers takes the CPUs first, as reads ahead can wait.
        .start_handler(|_| {
            // SAFETY: setpriority only lowers the calling thread's own priority.
            unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 19) };
        })
        .build()
        .expect("the read-ahead threads start")
});

/// Starts the threads of [`reading_ahead`], so that a caller that later keeps to one CPU leaves
/// them the others.
pub fn start_readers() {
    LazyLock::force(&READ_AHEAD);
}

/// The rows tokens look up in one of a model's tables, a row for each look-up.
#[derive(Clone, Copy, Debug)]
pub struct Lookup<'m> {
    /// Which of the model's tables it is, as traces number them.
    pub index: usize,
    pub table: &'m Matrix<'m>,
    pub rows: &'m [usize],
}

impl Lookup<'_> {
    /// How many values the rows hold.
    #[must_use]
    pub fn values(&self) -> usize {
        self.rows.len() * self.table.cols()
    }

    /// Writes the rows into `out`, one after another.
    ///
    /// # Panics
    ///
    /// When `out` does not hold a row for each look-up, or the table lacks a row.
    pub fn decode(&self, out: &mut [f32]) {
        let Self { index, table, rows } = *self;
        let width = table.cols();
        assert_eq!(out.len(), self.values(), "a row for each look-up");
        probes::look_up_start(index, rows.len());
        let crew = crew();
        let each = rows.len().div_ceil(crew.threads() * JOBS_A_THREAD);
        let jobs = rows
            .chunks(each.max(1))
            .zip(out.chunks_mut(each.max(1) * width));
        crew.for_each(jobs.collect(), |(rows, out): (&[usize], &mut [f32])| {
            for (&row, out) in rows.iter().zip(out.chunks_exact_mut(width)) {
                table.row(row, out);
            }
        });
        probes::look_up_done(index);
    }

    /// The rows on `gpu`, one after another, copied on `lane`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take them.
    ///
    /// # Panics
    ///
    /// As [`Lookup::decode`].
    pub fn on_gpu(&self, gpu: &Gpu, lane: Lane) -> Result<Buffer<f32>, GpuError> {
        let fill = |out: &mut [f32]| self.decode(out);
        match lane {
            Lane::Work => gpu.upload_filled(self.values(), fill),
            Lane::Copies => gpu.copy_filled(self.values(), fill),
        }
    }

    /// Reads the rows' bytes into memory in jobs on `scope`.
    fn read<'s>(self, scope: &ScopeFifo<'s>)
    where
        Self: 's,
    {
        let Self { index, table, rows } = self;
        // A short pass soon reaches the layer that reads them, so its few are read side by side.
        let each = rows.len().div_ceil(READERS).clamp(1, ROWS_A_READ);
        for rows in rows.chunks(each) {
            scope.spawn_fifo(move |_| {
                probes::read_ahead_start(index, rows.len());
                for &row in rows {
                    table.touch_row(row);
                }
                probes::read_ahead_done(index);
            });
        }
    }
}

/// Runs `work` while the rows of `lookups` are read into memory on threads of their own, those of
/// the first first.
pub fn reading_ahead<R>(lookups: &[Lookup], work: impl FnOnce() -> R) -> R {
    READ_AHEAD.in_place_scope_fifo(|scope| {
        // One job queues the reads, as waking the threads takes longer than a layer waits.
        scope.spawn_fifo(|scope| {
            for lookup in lookups {
                lookup.read(scope);
            }
        });
        work()
    })
}
