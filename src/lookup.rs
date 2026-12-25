//! The rows of a matrix in memory that tokens name, as of embeddings and tables of n-grams: read
//! from disk ahead, decoded by the crew, and brought to a GPU and into a model's streams there.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Gpu, GpuError, Lane};
use crate::host;
use crate::matrix::{Matrix, Split, Table};
use crate::probes;
use crate::rows::RowKernels;
use crate::threads::crew;
use crate::tokens::TokenId;
use rayon::{ScopeFifo, ThreadPool, ThreadPoolBuilder};
use std::sync::LazyLock;

/// Threads that read rows ahead, as many as a disk answers at once: they wait for it, mostly.
const READERS: usize = 64;

/// The most pages one read-ahead job reads in turn, beside which handing a thread the job takes
/// little even where memory holds them.
const PAGES_A_READ: usize = 64;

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

/// Writes into `out` the row of `table` that `row` gives for each of `names`, one after another.
fn decode<N: Copy + Sync>(
    table: &Table,
    names: &[N],
    row: impl Fn(N) -> usize + Sync,
    out: &mut [f32],
) {
    let width = table.cols();
    assert_eq!(out.len(), names.len() * width, "a row for each name");
    let decode = |(names, out): (&[N], &mut [f32])| {
        for (&name, out) in names.iter().zip(out.chunks_exact_mut(width)) {
            table.row(row(name), out);
        }
    };
    // TODO: time look-ups cut by `Split::cut`, as products are.
    let each = Split::decoding(table, names.len());
    // A single task is done sooner than the crew wakes.
    if names.len() <= each {
        return decode((names, out));
    }
    let tasks = names.chunks(each).zip(out.chunks_mut(each * width));
    crew().for_each(tasks.collect(), decode);
}

/// The row of `token` in a matrix with a row for each token of the vocabulary.
fn row_of(token: TokenId) -> usize {
    token.0 as usize
}

/// The rows of `embedding` that embed `tokens`, one after another.
///
/// # Panics
///
/// When the matrix lacks the row of a token.
#[must_use]
pub fn embeddings(embedding: &Matrix, tokens: &[TokenId]) -> Vec<f32> {
    let mut rows = vec![0.0; tokens.len() * embedding.cols()];
    decode(&embedding.table(), tokens, row_of, &mut rows);
    rows
}

/// [`embeddings`] on `gpu`.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot hold or take them.
///
/// # Panics
///
/// As [`embeddings`].
pub fn embeddings_on_gpu(
    gpu: &Gpu,
    embedding: &Matrix,
    tokens: &[TokenId],
) -> Result<Buffer<f32>, GpuError> {
    gpu.upload_filled(tokens.len() * embedding.cols(), |out| {
        decode(&embedding.table(), tokens, row_of, out);
    })
}

/// The streams `tokens` enter a model of `copies` hyper-connected streams a token with, on the GPU
/// of `kernels`: each token's row of `embedding` in each of its streams.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot hold or take them.
///
/// # Panics
///
/// As [`embeddings`].
pub fn streams_on_gpu(
    kernels: &RowKernels,
    embedding: &Matrix,
    tokens: &[TokenId],
    copies: usize,
) -> Result<Buffer<f32>, GpuError> {
    let embedded = embeddings_on_gpu(kernels.gpu, embedding, tokens)?;
    kernels.repeat_rows(&embedded, embedding.cols(), copies)
}

/// The rows tokens look up in one of a model's tables, a row for each look-up.
#[derive(Clone, Copy, Debug)]
pub struct Lookup<'m> {
    /// Which of the model's tables it is, as traces number them.
    pub index: usize,
    pub table: &'m Table<'m>,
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
        probes::look_up_start(index, rows.len());
        decode(table, rows, |row| row, out);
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
        let pages = (table.bytes().len() / table.rows().max(1)).div_ceil(host::page());
        let most = (PAGES_A_READ / pages.max(1)).max(1);
        // A short pass soon reaches the layer that reads them, so its few are read side by side.
        let each = rows.len().div_ceil(READERS).clamp(1, most);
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

/// The rows that the layers of a pass look up, on a GPU, each layer's copied ahead of it.
pub struct LookedUp<'m> {
    gpu: &'m Gpu,
    lane: Lane,
    /// By layer, what it looks up, until its copy is queued.
    lookups: Vec<Option<Lookup<'m>>>,
    /// By layer, the rows whose copy is queued.
    rows: Vec<Option<Buffer<f32>>>,
}

impl<'m> LookedUp<'m> {
    /// For layers that look up `lookups`, whose rows go to `gpu` on `lane`.
    pub fn new(
        gpu: &'m Gpu,
        lane: Lane,
        lookups: impl IntoIterator<Item = Option<Lookup<'m>>>,
    ) -> Self {
        let lookups: Vec<_> = lookups.into_iter().collect();
        let rows = lookups.iter().map(|_| None).collect();
        Self {
            gpu,
            lane,
            lookups,
            rows,
        }
    }

    /// Queues the copy of `layer`'s rows, unless it is queued or there are none.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take them.
    pub fn copy(&mut self, layer: usize) -> Result<(), GpuError> {
        if let Some(lookup) = self.lookups.get_mut(layer).and_then(Option::take) {
            self.rows[layer] = Some(lookup.on_gpu(self.gpu, self.lane)?);
        }
        Ok(())
    }

    /// The rows of `layer`, once their copy is queued, where it looks some up.
    pub fn take(&mut self, layer: usize) -> Option<Buffer<f32>> {
        self.rows[layer].take()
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
