//! The rows of a matrix in memory that tokens name, as of embeddings and tables of n-grams: read
//! from disk ahead, decoded by the crew, and brought to a GPU and into a model's streams there.

mod cache;
pub mod given;
pub mod remembered;
#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Bytes, Gpu, GpuError, Lane};
use crate::host;
use crate::matrix::{Matrix, Split, Table};
use crate::model_files::ModelFiles;
use crate::ngram::NgramKey;
use crate::probes;
use crate::rows::RowKernels;
use crate::threads::crew;
use crate::tokens::TokenId;
use cache::Cache;
use given::{Entering, Piece};
use rayon::{ScopeFifo, ThreadPool, ThreadPoolBuilder};
use std::sync::{Arc, LazyLock};

/// Threads that read rows ahead, as many as a disk answers at once: they wait for it, mostly.
const READERS: usize = 64;

/// The most pages one read-ahead job reads in turn, beside which handing a thread the job takes
/// little even where memory holds them.
const PAGES_A_READ: usize = 64;

/// The n-grams looked up at once that are looked for in memory sooner than another thread wakes.
const FEW: usize = 256;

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

/// Has `decode` write into `out`, one after another, what each of `names` stands for: `rows` rows of
/// `table`.
fn decode<N: Copy + Sync>(
    table: &Table,
    names: &[N],
    rows: usize,
    decode: impl Fn(N, &mut [f32]) + Sync,
    out: &mut [f32],
) {
    let width = rows * table.cols();
    assert_eq!(out.len(), names.len() * width, "the rows of each name");
    if names.is_empty() {
        return;
    }
    let decode = |(names, out): (&[N], &mut [f32])| {
        for (&name, out) in names.iter().zip(out.chunks_exact_mut(width)) {
            decode(name, out);
        }
    };
    // TODO: time look-ups cut by `Split::cut`, as products are.
    let each = Split::decoding(table, names.len() * rows).div_ceil(rows);
    // A single task is done sooner than the crew wakes.
    if names.len() <= each {
        return decode((names, out));
    }
    let tasks = names.chunks(each).zip(out.chunks_mut(each * width));
    crew().for_each(tasks.collect(), decode);
}

/// Writes into `out` the row that each of `tokens` enters as: its own in `embedding`, which has one for each
/// token of the vocabulary, or the one given for it.
fn embed(embedding: &Matrix, tokens: Entering, mut out: &mut [f32]) {
    // TODO: have `ModelFiles::read_ahead` bring an embedding that stays in its file (Qwen4, Mistral 5): a token first read waited 0.7 ms for an SSD.
    let table = embedding.table();
    let row = |token: TokenId, out: &mut [f32]| table.row(token.0 as usize, out);
    for Piece { tokens, rows } in tokens.pieces() {
        let here = out.split_off_mut(..tokens.len() * table.cols());
        let here = here.expect("a row for each token");
        match rows {
            Some(rows) => here.copy_from_slice(rows),
            None => decode(&table, tokens, 1, row, here),
        }
    }
}

/// The rows that `tokens` enter a model with this `embedding` as, one after another.
///
/// # Panics
///
/// When the matrix lacks the row of a token, or a given row is not as wide as its own.
#[must_use]
pub fn embeddings(embedding: &Matrix, tokens: Entering) -> Vec<f32> {
    let mut rows = vec![0.0; tokens.count() * embedding.cols()];
    embed(embedding, tokens, &mut rows);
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
    tokens: Entering,
) -> Result<Buffer<f32>, GpuError> {
    gpu.upload_filled(tokens.count() * embedding.cols(), |out| {
        embed(embedding, tokens, out);
    })
}

/// The streams `tokens` enter a model of `copies` hyper-connected streams a token with, on the GPU
/// of `kernels`: the row it enters as, by `embedding` or given, in each of its streams.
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
    tokens: Entering,
    copies: usize,
) -> Result<Buffer<f32>, GpuError> {
    let embedded = embeddings_on_gpu(kernels.gpu, embedding, tokens)?;
    kernels.repeat_rows(&embedded, embedding.cols(), copies)
}

/// A table whose rows a model looks up by number, such as those of its n-grams.
#[derive(Debug)]
pub struct LookupTable<'a> {
    table: Table<'a>,
    /// How many rows an n-gram reads.
    heads: usize,
    /// Whether passes read their rows of it from disk.
    on_disk: bool,
    /// The rows of the n-grams that text often has, where the table is on disk.
    cache: Option<Arc<Cache>>,
    /// What each head of each length of n-grams adds to the rows it reads, where it adds something.
    biases: Vec<f32>,
}

impl<'a> LookupTable<'a> {
    /// The rows of `table`, `heads` for each n-gram, on disk until [`settle`] finds memory for them.
    #[must_use]
    pub fn new(table: Table<'a>, heads: usize) -> Self {
        Self {
            table,
            heads,
            on_disk: true,
            cache: None,
            biases: Vec::new(),
        }
    }

    /// The table, to whose rows each head adds its part of `biases`: a row for each length of n-grams, from the
    /// shortest, and head.
    #[must_use]
    pub fn with_biases(self, biases: Vec<f32>) -> Self {
        Self { biases, ..self }
    }

    /// How many values a row holds.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.table.cols()
    }

    /// Whether passes read their rows of it from disk, best ahead of the layer that needs them.
    #[must_use]
    pub fn on_disk(&self) -> bool {
        self.on_disk
    }

    /// Reads `row` of the table, row `at` of the n-gram of `key`, into memory.
    fn bring(&self, key: NgramKey, at: usize, row: usize) {
        self.table.touch_row(row);
        if let Some(cache) = &self.cache {
            cache.fill(key, at, self.table.row_bytes(row));
        }
    }

    /// Writes into `out` the `rows` that the n-gram of `key` reads, one after another, with their heads' biases.
    fn decode(&self, key: NgramKey, rows: &[usize], out: &mut [f32]) {
        self.decode_rows(key, rows, out);
        if !self.biases.is_empty() {
            let biases = &self.biases[usize::from(key.length) * out.len()..][..out.len()];
            for (value, bias) in out.iter_mut().zip(biases) {
                *value += bias;
            }
        }
    }

    /// Decodes into `out` the `rows` that the n-gram of `key` reads, one after another.
    fn decode_rows(&self, key: NgramKey, rows: &[usize], out: &mut [f32]) {
        let (table, width) = (&self.table, self.table.cols());
        let held = |bytes: &[u8]| {
            let bytes = bytes.chunks_exact(table.row_len());
            for (bytes, out) in bytes.zip(out.chunks_exact_mut(width)) {
                table.decode_row(bytes, out);
            }
        };
        if (self.cache.as_ref()).is_some_and(|cache| cache.read(key, held)) {
            return;
        }
        for (&row, out) in rows.iter().zip(out.chunks_exact_mut(width)) {
            table.row(row, out);
        }
    }
}

/// Starts to read `tables`, all that a model in `files` looks rows up in, into memory beside its load,
/// where [`settle`] would find memory for them were the rest of the files in memory too.
pub fn begin<'t, 'a: 't>(
    files: &ModelFiles,
    tables: impl IntoIterator<Item = &'t mut LookupTable<'a>>,
) {
    begin_in(host::available(), files, tables);
}

/// [`begin`] with `free` bytes of memory.
fn begin_in<'t, 'a: 't>(
    free: Option<Bytes>,
    files: &ModelFiles,
    tables: impl IntoIterator<Item = &'t mut LookupTable<'a>>,
) {
    let mut tables: Vec<_> = tables.into_iter().collect();
    let rest = files.size().0.saturating_sub(size(&tables));
    let free = free.map(|free| Bytes(free.0.saturating_sub(rest)));
    read_where_they_fit(free, files, &mut tables);
}

/// The bytes that `tables` take together.
fn size(tables: &[&mut LookupTable]) -> usize {
    tables.iter().map(|its| its.table.bytes().len()).sum()
}

/// Has threads read `tables` into memory where they take at most half of the `free` bytes.
fn read_where_they_fit(free: Option<Bytes>, files: &ModelFiles, tables: &mut [&mut LookupTable]) {
    let bytes = size(tables);
    if free.is_some_and(|free| bytes <= free.0 / 2) {
        for its in tables {
            its.on_disk = files.read_ahead(its.table.bytes()).is_none();
        }
    }
}

/// Reads those of `tables`, all that a model in `files` looks rows up in, that [`begin`] left on disk
/// into memory beside its work, where they take at most half of what is free. Elsewhere they stay on
/// disk but for the rows that text often reads, and the threads of [`reading_ahead`] start, so that a
/// caller that later keeps to one CPU leaves them the others.
pub fn settle<'t, 'a: 't>(
    files: &ModelFiles,
    tables: impl IntoIterator<Item = &'t mut LookupTable<'a>>,
) {
    settle_in(host::available(), files, tables);
}

/// [`settle`] with `free` bytes of memory.
fn settle_in<'t, 'a: 't>(
    free: Option<Bytes>,
    files: &ModelFiles,
    tables: impl IntoIterator<Item = &'t mut LookupTable<'a>>,
) {
    let mut tables: Vec<_> = tables.into_iter().filter(|its| its.on_disk).collect();
    let bytes = size(&tables);
    if bytes == 0 {
        return;
    }
    read_where_they_fit(free, files, &mut tables);
    if tables.iter().any(|its| its.on_disk) {
        let gib = bytes >> 30;
        tracing::info!("tables of {gib} GiB stay on disk but for the rows that text often reads");
        let left = (tables.iter_mut()).filter(|its| its.on_disk && its.heads <= cache::MOST_ROWS);
        let caches: Vec<_> = left
            .map(|its| {
                let cache = Arc::new(Cache::new(its.table.row_len(), its.heads));
                Arc::clone(its.cache.insert(cache))
            })
            .collect();
        cache::follow_memory(&caches, free);
        LazyLock::force(&READ_AHEAD);
    }
}

/// The rows tokens look up in one of a model's tables, a row for each look-up.
#[derive(Clone, Copy, Debug)]
pub struct Lookup<'m> {
    /// Which of the model's tables it is, as traces number them.
    pub index: usize,
    pub table: &'m LookupTable<'m>,
    pub rows: &'m [usize],
    /// The n-grams that read the rows, each an equal share of them in turn; rows of none are zeros.
    pub keys: &'m [Option<NgramKey>],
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
        let Self { index, table, .. } = *self;
        probes::look_up_start(index, self.rows.len());
        let ngrams: Vec<_> = self.ngrams().collect();
        let rows = |(key, rows): (Option<NgramKey>, &[usize]), out: &mut [f32]| match key {
            Some(key) => table.decode(key, rows, out),
            None => out.fill(0.0),
        };
        decode(&table.table, &ngrams, table.heads, rows, out);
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

    /// Each n-gram's key and rows.
    fn ngrams(&self) -> impl Iterator<Item = (Option<NgramKey>, &[usize])> {
        let rows = self.rows.chunks_exact(self.table.heads);
        self.keys.iter().copied().zip(rows)
    }

    /// The rows to read from disk, by their places among [`Lookup::rows`]: those of the n-grams that are
    /// not in memory. Counts a read of each n-gram.
    fn missing(&self) -> Vec<usize> {
        let heads = self.table.heads;
        let lacks =
            |key: NgramKey| (self.table.cache.as_ref()).is_none_or(|cache| cache.claim(key));
        let ngrams = (self.keys.iter().enumerate()).filter(|&(_, key)| key.is_some_and(lacks));
        ngrams
            .flat_map(|(at, _)| at * heads..(at + 1) * heads)
            .collect()
    }

    /// Reads the rows at `places` among its own into memory in jobs on `scope`.
    fn read<'s>(self, places: &[usize], scope: &ScopeFifo<'s>)
    where
        Self: 's,
    {
        let Self { index, table, .. } = self;
        let pages = table.table.row_len().div_ceil(host::page());
        let most = (PAGES_A_READ / pages.max(1)).max(1);
        // A short pass soon reaches the layer that reads them, so its few are read side by side.
        let each = places.len().div_ceil(READERS).clamp(1, most);
        for places in places.chunks(each) {
            let places = places.to_vec();
            scope.spawn_fifo(move |_| {
                probes::read_ahead_start(index, places.len());
                for at in places {
                    if let Some(key) = self.keys[at / table.heads] {
                        table.bring(key, at % table.heads, self.rows[at]);
                    }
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

/// Runs `work` while the rows of `lookups` that are not in memory are read into it on threads of their
/// own, those of the first first.
pub fn reading_ahead<R>(lookups: &[Lookup], work: impl FnOnce() -> R) -> R {
    let ngrams: usize = lookups.iter().map(|lookup| lookup.keys.len()).sum();
    let known: Option<Vec<_>> =
        (ngrams <= FEW).then(|| lookups.iter().map(Lookup::missing).collect());
    if known
        .as_ref()
        .is_some_and(|known| known.iter().all(Vec::is_empty))
    {
        return work();
    }
    // TODO: time a whole pass whose rows all come from the drive, the usual case of a table on disk: a token's 48 rows take 5.03 ms from NVMe drives under ZFS (DeepSeek 1214, look-ups alone).
    READ_AHEAD.in_place_scope_fifo(|scope| {
        // One job queues the reads, as waking the threads takes longer than a layer waits.
        scope.spawn_fifo(move |scope| match known {
            Some(known) => {
                for (lookup, missing) in lookups.iter().zip(known) {
                    lookup.read(&missing, scope);
                }
            }
            None => {
                for lookup in lookups {
                    lookup.read(&lookup.missing(), scope);
                }
            }
        });
        work()
    })
}
