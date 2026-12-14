//! The engram: hashes the n-grams that end at each token into rows of a table, and adds what
//! those rows hold to each copy of the residual stream, as far as the copy matches it.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::{Config, EngramSizes};
use crate::deepseek41::kernels::{COPIES, Kernels, THREADS};
use crate::gpu::{Buffer, Gpu, GpuError, Lane};
use crate::matrix::Matrix;
use crate::ops::{mean_square, sigmoid};
use crate::probes;
use crate::tokens::TokenId;
use crate::weights::Weights;
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::{LazyLock, OnceLock};

/// Threads that read the tables' rows ahead, more than the CPU has cores, as they wait for the disk.
const READERS: usize = 64;

/// Rows one read-ahead job reads in turn.
const ROWS_A_READ: usize = 64;

/// The threads that read the tables' rows ahead of the layers.
static READ_AHEAD: LazyLock<ThreadPool> = LazyLock::new(|| {
    let builder = ThreadPoolBuilder::new().num_threads(READERS);
    builder
        .thread_name(|i| format!("engram-{i}"))
        // The thread that runs the layers takes the CPUs first, as reads ahead can wait.
        .start_handler(|_| {
            // SAFETY: setpriority only lowers the calling thread's own priority.
            unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 19) };
        })
        .build()
        .expect("the read-ahead threads start")
});

/// The smallest magnitude the gate's signed square root takes, as the reference trains with.
const GATE_FLOOR: f32 = 1e-6;

/// The tables that turn n-grams into rows of each engram layer's table.
#[derive(Clone, Debug)]
pub struct HashTables {
    /// Each token's id among the tokens that normalize alike.
    pub token_map: Vec<u32>,
    /// Per engram layer, an odd multiplier per token of the longest n-gram.
    pub multipliers: Vec<i64>,
    /// Per engram layer, n-gram length and head: how many rows its range holds.
    pub primes: Vec<i64>,
    /// Per engram layer, n-gram length and head: the first row of its range.
    pub offsets: Vec<i64>,
}

/// Hashes the n-grams that end at each token into the rows each engram layer reads.
#[derive(Debug)]
pub struct NgramHash {
    tables: HashTables,
    /// The id that stands in for tokens before the sequence starts.
    pad: i64,
    max_ngram: usize,
    heads: usize,
    layers: usize,
}

/// The ids of a sequence's last tokens, oldest first, as far back as the longest n-gram reaches.
#[derive(Clone, Debug, Default)]
pub struct Lookback(Vec<i64>);

/// The rows each engram layer reads for a chunk's tokens.
#[derive(Clone, Debug)]
pub struct Hashes {
    /// Per engram layer, per token, a row per n-gram length and head.
    rows: Vec<usize>,
    tokens: usize,
    cols: usize,
}

impl Hashes {
    /// The rows engram layer `index` reads, `cols` per token.
    fn layer(&self, index: usize) -> &[usize] {
        let width = self.tokens * self.cols;
        &self.rows[index * width..(index + 1) * width]
    }
}

impl NgramHash {
    /// A hasher over `tables`, laid out for `sizes`.
    ///
    /// # Panics
    ///
    /// When the tables do not fit `sizes` or each other.
    #[must_use]
    pub fn new(tables: HashTables, sizes: &EngramSizes) -> Self {
        let max_ngram = sizes.max_ngram;
        let layers = tables.multipliers.len() / max_ngram;
        let cols = (max_ngram - 1) * sizes.heads;
        assert!(
            layers > 0 && tables.multipliers.len() == layers * max_ngram,
            "multipliers"
        );
        assert_eq!(tables.primes.len(), layers * cols, "primes");
        assert_eq!(tables.offsets.len(), layers * cols, "offsets");
        assert!(tables.primes.iter().all(|p| *p > 0), "primes");
        assert!(tables.offsets.iter().all(|o| *o >= 0), "offsets");
        let pad = tables.token_map[sizes.pad.0 as usize];
        Self {
            tables,
            pad: i64::from(pad),
            max_ngram,
            heads: sizes.heads,
            layers,
        }
    }

    /// How many rows engram layer `index`'s table needs to hold every row its hashes reach.
    ///
    /// # Panics
    ///
    /// When `index` is not one of the tables' engram layers.
    #[must_use]
    pub fn reach(&self, index: usize) -> usize {
        let cols = (self.max_ngram - 1) * self.heads;
        let primes = &self.tables.primes[index * cols..][..cols];
        let offsets = &self.tables.offsets[index * cols..][..cols];
        let ends = primes
            .iter()
            .zip(offsets)
            .map(|(p, o)| p.saturating_add(*o));
        usize::try_from(ends.max().unwrap_or(0)).expect("rows are non-negative")
    }

    /// Moves `lookback` on past `tokens`, as [`NgramHash::hash`] does.
    pub fn follow(&self, tokens: &[TokenId], lookback: &mut Lookback) {
        for token in tokens {
            self.push(lookback, i64::from(self.tables.token_map[token.0 as usize]));
        }
    }

    /// Adds `id` to `lookback` as the newest, keeping the ids of the longest n-gram's earlier
    /// tokens.
    fn push(&self, lookback: &mut Lookback, id: i64) {
        lookback.0.push(id);
        if lookback.0.len() == self.max_ngram {
            lookback.0.remove(0);
        }
    }

    /// The rows of the n-grams that end at each of `tokens`, which follow those in `lookback`;
    /// the tokens join `lookback`.
    ///
    /// # Panics
    ///
    /// When a token is outside the vocabulary.
    #[must_use]
    pub fn hash(&self, tokens: &[TokenId], lookback: &mut Lookback) -> Hashes {
        let cols = (self.max_ngram - 1) * self.heads;
        let mut rows = vec![0; self.layers * tokens.len() * cols];
        let mut ngram = vec![0; self.max_ngram];
        for (t, token) in tokens.iter().enumerate() {
            ngram[0] = i64::from(self.tables.token_map[token.0 as usize]);
            let earlier = &lookback.0;
            for (back, id) in ngram.iter_mut().enumerate().skip(1) {
                *id = earlier
                    .len()
                    .checked_sub(back)
                    .map_or(self.pad, |i| earlier[i]);
            }
            for layer in 0..self.layers {
                let out = (layer * tokens.len() + t) * cols;
                self.rows_of(layer, &ngram, &mut rows[out..out + cols]);
            }
            self.push(lookback, ngram[0]);
        }
        Hashes {
            rows,
            tokens: tokens.len(),
            cols,
        }
    }

    /// The rows engram layer `layer` reads for `ngram`, the ids of a token and of those before it,
    /// newest first: per n-gram length, a row per head.
    fn rows_of(&self, layer: usize, ngram: &[i64], out: &mut [usize]) {
        let cols = out.len();
        let multipliers = &self.tables.multipliers[layer * self.max_ngram..][..self.max_ngram];
        let primes = &self.tables.primes[layer * cols..][..cols];
        let offsets = &self.tables.offsets[layer * cols..][..cols];
        let per_length = out
            .chunks_exact_mut(self.heads)
            .zip(primes.chunks_exact(self.heads))
            .zip(offsets.chunks_exact(self.heads));
        let mut rolling = ngram[0].wrapping_mul(multipliers[0]);
        for (((out, primes), offsets), (id, multiplier)) in
            per_length.zip(ngram.iter().zip(multipliers).skip(1))
        {
            // Each token further back makes `rolling` the hash of an n-gram one longer.
            rolling ^= id.wrapping_mul(*multiplier);
            for ((row, prime), offset) in out.iter_mut().zip(primes).zip(offsets) {
                *row = usize::try_from(rolling.rem_euclid(*prime) + offset)
                    .expect("rows are non-negative");
            }
        }
    }
}

/// The weights of one layer's engram.
#[derive(Debug)]
pub struct EngramWeights<'a> {
    /// The rows the n-grams hash to.
    pub table: Matrix<'a>,
    /// Turns a token's rows into a key per copy of the stream and a value the copies share.
    pub kv: Weights<'a>,
    /// Weigh how well each copy matches its key, per value; only their product counts.
    pub q: Vec<f32>,
    pub k: Vec<f32>,
}

/// One layer's engram.
#[derive(Debug)]
pub struct Engram<'a> {
    table: Matrix<'a>,
    kv: Weights<'a>,
    /// The product of the two match weights, per copy and value.
    weight: Vec<f32>,
    /// `weight` on the GPU, copied there at first use.
    weight_on_gpu: OnceLock<Buffer<f32>>,
    /// Which engram layer of the hashes this one reads.
    index: usize,
    copies: usize,
    norm_eps: f32,
    scale: f32,
}

impl<'a> Engram<'a> {
    /// Layer `layer`'s engram.
    ///
    /// # Panics
    ///
    /// When the layer has no engram or the weights do not fit `config`'s sizes.
    #[must_use]
    pub fn new(weights: EngramWeights<'a>, config: &Config, layer: usize) -> Self {
        let EngramWeights { table, kv, q, k } = weights;
        let sizes = config.engram.as_ref().expect("a model with an engram");
        assert!(config.layers[layer].engram, "layer {layer} has no engram");
        let copies = config.hyper.copies;
        assert_eq!(table.cols(), sizes.head_dim, "table: {table:?}");
        let looked_up = (sizes.max_ngram - 1) * sizes.heads * sizes.head_dim;
        let kv_rows = (copies + 1) * config.dim;
        assert!(kv.cols() == looked_up && kv.rows() == kv_rows, "kv: {kv:?}");
        assert_eq!(q.len(), copies * config.dim, "q");
        assert_eq!(k.len(), copies * config.dim, "k");
        let weight = q.into_iter().zip(k).map(|(q, k)| q * k).collect();
        #[expect(clippy::cast_precision_loss, reason = "model widths are small")]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference scales in f32"
        )]
        let scale = (config.dim as f64).powf(-0.5) as f32;
        Self {
            table,
            kv,
            weight,
            weight_on_gpu: OnceLock::new(),
            index: config.layers[..layer].iter().filter(|l| l.engram).count(),
            copies,
            norm_eps: config.norm_eps,
            scale,
        }
    }

    /// The matrix the engram multiplies its rows with; the table stays in the model's file.
    pub fn weights_mut(&mut self) -> &mut Weights<'a> {
        &mut self.kv
    }

    /// Adds the value each token's rows hold to each copy of its residual `stream`, gated by how
    /// well the copy matches the rows' key for it.
    ///
    /// # Panics
    ///
    /// When `stream` is not a copy of each copy for each token of `hashes`.
    pub fn apply(&self, hashes: &Hashes, stream: &mut [f32]) {
        let mut looked_up = vec![0.0; hashes.layer(self.index).len() * self.table.cols()];
        self.look_up(hashes, &mut looked_up);
        let dim = self.weight.len() / self.copies;
        assert_eq!(
            stream.len(),
            hashes.tokens * self.weight.len(),
            "a stream per token"
        );
        let mut kv = vec![0.0; hashes.tokens * self.kv.rows()];
        self.kv.apply(&looked_up, &mut kv);
        let per_token = stream
            .chunks_exact_mut(self.weight.len())
            .zip(kv.chunks_exact(self.kv.rows()));
        for (copies, kv) in per_token {
            let (keys, value) = kv.split_at(self.weight.len());
            let per_copy = copies
                .chunks_exact_mut(dim)
                .zip(keys.chunks_exact(dim))
                .zip(self.weight.chunks_exact(dim));
            for ((copy, key), weight) in per_copy {
                let gate = self.gate(copy, key, weight);
                for (x, v) in copy.iter_mut().zip(value) {
                    *x += gate * v;
                }
            }
        }
    }

    /// The table's rows each token of `hashes` looks up, side by side, on `gpu`, copied on `lane`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take them.
    pub fn look_up_on_gpu(
        &self,
        gpu: &Gpu,
        hashes: &Hashes,
        lane: Lane,
    ) -> Result<Buffer<f32>, GpuError> {
        let len = hashes.layer(self.index).len() * self.table.cols();
        let fill = |out: &mut [f32]| self.look_up(hashes, out);
        match lane {
            Lane::Work => gpu.upload_filled(len, fill),
            Lane::Copies => gpu.copy_filled(len, fill),
        }
    }

    /// [`Engram::apply`] on the GPU of `kernels`, to `streams` there, of the rows `looked_up`
    /// holds from [`Engram::look_up_on_gpu`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the streams have other than [`COPIES`] copies, or `streams` is not a stream for each
    /// token of `hashes`.
    pub fn apply_on_gpu(
        &self,
        kernels: &Kernels,
        hashes: &Hashes,
        looked_up: &CudaSlice<f32>,
        streams: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        assert_eq!(self.copies, COPIES, "the kernels' copies");
        assert_eq!(
            streams.len(),
            hashes.tokens * self.weight.len(),
            "a stream per token"
        );
        let keys_and_values = self.kv.apply_on_gpu(gpu, looked_up)?;
        let weight = (self.weight_on_gpu)
            .get_or_init(|| gpu.upload(&self.weight).expect("the GPU holds the weight"));
        let dim = self.weight.len() / self.copies;
        let n = i32::try_from(dim).expect("rows fit in i32");
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(COPIES).expect("copies fit in u32"),
                u32::try_from(hashes.tokens).expect("tokens fit in u32"),
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = gpu.launcher(&kernels.engram_gate);
        launch
            .arg(streams)
            .arg(&keys_and_values)
            .arg(weight)
            .arg(&n)
            .arg(&self.norm_eps)
            .arg(&self.scale);
        gpu.timed(c"engram_gate", 0, || {
            // SAFETY: for each copy of each of `hashes.tokens` tokens the kernel reads and writes
            // `dim` floats of its stream, and reads its key, the token's value and `dim` floats of
            // `weight`, all of which the buffers hold.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Writes into `out` the rows each token of `hashes` reads from the table, side by side.
    fn look_up(&self, hashes: &Hashes, out: &mut [f32]) {
        let rows = hashes.layer(self.index);
        let width = self.table.cols();
        assert_eq!(out.len(), rows.len() * width, "a row for each lookup");
        probes::look_up_start(self.index, rows.len());
        (rows.par_iter().zip(out.par_chunks_exact_mut(width)))
            .for_each(|(row, out)| self.table.row(*row, out));
        probes::look_up_done(self.index);
    }

    /// Reads the table's rows that the tokens of `hashes` look up into memory, in jobs on `scope`.
    fn read_ahead<'s>(&'s self, hashes: &'s Hashes, scope: &rayon::ScopeFifo<'s>) {
        for rows in hashes.layer(self.index).chunks(ROWS_A_READ) {
            scope.spawn_fifo(move |_| {
                probes::read_ahead_start(self.index, rows.len());
                for &row in rows {
                    self.table.touch_row(row);
                }
                probes::read_ahead_done(self.index);
            });
        }
    }
}

/// Runs `work` while the rows that `engrams` look up for the tokens of `hashes` are read into
/// memory on threads of their own, the earliest layer's first.
pub fn reading_ahead<R>(engrams: &[&Engram], hashes: &Hashes, work: impl FnOnce() -> R) -> R {
    READ_AHEAD.in_place_scope_fifo(|scope| {
        // One job queues the reads, as waking the threads takes longer than a layer waits.
        scope.spawn_fifo(|scope| {
            for engram in engrams {
                engram.read_ahead(hashes, scope);
            }
        });
        work()
    })
}

impl Engram<'_> {
    /// How much of the value a copy of the stream takes: a sigmoid of its weighted match with
    /// `key`, both normalized.
    fn gate(&self, copy: &[f32], key: &[f32], weight: &[f32]) -> f32 {
        let eps = self.norm_eps;
        let norms = 1.0 / (mean_square(copy) + eps).sqrt() / (mean_square(key) + eps).sqrt();
        let matched: f32 = copy
            .iter()
            .zip(weight)
            .zip(key)
            .map(|((c, w), k)| c * w * k)
            .sum();
        let similarity = matched * norms * self.scale;
        let lifted = similarity.abs().max(GATE_FLOOR).sqrt().copysign(similarity);
        sigmoid(lifted)
    }
}
