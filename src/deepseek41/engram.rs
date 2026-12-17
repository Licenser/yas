//! The engram: hashes the n-grams that end at each token into rows of a table, and adds what
//! those rows hold to each copy of the residual stream, as far as the copy matches it.

#[cfg(test)]
mod tests;

use crate::deepseek41::config::Config;
use crate::deepseek41::kernels::{COPIES, Kernels};
use crate::gpu::{Buffer, Gpu, GpuError, Lane};
use crate::matrix::Matrix;
use crate::ngram::Hashes;
use crate::ops::{mean_square, sigmoid};
use crate::probes;
use crate::rows::THREADS;
use crate::threads::crew;
use crate::weights::Weights;
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::{LazyLock, OnceLock};

/// Threads that read the tables' rows ahead, more than the CPU has cores, as they wait for the disk.
const READERS: usize = 64;

/// The most rows one read-ahead job reads in turn.
const ROWS_A_READ: usize = 64;

/// Jobs of a look-up for each thread of the crew, so that none waits long for the last.
const LOOK_UPS_A_THREAD: usize = 16;

/// The threads that read the tables' rows ahead of the layers, on the CPUs of the thread that first
/// asks for them.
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

/// The weights of one layer's engram.
#[derive(Debug)]
pub struct EngramWeights<'a> {
    /// The rows the n-grams hash to.
    pub table: Matrix<'a>,
    /// Turns a token's rows into a key per copy of the stream and a value the copies share.
    pub kv: Weights<'a>,
    /// Weighs how well each copy matches its key, per copy and value.
    pub gate: Vec<f32>,
}

/// One layer's engram.
#[derive(Debug)]
pub struct Engram<'a> {
    table: Matrix<'a>,
    kv: Weights<'a>,
    /// How much each copy's match with its key counts, per copy and value.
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
    /// Layer `layer`'s engram. Starts the threads that read its rows ahead, so a caller that later
    /// keeps to one CPU leaves them the others.
    ///
    /// # Panics
    ///
    /// When the layer has no engram or the weights do not fit `config`'s sizes.
    #[must_use]
    pub fn new(weights: EngramWeights<'a>, config: &Config, layer: usize) -> Self {
        let EngramWeights { table, kv, gate } = weights;
        let sizes = config.engram.as_ref().expect("a model with an engram");
        assert!(config.layers[layer].engram, "layer {layer} has no engram");
        let copies = config.hyper.copies;
        assert_eq!(table.cols(), sizes.head_dim, "table: {table:?}");
        let looked_up = (sizes.max_ngram - 1) * sizes.heads * sizes.head_dim;
        let kv_rows = (copies + 1) * config.dim;
        assert!(kv.cols() == looked_up && kv.rows() == kv_rows, "kv: {kv:?}");
        assert_eq!(gate.len(), copies * config.dim, "gate");
        #[expect(clippy::cast_precision_loss, reason = "model widths are small")]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference scales in f32"
        )]
        let scale = (config.dim as f64).powf(-0.5) as f32;
        LazyLock::force(&READ_AHEAD);
        Self {
            table,
            kv,
            weight: gate,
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
            hashes.tokens() * self.weight.len(),
            "a stream per token"
        );
        let mut kv = vec![0.0; hashes.tokens() * self.kv.rows()];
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
            hashes.tokens() * self.weight.len(),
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
                u32::try_from(hashes.tokens()).expect("tokens fit in u32"),
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = gpu.launcher(&kernels.functions.engram_gate);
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
        let crew = crew();
        let each = rows.len().div_ceil(crew.threads() * LOOK_UPS_A_THREAD);
        let tasks = rows.chunks(each).zip(out.chunks_mut(each * width));
        crew.for_each(tasks.collect(), |(rows, out): (&[usize], &mut [f32])| {
            for (&row, out) in rows.iter().zip(out.chunks_exact_mut(width)) {
                self.table.row(row, out);
            }
        });
        probes::look_up_done(self.index);
    }

    /// Reads the table's rows that the tokens of `hashes` look up into memory, in jobs on `scope`.
    fn read_ahead<'s>(&'s self, hashes: &'s Hashes, scope: &rayon::ScopeFifo<'s>) {
        let rows = hashes.layer(self.index);
        // A short pass reaches its first engram soon, so its few rows are read side by side.
        let each = rows.len().div_ceil(READERS).clamp(1, ROWS_A_READ);
        for rows in rows.chunks(each) {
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
