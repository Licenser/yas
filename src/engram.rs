//! The engram: hashes the n-grams that end at each token into rows of a table, and adds what
//! those rows hold to each copy of the residual stream, as far as the copy matches it.

pub(crate) mod load;
#[cfg(test)]
mod tests;

use crate::gpu::per_gpu::PerGpu;
use crate::gpu::{Buffer, GpuError, Slice};
use crate::lookup::{Lookup, LookupTable};
use crate::matrix::Table;
use crate::ngram::Hashes;
use crate::ops::{mean_square, sigmoid};
use crate::rows::{Match, Ngrams, RowKernels};
use crate::tokens::TokenId;
use crate::weights::Weights;

/// The smallest magnitude the gate's signed square root takes, as the reference trains with.
const GATE_FLOOR: f32 = 1e-6;

/// The engram: n-gram hash lookups added to the stream at some layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramSizes {
    /// The longest n-gram hashed; each position hashes the 2-grams up to it.
    pub max_ngram: usize,
    /// Hash heads per n-gram size.
    pub heads: usize,
    /// Width of one looked-up row.
    pub head_dim: usize,
    /// The token that fills n-gram slots before the sequence starts.
    pub pad: TokenId,
}

impl EngramSizes {
    /// The rows a token looks up in a layer's table.
    #[must_use]
    pub fn cols(&self) -> usize {
        (self.max_ngram - 1) * self.heads
    }

    /// The floats of the rows a token looks up in a layer's table.
    #[must_use]
    pub fn width(&self) -> usize {
        self.cols() * self.head_dim
    }
}

/// The residual streams that an engram adds to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Copies {
    /// The copies of a token's stream.
    pub count: usize,
    /// The width of each.
    pub dim: usize,
    pub norm_eps: f32,
}

/// The weights of one layer's engram.
#[derive(Debug)]
pub struct EngramWeights<'a> {
    /// The rows the n-grams hash to.
    pub table: Table<'a>,
    /// Turns a token's rows into a key per copy of the stream and a value the copies share.
    pub kv: Weights<'a>,
    /// Weighs how well each copy matches its key, per copy and value.
    pub gate: Vec<f32>,
}

/// One layer's engram.
#[derive(Debug)]
pub struct Engram<'a> {
    table: LookupTable<'a>,
    kv: Weights<'a>,
    /// How much each copy's match with its key counts, per copy and value.
    weight: Vec<f32>,
    /// `weight` on each GPU, copied there at first use.
    weight_on_gpu: PerGpu<Buffer<f32>>,
    /// Which engram layer of the hashes this one reads.
    index: usize,
    copies: usize,
    norm_eps: f32,
    scale: f32,
}

impl<'a> Engram<'a> {
    /// The engram of `sizes` that is the model's `index`-th, over the streams of `copies`.
    ///
    /// # Panics
    ///
    /// When the weights do not fit `sizes` or `copies`.
    #[must_use]
    pub fn new(
        weights: EngramWeights<'a>,
        sizes: &EngramSizes,
        copies: Copies,
        index: usize,
    ) -> Self {
        let EngramWeights { table, kv, gate } = weights;
        let Copies {
            count,
            dim,
            norm_eps,
        } = copies;
        assert_eq!(table.cols(), sizes.head_dim, "table: {table:?}");
        let kv_rows = (count + 1) * dim;
        assert!(
            kv.cols() == sizes.width() && kv.rows() == kv_rows,
            "kv: {kv:?}"
        );
        assert_eq!(gate.len(), count * dim, "gate");
        #[expect(clippy::cast_precision_loss, reason = "model widths are small")]
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the reference scales in f32"
        )]
        let scale = (dim as f64).powf(-0.5) as f32;
        Self {
            table: LookupTable::new(table, sizes.heads),
            kv,
            weight: gate,
            weight_on_gpu: PerGpu::default(),
            index,
            copies: count,
            norm_eps,
            scale,
        }
    }

    /// The table it looks its rows up in.
    pub fn table_mut(&mut self) -> &mut LookupTable<'a> {
        &mut self.table
    }

    /// The table it looks its rows up in, for whoever only reads it.
    #[must_use]
    pub fn table(&self) -> &LookupTable<'a> {
        &self.table
    }

    /// Whether its table's rows are read from disk.
    #[must_use]
    pub fn on_disk(&self) -> bool {
        self.table.on_disk()
    }

    /// The matrix the engram multiplies its rows with.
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
        let lookup = self.lookup(hashes);
        let mut looked_up = vec![0.0; lookup.values()];
        lookup.decode(&mut looked_up);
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

    /// The floats of the rows a token looks up.
    #[must_use]
    pub fn width(&self) -> usize {
        self.kv.cols()
    }

    /// The table's rows each token of `hashes` looks up, side by side.
    #[must_use]
    pub fn lookup<'m>(&'m self, hashes: &'m Hashes) -> Lookup<'m> {
        Lookup {
            index: self.index,
            table: &self.table,
            rows: hashes.layer(self.index),
            keys: hashes.keys(self.index),
        }
    }

    /// [`Engram::apply`] on the GPU of `kernels`, to `streams` there, of the rows `looked_up` holds of
    /// [`Engram::lookup`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `streams` is not a stream of each copy for each token whose rows were looked up.
    pub fn apply_on_gpu(
        &self,
        kernels: &RowKernels,
        looked_up: &Slice<f32>,
        streams: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        assert_eq!(
            streams.len() * self.kv.cols(),
            looked_up.len() * self.weight.len(),
            "a stream per token"
        );
        let weight = (self.weight_on_gpu).get(gpu.ordinal(), || gpu.upload(&self.weight))?;
        let keys_and_values = self.kv.apply_on_gpu(gpu, looked_up)?;
        let ngrams = Ngrams {
            keys: keys_and_values.slice(..),
            key_stride: self.kv.rows(),
            values: keys_and_values.slice(self.weight.len()..),
            value_stride: self.kv.rows(),
        };
        let scale = self.scale;
        let by = Match::Weighed { weight, scale };
        kernels.add_ngrams(&ngrams, by, streams, self.copies, self.norm_eps)
    }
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
