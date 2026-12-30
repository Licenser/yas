//! The engram: hashes the n-grams that end at each token into rows of a table, and adds what
//! those rows hold to each copy of the residual stream, as far as the copy matches it.

pub(crate) mod load;
#[cfg(test)]
mod tests;

use crate::gpu::per_gpu::PerGpu;
use crate::gpu::{Buffer, Gpu, GpuError, INT8_GROUP, Slice};
use crate::lookup::{Lookup, LookupTable};
use crate::matrix::Table;
use crate::ngram::Hashes;
use crate::ops::{mean_square, rms_norm, sigmoid};
use crate::rows::{Match, Ngrams, Norm, RowKernels, Signal, Squares};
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
    /// Where the engram norms what it looks up.
    pub signal: Option<SignalWeights>,
}

/// The weights of an engram that norms its rows and its value, and adds the value to each copy beside the gate too.
#[derive(Clone, Debug)]
pub struct SignalWeights {
    /// Norms each of a token's rows.
    pub rows: Vec<f32>,
    /// Added to a token's keys and then to its value.
    pub bias: Vec<f32>,
    /// Norms the value.
    pub value: Vec<f32>,
    /// What each copy takes of the normed value beside its gate, per copy and value.
    pub offsets: Vec<f32>,
}

/// [`SignalWeights`] on a GPU.
#[derive(Debug)]
struct GpuSignal {
    rows: Buffer<f32>,
    bias: Buffer<f32>,
    value: Buffer<f32>,
    offsets: Buffer<f32>,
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
    signal: Option<SignalWeights>,
    /// `signal` on each GPU, copied there at first use.
    signal_on_gpu: PerGpu<GpuSignal>,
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
        let EngramWeights {
            table,
            kv,
            gate,
            signal,
        } = weights;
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
        assert!(
            signal.as_ref().is_none_or(|signal| {
                signal.rows.len() == sizes.width()
                    && signal.bias.len() == kv_rows
                    && signal.value.len() == dim
                    && signal.offsets.len() == count * dim
            }),
            "the norms, the bias and the offsets"
        );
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
            signal,
            signal_on_gpu: PerGpu::default(),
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
        if let Some(signal) = &self.signal {
            self.norm_rows(&signal.rows, &mut looked_up);
        }
        let dim = self.weight.len() / self.copies;
        assert_eq!(
            stream.len(),
            hashes.tokens() * self.weight.len(),
            "a stream per token"
        );
        let mut kv = vec![0.0; hashes.tokens() * self.kv.rows()];
        self.kv.apply(&looked_up, &mut kv);
        let apart = self.signal.as_ref().and_then(|_| hashes.apart());
        let per_token = stream
            .chunks_exact_mut(self.weight.len())
            .zip(kv.chunks_exact_mut(self.kv.rows()));
        for (t, (copies, kv)) in per_token.enumerate() {
            if apart.as_ref().is_some_and(|apart| apart[t] == 1) {
                continue;
            }
            if let Some(signal) = &self.signal {
                for (value, bias) in kv.iter_mut().zip(&signal.bias) {
                    *value += bias;
                }
                let value = &mut kv[self.weight.len()..];
                let looked_up = value.to_vec();
                rms_norm(&looked_up, &signal.value, self.norm_eps, value);
            }
            let (keys, value) = kv.split_at(self.weight.len());
            let per_copy = copies
                .chunks_exact_mut(dim)
                .zip(keys.chunks_exact(dim))
                .zip(self.weight.chunks_exact(dim));
            for (c, ((copy, key), weight)) in per_copy.enumerate() {
                let gate = self.gate(copy, key, weight);
                match &self.signal {
                    None => {
                        for (x, v) in copy.iter_mut().zip(value) {
                            *x += gate * v;
                        }
                    }
                    Some(signal) => {
                        let offsets = &signal.offsets[c * dim..][..dim];
                        for ((x, v), offset) in copy.iter_mut().zip(value).zip(offsets) {
                            *x += (gate + offset) * v;
                        }
                    }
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

    /// Norms each of the rows `looked_up`, a token's by their parts of `weights` in turn.
    fn norm_rows(&self, weights: &[f32], looked_up: &mut [f32]) {
        let each = self.table.cols();
        for (row, weight) in
            (looked_up.chunks_exact_mut(each)).zip(weights.chunks_exact(each).cycle())
        {
            let held = row.to_vec();
            rms_norm(&held, weight, self.norm_eps, row);
        }
    }

    /// [`Engram::apply`] on the GPU of `kernels`, to `streams` there, of the rows `looked_up` holds of
    /// [`Engram::lookup`]; `apart` holds [`Hashes::apart`] where the tokens have some.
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
        apart: Option<&Slice<u8>>,
        streams: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        assert_eq!(
            streams.len() * self.kv.cols(),
            looked_up.len() * self.weight.len(),
            "a stream per token"
        );
        let weight = (self.weight_on_gpu).get(gpu.ordinal(), || gpu.upload(&self.weight))?;
        if let Some(signal) = &self.signal {
            let signal = (self.signal_on_gpu).get(gpu.ordinal(), || signal.on(gpu))?;
            let norm = Norm {
                weight: &signal.rows,
                width: self.table.cols(),
                eps: self.norm_eps,
                squares: Squares::Floats,
            };
            // TODO: norm a token's rows of 96 values in blocks of fewer threads, for yas to time.
            let rounded = signal.rows.len().is_multiple_of(INT8_GROUP);
            let rows = kernels.normed_rows(looked_up, &norm, rounded)?;
            let keys_and_values = self.kv.apply_on_gpu(gpu, rows.tokens())?;
            let by = Signal {
                bias: &signal.bias,
                weight,
                scale: self.scale,
                norm: &signal.value,
                offsets: &signal.offsets,
            };
            return kernels.add_signals(&keys_and_values, &by, apart, streams, self.norm_eps);
        }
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

impl SignalWeights {
    /// The weights copied to `gpu`.
    fn on(&self, gpu: &Gpu) -> Result<GpuSignal, GpuError> {
        Ok(GpuSignal {
            rows: gpu.upload(&self.rows)?,
            bias: gpu.upload(&self.bias)?,
            value: gpu.upload(&self.value)?,
            offsets: gpu.upload(&self.offsets)?,
        })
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
