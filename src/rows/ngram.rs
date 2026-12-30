//! The gate of an n-gram embedding: each of a token's streams takes the value its n-grams looked up
//! as far as it matches their key for it.

use crate::attention::or_null;
use crate::gpu::{Buffer, GpuError, LaunchConfig, Slice, View};
use crate::rows::{RowKernels, THREADS, int};

/// What the tokens' n-grams looked up: a key for each of a token's streams, side by side, and a
/// value its streams share.
#[derive(Debug)]
pub struct Ngrams<'p> {
    pub keys: View<'p, f32>,
    /// Floats from a token's keys to the next one's.
    pub key_stride: usize,
    pub values: View<'p, f32>,
    /// Floats from a token's value to the next one's.
    pub value_stride: usize,
}

/// How a stream is matched with its key, both scaled to a root mean square of one: forms that
/// differ in the order they round in, so each model keeps the one it was made with.
#[derive(Clone, Copy, Debug)]
pub enum Match<'p> {
    /// Their products each times a weight for the stream's place, their sum times `scale`.
    Weighed { weight: &'p Slice<f32>, scale: f32 },
    /// Each normed by weights of its own, their products' sum over the root of the streams' width.
    Normed {
        key: &'p Slice<f32>,
        stream: &'p Slice<f32>,
    },
}

/// What turns the keys and the value that a token looked up into what its streams take.
#[derive(Clone, Copy, Debug)]
pub struct Signal<'p> {
    /// Added to a token's keys and then to its value.
    pub bias: &'p Slice<f32>,
    /// Weighs each product of a stream with its key, whose sum is taken times `scale`.
    pub weight: &'p Slice<f32>,
    pub scale: f32,
    /// Norms the value.
    pub norm: &'p Slice<f32>,
    /// What each stream takes of the normed value beside its gate, value by value.
    pub offsets: &'p Slice<f32>,
}

impl RowKernels<'_> {
    /// Adds to the `streams` of each token the value in its row of `rows`, which follows their keys there, as `by` says;
    /// leaves the tokens whose byte of `apart` is set.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `rows`, `apart` or the weights of `by` do not fit the streams.
    pub fn add_signals(
        &self,
        rows: &Slice<f32>,
        by: &Signal,
        apart: Option<&Slice<u8>>,
        streams: &mut Slice<f32>,
        eps: f32,
    ) -> Result<(), GpuError> {
        let (dim, width) = (by.norm.len(), by.weight.len());
        assert!(width.is_multiple_of(dim), "a weight for each value");
        assert!(streams.len().is_multiple_of(width), "whole tokens");
        let tokens = streams.len() / width;
        assert_eq!(rows.len(), tokens * (width + dim), "keys and a value each");
        assert_eq!(by.bias.len(), width + dim, "a bias for each");
        assert_eq!(by.offsets.len(), width, "an offset for each value");
        assert!(apart.is_none_or(|apart| apart.len() == tokens));
        let config = gates(width / dim, tokens);
        let [n, copies] = [dim, width / dim].map(int);
        let mut launch = self.gpu.launcher(&self.functions.ngram_signal);
        launch.arg(rows).arg(by.bias).arg(streams);
        launch.arg(by.weight).arg(&by.scale);
        launch.arg(by.norm).arg(by.offsets);
        or_null(&mut launch, apart);
        launch.arg(&n).arg(&copies).arg(&eps);
        self.gpu.timed(c"ngram_signal", 0, || {
            // SAFETY: a block reads its token's row and byte, and the weights of one of its streams, and alone writes
            // the stream's values.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds to each of a token's `copies` streams its value of `ngrams`, gated by how far the
    /// stream matches its key by `by`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `ngrams` or the weights of `by` do not fit the streams.
    pub fn add_ngrams(
        &self,
        ngrams: &Ngrams,
        by: Match,
        streams: &mut Slice<f32>,
        copies: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        self.queue_gate(ngrams, by, To::Streams(streams), copies, eps)
    }

    /// The gated values [`RowKernels::add_ngrams`] would add to each of the `streams`, and those
    /// scaled to a root mean square of one, then by `norm`: `[gated, normed]`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`RowKernels::add_ngrams`].
    pub fn gated_ngrams(
        &self,
        ngrams: &Ngrams,
        by: Match,
        streams: &Slice<f32>,
        norm: &Slice<f32>,
        copies: usize,
        eps: f32,
    ) -> Result<[Buffer<f32>; 2], GpuError> {
        // SAFETY: the kernel writes every value of both.
        let (mut gated, mut normed) = unsafe {
            (
                self.gpu.unwritten::<f32>(streams.len())?,
                self.gpu.unwritten::<f32>(streams.len())?,
            )
        };
        let to = To::Apart {
            streams,
            norm,
            gated: &mut gated,
            normed: &mut normed,
        };
        self.queue_gate(ngrams, by, to, copies, eps)?;
        Ok([gated, normed])
    }

    /// Launches `ngram_gate` over the streams of `to`, `copies` a token.
    fn queue_gate(
        &self,
        ngrams: &Ngrams,
        by: Match,
        to: To,
        copies: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let (weight, key_weight, scale) = match by {
            Match::Weighed { weight, scale } => (weight, None, scale),
            Match::Normed { key, stream } => (stream, Some(key), 0.0),
        };
        let (width, len) = (weight.len(), to.streams().len());
        assert!(len.is_multiple_of(width), "whole tokens of streams");
        let tokens = len / width;
        // What the last token reads lies within the views; no token needs a stride past it.
        let held = |view: &View<f32>, stride: usize, row: usize| {
            row <= stride && view.len() + stride >= tokens * stride + row
        };
        let &Ngrams {
            ref keys,
            key_stride,
            ref values,
            value_stride,
        } = ngrams;
        assert!(held(keys, key_stride, width), "a key for each stream");
        assert!(held(values, value_stride, width / copies), "a value each");
        assert!(key_weight.is_none_or(|weight| weight.len() == width));
        let config = gates(copies, tokens);
        let [key_stride, value_stride, dim, copies] =
            [key_stride, value_stride, width / copies, copies].map(int);
        let null = 0_u64;
        let mut launch = self.gpu.launcher(&self.functions.ngram_gate);
        launch.arg(keys).arg(&key_stride);
        launch.arg(values).arg(&value_stride);
        let apart = match to {
            To::Streams(streams) => {
                launch.arg(streams);
                None
            }
            To::Apart {
                streams,
                norm,
                gated,
                normed,
            } => {
                assert_eq!(norm.len(), width, "a norm for each stream");
                launch.arg(streams);
                Some((norm, gated, normed))
            }
        };
        launch.arg(weight);
        match key_weight {
            Some(weight) => launch.arg(weight),
            None => launch.arg(&null),
        };
        launch.arg(&scale);
        match apart {
            Some((norm, gated, normed)) => launch.arg(norm).arg(gated).arg(normed),
            None => launch.arg(&null).arg(&null).arg(&null),
        };
        launch.arg(&dim).arg(&copies).arg(&eps);
        self.gpu.timed(c"ngram_gate", 0, || {
            // SAFETY: a block reads one stream of one token, its key and the token's value, and
            // alone writes the stream's values.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}

/// A block for each of the `copies` streams of `tokens` tokens.
fn gates(copies: usize, tokens: usize) -> LaunchConfig {
    let blocks = |count| u32::try_from(count).expect("blocks fit in u32");
    LaunchConfig {
        grid_dim: (blocks(copies), blocks(tokens), 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Where the gated values go.
enum To<'p> {
    /// Added to the streams.
    Streams(&'p mut Slice<f32>),
    /// Beside the streams, and normed by `norm` too.
    Apart {
        streams: &'p Slice<f32>,
        norm: &'p Slice<f32>,
        gated: &'p mut Slice<f32>,
        normed: &'p mut Slice<f32>,
    },
}

impl To<'_> {
    /// The streams gated.
    fn streams(&self) -> &Slice<f32> {
        match self {
            Self::Streams(streams) => streams,
            Self::Apart { streams, .. } => streams,
        }
    }
}
