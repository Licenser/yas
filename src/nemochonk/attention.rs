//! Mistral 5's attention: heads that read the positions in no order of their own, over every row so
//! far or, past the indexer's budget, over the rows whose index keys each token scores highest.

use super::config::Config;
use super::moe::FEW;
use crate::attention::{AttentionKernels, HeadsIn, Picks, Prepare, Stored};
use crate::gpu::{Buffer, GpuError, Slice, Tokens};
use crate::index::{Exact, IndexHeads, IndexKernels, Seen};
use crate::products::{self, Written};
use crate::rows::{LayerNorm, RowKernels};
use crate::sequence::{Part, Walk};
use crate::tokens::Position;
use crate::weights::Weights;
use half::f16;

/// The kernels attention runs.
pub(super) struct Kernels<'a> {
    pub rows: RowKernels<'a>,
    pub attention: AttentionKernels<'a>,
    pub index: IndexKernels<'a>,
}

/// The weight and the bias of a layer norm.
pub(super) struct Shift {
    pub weight: Buffer<f32>,
    pub bias: Buffer<f32>,
    pub eps: f32,
}

impl Shift {
    fn norm(&self) -> LayerNorm<'_> {
        LayerNorm {
            weight: &self.weight,
            bias: &self.bias,
            eps: self.eps,
        }
    }
}

/// The weights of an attention layer.
pub(super) struct Attention<'a> {
    pub q: Weights<'a>,
    pub k: Weights<'a>,
    pub v: Weights<'a>,
    pub out: Weights<'a>,
    pub indexer: Indexer<'a>,
}

/// The weights of an attention layer's indexer.
pub(super) struct Indexer<'a> {
    /// The norm of a token before its query heads are made of it.
    pub q_norm: Shift,
    pub q: Weights<'a>,
    pub k: Weights<'a>,
    /// The norm of an index key.
    pub k_norm: Shift,
    /// To what each query head's scores weigh.
    pub weigh: Weights<'a>,
}

/// An attention layer's rows: the key, the value and the index key of each position.
pub(super) struct Rows {
    keys: Part<f16>,
    values: Part<f16>,
    index: Part<f32>,
}

/// The rows that each token of a pass attends over, in slots of as many a token, and how many of
/// its slots each fills.
struct Lists {
    rows: Buffer<u32>,
    counts: Buffer<i32>,
}

impl Rows {
    /// Those of a sequence of the model `config` describes, before the first token.
    pub fn new(config: &Config) -> Self {
        let heads = || Part::rows(config.attention.keys * config.attention.dim, 1);
        Self {
            keys: heads(),
            values: heads(),
            index: Part::rows(config.indexer.head_dim, 1),
        }
    }

    /// Shows its parts to `walk`, after the layer read `at` tokens.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, at: usize, walk: &mut Walk) -> Result<(), GpuError> {
        walk.part(&mut self.keys, at)?;
        walk.part(&mut self.values, at)?;
        walk.part(&mut self.index, at)
    }
}

impl<'a> Attention<'a> {
    /// The matrices that read its input.
    pub fn reading(&self) -> Vec<&Weights<'a>> {
        vec![&self.q, &self.k, &self.v, &self.indexer.k]
    }

    /// Every matrix.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let i = &mut self.indexer;
        [&mut self.q, &mut self.k, &mut self.v, &mut self.out]
            .into_iter()
            .chain([&mut i.q, &mut i.k, &mut i.weigh])
    }

    /// The outputs of the heads for the tokens of `x`, from row `start` on, over the rows so far and
    /// theirs, which `rows` takes in, in the form the output's matrix reads them in.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn forward(
        &self,
        kernels: &Kernels,
        config: &Config,
        rows: &mut Rows,
        x: Tokens,
        start: usize,
    ) -> Result<Written, GpuError> {
        let (gpu, k, heads) = (kernels.rows.gpu, &kernels.attention, config.attention);
        let tokens = x.len() / config.dim;
        let reading = [&self.q, &self.k, &self.v, &self.indexer.k];
        let [q, key, value, index] = products::of_each(gpu, reading, x)?;
        let plain = Prepare {
            norm: None,
            rope_dim: 0,
            rope_base: 1.0,
            eps: config.norm_eps,
        };
        // SAFETY: preparing writes every head of every token.
        let mut queries = unsafe { gpu.unwritten::<f16>(q.len()) }?;
        let (dim, own) = (heads.dim, HeadsIn::packed(heads.keys, heads.dim));
        let asking = HeadsIn::packed(heads.queries, dim);
        k.prepare_heads(&q, asking, plain, &mut queries, dim, 0, start, tokens)?;
        for (new, rows) in [(&key, &mut rows.keys), (&value, &mut rows.values)] {
            let rows = rows.on_gpu_mut();
            k.prepare_heads(new, own, plain, rows, dim, start, start, tokens)?;
        }
        let floats = x.floats().expect("the tokens in f32");
        let lists = self
            .indexer
            .lists(kernels, config, floats, &index, &mut rows.index, start)?;
        let picks = lists.as_ref().map(|lists| Picks::Blocks {
            list: lists.rows.slice(..),
            counts: Some(&lists.counts),
            ratio: 1,
        });
        let stored = Stored::Halves([rows.keys.on_gpu(), rows.values.on_gpu()]);
        let picks = picks.as_ref();
        if (2..=FEW).contains(&tokens) {
            let each = k.attend_each(&queries, stored, heads, start, None, picks)?;
            return Ok(Written::Floats(each));
        }
        let halves = self.out.takes_halves(gpu, tokens);
        let queries = queries.slice(..);
        k.attend(&queries, stored, heads, start, None, picks, halves)
    }
}

impl Indexer<'_> {
    /// Takes the index keys of the tokens of `x`, from row `start` on, made of their products `new`,
    /// into `keys`; where the last token sees more rows than the budget, the rows each attends over.
    fn lists(
        &self,
        kernels: &Kernels,
        config: &Config,
        x: &Slice<f32>,
        new: &Slice<f32>,
        keys: &mut Part<f32>,
        start: usize,
    ) -> Result<Option<Lists>, GpuError> {
        let (gpu, rows, i) = (kernels.rows.gpu, &kernels.rows, &config.indexer);
        let (tokens, dim, budget) = (x.len() / config.dim, i.head_dim, i.top_k);
        let keys = keys.on_gpu_mut();
        let seen = start + tokens;
        let to = &mut keys.slice_mut(start * dim..seen * dim);
        rows.layer_norm(new, &self.k_norm.norm(), to, None)?;
        if seen <= budget {
            return Ok(None);
        }
        let int8 = self.q.takes_int8(gpu, tokens);
        let asking = rows.layer_normed_rows(x, &self.q_norm.norm(), int8)?;
        let queries = self.q.apply_on_gpu(gpu, asking.tokens())?;
        let weights = self.weigh.apply_on_gpu(gpu, x)?;
        // SAFETY: the picks write each token's count and as many of its slots, all that is read.
        let mut lists = unsafe {
            Lists {
                rows: gpu.unwritten(tokens * budget)?,
                counts: gpu.unwritten(tokens)?,
            }
        };
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / ((dim * i.heads) as f32).sqrt();
        let shape = IndexHeads {
            count: i.heads,
            dim,
            scale,
            exact: Exact::InF32,
        };
        let seen = Seen {
            start: Position::after(start),
            tokens,
            ratio: 1,
            keys: seen,
        };
        let index = &kernels.index;
        index.scores_in_runs(
            &queries,
            &weights,
            keys,
            shape,
            seen,
            |scores, seen, run| {
                let picks = &mut (lists.rows).slice_mut(run.start * budget..run.end * budget);
                index.pick(
                    scores,
                    seen,
                    budget,
                    picks,
                    &mut lists.counts.slice_mut(run),
                )
            },
        )?;
        Ok(Some(lists))
    }
}
