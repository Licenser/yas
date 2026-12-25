//! Mistral 5's attention: heads that read the positions in no order of their own, over every row so
//! far or, past the indexer's budget, over the rows whose index keys each token scores highest.

use super::config::Config;
use super::moe::FEW;
use crate::attention::kept::KeyValues;
use crate::attention::{AttentionKernels, HeadsIn, Picks, Prepare};
use crate::gpu::{Beside, Buffer, Forms, Gpu, GpuError, Slice, Tokens};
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
    kept: KeyValues,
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
        Self {
            kept: KeyValues::new(config.kept_heads(), config.kept),
            index: Part::rows(config.indexer.head_dim, 1),
        }
    }

    /// Shows its parts to `walk`, after the layer read `at` tokens.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, at: usize, walk: &mut Walk) -> Result<(), GpuError> {
        self.kept.walk(at, walk)?;
        walk.part(&mut self.index, at)
    }
}

/// Heads as their products are, neither normed nor turned by their positions.
const fn plain(config: &Config) -> Prepare<'static> {
    Prepare {
        norm: None,
        rope_dim: 0,
        rope_base: 1.0,
        eps: config.norm_eps,
    }
}

impl<'a> Attention<'a> {
    /// The matrices that make what later tokens read of a token: its key, its value and its index key.
    const fn keeping(&self) -> [&Weights<'a>; 3] {
        [&self.k, &self.v, &self.indexer.k]
    }

    /// The matrices that multiply its tokens: what makes its heads and index keys and, where it `asks`
    /// which rows to attend over, what the scores weigh.
    fn reading(&self, asks: bool) -> Vec<&Weights<'a>> {
        let mut reading = vec![&self.q];
        reading.extend(self.keeping());
        reading.extend(asks.then_some(&self.indexer.weigh));
        reading
    }

    /// The forms in which [`Attention::keep`] reads `tokens` tokens on `gpu`.
    pub fn keep_reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        products::forms(gpu, &self.keeping(), tokens)
    }

    /// The forms in which it reads the `tokens` tokens from row `start` on, on `gpu`.
    pub fn reads(&self, gpu: &Gpu, config: &Config, start: usize, tokens: usize) -> Forms {
        let asks = asks(config, start + tokens);
        let multiplied = products::forms(gpu, &self.reading(asks), tokens);
        if asks {
            // The norm before the indexer's queries reads f32.
            multiplied | Forms::FLOATS
        } else {
            multiplied
        }
    }

    /// Every matrix.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let i = &mut self.indexer;
        [&mut self.q, &mut self.k, &mut self.v, &mut self.out]
            .into_iter()
            .chain([&mut i.q, &mut i.k, &mut i.weigh])
    }

    /// Takes what later tokens read of the tokens of `x`, from row `start` on, into `rows`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn keep(
        &self,
        kernels: &Kernels,
        config: &Config,
        rows: &mut Rows,
        x: Tokens,
        start: usize,
    ) -> Result<(), GpuError> {
        let (gpu, tokens) = (kernels.rows.gpu, x.len() / config.dim);
        let [key, value, index] = products::of_each(gpu, self.keeping(), x)?;
        let Rows { kept, index: keys } = rows;
        let new = [(&*key, plain(config)), (&*value, plain(config))];
        gpu.beside(
            || self.indexer.keep(kernels, &index, keys, start),
            || kernels.attention.keep(new, kept, start, tokens),
        )?;
        Ok(())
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
        // The indexer's queries read the tokens alone, so a capture makes them beside the heads.
        let asks = asks(config, start + tokens);
        let asking = || {
            let floats = x.floats().expect("the tokens in f32");
            gpu.fork(|| self.indexer.asking(kernels, floats, tokens))
        };
        let asking = asks.then(asking).transpose()?;
        let mut products = products::of_all(gpu, &self.reading(asks), x)?;
        let asking =
            asking.map(|queries| (queries, products.pop().expect("what the scores weigh")));
        let [q, key, value, index] = <[_; 4]>::try_from(products)
            .unwrap_or_else(|_| unreachable!("a product for each matrix"));
        let plain = plain(config);
        // SAFETY: preparing writes every head of every token.
        let mut queries = unsafe { gpu.unwritten::<f16>(q.len()) }?;
        let (dim, packed) = (heads.dim, HeadsIn::packed(heads.queries, heads.dim));
        let indexed = &mut rows.index;
        let lists =
            gpu.fork(|| (self.indexer).lists(kernels, config, asking, &index, indexed, start))?;
        let turned =
            gpu.fork(|| k.prepare_heads(&q, packed, plain, &mut queries, dim, 0, start, tokens))?;
        let new = [(&*key, plain), (&*value, plain)];
        k.keep(new, &mut rows.kept, start, tokens)?;
        turned.join()?;
        let lists = lists.join()?;
        let picks = lists.as_ref().map(|lists| Picks::Blocks {
            list: lists.rows.slice(..),
            counts: Some(&lists.counts),
            ratio: 1,
        });
        let stored = rows.kept.stored();
        let picks = picks.as_ref();
        if (2..=FEW).contains(&tokens) {
            let each = k.attend_each(&queries, stored, heads, start, None, picks)?;
            return Ok(Written::Floats(each));
        }
        // TODO: let the attention write the int8 rows `out` reads, which a launch of its own makes.
        let halves = self.out.takes_halves(gpu, tokens);
        let queries = queries.slice(..);
        k.attend(&queries, stored, heads, start, None, picks, halves)
    }
}

/// Whether attention that sees `rows` rows picks among them, as they are more than its budget.
fn asks(config: &Config, rows: usize) -> bool {
    rows > config.indexer.top_k
}

impl Indexer<'_> {
    /// The query heads of the `tokens` tokens of `x`.
    fn asking(
        &self,
        kernels: &Kernels,
        x: &Slice<f32>,
        tokens: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, rows) = (kernels.rows.gpu, &kernels.rows);
        let int8 = self.q.takes_int8(gpu, tokens);
        // TODO: let the layer norm write the f16 rows `q` reads, which a launch of its own makes.
        let normed = rows.layer_normed_rows(x, &self.q_norm.norm(), int8)?;
        self.q.apply_on_gpu(gpu, normed.tokens())
    }

    /// Takes the index keys of tokens from row `start` on, made of their products `new`, into `keys`.
    fn keep(
        &self,
        kernels: &Kernels,
        new: &Slice<f32>,
        keys: &mut Part<f32>,
        start: usize,
    ) -> Result<(), GpuError> {
        let first = start * self.k_norm.weight.len();
        let to = &mut keys.on_gpu_mut().slice_mut(first..first + new.len());
        (kernels.rows).layer_norm(new, &self.k_norm.norm(), to, None)
    }

    /// Takes the index keys of tokens from row `start` on, made of their products `new`, into `keys`;
    /// where the last sees more rows than the budget, the rows each attends over by its query heads
    /// `asking` and what the scores of each weigh.
    fn lists(
        &self,
        kernels: &Kernels,
        config: &Config,
        asking: Option<(Beside<'_, Buffer<f32>>, Buffer<f32>)>,
        new: &Slice<f32>,
        keys: &mut Part<f32>,
        start: usize,
    ) -> Result<Option<Lists>, GpuError> {
        let (gpu, i) = (kernels.rows.gpu, &config.indexer);
        let (tokens, dim, budget) = (new.len() / i.head_dim, i.head_dim, i.top_k);
        let seen = start + tokens;
        self.keep(kernels, new, keys, start)?;
        let Some((asking, weights)) = asking else {
            return Ok(None);
        };
        let queries = asking.join()?;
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
            keys.on_gpu(),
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
