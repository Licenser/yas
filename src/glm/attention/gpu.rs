//! [`Attention`] on a GPU.

use super::{Attention, IndexerWeights, Run};
use crate::attention::at::At;
use crate::attention::latent::{LATENT, LatentKernels, LatentKeys, LatentQueries, OwnKeys, TURNED};
use crate::attention::per_head::{HeadOrder, HeadProducts};
use crate::attention::{AttentionKernels, HeadsIn, HeadsOut, Pairs, Picks, Prepare};
use crate::glm::memory::LayerRows;
use crate::gpu::{Beside, Buffer, Forms, Gpu, GpuError, Slice, Tokens};
use crate::index::{Best, Exact, IndexHeads, IndexKernels, Seen};
use crate::products;
use crate::rows::{LayerNorm, Norm, RowKernels, Squares};
use crate::sequence::Part;
use crate::tokens::{Position, TokenCount};
use crate::weights::Weights;
use half::f16;

/// The kernels attention runs.
#[derive(Debug)]
pub struct Kernels<'a> {
    pub rows: RowKernels<'a>,
    pub attention: AttentionKernels<'a>,
    pub latent: LatentKernels<'a>,
    pub index: IndexKernels<'a>,
}

/// The norms of a layer's attention.
#[derive(Debug)]
pub struct Norms {
    low_rank: Buffer<f32>,
    latent: Buffer<f32>,
    /// The scale and the shift of the index keys', where the layer picks rows.
    index: Option<[Buffer<f32>; 2]>,
}

/// The rows that each token of a pass attends over, a list a token, of each layer that picked some.
#[derive(Debug)]
pub struct Lists(Vec<Option<Buffer<u32>>>);

impl Lists {
    /// Of a pass through `layers` layers, before the first.
    #[must_use]
    pub fn new(layers: usize) -> Self {
        Self((0..layers).map(|_| None).collect())
    }

    /// Lets go of those that `layer` picked.
    pub fn drop_of(&mut self, layer: usize) {
        self.0[layer] = None;
    }
}

/// What tokens that see more rows than they may attend over ask for some with.
struct Asking {
    heads: Buffer<f32>,
    weights: Buffer<f32>,
}

/// Heads as their products are, neither normed nor turned.
const fn plain() -> Prepare<'static> {
    Prepare {
        norm: None,
        rope_dim: 0,
        rope_base: 1.0,
        pairs: Pairs::Adjacent,
        at: At::Line(0),
        eps: 0.0,
    }
}

impl Attention<'_> {
    /// Its norms on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn norms_on(&self, gpu: &Gpu) -> Result<Norms, GpuError> {
        let index = self.weights.indexer.as_ref().map(|indexer| {
            let [scale, shift] = &indexer.key_norm;
            Ok::<_, GpuError>([gpu.upload(scale)?, gpu.upload(shift)?])
        });
        Ok(Norms {
            low_rank: gpu.upload(&self.weights.q_norm)?,
            latent: gpu.upload(&self.weights.latent_norm)?,
            index: index.transpose()?,
        })
    }

    /// The indexer in a run that picks rows, and whether its tokens, the last of which sees `seen` rows, see more than
    /// they may attend over.
    fn picking(&self, again: bool, seen: usize) -> Option<(&IndexerWeights<'_>, bool)> {
        let indexer = self.weights.indexer.as_ref().filter(|_| !again);
        indexer.map(|indexer| (indexer, seen > self.indexer.top_k))
    }

    /// The matrices that multiply its tokens in such a run.
    fn reading(&self, again: bool, seen: usize) -> Vec<&Weights<'_>> {
        let mut reading = vec![&self.weights.q_a, &self.weights.key];
        if let Some((indexer, asks)) = self.picking(again, seen) {
            reading.push(&indexer.key);
            reading.extend(asks.then_some(&indexer.weigh));
        }
        reading
    }

    /// The matrices that make what a run keeps of its tokens for later ones.
    fn keeping(&self, again: bool) -> Vec<&Weights<'_>> {
        let indexer = self.picking(again, 0).map(|(indexer, _)| &indexer.key);
        [&self.weights.key].into_iter().chain(indexer).collect()
    }

    /// The forms in which [`Attention::keep_on_gpu`] reads `tokens` tokens.
    #[must_use]
    pub(in crate::glm) fn keep_reads(&self, gpu: &Gpu, again: bool, tokens: usize) -> Forms {
        products::forms(gpu, &self.keeping(again), tokens)
    }

    /// The forms in which it reads the `tokens` tokens from position `start` on, in a run that is the layer's second in
    /// the pass where `again`.
    #[must_use]
    pub(in crate::glm) fn reads(
        &self,
        gpu: &Gpu,
        again: bool,
        start: Position,
        tokens: usize,
    ) -> Forms {
        let seen = start.0 as usize + tokens;
        products::forms(gpu, &self.reading(again, seen), tokens)
    }

    /// [`Attention::forward`] on the GPU of `kernels`, which has `norms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Attention::forward`].
    pub fn forward_on_gpu(
        &self,
        kernels: &Kernels,
        norms: &Norms,
        x: Tokens,
        start: Position,
        run: Run<Lists>,
    ) -> Result<Buffer<f32>, GpuError> {
        let Run {
            picked_by,
            again,
            rows,
            picks,
        } = run;
        let (w, s, gpu) = (&self.weights, self.sizes, kernels.rows.gpu);
        let (first, tokens) = (start.0 as usize, x.len() / w.q_a.cols());
        let seen = first + tokens;
        let picking = self.picking(again, seen);
        let mut products = products::of_all(gpu, &self.reading(again, seen), x)?.into_iter();
        let mut product = || products.next().expect("a product for each matrix");
        let (low_rank, key) = (product(), product());
        let index_key = picking.map(|_| product());
        let (index, slots) = (rows.index.as_mut(), rows.keys.on_gpu_mut());
        let window = rows.again.as_ref().filter(|_| again);
        // The keys wait for none of the queries, which take longer.
        let keys = gpu.fork(|| {
            if let Some((key, index)) = index_key.zip(index) {
                self.put_index(kernels, norms, &key, start, index)?;
            }
            if again {
                let window = window.expect("a layer that runs again");
                return (self.after_ring(kernels, norms, &key, start, window)).map(Some);
            }
            self.put_keys(kernels, norms, &key, start, slots, first)?;
            Ok(None)
        })?;
        let norm = Norm {
            weight: &norms.low_rank,
            width: s.rank,
            eps: self.norm_eps,
            squares: Squares::Floats,
        };
        let int8 = w.q_b.takes_int8(gpu, tokens);
        let low_rank = kernels.rows.normed_rows(&low_rank, &norm, int8)?;
        let asks = picking
            .filter(|(_, asks)| *asks)
            .map(|(indexer, _)| &indexer.q);
        let from_low_rank: Vec<&Weights> = [&w.q_b].into_iter().chain(asks).collect();
        let mut heads = products::of_all(gpu, &from_low_rank, low_rank.tokens())?;
        let asking = asks.map(|_| heads.pop().expect("the indexer's heads"));
        let heads = heads.pop().expect("the queries");
        let own = keys.join()?;
        if let (Some(_), Some(index)) = (picking, &mut rows.index) {
            let asking = asking.map(|heads| Asking {
                heads,
                weights: product(),
            });
            let asking = asking.map(|asking| self.list(kernels, asking, start, tokens, index));
            picks.0[picked_by] = asking.transpose()?;
        }
        let list = picks.0[picked_by].as_ref();
        let picked = list.map(|list| Picks::Blocks {
            list: list.slice(..),
            counts: None,
            ratio: 1,
        });
        let keys = rows.keys.on_gpu().slice(..seen * s.key());
        let own_rows = own.as_ref().map(|(keys, ring)| (keys.slice(..), *ring));
        let own_keys = own_rows.as_ref().map(|(rows, ring)| OwnKeys {
            rows,
            ring: TokenCount::of(*ring),
            reach: TokenCount::of(self.window),
            behind: true,
        });
        let keys = LatentKeys {
            rows: Some(&keys),
            picked: picked.as_ref(),
            together: None,
            own: own_keys,
        };
        let stored = (own.as_ref())
            .zip(rows.again.as_mut())
            .map(|((keys, ring), window)| {
                gpu.fork(|| store(gpu, keys, *ring, window, first, tokens))
            });
        let stored = stored.transpose()?;
        let out = self.heads_on_gpu(kernels, heads, &keys, start, tokens)?;
        stored.map(Beside::join).transpose()?;
        Ok(out)
    }

    /// Leaves in `rows` what [`Attention::forward_on_gpu`] does of the tokens `x` for later ones, where nothing reads its
    /// output.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Attention::forward`].
    pub fn keep_on_gpu(
        &self,
        kernels: &Kernels,
        norms: &Norms,
        x: Tokens,
        start: Position,
        again: bool,
        rows: &mut LayerRows,
    ) -> Result<(), GpuError> {
        let (gpu, first) = (kernels.rows.gpu, start.0 as usize);
        let tokens = x.len() / self.weights.key.cols();
        let mut products = products::of_all(gpu, &self.keeping(again), x)?.into_iter();
        let key = products.next().expect("the keys");
        if again {
            let window = rows.again.as_mut().expect("a layer that runs again");
            let (keys, ring) = self.after_ring(kernels, norms, &key, start, window)?;
            return store(gpu, &keys, ring, window, first, tokens);
        }
        self.put_keys(kernels, norms, &key, start, rows.keys.on_gpu_mut(), first)?;
        if let Some((key, index)) = products.next().zip(rows.index.as_mut()) {
            self.put_index(kernels, norms, &key, start, index)?;
        }
        Ok(())
    }

    /// The keys that `window` holds and behind them those of tokens from `start` on, made of their products `new`; and
    /// how many the window has slots for.
    fn after_ring(
        &self,
        kernels: &Kernels,
        norms: &Norms,
        new: &Slice<f32>,
        start: Position,
        window: &Part<f16>,
    ) -> Result<(Buffer<f16>, usize), GpuError> {
        let (gpu, ring, held) = (kernels.rows.gpu, window.slots(), window.on_gpu());
        let before = ring * self.sizes.key();
        // SAFETY: the copy writes the ring, and the pass its keys after it, before anything reads them.
        let mut keys = unsafe { gpu.unwritten::<f16>(before + new.len()) }?;
        // TODO: keep room for a step's keys behind the ring, in place of two copies a layer.
        gpu.copy_into(&held.slice(..), &mut keys.slice_mut(..before))?;
        self.put_keys(kernels, norms, new, start, &mut keys, ring)?;
        Ok((keys, ring))
    }

    /// Writes the keys of tokens from `start` on, made of their products `new`, into `to` from row `first` on.
    fn put_keys(
        &self,
        kernels: &Kernels,
        norms: &Norms,
        new: &Slice<f32>,
        start: Position,
        to: &mut Slice<f16>,
        first: usize,
    ) -> Result<(), GpuError> {
        let s = self.sizes;
        let tokens = new.len() / s.key();
        let from = |offset| HeadsIn {
            stride: s.key(),
            offset,
            heads: 1,
        };
        let out = |dim, offset| HeadsOut {
            dim,
            stride: s.key(),
            offset,
        };
        let latent = Prepare {
            norm: Some(&norms.latent),
            eps: self.norm_eps,
            ..plain()
        };
        let k = &kernels.attention;
        // TODO: prepare both parts of a key in one launch.
        k.prepare_heads(new, from(0), latent, to, out(s.latent, 0), first, tokens)?;
        let (turned, at) = (self.turned(start), out(s.turned, s.latent));
        k.prepare_heads(new, from(s.latent), turned, to, at, first, tokens)
    }

    /// Heads turned by the positions of their tokens, which stand from `start` on.
    const fn turned(&self, start: Position) -> Prepare<'static> {
        Prepare {
            rope_dim: self.sizes.turned,
            rope_base: self.sizes.rope_base,
            at: At::Line(start.0 as usize),
            ..plain()
        }
    }

    /// The layer's output for `tokens` tokens from `start` on, whose queries are made of `heads`, over `keys`.
    fn heads_on_gpu(
        &self,
        kernels: &Kernels,
        heads: Buffer<f32>,
        keys: &LatentKeys,
        start: Position,
        tokens: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let (w, s, gpu) = (&self.weights, self.sizes, kernels.rows.gpu);
        let k = &kernels.attention;
        let from = |offset| HeadsIn {
            stride: s.query,
            offset,
            heads: s.heads,
        };
        let all = tokens * s.heads;
        // SAFETY: preparing writes every head's part.
        let (mut plain_part, mut turned) = unsafe {
            (
                gpu.unwritten(all * s.plain())?,
                gpu.unwritten(all * s.turned)?,
            )
        };
        // TODO: split the queries in one launch, or multiply by the two parts' own rows of the matrix.
        let to = HeadsOut::packed(s.plain());
        k.prepare_heads_f32(&heads, from(0), plain(), &mut plain_part, to, 0, tokens)?;
        let (by, to) = (self.turned(start), HeadsOut::packed(s.turned));
        k.prepare_heads_f32(&heads, from(s.plain()), by, &mut turned, to, 0, tokens)?;
        drop(heads);
        // TODO: round the plain part to int8 in the launch that takes it out of the queries.
        let HeadProducts { rows, order } = w.to_latent.apply_on_gpu(gpu, &plain_part)?;
        drop(plain_part);
        let queries = LatentQueries {
            latents: &rows,
            order,
            turned: &turned,
            sinks: None,
        };
        // TODO: attend over the keys of a run of a long pass's tokens at a time: the heads take 260 KB a token.
        // TODO: read a long pass's sums in f16 where the matrices take them.
        let reads = match w.from_latent.reads(gpu, tokens) {
            reads if reads.halves => Forms::FLOATS,
            reads => reads,
        };
        let sums = (kernels.latent).attend(queries, keys, s.heads, start, s.scale(), reads)?;
        drop((rows, turned));
        let HeadProducts { rows, order } = w.from_latent.apply_on_gpu(gpu, sums.tokens())?;
        let rows = match order {
            HeadOrder::ByToken => rows,
            HeadOrder::ByHead => {
                let [head, token] = order.strides(s.heads, tokens);
                let place =
                    |t: usize| (0..s.heads).map(move |h| u32::try_from(h * head + t * token));
                let places = (0..tokens).flat_map(place).collect::<Result<Vec<u32>, _>>();
                let places = gpu.upload(&places.expect("rows fit in u32"))?;
                (kernels.rows).gather_rows(&rows, &places.slice(..), s.output)?
            }
        };
        w.out.apply_on_gpu(gpu, &*rows)
    }

    /// Takes the index keys of tokens from `start` on, made of their products `new`, into `index`.
    fn put_index(
        &self,
        kernels: &Kernels,
        norms: &Norms,
        new: &Slice<f32>,
        start: Position,
        index: &mut Part<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, i) = (kernels.rows.gpu, self.indexer);
        let [weight, bias] = norms.index.as_ref().expect("a layer that picks rows");
        let (first, tokens) = (start.0 as usize, new.len() / i.head_dim);
        // SAFETY: the norm writes every key.
        let mut normed = unsafe { gpu.unwritten::<f32>(new.len()) }?;
        let norm = LayerNorm {
            weight,
            bias,
            eps: i.eps,
        };
        (kernels.rows).layer_norm(new, &norm, &mut normed.slice_mut(..), None)?;
        let (one, packed) = (HeadsIn::packed(1, i.head_dim), HeadsOut::packed(i.head_dim));
        (kernels.attention).prepare_heads_f32(
            &normed,
            one,
            self.turned(start),
            index.on_gpu_mut(),
            packed,
            first,
            tokens,
        )
    }

    /// The rows that each of `tokens` tokens from `start` on attends over, of those whose keys `index` holds.
    fn list(
        &self,
        kernels: &Kernels,
        Asking { heads, weights }: Asking,
        start: Position,
        tokens: usize,
        index: &Part<f32>,
    ) -> Result<Buffer<u32>, GpuError> {
        let (gpu, i) = (kernels.rows.gpu, self.indexer);
        let (first, turned) = (start.0 as usize, self.turned(start));
        // SAFETY: preparing writes every head, and the picks each token's count and its slots, all that is read.
        let (mut queries, mut picks, mut counts) = unsafe {
            (
                gpu.unwritten::<f32>(heads.len())?,
                gpu.unwritten::<u32>(tokens * i.top_k)?,
                gpu.unwritten::<i32>(tokens)?,
            )
        };
        let (each, packed) = (
            HeadsIn::packed(i.heads, i.head_dim),
            HeadsOut::packed(i.head_dim),
        );
        (kernels.attention).prepare_heads_f32(
            &heads,
            each,
            turned,
            &mut queries,
            packed,
            0,
            tokens,
        )?;
        let shape = IndexHeads {
            count: i.heads,
            dim: i.head_dim,
            scale: i.scale(),
            exact: Exact::InF32,
        };
        let seen = Seen {
            start,
            tokens,
            ratio: 1,
            keys: first + tokens,
        };
        let best = Best {
            k: i.top_k,
            picks: &mut picks,
            counts: &mut counts,
        };
        (kernels.index).best(&queries, &weights, index.on_gpu(), shape, seen, best)?;
        Ok(picks)
    }
}

/// Leaves the last of a pass's `tokens` keys, which stand from position `first` on and lie in `keys` behind a ring of
/// `ring` rows, in their slots of `window`.
fn store(
    gpu: &Gpu,
    keys: &Slice<f16>,
    ring: usize,
    window: &mut Part<f16>,
    first: usize,
    tokens: usize,
) -> Result<(), GpuError> {
    let width = keys.len() / (ring + tokens);
    let end = first + tokens;
    let mut at = end - tokens.min(ring);
    while at < end {
        // As many as lie one after another before the ring goes round.
        let slot = at % ring;
        let run = (ring - slot).min(end - at);
        let from = (ring + at - first) * width;
        let to = slot * width..(slot + run) * width;
        let rows = keys.slice(from..from + run * width);
        gpu.copy_into(&rows, &mut window.on_gpu_mut().slice_mut(to))?;
        at += run;
    }
    Ok(())
}

/// Whether the kernels take the sizes of `attention`.
pub(in crate::glm) fn takes(attention: &super::LatentSizes) -> bool {
    attention.latent == LATENT && attention.turned == TURNED
}
