//! [`Attention`] on a GPU.

use super::{Attention, IndexerWeights};
use crate::attention::at::{At, Standing, Stands};
use crate::attention::latent::{
    LATENT, LatentKernels, LatentKeys, LatentQueries, OwnKeys, TURNED, keep_latest,
};
use crate::attention::per_head::HeadProducts;
use crate::attention::{AttentionKernels, HeadsIn, HeadsOut, Pairs, Picks, Prepare};
use crate::gpu::{Buffer, Forms, Gpu, GpuError, Slice, Tokens, View};
use crate::hy::config::{AttentionSizes, IndexerSizes};
use crate::hy::memory::{Index, LayerRows};
use crate::index::{Best, Exact, IndexHeads, IndexKernels, Seen};
use crate::products;
use crate::rows::{Norm, RowKernels, Squares};
use crate::tokens::{Position, TokenCount};
use crate::weights::Weights;
use half::f16;
use std::ops::Range;

/// The kernels attention runs.
#[derive(Debug)]
pub struct Kernels<'a> {
    pub rows: RowKernels<'a>,
    pub attention: AttentionKernels<'a>,
    pub latent: LatentKernels<'a>,
    pub index: IndexKernels<'a>,
}

/// The norms of a layer's attention and the sinks of its heads.
#[derive(Debug)]
pub struct Constants {
    low_rank: Buffer<f32>,
    latent: Buffer<f32>,
    sinks: Buffer<f32>,
    index: Option<IndexConstants>,
}

/// The norms of an indexer's keys, and what the places in a group add to the scores of its tokens.
#[derive(Debug)]
struct IndexConstants {
    key: Buffer<f32>,
    places: Buffer<f32>,
    group: Buffer<f32>,
}

/// What a pass's tokens ask the indexer for groups with.
struct Asked {
    heads: Buffer<f32>,
    weights: Buffer<f32>,
}

/// Heads as their products are, neither normed nor turned.
const PLAIN: Prepare<'static> = Prepare {
    norm: None,
    rope_dim: 0,
    rope_base: 1.0,
    pairs: Pairs::Adjacent,
    at: At::Line(0),
    eps: 0.0,
};

/// Whether the kernels take attention of `sizes` with an indexer of `indexer`.
#[must_use]
pub fn takes(sizes: &AttentionSizes, indexer: &IndexerSizes) -> bool {
    let latents = sizes.latent == LATENT && sizes.turned == TURNED;
    latents && indexer.head_dim.is_multiple_of(32) && indexer.ratio.is_power_of_two()
}

impl Attention<'_> {
    /// Its norms and sinks on `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold them.
    pub fn constants_on(&self, gpu: &Gpu) -> Result<Constants, GpuError> {
        let w = &self.weights;
        let index = w.indexer.as_ref().map(|indexer| {
            Ok::<_, GpuError>(IndexConstants {
                key: gpu.upload(&indexer.key_norm)?,
                places: gpu.upload(&indexer.places)?,
                group: gpu.upload(&indexer.group_norm)?,
            })
        });
        Ok(Constants {
            low_rank: gpu.upload(&w.q_norm)?,
            latent: gpu.upload(&w.latent_norm)?,
            sinks: gpu.upload(&w.sinks)?,
            index: index.transpose()?,
        })
    }

    /// The indexer where tokens up to position `end` see more rows than they may attend over.
    fn asking(&self, end: usize) -> Option<&IndexerWeights<'_>> {
        (self.weights.indexer.as_ref()).filter(|_| end > self.indexer.top_k)
    }

    /// The matrices that multiply its tokens in a pass up to position `end`.
    fn reading(&self, end: usize) -> Vec<&Weights<'_>> {
        let w = &self.weights;
        let mut reading = vec![&w.q_a, &w.key, &w.gate];
        reading.extend(w.indexer.as_ref().map(|indexer| &indexer.key));
        reading.extend(self.asking(end).map(|indexer| &indexer.weigh));
        reading
    }

    /// The forms in which it reads the `tokens` tokens from `start` on.
    #[must_use]
    pub(in crate::hy) fn reads(&self, gpu: &Gpu, start: Position, tokens: usize) -> Forms {
        let end = start.0 as usize + tokens;
        products::forms(gpu, &self.reading(end), tokens)
    }

    /// A norm of the attention by `weight`.
    fn norm_by<'w>(&self, weight: &'w Slice<f32>) -> Norm<'w> {
        Norm {
            weight,
            width: weight.len(),
            eps: self.norm_eps,
            squares: Squares::Floats,
        }
    }

    /// [`Attention::forward`] on the GPU of `kernels`, which has `constants`: also the groups that each token picks beside its
    /// own, where there are more than it attends over.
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
        constants: &Constants,
        x: Tokens,
        stands: &Stands<Standing>,
        rows: &mut LayerRows,
    ) -> Result<(Buffer<f32>, Option<Buffer<u32>>), GpuError> {
        let (s, gpu) = (self.sizes, kernels.rows.gpu);
        let (first, tokens) = (stands.start.0 as usize, x.len() / self.weights.q_a.cols());
        let end = first + tokens;
        let with = With {
            kernels,
            constants,
            stands,
        };
        match rows {
            LayerRows::Picked { keys: held, index } => {
                let keys = |key: &Slice<f32>| {
                    self.put_keys(&with, key, 0..tokens, held.on_gpu_mut(), first)
                };
                let (begun, ()) = self.begin(with, x, keys)?;
                let own = begun.own.expect("an indexer where it picks");
                // TODO: make the groups' keys beside the queries too.
                let list = self.list(kernels, constants, own, begun.asked, stands, index)?;
                let picked = list.as_ref().map(|list| Picks::Blocks {
                    list: list.slice(..),
                    counts: None,
                    ratio: self.indexer.ratio,
                });
                let keys = LatentKeys {
                    rows: Some(&held.on_gpu().slice(..end * s.key())),
                    picked: picked.as_ref(),
                    own: None,
                    together: None,
                };
                let out = self.heads_on_gpu(begun.queries, &keys)?;
                Ok((out, list))
            }
            LayerRows::Window(window) => {
                let (ring, reach) = (window.slots(), self.window.0 as usize);
                let own = |rows, behind| OwnKeys {
                    rows,
                    ring: TokenCount::of(ring),
                    reach: self.window,
                    behind,
                };
                let over = |own| LatentKeys {
                    rows: None,
                    picked: None,
                    own: Some(own),
                    together: None,
                };
                if reach + tokens <= ring + 1 {
                    let keys = |key: &Slice<f32>| {
                        // As many as lie one after another before the ring goes round.
                        let mut at = 0;
                        while at < tokens {
                            let slot = (first + at) % ring;
                            let run = at..tokens.min(at + ring - slot);
                            at = run.end;
                            self.put_keys(&with, key, run, window.on_gpu_mut(), slot)?;
                        }
                        Ok(())
                    };
                    let (begun, ()) = self.begin(with, x, keys)?;
                    let rows = window.on_gpu().slice(..);
                    let out = self.heads_on_gpu(begun.queries, &over(own(&rows, false)))?;
                    return Ok((out, None));
                }
                let behind_ring = |key: &Slice<f32>| {
                    // SAFETY: the copy writes the ring, and the pass its keys after it, before the attention reads them.
                    let mut keys = unsafe { gpu.unwritten::<f16>((ring + tokens) * s.key()) }?;
                    let mut to = keys.slice_mut(..ring * s.key());
                    gpu.copy_into(&window.on_gpu().slice(..), &mut to)?;
                    self.put_keys(&with, key, 0..tokens, &mut keys, ring)?;
                    Ok(keys)
                };
                let (begun, keys) = self.begin(with, x, behind_ring)?;
                let kept =
                    gpu.fork(|| keep_latest(gpu, &keys, window.on_gpu_mut(), ring, first))?;
                let rows = keys.slice(..);
                let out = self.heads_on_gpu(begun.queries, &over(own(&rows, true)))?;
                kept.join()?;
                Ok((out, None))
            }
        }
    }

    /// [`Attention::forward_over`] on the GPU of `kernels`, which has `constants`: the groups in `list`, or all rows without
    /// one, are those that the layer of `rows` picked for the token before `start`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Attention::forward_over`].
    pub fn over_on_gpu(
        &self,
        kernels: &Kernels,
        constants: &Constants,
        x: Tokens,
        stands: &Stands<Standing>,
        rows: &mut LayerRows,
        list: Option<View<u32>>,
    ) -> Result<Buffer<f32>, GpuError> {
        let LayerRows::Picked { keys: held, .. } = rows else {
            panic!("the rows of a layer that picks");
        };
        let (first, ratio) = (stands.start.0 as usize, self.indexer.ratio);
        let tokens = x.len() / self.weights.q_a.cols();
        let with = With {
            kernels,
            constants,
            stands,
        };
        let (begun, ()) = self.begin(with, x, |key| {
            self.put_keys(&with, key, 0..tokens, held.on_gpu_mut(), first)
        })?;
        let together = (list.is_some()).then(|| Position::after((first - 1) / ratio * ratio));
        let picked = list.map(|list| Picks::Blocks {
            list,
            counts: None,
            ratio,
        });
        let keys = LatentKeys {
            rows: Some(&held.on_gpu().slice(..(first + tokens) * self.sizes.key())),
            picked: picked.as_ref(),
            own: None,
            together,
        };
        self.heads_on_gpu(begun.queries, &keys)
    }

    /// What the tokens of `x` attend with, and beside it what `keys` makes of their keys' products.
    fn begin<'k, K>(
        &self,
        with: With<'k>,
        x: Tokens,
        keys: impl FnOnce(&Slice<f32>) -> Result<K, GpuError>,
    ) -> Result<(Begun<'k>, K), GpuError> {
        let With {
            kernels,
            constants,
            stands,
        } = with;
        let (w, gpu) = (&self.weights, kernels.rows.gpu);
        let tokens = x.len() / w.q_a.cols();
        let end = stands.start.0 as usize + tokens;
        let mut products = products::of_all(gpu, &self.reading(end), x)?.into_iter();
        let mut product = || products.next().expect("a product for each matrix");
        let (low_rank, key, gates) = (product(), product(), product());
        // The keys wait for none of the queries, which take longer.
        let keys = gpu.fork(|| keys(&key))?;
        let int8 = w.q_b.takes_int8(gpu, tokens);
        let norm = self.norm_by(&constants.low_rank);
        let low_rank = kernels.rows.normed_rows(&low_rank, &norm, int8)?;
        let asks = self.asking(end).map(|indexer| &indexer.q);
        let from_low_rank: Vec<&Weights> = [&w.q_b].into_iter().chain(asks).collect();
        let mut heads = products::of_all(gpu, &from_low_rank, low_rank.tokens())?;
        let asked = asks.map(|_| heads.pop().expect("the indexer's heads"));
        let heads = heads.pop().expect("the queries");
        let own = w.indexer.as_ref().map(|_| product());
        let begun = Begun {
            queries: Queries {
                with,
                heads,
                gates,
                tokens,
            },
            own,
            asked: asked.map(|heads| Asked {
                heads,
                weights: product(),
            }),
        };
        Ok((begun, keys.join()?))
    }

    /// Heads turned by where their tokens stand, `at`.
    const fn turned<'s>(&self, at: At<'s>) -> Prepare<'s> {
        Prepare {
            rope_dim: self.sizes.turned,
            rope_base: self.rope_base,
            at,
            ..PLAIN
        }
    }

    /// The indexer's heads turned by where they stand, `at`.
    const fn asking_at<'s>(&self, at: At<'s>) -> Prepare<'s> {
        Prepare {
            norm: None,
            rope_dim: self.sizes.turned,
            rope_base: self.rope_base,
            pairs: Pairs::LastAdjacent,
            at,
            eps: 0.0,
        }
    }

    /// Writes the keys of the pass's tokens `which`, made of their products `new`, into `to` from row `first` on.
    fn put_keys(
        &self,
        with: &With,
        new: &Slice<f32>,
        which: Range<usize>,
        to: &mut Slice<f16>,
        first: usize,
    ) -> Result<(), GpuError> {
        let (s, k) = (self.sizes, &with.kernels.attention);
        let from = |offset| HeadsIn {
            stride: s.key(),
            offset: which.start * s.key() + offset,
            heads: 1,
        };
        let out = |dim, offset| HeadsOut {
            dim,
            stride: s.key(),
            offset,
        };
        let latent = Prepare {
            norm: Some(&with.constants.latent),
            eps: self.norm_eps,
            ..PLAIN
        };
        let count = which.len();
        // TODO: prepare both parts of a key in one launch.
        k.prepare_heads(new, from(0), latent, to, out(s.latent, 0), first, count)?;
        let stand = with.stands.tokens.past(k.gpu, which.start)?;
        let turned = self.turned(stand.at());
        let at = out(s.turned, s.latent);
        k.prepare_heads(new, from(s.latent), turned, to, at, first, count)
    }

    /// The layer's output for the tokens of `queries` over `keys`.
    // TODO: share this and the keys with GLM-5.4's attention, which differs by the sinks and the gates.
    fn heads_on_gpu(&self, queries: Queries, keys: &LatentKeys) -> Result<Buffer<f32>, GpuError> {
        let Queries {
            with,
            heads,
            gates,
            tokens,
        } = queries;
        let With {
            kernels,
            constants,
            stands,
        } = with;
        let (w, s, gpu) = (&self.weights, self.sizes, kernels.rows.gpu);
        let k = &kernels.attention;
        let from = |offset| HeadsIn {
            stride: s.query,
            offset,
            heads: self.heads,
        };
        let all = tokens * self.heads;
        // SAFETY: preparing writes every head's part.
        let (mut plain, mut turned) = unsafe {
            (
                gpu.unwritten(all * s.plain())?,
                gpu.unwritten(all * s.turned)?,
            )
        };
        // TODO: split the queries in one launch, or multiply by the two parts' own rows of the matrix.
        let to = HeadsOut::packed(s.plain());
        k.prepare_heads_f32(&heads, from(0), PLAIN, &mut plain, to, 0, tokens)?;
        let (by, to) = (self.turned(stands.tokens.at()), HeadsOut::packed(s.turned));
        k.prepare_heads_f32(&heads, from(s.plain()), by, &mut turned, to, 0, tokens)?;
        drop(heads);
        let HeadProducts { rows, order } = w.to_latent.apply_on_gpu(gpu, &plain)?;
        drop(plain);
        let latents = LatentQueries {
            latents: &rows,
            order,
            turned: &turned,
            sinks: Some(&constants.sinks),
        };
        // TODO: attend over the keys of a run of a long pass's tokens at a time: the heads of 64 take 400 KB a token.
        let latent = &kernels.latent;
        let sums = latent.attend(
            latents,
            keys,
            self.heads,
            stands.start,
            s.scale(),
            Forms::FLOATS,
        )?;
        drop((rows, turned));
        let products = w.from_latent.apply_on_gpu(gpu, &sums.into_floats())?;
        let gated = latent.gate(&products, &gates, self.heads, tokens)?;
        drop((products, gates));
        w.out.apply_on_gpu(gpu, &gated)
    }

    /// Takes the tokens that stand as `stands` says, whose products with the matrix of index keys are `own`, into `index`, with a key
    /// for each group they complete; gives the groups that each token attends over beside its own where they are `asked`
    /// for.
    fn list(
        &self,
        kernels: &Kernels,
        constants: &Constants,
        mut own: Buffer<f32>,
        asked: Option<Asked>,
        stands: &Stands<Standing>,
        index: &mut Index,
    ) -> Result<Option<Buffer<u32>>, GpuError> {
        let (gpu, i, ratio) = (kernels.rows.gpu, self.indexer, self.indexer.ratio);
        let indexer = self.weights.indexer.as_ref().expect("an indexer");
        let norms = constants.index.as_ref().expect("its norms");
        let k = &kernels.attention;
        let start = stands.start;
        let (first, tokens) = (start.0 as usize, own.len() / i.head_dim);
        let end = first + tokens;
        kernels
            .rows
            .norm_rows(&mut own, &self.norm_by(&norms.key))?;
        let [parts, scores] =
            products::of_each(gpu, [&indexer.part, &indexer.score], (&own).into())?;
        let parts = index.parts.joined_with(gpu, start, parts)?;
        let scores = index.scores.joined_with(gpu, start, scores)?;
        let whole = parts.whole();
        if !whole.is_empty() {
            let (parts, scores) = (parts.rows(whole.clone()), scores.rows(whole.clone()));
            let places = Some(&*norms.places);
            let pooled = (kernels.rows).pool_groups(&parts, &scores, places, i.head_dim, ratio)?;
            let by = Prepare {
                norm: Some(&norms.group),
                eps: self.norm_eps,
                ..self.asking_at(stands.groups.spaced(ratio))
            };
            let (one, to, count) = (
                HeadsIn::packed(1, i.head_dim),
                HeadsOut::packed(i.head_dim),
                whole.len() / ratio,
            );
            let groups = index.groups.on_gpu_mut();
            k.prepare_heads_f32(&pooled, one, by, groups, to, whole.start / ratio, count)?;
        }
        parts.keep(gpu)?;
        scores.keep(gpu)?;
        let Some(Asked { heads, weights }) = asked else {
            return Ok(None);
        };
        // The first token of a conversation has no group before its own.
        let skipped = usize::from(first == 0);
        let asking = tokens - skipped;
        // SAFETY: turning writes every head, and picking each token's count and as many of its slots, all that is read.
        let (mut queries, mut picks, mut counts) = unsafe {
            (
                gpu.unwritten::<f32>(asking * i.heads * i.head_dim)?,
                gpu.unwritten::<u32>(asking * i.picked())?,
                gpu.unwritten::<i32>(asking)?,
            )
        };
        let from = HeadsIn {
            offset: skipped * i.heads * i.head_dim,
            ..HeadsIn::packed(i.heads, i.head_dim)
        };
        let stand = stands.tokens.past(gpu, skipped)?;
        let by = self.asking_at(stand.at());
        let to = HeadsOut::packed(i.head_dim);
        k.prepare_heads_f32(&heads, from, by, &mut queries, to, 0, asking)?;
        let weights = match skipped {
            0 => weights,
            _ => gpu.suffix(&weights, i.heads)?,
        };
        let shape = IndexHeads {
            count: i.heads,
            dim: i.head_dim,
            scale: i.scale(),
            exact: Exact::InF32,
        };
        // A token sees the groups that end before its own begins: those that are done by the token before it.
        let seen = Seen {
            start: Position::after(first + skipped - 1),
            tokens: asking,
            ratio,
            keys: (end - 1) / ratio,
        };
        let best = Best {
            k: i.picked(),
            picks: &mut picks,
            counts: &mut counts,
        };
        let groups = index.groups.on_gpu();
        (kernels.index).best(&queries, &weights, groups, shape, seen, best)?;
        if skipped == 0 {
            return Ok(Some(picks));
        }
        // SAFETY: the first token reads no slot, and the copy writes the others'.
        let mut lists = unsafe { gpu.unwritten::<u32>(tokens * i.picked()) }?;
        let mut to = lists.slice_mut(i.picked()..);
        gpu.copy_into(&picks.slice(..), &mut to)?;
        Ok(Some(lists))
    }
}

/// What a pass's tokens attend with, before what they attend over is known: their queries, and the products of their index
/// keys with what they ask the indexer with.
struct Begun<'k> {
    queries: Queries<'k>,
    own: Option<Buffer<f32>>,
    asked: Option<Asked>,
}

/// What a pass runs on, and where its tokens stand.
#[derive(Clone, Copy)]
struct With<'k> {
    kernels: &'k Kernels<'k>,
    constants: &'k Constants,
    stands: &'k Stands<Standing>,
}

/// The queries of a pass's `tokens` tokens before they are turned, and the gates of what their heads give.
struct Queries<'k> {
    with: With<'k>,
    heads: Buffer<f32>,
    gates: Buffer<f32>,
    tokens: usize,
}
