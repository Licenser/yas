//! `DFlash 2`: a few layers that draft a block of tokens at once. Each attends over what it keeps of the backbone's last
//! positions and over the block; a selector then picks among each row's likeliest tokens by the pick before.
//!
//! What it computes follows its publisher's model, under the MIT licence in `third_party/dflash2/LICENSE`.

mod decode;
mod load;
mod selector;
#[cfg(test)]
mod tests;

pub use load::{LoadError, Settings};

use crate::attention::{AttentionKernels, Heads, HeadsIn, HeadsOut, Picks, Prepare, Stored};
use crate::experts::Expert;
use crate::gpu::{Buffer, Forms, Gpu, GpuError, Slice};
use crate::products::of_each;
use crate::rows::{Norm, RowKernels};
use crate::sequence::{Part, Parts, Walk};
use crate::weights::Weights;
use half::f16;
use selector::Selector;
use std::ops::Range;

/// The width of the heads that the attention's kernels take: two key heads of a drafter's side by side.
const PAIR: usize = 256;

/// A convolution of each row with the one before it, on both sides of a layer's part.
struct Convolution<'a> {
    /// The weights of a row and of the one before it, for the side ahead and then for the one behind.
    base: Buffer<f32>,
    /// Makes a row's gates out of it: one for each group of values and each row of `base`.
    gates: Weights<'a>,
    group: usize,
}

impl Convolution<'_> {
    const AHEAD: usize = 0;
    const BEHIND: usize = 1;

    /// The rows of `x` convolved ahead of a part, and the gates that [`Convolution::finish`] takes.
    fn start(&self, rows: &RowKernels, x: &Slice<f32>) -> Result<[Buffer<f32>; 2], GpuError> {
        let gates = self.gates.apply_on_gpu(rows.gpu, x)?;
        // SAFETY: the convolution writes every value.
        let mut out = unsafe { rows.gpu.unwritten(x.len()) }?;
        let by = (&*self.base, &*gates);
        rows.convolve_rows(x, by, Self::AHEAD, self.group, &mut out, false)?;
        Ok([out, gates])
    }

    /// Adds the rows of `y`, a part's outputs, convolved to those of `x`.
    fn finish(
        &self,
        rows: &RowKernels,
        y: &Slice<f32>,
        gates: &Slice<f32>,
        x: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        rows.convolve_rows(y, (&self.base, gates), Self::BEHIND, self.group, x, true)
    }
}

/// A layer: attention, then a gated network, each between the two sides of a convolution.
struct Layer<'a> {
    norms: [Buffer<f32>; 2],
    convolutions: [Convolution<'a>; 2],
    /// The queries, keys and values, and the output.
    attention: [Weights<'a>; 4],
    /// Of a query's and of a key's head; the first times what the kernels' wider heads divide a score by too much.
    head_norms: [Buffer<f32>; 2],
    feed: Expert<'a>,
}

/// A drafter, its matrices on the GPU that its backbone's tokens leave from.
pub struct Dflash2<'a> {
    settings: Settings,
    gpu: &'a Gpu,
    rows: RowKernels<'a>,
    attention: AttentionKernels<'a>,
    /// Makes the layers' context out of what the backbone hands out for a token.
    context: Weights<'a>,
    context_norm: Buffer<f32>,
    layers: Vec<Layer<'a>>,
    /// The norm before the backbone's head.
    norm: Buffer<f32>,
    selector: Selector<'a>,
}

/// What it keeps of a sequence: each layer's keys and values of the last positions, in f16, a token's key heads a row.
pub struct Kept {
    layers: Vec<[Part<f16>; 2]>,
    notes: (),
}

impl Kept {
    /// One that holds nothing yet, of a drafter of `settings`.
    fn new(settings: &Settings) -> Self {
        let part = || Part::window(settings.kv_heads * settings.head_dim, settings.window);
        let layers = (0..settings.layers).map(|_| [part(), part()]).collect();
        Self { layers, notes: () }
    }
}

impl Parts for Kept {
    type Notes = ();

    // The tokens it is handed are those that stay.
    const BACK: usize = 1;

    fn notes(&self) -> &() {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut () {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        let mut parts = self.layers.iter_mut().flatten();
        parts.try_for_each(|part| walk.part(part, next))
    }
}

/// The lists that put a block's queries, each half as wide as the attention's kernels take them, beside zeros into the
/// half of the pair of key heads that theirs is, and take that half of the outputs back.
struct Pads {
    zeros: Buffer<f16>,
    queries: Buffer<u32>,
    outputs: Buffer<u32>,
}

impl Pads {
    /// Those of a `block` of tokens.
    fn new(gpu: &Gpu, settings: &Settings, block: usize) -> Result<Self, GpuError> {
        let [queries, outputs] = padded(block, [settings.heads, settings.kv_heads]);
        Ok(Self {
            zeros: gpu.upload(&vec![f16::ZERO; settings.head_dim])?,
            queries: gpu.upload(&queries)?,
            outputs: gpu.upload(&outputs)?,
        })
    }
}

/// The heads that lie side by side in each wider one, for the queries of a `block` of tokens and then one head of
/// zeros; and where each query's outputs lie among the halves of the wider ones.
fn padded(block: usize, [heads, kv_heads]: [usize; 2]) -> [Vec<u32>; 2] {
    let all = block * heads;
    let row = |n: usize| u32::try_from(n).expect("heads fit in u32");
    let half = |head: usize| head % heads / (heads / kv_heads) % 2;
    let queries = (0..all).flat_map(|head| {
        let mut halves = [all; 2];
        halves[half(head)] = head;
        halves.map(row)
    });
    let outputs = (0..all).map(|head| row(2 * head + half(head)));
    [queries.collect(), outputs.collect()]
}

/// The runs of slots, next to each other, that `positions` have in a window of `slots`: each its first slot, and the
/// first of the positions there and how many they are.
fn runs(positions: Range<usize>, slots: usize) -> impl Iterator<Item = (usize, Range<usize>)> {
    let mut next = positions.start;
    std::iter::from_fn(move || {
        let end = positions.end.min((next / slots + 1) * slots);
        let run = next..end;
        next = end;
        (!run.is_empty()).then(|| (run.start % slots, run))
    })
}

/// The slots, for each token of a block after `end` positions, of those it attends over: the last `reach` positions,
/// oldest first, then the tokens of the block, up to itself where `causal`; and how many they are for each token.
fn listed(
    end: usize,
    block: usize,
    [reach, slots]: [usize; 2],
    causal: bool,
) -> (Vec<u32>, Vec<i32>) {
    let first = end.saturating_sub(reach);
    let slot = |position: usize| u32::try_from(position % slots).expect("slots fit in u32");
    let row: Vec<u32> = (first..end + block).map(slot).collect();
    let seen = |token| end - first + if causal { token + 1 } else { block };
    let counts = (0..block).map(|token| i32::try_from(seen(token)).expect("slots fit in i32"));
    (row.repeat(block), counts.collect())
}

impl Dflash2<'_> {
    /// The keys and values that each layer makes of the tokens for which the backbone handed out `taps`, a row of its
    /// layers' one after another for each.
    fn heads(&self, taps: &Slice<f32>) -> Result<Vec<[Buffer<f32>; 2]>, GpuError> {
        let mut context = self.context.apply_on_gpu(self.gpu, taps)?;
        let norm = Norm::as_host(&self.context_norm, self.settings.eps);
        self.rows.norm_rows(&mut context, &norm)?;
        let of = |layer: &Layer| {
            let [_, keys, values, _] = &layer.attention;
            of_each(self.gpu, [keys, values], (&*context).into())
        };
        self.layers.iter().map(of).collect()
    }

    /// Keeps each layer's `heads` of the tokens from position `start` on in `kept`.
    fn keep(
        &self,
        heads: &[[Buffer<f32>; 2]],
        start: usize,
        kept: &mut Kept,
    ) -> Result<(), GpuError> {
        let width = self.settings.kv_heads * self.settings.head_dim;
        for ((layer, heads), kept) in self.layers.iter().zip(heads).zip(&mut kept.layers) {
            let positions = start..start + heads[0].len() / width;
            self.store(layer, heads, positions, kept)?;
        }
        Ok(())
    }

    /// Writes the `heads` of keys and of values of the tokens at `positions` into their slots of `kept`.
    fn store(
        &self,
        layer: &Layer,
        heads: &[Buffer<f32>; 2],
        positions: Range<usize>,
        kept: &mut [Part<f16>; 2],
    ) -> Result<(), GpuError> {
        let s = &self.settings;
        let slots = kept[0].slots();
        for (slot, run) in runs(positions.clone(), slots) {
            let layout = HeadsIn {
                offset: (run.start - positions.start) * s.kv_heads * s.head_dim,
                ..HeadsIn::packed(s.kv_heads, s.head_dim)
            };
            let turned = s.prepare(Some(&layer.head_norms[1]), run.start);
            let plain = Prepare {
                norm: None,
                rope_dim: 0,
                ..turned
            };
            for ((heads, kept), prepare) in heads.iter().zip(kept.iter_mut()).zip([turned, plain]) {
                let to = kept.on_gpu_mut();
                (self.attention).prepare_heads(
                    heads,
                    layout,
                    prepare,
                    to,
                    HeadsOut::packed(s.head_dim),
                    slot,
                    run.len(),
                )?;
            }
        }
        Ok(())
    }

    /// The rows of a block that starts with `x`, its tokens' embeddings, after the `end` positions that `kept` holds,
    /// as the layers leave them: the block's own keys and values lie in the slots of positions to come.
    fn run(
        &self,
        mut x: Buffer<f32>,
        end: usize,
        kept: &mut Kept,
    ) -> Result<Buffer<f32>, GpuError> {
        let (settings, gpu, rows) = (&self.settings, self.gpu, &self.rows);
        let block = x.len() / settings.dim;
        let slots = kept.layers[0][0].slots();
        let (list, counts) = listed(end, block, [settings.window, slots], settings.causal);
        let (list, counts) = (gpu.upload(&list)?, gpu.upload(&counts)?);
        let picks = Picks::Blocks {
            list: list.slice(..),
            counts: Some(&counts),
            ratio: 1,
        };
        let pads = Pads::new(gpu, settings, block)?;
        let ones = rows.ones(block)?;
        for (layer, kept) in self.layers.iter().zip(&mut kept.layers) {
            let [ahead_attention, ahead_feed] = &layer.norms;
            let [around_attention, around_feed] = &layer.convolutions;
            let normed = |x: &Slice<f32>, norm| {
                rows.normed_rows(x, &Norm::as_host(norm, settings.eps), false)
            };
            let row = normed(&x, ahead_attention)?;
            let [row, gates] = around_attention.start(rows, row.floats())?;
            let [q, k, v, out] = &layer.attention;
            let [q, k, v] = of_each(gpu, [q, k, v], (&*row).into())?;
            self.store(layer, &[k, v], end..end + block, kept)?;
            let outputs = self.attend(layer, &q, end, kept, &picks, &pads)?;
            let outputs = out.apply_on_gpu(gpu, &outputs)?;
            around_attention.finish(rows, &outputs, &gates, &mut x)?;
            let row = normed(&x, ahead_feed)?;
            let [row, gates] = around_feed.start(rows, row.floats())?;
            let outputs = (layer.feed).apply_on_gpu(rows, &*row, &ones.slice(..block))?;
            around_feed.finish(rows, &outputs, &gates, &mut x)?;
        }
        rows.norm_rows(&mut x, &Norm::as_host(&self.norm, settings.eps))?;
        Ok(x)
    }

    /// The outputs of a block's heads for the products `q` of its tokens, which attend over the rows of `kept` that
    /// `picks` names.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        layer: &Layer,
        q: &Slice<f32>,
        end: usize,
        kept: &[Part<f16>; 2],
        picks: &Picks,
        pads: &Pads,
    ) -> Result<Buffer<f32>, GpuError> {
        let (s, gpu) = (&self.settings, self.gpu);
        let tokens = q.len() / (s.heads * s.head_dim);
        // One head more, of the zeros.
        // SAFETY: the preparation and the copy write every value.
        let mut queries = unsafe { gpu.unwritten::<f16>(q.len() + s.head_dim) }?;
        let layout = HeadsIn::packed(s.heads, s.head_dim);
        let prepare = s.prepare(Some(&layer.head_norms[0]), end);
        (self.attention).prepare_heads(
            q,
            layout,
            prepare,
            &mut queries,
            HeadsOut::packed(s.head_dim),
            0,
            tokens,
        )?;
        gpu.copy_into(&pads.zeros.slice(..), &mut queries.slice_mut(q.len()..))?;
        let queries = (self.rows).gather_rows(&queries, &pads.queries.slice(..), s.head_dim)?;
        let heads = Heads {
            queries: s.heads,
            keys: s.kv_heads / 2,
            dim: PAIR,
        };
        let [keys, values] = kept;
        let stored = Stored::Halves([keys.on_gpu(), values.on_gpu()]);
        let picks = Some(picks);
        let out = (self.attention).attend_each(
            &queries.slice(..),
            stored,
            heads,
            0,
            None,
            picks,
            Forms::FLOATS,
        )?;
        let out = out.into_floats();
        (self.rows).gather_rows(&out, &pads.outputs.slice(..), s.head_dim)
    }
}
