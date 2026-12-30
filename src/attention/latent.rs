//! Multi-head latent attention: all heads of a token attend over keys they share, each a latent, which is its value too,
//! and a part turned by the key's position.

#[cfg(test)]
mod tests;

use super::per_head::HeadOrder;
use super::{AttentionKernels, Picks, or_null};
use crate::backend::{AttendLatent, LatentForm};
use crate::gpu::{Forms, Function, Gpu, GpuError, LaunchConfig, Slice, View, int8_row_bytes};
use crate::ops::dot;
use crate::products::Written;
use crate::rows::int;
use crate::threads::crew;
use crate::tokens::{Position, TokenCount};
use half::f16;

/// The values of a latent, of a key's turned part, and of a key, which has the one after the other.
pub const LATENT: usize = 512;
pub const TURNED: usize = 64;
pub const LATENT_KEY: usize = LATENT + TURNED;

/// The keys that a part of a token's is a multiple of: two tiles.
const PART_KEYS: usize = 64;

/// The threads of a block of `merge_latent`, a warp for each of eight heads.
const MERGE_THREADS: u32 = 256;

/// The heads of a pass's tokens: their [`LATENT`] values as `order` puts them, and their [`TURNED`] ones, a token's heads
/// one after another.
#[derive(Clone, Copy, Debug)]
pub struct LatentQueries<'q> {
    pub latents: &'q Slice<f32>,
    pub order: HeadOrder,
    pub turned: &'q Slice<f32>,
}

/// The keys that a pass's tokens attend over.
#[derive(Clone, Copy, Debug)]
pub struct LatentKeys<'k> {
    /// The keys of every token up to the pass's last.
    pub rows: &'k View<'k, f16>,
    /// Those of them that each token attends over, as blocks of one row, where it is not all up to its own.
    pub picked: Option<&'k Picks<'k>>,
    /// The keys of a later run of the layer, which its tokens attend over beside those of the first.
    pub own: Option<OwnKeys<'k>>,
}

/// The latest keys of a layer's run: a ring of `ring` keys, then one for each token of the pass, each of which attends
/// over the last `reach` up to its own.
#[derive(Clone, Copy, Debug)]
pub struct OwnKeys<'k> {
    pub rows: &'k View<'k, f16>,
    pub ring: TokenCount,
    pub reach: TokenCount,
}

/// The kernels of multi-head latent attention on `gpu`.
#[derive(Debug)]
pub struct LatentKernels<'g> {
    gpu: &'g Gpu,
    kernels: AttendLatent<Function>,
}

impl<'g> LatentKernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let AttendLatent { many, few, merge } = gpu.backend().attend_latent();
        let load = |form: LatentForm| {
            Ok::<_, GpuError>(LatentForm {
                kernel: gpu.function_sharing(form.kernel, form.shared)?,
                heads: form.heads,
                threads: form.threads,
                shared: form.shared,
            })
        };
        let kernels = AttendLatent {
            many: load(many)?,
            few: load(few)?,
            merge: gpu.function(merge)?,
        };
        Ok(Self { gpu, kernels })
    }

    /// Each of the `heads` heads of the tokens in `queries`, which stand from `start` on, attends over its token's keys
    /// of `keys` with its scores scaled by `scale`: its [`LATENT`] values, a token's heads one after another, in f16
    /// where what `reads` them takes that, with an int8 row a head where it takes plain ones and a merge writes them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the heads are not whole blocks, or the queries, the keys or the picks are not those of the tokens.
    pub(crate) fn attend(
        &self,
        queries: LatentQueries,
        keys: &LatentKeys,
        heads: usize,
        start: Position,
        scale: f32,
        reads: Forms,
    ) -> Result<Written, GpuError> {
        let tokens = queries.latents.len() / (heads * LATENT);
        let (form, part) = self.split(tokens * heads, keys.most(tokens, start));
        self.attend_in(form, part, queries, keys, heads, start, scale, reads)
    }

    /// The kernel for so many heads of tokens over up to `rows` keys each, and the keys of a part where the blocks for
    /// whole tokens would leave multiprocessors idle.
    // TODO: have yas time the parts and the kernels on its card.
    fn split(&self, heads: usize, rows: usize) -> (&LatentForm<Function>, Option<usize>) {
        let AttendLatent { many, few, .. } = &self.kernels;
        let blocks = heads.div_ceil(few.heads).max(1);
        let each = self.gpu.multiprocessors() as usize / blocks;
        let part = rows.div_ceil(each.max(1)).next_multiple_of(PART_KEYS);
        let form = if each == 0 { many } else { few };
        (form, (part < rows).then_some(part))
    }

    /// [`Self::attend`] by the kernel of `form`, a block for each `part` keys of a token where given.
    #[expect(
        clippy::too_many_arguments,
        reason = "attend's arguments, the kernel and the split"
    )]
    fn attend_in(
        &self,
        form: &LatentForm<Function>,
        part: Option<usize>,
        queries: LatentQueries,
        keys: &LatentKeys,
        heads: usize,
        start: Position,
        scale: f32,
        reads: Forms,
    ) -> Result<Written, GpuError> {
        let tokens = queries.latents.len() / (heads * LATENT);
        let all = tokens * heads;
        assert!(heads.is_multiple_of(form.heads), "whole blocks of heads");
        assert_eq!(queries.latents.len(), all * LATENT, "whole tokens");
        assert_eq!(queries.turned.len(), all * TURNED, "a turned part a head");
        let end = start.0 as usize + tokens;
        assert!(keys.rows.len() >= end * LATENT_KEY, "a key for each token");
        // SAFETY: a block writes the values of its heads, or the merge does from its parts.
        let mut out = unsafe { Written::unwritten(self.gpu, all * LATENT, reads.halves) }?;
        if tokens == 0 {
            return Ok(out);
        }
        let most_parts = part.map_or(1, |part| keys.most(tokens, start).div_ceil(part));
        let mut parts = part
            // SAFETY: the merge reads the parts that hold keys of a token, which a block each writes.
            .map(|_| unsafe { self.gpu.unwritten::<f32>(all * most_parts * (LATENT + 2)) })
            .transpose()?;
        // TODO: round them in the launch of heads without parts too.
        let mut rows = (parts.is_some() && reads.plain())
            // SAFETY: the merge writes each head's row.
            .then(|| unsafe { self.gpu.unwritten::<u8>(all * int8_row_bytes(LATENT)) })
            .transpose()?;
        let (lists, counts, slots) = keys.lists(tokens);
        let own = keys.own.map(|own| own.checked(tokens));
        let (ring, reach) = own.map_or((0, 0), |own| (own.ring(), own.reach()));
        let [head_stride, token_stride] = queries.order.strides(heads, tokens).map(int);
        let [slots, start, ring, reach, count, part, most] = [
            slots,
            start.0 as usize,
            ring,
            reach,
            heads,
            part.unwrap_or(0),
            most_parts,
        ]
        .map(int);
        let dim = |n: usize| u32::try_from(n).expect("blocks fit in u32");
        let queue = out.queue();
        let (to, written) = out.argument(&queue);
        let mut launch = self.gpu.launcher(&form.kernel);
        launch.arg(&to).arg(queries.latents);
        launch.arg(&head_stride).arg(&token_stride);
        launch.arg(queries.turned).arg(keys.rows);
        or_null(&mut launch, lists);
        or_null(&mut launch, counts);
        launch.arg(&slots).arg(&start);
        or_null(&mut launch, own.map(|own| own.rows));
        launch.arg(&ring).arg(&reach).arg(&count).arg(&scale);
        or_null(&mut launch, parts.as_mut());
        launch.arg(&part).arg(&most);
        let config = LaunchConfig {
            grid_dim: (dim(all / form.heads), dim(most_parts), 1),
            block_dim: (form.threads, 1, 1),
            shared_mem_bytes: form.shared,
        };
        self.gpu.timed(c"attend_latent", 0, || {
            // SAFETY: a block reads its heads' queries and the keys that its token's list names, that lie up to its own,
            // or that its run's ring and pass hold; it writes its heads' values, or their slots of its part.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        if let Some(parts) = &parts {
            let mut launch = self.gpu.launcher(&self.kernels.merge);
            launch.arg(&to).arg(parts).arg(&part).arg(&most);
            or_null(&mut launch, lists);
            or_null(&mut launch, counts);
            launch.arg(&slots).arg(&start).arg(&reach).arg(&count);
            or_null(&mut launch, rows.as_mut());
            let config = LaunchConfig {
                grid_dim: (dim(tokens), dim(heads.div_ceil(8)), dim(LATENT / 32)),
                block_dim: (MERGE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            self.gpu.timed(c"merge_latent", 0, || {
                // SAFETY: a block reads the parts that hold its token's keys and writes 32 values of each of its heads.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
        }
        drop(written);
        Ok(match (out, rows) {
            (Written::Floats(floats), Some(rows)) => Written::Rounded(floats, rows),
            (out, _) => out,
        })
    }
}

impl<'k> LatentKeys<'k> {
    /// The most keys that one of `tokens` tokens from `start` on attends over.
    fn most(&self, tokens: usize, start: Position) -> usize {
        let start = start.0 as usize;
        let own = self.own.map_or(0, |own| own.reach().min(start + tokens));
        AttentionKernels::attended(tokens, start, self.picked) + own
    }

    /// The lists of the picks of `tokens` tokens, their counts where they have any, and the slots of a list.
    fn lists(&self, tokens: usize) -> (Option<&'k View<'k, u32>>, Option<&'k Slice<i32>>, usize) {
        match self.picked {
            None => (None, None, 0),
            Some(Picks::Blocks {
                list,
                counts,
                ratio: 1,
            }) => {
                assert!(list.len().is_multiple_of(tokens), "as many slots a token");
                let counted = counts.is_none_or(|counts| counts.len() >= tokens);
                assert!(counted, "a count a token");
                (Some(list), *counts, list.len() / tokens)
            }
            Some(_) => panic!("lists of single rows"),
        }
    }
}

impl OwnKeys<'_> {
    fn ring(&self) -> usize {
        self.ring.0 as usize
    }

    fn reach(&self) -> usize {
        self.reach.0 as usize
    }

    /// Itself, once it has the keys that `tokens` tokens attend over.
    fn checked(self, tokens: usize) -> Self {
        let rows = self.rows.len() / LATENT_KEY;
        assert!(rows >= self.ring() + tokens, "a key for each token");
        assert!(self.ring.0 + 1 >= self.reach.0, "a ring of the keys before");
        self
    }
}

/// Each head of `query`, a head a sink, attends over `keys` of its width, whose first values are what it sums, its
/// scores scaled by `scale`, with its sink taking a share of the weight.
pub(crate) fn attend(query: &[f32], keys: &[&[f32]], sinks: &[f32], scale: f32, out: &mut [f32]) {
    let [from, to] = [query.len(), out.len()].map(|len| len / sinks.len());
    let heads = out.chunks_mut(to).zip(query.chunks(from));
    crew().for_each(heads.zip(sinks).collect(), |((out, query), sink)| {
        let scores: Vec<f32> = keys.iter().map(|key| dot(query, key) * scale).collect();
        let max = scores.iter().fold(f32::NEG_INFINITY, |max, s| max.max(*s));
        out.fill(0.0);
        let mut total = 0.0;
        for (key, score) in keys.iter().zip(&scores) {
            let weight = (score - max).exp();
            total += weight;
            for (out, value) in out.iter_mut().zip(*key) {
                *out += weight * value;
            }
        }
        total += (sink - max).exp();
        for out in out {
            *out /= total;
        }
    });
}
