//! Multi-head latent attention: all heads of a token attend over keys they share, each a latent, which is its value too,
//! and a part turned by the key's position.

#[cfg(test)]
mod tests;

use super::per_head::{HeadOrder, HeadProducts};
use super::{Picks, or_null};
use crate::backend::{AttendLatent, LatentForm};
use crate::gpu::{
    Buffer, Forms, Function, Gpu, GpuError, LaunchConfig, Slice, View, int8_row_bytes,
};
use crate::ops::dot;
use crate::products::Written;
use crate::rows::{int, spread};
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
/// one after another. Each head has a sink where `sinks` gives their scores: a key that takes its share of the weight and
/// adds nothing.
#[derive(Clone, Copy, Debug)]
pub struct LatentQueries<'q> {
    pub latents: &'q Slice<f32>,
    pub order: HeadOrder,
    pub turned: &'q Slice<f32>,
    pub sinks: Option<&'q Slice<f32>>,
}

/// The keys that a pass's tokens attend over.
#[derive(Clone, Copy, Debug)]
pub struct LatentKeys<'k> {
    /// The keys of every token up to the pass's last, where the tokens attend over some of them.
    pub rows: Option<&'k View<'k, f16>>,
    /// Those of them that each token attends over, as blocks of a power of two of rows, where it is not all up to its own.
    /// Of blocks of several rows each token attends over its own up to itself too, which its list does not name.
    pub picked: Option<&'k Picks<'k>>,
    /// The latest keys of a layer that keeps no others, or of a later run of it, which its tokens attend over beside those
    /// of the first.
    pub own: Option<OwnKeys<'k>>,
    /// The first row that each token attends over beside those listed, up to its own, where the tokens share one list: a
    /// block of drafts does, which goes on from the token that the list was made for.
    pub together: Option<Position>,
}

/// The latest keys of a layer's run: a ring of `ring` keys, a key in the slot of its position modulo `ring`, of which each
/// token of the pass attends over the last `reach` up to its own.
#[derive(Clone, Copy, Debug)]
pub struct OwnKeys<'k> {
    pub rows: &'k View<'k, f16>,
    pub ring: TokenCount,
    pub reach: TokenCount,
    /// Whether the keys of the pass's tokens lie behind the ring, one after another, and not in it.
    pub behind: bool,
}

/// The lists that name the blocks each token attends over, as the kernels take them.
struct Lists<'k> {
    rows: Option<&'k View<'k, u32>>,
    counts: Option<&'k Slice<i32>>,
    /// The slots of a token's list, and the power of two that a block has rows.
    slots: usize,
    bits: usize,
    /// The first row beside those listed where all tokens share the first list, else -1.
    together: i32,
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
        let AttendLatent {
            many,
            few,
            merge,
            gate,
        } = gpu.backend().attend_latent();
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
            gate: gpu.function(gate)?,
        };
        Ok(Self { gpu, kernels })
    }

    /// Checks that blocks of the kernels share out `heads` heads a token evenly.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when they do not.
    pub fn takes(&self, heads: usize) -> Result<(), GpuError> {
        let blocks = [&self.kernels.many, &self.kernels.few].map(|form| form.heads);
        let whole = blocks.iter().all(|&block| heads.is_multiple_of(block));
        GpuError::unless(
            whole,
            format_args!("{heads} heads over shared latents, in blocks of {blocks:?}"),
        )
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

    /// What the `heads` heads of each token give in `products`, each value times the sigmoid of its own in `gates`: there,
    /// as in what it gives, a token's heads lie one after another.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When there is not a gate for each value of whole tokens.
    // TODO: write the forms that the matrix after it reads, in place of a launch that rounds what this gives.
    pub fn gate(
        &self,
        products: &HeadProducts,
        gates: &Slice<f32>,
        heads: usize,
        tokens: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let (rows, all) = (&products.rows, tokens * heads);
        assert_eq!(rows.len(), gates.len(), "a gate for each value");
        assert!(rows.len().is_multiple_of(all.max(1)), "whole tokens");
        // SAFETY: gate_heads writes each value, a thread each.
        let mut out = unsafe { self.gpu.unwritten(rows.len()) }?;
        let [head_stride, token_stride] = products.order.strides(heads, tokens).map(int);
        let [count, each, width] = [tokens, heads, rows.len() / all.max(1)].map(int);
        let mut launch = self.gpu.launcher(&self.kernels.gate);
        launch.arg(rows).arg(&head_stride).arg(&token_stride);
        launch.arg(gates).arg(&mut out);
        launch.arg(&count).arg(&each).arg(&width);
        self.gpu.timed(c"gate_heads", 0, || {
            // SAFETY: a thread reads a value of a head and its gate, and writes it gated.
            unsafe { launch.launch(spread(rows.len())) }?;
            Ok(())
        })?;
        Ok(out)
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
        let held = keys.rows.is_none_or(|rows| rows.len() >= end * LATENT_KEY);
        assert!(held, "a key for each token");
        assert!(keys.rows.is_some() || keys.own.is_some(), "keys");
        let fits = queries.sinks.is_none_or(|sinks| sinks.len() == heads);
        assert!(fits, "a sink a head");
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
        let lists = keys.lists(tokens);
        let own = keys.own.map(|own| own.checked(tokens));
        let (ring, reach) = own.map_or((0, 0), |own| (own.ring(), own.reach()));
        let behind = i32::from(own.is_some_and(|own| own.behind));
        let [head_stride, token_stride] = queries.order.strides(heads, tokens).map(int);
        let [slots, bits, start, ring, reach, count, part, most] = [
            lists.slots,
            lists.bits,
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
        let together = lists.together;
        let mut launch = self.gpu.launcher(&form.kernel);
        launch.arg(&to).arg(queries.latents);
        launch.arg(&head_stride).arg(&token_stride);
        launch.arg(queries.turned);
        or_null(&mut launch, keys.rows);
        or_null(&mut launch, lists.rows);
        or_null(&mut launch, lists.counts);
        launch.arg(&slots).arg(&bits).arg(&start).arg(&together);
        or_null(&mut launch, own.map(|own| own.rows));
        launch.arg(&ring).arg(&behind).arg(&reach).arg(&count);
        or_null(&mut launch, queries.sinks);
        launch.arg(&scale);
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
            or_null(&mut launch, keys.rows);
            or_null(&mut launch, lists.rows);
            or_null(&mut launch, lists.counts);
            launch.arg(&slots).arg(&bits).arg(&start).arg(&together);
            launch.arg(&reach).arg(&count);
            or_null(&mut launch, queries.sinks);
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
        let end = start.0 as usize + tokens;
        let own = self.own.map_or(0, |own| own.reach().min(end));
        let lists = self.lists(tokens);
        let beside = match self.together {
            Some(first) => end - first.0 as usize,
            None if lists.bits > 0 => 1 << lists.bits,
            None => 0,
        };
        let listed = match (self.rows, lists.rows) {
            (None, _) => 0,
            (Some(_), None) => end,
            (Some(_), Some(_)) => end.min((lists.slots << lists.bits) + beside),
        };
        listed + own
    }

    /// The lists of the picks of `tokens` tokens.
    fn lists(&self, tokens: usize) -> Lists<'k> {
        match self.picked {
            None => Lists {
                rows: None,
                counts: None,
                slots: 0,
                bits: 0,
                together: -1,
            },
            Some(Picks::Blocks {
                list,
                counts,
                ratio,
            }) => {
                assert!(ratio.is_power_of_two(), "blocks of a power of two of rows");
                let listed = self.together.map_or(tokens, |_| 1);
                assert!(list.len().is_multiple_of(listed), "as many slots a token");
                let counted = counts.is_none_or(|counts| counts.len() >= tokens);
                assert!(counted, "a count a token");
                Lists {
                    rows: Some(list),
                    counts: *counts,
                    slots: list.len() / listed,
                    bits: ratio.trailing_zeros() as usize,
                    together: self.together.map_or(-1, |first| int(first.0 as usize)),
                }
            }
            Some(Picks::Mask(_)) => panic!("lists of blocks"),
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
        let (rows, ring, reach) = (self.rows.len() / LATENT_KEY, self.ring(), self.reach());
        let [held, needed] = if self.behind {
            [ring + tokens, reach - 1]
        } else {
            [ring, reach + tokens - 1]
        };
        assert!(rows >= held, "a key for each token");
        assert!(ring >= needed, "a ring of the keys that they reach");
        self
    }
}

/// Leaves the latest of the `keys` of a pass from position `first` on, which lie behind a copy of the ring, in their slots
/// of `window`, a ring of `ring` keys.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot copy them.
pub(crate) fn keep_latest(
    gpu: &Gpu,
    keys: &Slice<f16>,
    window: &mut Slice<f16>,
    ring: usize,
    first: usize,
) -> Result<(), GpuError> {
    let tokens = keys.len() / LATENT_KEY - ring;
    let end = first + tokens;
    let mut at = end - tokens.min(ring);
    while at < end {
        // As many as lie one after another before the ring goes round.
        let slot = at % ring;
        let run = (ring - slot).min(end - at);
        let from = (ring + at - first) * LATENT_KEY;
        let to = slot * LATENT_KEY..(slot + run) * LATENT_KEY;
        let rows = keys.slice(from..from + run * LATENT_KEY);
        gpu.copy_into(&rows, &mut window.slice_mut(to))?;
        at += run;
    }
    Ok(())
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
