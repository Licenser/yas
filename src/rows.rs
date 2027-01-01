//! Kernels over rows of floats that any model runs: norms, gathers and sums of rows, and the
//! routing and activation of experts.

pub(crate) mod given;
mod ngram;
#[cfg(test)]
mod tests;

pub use ngram::{Match, Ngrams, Signal};

use crate::attention::or_null;
use crate::backend::{ManyRoutes, Rows};
use crate::experts::ExpertId;
use crate::experts::activation::Activation;
use crate::gpu::{
    Buffer, Bytes, CLUSTER, Choice, DeviceRepr, Download, EachRounding, Formed, Forms, Function,
    Gpu, GpuError, GpuMatrix, INT8_GROUP, LaunchConfig, Slice, TokenFloats, ToldBy, View, ViewMut,
    Way, int8_row_bytes,
};
use crate::logits::{Logits, Needs};
use crate::quant::{Rounding, WeightType};
use crate::rows::given::{GivenOrder, PickOrder, RowWeights};
use crate::threads::crew;
use crate::tokens::TokenId;
use half::f16;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// Threads of a block of the kernels that walk a token's floats.
pub(crate) const THREADS: u32 = 256;

/// Floats of a stream that a thread of `read_streams` takes at once.
pub(crate) const READ_AT_ONCE: usize = 4;
/// The most streams that `read_few_streams_3` and its siblings take.
const FEW_STREAMS: usize = 3;
/// The floats of a stream that a block of `read_few_streams_3` keeps, in three steps.
const NARROW_READ: usize = 3 * READ_AT_ONCE * THREADS as usize;

/// Floats of a stream that a thread of `write_streams` takes.
const WRITTEN_AT_ONCE: usize = 2;

/// Neighbours of a row that a thread takes at once.
const NEIGHBOURS: usize = 4;

/// Values of a row that a thread of the activations takes.
const ACTIVATED_AT_ONCE: usize = 4;

/// Where a GPU writes the rows it activates: the form that the matrix after reads them in.
pub(crate) enum Activated<'r, 'm> {
    /// As floats where the products were.
    InPlace,
    /// As f16, at the start of these.
    Half(&'r mut ViewMut<'m, f16>),
    /// As int8 rows at the start of those of each rounding; where each row's [`Rounding`] is given,
    /// only by that.
    ///
    /// [`Rounding`]: crate::quant::Rounding
    Int8(&'r mut EachRounding<Buffer<u8>>, Option<&'r View<'m, u32>>),
    /// In every form that `to` has room for, and where `in_place` as floats where the products were.
    Formed { to: &'r mut Formed, in_place: bool },
}

/// `n` as the kernels take sizes.
pub(crate) fn int(n: usize) -> i32 {
    i32::try_from(n).expect("sizes fit in i32")
}

/// Blocks of [`THREADS`] threads, enough for `threads` of them.
pub(crate) fn spread(threads: usize) -> LaunchConfig {
    let blocks = threads.div_ceil(THREADS as usize);
    LaunchConfig {
        grid_dim: (u32::try_from(blocks).expect("blocks fit in u32"), 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The launch of [`RowKernels::write_streams`] for `floats` floats of rows.
fn written(floats: usize) -> LaunchConfig {
    spread(floats / WRITTEN_AT_ONCE)
}

/// The blocks of [`RowKernels::write_streams`] for `floats` floats of rows.
pub(crate) fn blocks_of_write(floats: usize) -> u32 {
    written(floats).grid_dim.0
}

/// A block of [`THREADS`] threads for each of `blocks`.
pub(crate) fn blocks(blocks: (usize, usize)) -> LaunchConfig {
    let count = |n: usize| u32::try_from(n).expect("blocks fit in u32");
    LaunchConfig {
        grid_dim: (count(blocks.0), count(blocks.1), 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// What a router scores each expert by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    /// The square root of the softplus of its logit.
    SqrtSoftplus,
    /// Its share of the softmax over the logits.
    Softmax,
    /// The sigmoid of its logit.
    Sigmoid(Biased),
}

impl Score {
    /// Its number in `route.cuh`.
    fn number(self) -> usize {
        match self {
            Self::SqrtSoftplus => 0,
            Self::Softmax => 1,
            Self::Sigmoid(Biased::Score) => 2,
            Self::Sigmoid(Biased::Logit) => 3,
        }
    }
}

/// What the bias that steers the picks of a router is added to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biased {
    Score,
    Logit,
}

/// The most experts `route` scores a token for, a thread each, and the most it picks, a lane each.
const MOST_EXPERTS: usize = 1024;
const MOST_USED: usize = 32;

/// Columns of a router whose products `route_near` adds in a chain, a thread each, four chains at a
/// time, and the most chains: its `CHAIN` and `MOST_CHAINS`.
const NEAR_CHAIN: usize = 32;
const NEAR_CHAINS: usize = 256;

/// How a norm sums a row's squares, which fixes the last bits of what it gives: a model keeps the
/// way its other kernels round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Squares {
    /// In f64, as `ops::rms_norm` does on the host.
    AsHost,
    /// In f32, which a GPU of few f64 units sums sooner.
    Floats,
}

/// A norm: rows are scaled to a root mean square of one, then by a weight.
#[derive(Clone, Copy, Debug)]
pub struct Norm<'w> {
    /// Parts of `width` floats, which the rows take in turn.
    pub weight: &'w Slice<f32>,
    /// Floats a row.
    pub width: usize,
    pub eps: f32,
    pub squares: Squares,
}

/// A bonus for the experts of a layer that cards run: by it a token's picks but the highest go by values that it lifts by a
/// share of their range.
#[derive(Clone, Debug)]
pub struct Lifted {
    share: f32,
    on: OnCards,
}

impl Lifted {
    /// A lift by `share` for the experts `on` cards.
    pub(crate) fn of(share: f32, on: impl Iterator<Item = ExpertId>) -> Self {
        let mut bits = [0; MOST_EXPERTS / 32];
        for ExpertId(id) in on {
            bits[id / 32] |= 1 << (id % 32);
        }
        Self {
            share,
            on: OnCards(bits),
        }
    }
}

/// Experts of a layer, a bit each, as the kernels' `OnCards`.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
struct OnCards([u32; MOST_EXPERTS / 32]);

// SAFETY: as many words as the kernels' `OnCards` has, and nothing else.
unsafe impl DeviceRepr for OnCards {}

/// Some of the tokens that are routed at once, next to each other, and what is added to their experts' scores.
#[derive(Clone, Debug)]
pub struct RoutedBy<'b> {
    pub tokens: Range<usize>,
    pub bias: &'b Slice<f32>,
}

/// What picks experts from logits of f16 products as from those of f32 ones.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NearLogits<'r> {
    pub(crate) router: &'r GpuMatrix,
    /// The norms of its rows, as [`RowKernels::row_norms`] gives them.
    pub(crate) norms: &'r Slice<f32>,
    /// The tokens.
    pub(crate) x: &'r Slice<f32>,
    /// Their products with the router in f16.
    pub(crate) logits: &'r Slice<f32>,
}

/// Where the ids and the weights of the picks from the one at `first` on go, of `all` picks whose ids and then
/// weights go to `at`.
const fn picks_at(at: u64, all: usize, first: usize) -> [u64; 2] {
    let ids = at + (first * size_of::<u32>()) as u64;
    [ids, ids + (all * size_of::<u32>()) as u64]
}

impl<'w> Norm<'w> {
    /// The norm of rows as wide as `weight`, its squares summed as on the host.
    #[must_use]
    pub fn as_host(weight: &'w Slice<f32>, eps: f32) -> Self {
        Self {
            weight,
            width: weight.len(),
            eps,
            squares: Squares::AsHost,
        }
    }
}

/// A layer norm: rows are moved to a mean of zero and scaled to a variance of one, then scaled by
/// a weight and moved by a bias, both as wide as a row.
#[derive(Clone, Copy, Debug)]
pub struct LayerNorm<'w> {
    pub weight: &'w Slice<f32>,
    pub bias: &'w Slice<f32>,
    pub eps: f32,
}

/// The most residual streams a token has: the kernels' `MOST_STREAMS`.
pub(crate) const MOST_STREAMS: usize = 8;

/// A write to the streams of a pass's tokens.
pub(crate) struct StreamWrite<'w> {
    /// A row for each token.
    pub update: &'w Slice<f32>,
    /// As many rows for each token, one after another's, which are added to its row in order.
    pub beside: Option<&'w Slice<f32>>,
    /// For each stream, the weights of them all and then that of the update.
    pub weights: &'w Slice<f32>,
}

impl StreamWrite<'_> {
    /// How many rows are added to each token's.
    pub fn rows_beside(&self) -> usize {
        self.beside.map_or(0, |rows| rows.len() / self.update.len())
    }
}

/// The blocks that write a token's streams and make the reads after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharedToken {
    /// As many, each of which reads all of its streams.
    Parts(usize),
    /// A cluster, each block of which reads a part of them.
    Cluster,
}

/// A read of a token's residual streams: their sum, each times its weight, normed to a root mean
/// square of one and then by `norm`, as wide as a stream.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamRead<'w> {
    pub weights: &'w Slice<f32>,
    pub norm: &'w Slice<f32>,
    pub eps: f32,
}

/// A row's likeliest token and its chance: its share of the softmax over the row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Likeliest {
    pub token: TokenId,
    pub chance: f32,
}

/// Most logits of its row a block of `likeliest` takes.
const LIKELIEST_SPAN: usize = 2048;

/// Bytes of shared memory that a block of `write_and_read_in_cluster` takes for `reads` of a token in `steps`: a
/// `float4` for each thread of each step.
const fn summed_in_cluster(reads: u32, steps: u32) -> u32 {
    reads * steps * THREADS * 16
}

/// The threads of a block of `likeliest_in_cluster` and of `likeliest_candidate_in_cluster`.
const CLUSTER_THREADS: u32 = 1024;

/// Logits a part of a row's softmax sums at least, and the most parts of a row: the same on every
/// GPU, so that each gives a token the same chance.
const SHARE_SPAN: usize = 4096;
const MOST_SHARES: usize = 84;

/// Logits of its row a block of `part_likeliest` takes at most, 16 a thread.
const LIKELIEST_PART: usize = 16 * THREADS as usize;

/// The most tokens `part_likeliest` picks of a row, as it finds them one after another.
const MOST_LIKELIEST: usize = 128;

/// The ids a block of `candidate_rows` picks: its `CANDIDATES`.
const CANDIDATES: usize = 8;

/// How many ids [`RowKernels::candidate_rows`] picks by a row of `n` logits.
pub(crate) const fn candidates(n: usize) -> usize {
    n.div_ceil(LIKELIEST_PART) * CANDIDATES
}

/// The logits after some tokens, on their way to the host.
pub struct QueuedLogits<'g> {
    queued: Queued<'g>,
    rows: usize,
}

/// What of the rows is on its way.
enum Queued<'g> {
    All(Download<'g, f32>),
    /// The keys of `most` tokens of each part of each row.
    Likeliest {
        keys: Download<'g, u64>,
        most: usize,
    },
}

impl QueuedLogits<'_> {
    /// Each row, once they are there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU could not do the work.
    pub fn read(&self) -> Result<Vec<Logits>, GpuError> {
        Ok(match &self.queued {
            Queued::All(logits) => {
                let logits = logits.read()?;
                let rows = logits.chunks_exact(logits.len() / self.rows).collect();
                crew().map(rows, |row: &[f32]| Logits::All(row.to_vec()))
            }
            Queued::Likeliest { keys, most } => {
                let keys = keys.read()?;
                let rows = keys.chunks_exact(keys.len() / self.rows);
                rows.map(|keys| likeliest_of(keys, *most)).collect()
            }
        })
    }
}

/// The logits of the `most` highest of `keys`, those of a row's parts.
fn likeliest_of(keys: &[u64], most: usize) -> Logits {
    let mut keys: Vec<u64> = keys.iter().copied().filter(|key| *key != 0).collect();
    if keys.len() > most {
        keys.select_nth_unstable_by(most - 1, |a, b| b.cmp(a));
        keys.truncate(most);
    }
    if keys.is_empty() {
        keys.push(0);
    }
    keys.sort_unstable_by_key(|&key| token(key).0);
    Logits::Likeliest {
        ids: keys.iter().copied().map(token).collect(),
        logits: keys.iter().copied().map(logit).collect(),
    }
}

/// The kernels over rows, loaded onto one GPU.
#[derive(Debug)]
pub struct RowKernels<'g> {
    pub(crate) gpu: &'g Gpu,
    pub(crate) functions: Rows<Function>,
    likeliest_in_cluster: Option<Function>,
    likeliest_candidate_in_cluster: Option<Function>,
    write_and_read_in_cluster: Option<Function>,
    many_routes: ManyRoutes<Function>,
    /// A one for each token of the longest pass so far.
    ones: Mutex<Arc<Buffer<f32>>>,
}

/// [`RowKernels::add`] with the kernel `add`, loaded onto `gpu`.
pub(crate) fn add(
    gpu: &Gpu,
    add: &Function,
    to: &mut Slice<f32>,
    from: &Slice<f32>,
) -> Result<(), GpuError> {
    assert_eq!(to.len(), from.len(), "as long");
    let config = spread(to.len());
    let n = to.len();
    let mut launch = gpu.launcher(add);
    launch.arg(to).arg(from).arg(&n);
    gpu.timed(c"add", 0, || {
        // SAFETY: a thread adds a float within both buffers.
        unsafe { launch.launch(config) }?;
        Ok(())
    })
}

impl<'g> RowKernels<'g> {
    /// The kernels, loaded onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot load them.
    pub fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let functions = gpu.backend().rows().load(|entry| gpu.function(entry))?;
        let many_routes = gpu
            .backend()
            .many_routes()
            .load(|entry| gpu.function(entry))?;
        let clustered = gpu.backend().clustered();
        let likeliest_in_cluster = clustered
            .map(|kernels| gpu.function(kernels.likeliest))
            .transpose()?;
        let likeliest_candidate_in_cluster = clustered
            .map(|kernels| gpu.function(kernels.likeliest_candidate))
            .transpose()?;
        let write_and_read_in_cluster = clustered
            .map(|kernels| {
                let most = summed_in_cluster(2, CLUSTER);
                gpu.function_sharing(kernels.write_and_read_streams, most)
            })
            .transpose()?;
        let ones = Mutex::new(Arc::new(gpu.upload(&[1.0])?));
        Ok(Self {
            gpu,
            functions,
            likeliest_in_cluster,
            likeliest_candidate_in_cluster,
            write_and_read_in_cluster,
            many_routes,
            ones,
        })
    }

    /// Checks that the GPU routes tokens to `used` of `experts` experts.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when no kernel does.
    pub fn routes(experts: usize, used: usize) -> Result<(), GpuError> {
        GpuError::unless(
            experts <= MOST_EXPERTS && used <= MOST_USED,
            format_args!("routes to {used} of {experts} experts"),
        )
    }

    /// The weights of outputs taken whole: a one for each of at least `tokens` tokens, uploaded
    /// only for a pass longer than any before.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take them.
    pub fn ones(&self, tokens: usize) -> Result<Arc<Buffer<f32>>, GpuError> {
        let mut ones = self.ones.lock().unwrap_or_else(PoisonError::into_inner);
        if ones.len() < tokens {
            *ones = Arc::new(self.gpu.upload(&vec![1.0; tokens])?);
        }
        Ok(Arc::clone(&ones))
    }

    /// Scales each row of `x` by `norm`, in place.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows for each part of the weight.
    pub fn norm_rows(&self, x: &mut Slice<f32>, norm: &Norm) -> Result<(), GpuError> {
        let len = x.len();
        // The rows may still be on their way among the copies.
        let (at, _written) = x.device_ptr_mut(self.gpu.queue());
        self.queue_norm(at, at, len, 1, norm, None)
    }

    /// The rows [`RowKernels::norm_rows`] makes of those of `x`, where `rounded` with an int8 row
    /// for each row that takes the first part of the weight and those after it up to the next.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`RowKernels::norm_rows`], and when rows to round are not whole int8 groups.
    pub fn normed_rows(
        &self,
        x: &Slice<f32>,
        norm: &Norm,
        rounded: bool,
    ) -> Result<TokenFloats, GpuError> {
        let (gpu, len, cols) = (self.gpu, x.len(), norm.weight.len());
        assert!(
            !rounded || norm.width.is_multiple_of(INT8_GROUP),
            "whole groups"
        );
        // SAFETY: norm_rows writes every value of the rows and every byte of the int8 rows.
        let (mut floats, mut rounded) = unsafe {
            let bytes = rounded.then(|| gpu.unwritten::<u8>(len / cols * int8_row_bytes(cols)));
            (gpu.unwritten::<f32>(len)?, bytes.transpose()?)
        };
        let parts = self.parts(len / norm.width, norm.width);
        // The rows may still be on their way among the copies.
        let (from, read) = x.device_ptr(gpu.queue());
        let (to, written) = floats.device_ptr_mut(gpu.queue());
        self.queue_norm(from, to, len, parts, norm, rounded.as_mut())?;
        drop((read, written));
        Ok(TokenFloats::new(floats, rounded))
    }

    /// The sums of each token's `each` rows of `from`, which lie one after another's, normed by `norm`, in `forms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not whole tokens, a row not whole fours or its sums more than shared memory holds, the norm has
    /// several parts or sums as the host does, or rows to round are not whole int8 groups.
    pub(crate) fn normed_sums(
        &self,
        from: &Slice<f32>,
        each: usize,
        norm: &Norm,
        forms: Forms,
    ) -> Result<Formed, GpuError> {
        let (gpu, n) = (self.gpu, norm.width);
        assert!(
            norm.weight.len() == n && norm.squares == Squares::Floats,
            "a norm of one part, summed in f32"
        );
        assert!(n.is_multiple_of(4), "whole fours");
        let tokens = from.len() / (each * n);
        assert_eq!(from.len(), tokens * each * n, "each token's rows");
        // TODO: time blocks of a thread a value: one token 0.13 us a launch less, 4 tokens 0.77 more (A40), one 0.15 more (2080 Ti).
        // SAFETY: norm_sums writes every value of the rows in each form.
        let mut normed = unsafe { Formed::unwritten(gpu, tokens, n, forms) }?;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(tokens).expect("tokens fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: u32::try_from(n * size_of::<f32>())
                .expect("a row's bytes fit in u32"),
        };
        let [each, n] = [each, n].map(int);
        let mut launch = gpu.launcher(&self.functions.norm_sums);
        launch.arg(from).arg(&each).arg(norm.weight);
        launch.arg(&n).arg(&norm.eps);
        normed.push_to(&mut launch);
        gpu.timed(c"norm_sums", 0, || {
            // SAFETY: a block reads its token's rows and the weight, writes the token's row in each form
            // that the buffers hold, and keeps its sums in the shared memory of the configuration.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(normed)
    }

    /// The blocks that share each of `rows` rows of `width` floats while a norm writes it.
    fn parts(&self, rows: usize, width: usize) -> usize {
        // A block sums a whole row whatever its part: parts pay while the GPU has blocks idle.
        let idle = self.gpu.multiprocessors() as usize / rows.max(1);
        idle.clamp(1, width.div_ceil(THREADS as usize))
    }

    /// The rows of `x`, normed by `norm`, where `rounded` with an int8 row for each.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows, or rows to round are not whole int8 groups.
    pub fn layer_normed_rows(
        &self,
        x: &Slice<f32>,
        norm: &LayerNorm,
        rounded: bool,
    ) -> Result<TokenFloats, GpuError> {
        let (gpu, len, n) = (self.gpu, x.len(), norm.weight.len());
        assert!(!rounded || n.is_multiple_of(INT8_GROUP), "whole groups");
        // SAFETY: layer_norm_rows writes every value of the rows and every byte of the int8 rows.
        let (mut floats, mut rounded) = unsafe {
            let bytes = rounded.then(|| gpu.unwritten::<u8>(len / n * int8_row_bytes(n)));
            (gpu.unwritten::<f32>(len)?, bytes.transpose()?)
        };
        self.layer_norm(x, norm, &mut floats.slice_mut(..), rounded.as_mut())?;
        Ok(TokenFloats::new(floats, rounded))
    }

    /// The rows of `x`, normed by `norm`, into `to`, with an int8 row for each into `rounded` when
    /// given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows, or `to` holds not as many.
    pub fn layer_norm(
        &self,
        x: &Slice<f32>,
        norm: &LayerNorm,
        to: &mut ViewMut<f32>,
        rounded: Option<&mut Buffer<u8>>,
    ) -> Result<(), GpuError> {
        let (len, n) = (x.len(), norm.weight.len());
        assert_eq!(norm.bias.len(), n, "a bias for each float of a row");
        assert!(len.is_multiple_of(n) && to.len() == len, "whole rows");
        let config = blocks((len / n, self.parts(len / n, n)));
        let (n, null) = (int(n), 0_u64);
        let mut launch = self.gpu.launcher(&self.functions.layer_norm_rows);
        launch.arg(x).arg(to).arg(norm.weight).arg(norm.bias);
        launch.arg(&n).arg(&norm.eps);
        match rounded {
            Some(rounded) => launch.arg(rounded),
            None => launch.arg(&null),
        };
        self.gpu.timed(c"layer_norm_rows", 0, || {
            // SAFETY: a block reads its row of `x`, the weight and the bias, and writes its part of
            // the row in `to` and of the int8 row when given.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Takes each row of `x` back towards that of `before`: of what lies between them stays the sigmoid of `bias` and
    /// the product of `weight` with the row before, scaled to a root mean square of one with `eps` beside its square.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the two are not as many whole rows as wide as `weight`.
    pub fn keep_shares(
        &self,
        before: &Slice<f32>,
        x: &mut Slice<f32>,
        weight: &Slice<f32>,
        bias: f32,
        eps: f32,
    ) -> Result<(), GpuError> {
        let (len, width) = (x.len(), weight.len());
        assert!(
            len.is_multiple_of(width) && before.len() == len,
            "whole rows"
        );
        let config = blocks((len / width, 1));
        let width = int(width);
        let mut launch = self.gpu.launcher(&self.functions.keep_shares);
        launch.arg(before).arg(x).arg(weight);
        launch.arg(&bias).arg(&width).arg(&eps);
        self.gpu.timed(c"keep_shares", 0, || {
            // SAFETY: a block reads its row of `before` and the weight, and writes its row of `x`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// What `read` reads from each token's `streams`, which lie one after another, in `forms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `streams` is not whole tokens, of more streams than [`MOST_STREAMS`], or rows to round
    /// are not whole int8 groups.
    pub(crate) fn read_streams(
        &self,
        streams: &Slice<f32>,
        read: &StreamRead,
        forms: Forms,
    ) -> Result<Formed, GpuError> {
        let (gpu, count, n) = (self.gpu, read.weights.len(), read.norm.len());
        assert!(count <= MOST_STREAMS, "streams the kernel holds");
        assert!(streams.len().is_multiple_of(count * n), "whole tokens");
        assert!(n.is_multiple_of(READ_AT_ONCE), "whole threads");
        let tokens = streams.len() / (count * n);
        let few = count <= FEW_STREAMS;
        let choice = Choice::SummedStreams {
            streams: int(count).cast_unsigned(),
            columns: int(n).cast_unsigned(),
            floats_alone: forms == Forms::FLOATS,
        };
        let begun = if few {
            Way::StepsAhead
        } else {
            Way::StepByStep
        };
        let runs = |way| few || way == Way::StepByStep;
        gpu.choose(choice, tokens, begun, runs, |way| {
            self.read_streams_by(way, (streams, tokens), read, forms)
        })
    }

    /// [`RowKernels::read_streams`] of `tokens` tokens by `way`, up to [`FEW_STREAMS`] streams with steps loaded ahead.
    fn read_streams_by(
        &self,
        way: Way,
        (streams, tokens): (&Slice<f32>, usize),
        read: &StreamRead,
        forms: Forms,
    ) -> Result<Formed, GpuError> {
        let (gpu, functions) = (self.gpu, &self.functions);
        let (count, n) = (read.weights.len(), read.norm.len());
        // SAFETY: each kernel writes every value of the rows in each form.
        let mut rows = unsafe { Formed::unwritten(gpu, tokens, n, forms) }?;
        let steps = n.div_ceil(READ_AT_ONCE * THREADS as usize);
        // TODO: let yas time floats alone in fewer blocks from 16 tokens: 2 to 10% less for a write and its read on an A40.
        let parts = fewest_parts(self.parts(tokens, n / READ_AT_ONCE), steps);
        let config = blocks((tokens, parts));
        let (ahead, narrow) = (way == Way::StepsAhead, n <= NARROW_READ);
        let alone = ahead && forms == Forms::FLOATS;
        let [count, n] = [count, n].map(int);
        let mut launch = gpu.launcher(match (ahead, alone, narrow) {
            (false, _, _) => &functions.read_streams,
            (true, true, true) => &functions.read_few_streams_floats_3,
            (true, true, false) => &functions.read_few_streams_floats_6,
            (true, false, true) => &functions.read_few_streams_3,
            (true, false, false) => &functions.read_few_streams_6,
        });
        launch.arg(streams).arg(read.weights).arg(read.norm);
        launch.arg(&count).arg(&n).arg(&read.eps);
        if alone {
            launch.arg(rows.floats.as_mut());
        } else {
            rows.push_to(&mut launch);
        }
        gpu.timed(c"read_streams", 0, || {
            // SAFETY: a block reads its token's streams, the weights and the norm, and writes its
            // part of the token's row in each form.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(rows)
    }

    /// Each group of `ratio` rows of `keys`, `width` floats a row, pooled into one row, value by
    /// value, weighed by a softmax of the group's `scores` for that value, to which `places` adds a row for each place in
    /// a group.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or do the work.
    ///
    /// # Panics
    ///
    /// When `keys` and `scores` differ in length or are not whole groups, or `places` is not one.
    pub fn pool_groups(
        &self,
        keys: &View<f32>,
        scores: &View<f32>,
        places: Option<&Slice<f32>>,
        width: usize,
        ratio: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let whole = places.is_none_or(|places| places.len() == width * ratio);
        assert!(whole, "a row a place");
        let groups = keys.len() / (width * ratio);
        assert!(
            keys.len() == groups * width * ratio && scores.len() == keys.len(),
            "whole groups"
        );
        // SAFETY: pool_groups writes each value, a thread each.
        let mut out = unsafe { self.gpu.unwritten(groups * width) }?;
        let sizes = [width, groups, ratio].map(int);
        let mut launch = self.gpu.launcher(&self.functions.pool_groups);
        launch.arg(keys).arg(scores);
        or_null(&mut launch, places);
        launch.arg(&mut out);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"pool_groups", 0, || {
            // SAFETY: a thread reads a value of each row of its group and writes it pooled.
            unsafe { launch.launch(spread(groups * width)) }?;
            Ok(())
        })?;
        Ok(out)
    }

    /// A next-token layer's input rows: each token's row of `embedded` normed by `norms[0]` beside each
    /// of its `streams` normed by its part of `norms[1]`, where `rounded` with an int8 row for each.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the streams are not whole tokens of whole streams of the norms' widths, or the width is
    /// not whole int8 groups.
    pub fn next_rows(
        &self,
        embedded: &Slice<f32>,
        streams: &View<f32>,
        [enorm, hnorm]: [&Slice<f32>; 2],
        eps: f32,
        rounded: bool,
    ) -> Result<TokenFloats, GpuError> {
        let (gpu, dim) = (self.gpu, enorm.len());
        let (tokens, count) = (embedded.len() / dim, hnorm.len() / dim);
        assert!(dim.is_multiple_of(INT8_GROUP), "whole groups");
        assert!(
            embedded.len() == tokens * dim
                && hnorm.len() == count * dim
                && streams.len() == tokens * count * dim,
            "whole tokens of whole streams"
        );
        // SAFETY: next_rows writes every value of the rows and every byte of the int8 rows.
        let (mut floats, mut rounded) = unsafe {
            let bytes = tokens * count * int8_row_bytes(2 * dim);
            let bytes = rounded.then(|| gpu.unwritten::<u8>(bytes));
            (gpu.unwritten::<f32>(2 * streams.len())?, bytes.transpose()?)
        };
        // Each half of a row has blocks of its own, whose threads take neighbours, so fewer parts.
        let idle = gpu.multiprocessors() as usize / (2 * tokens * count).max(1);
        let parts = idle.clamp(1, dim.div_ceil(THREADS as usize * NEIGHBOURS));
        let mut config = blocks((count, tokens));
        config.grid_dim.2 = u32::try_from(2 * parts).expect("parts fit in u32");
        let (dim, null) = (int(dim), 0_u64);
        let mut launch = gpu.launcher(&self.functions.next_rows);
        launch.arg(embedded).arg(streams).arg(enorm).arg(hnorm);
        launch.arg(&mut floats).arg(&dim).arg(&eps);
        match rounded.as_mut() {
            Some(rounded) => launch.arg(rounded),
            None => launch.arg(&null),
        };
        gpu.timed(c"next_rows", 0, || {
            // SAFETY: a block reads its token's embedding or its stream and the norm, and writes its
            // part of that half of the row and of the int8 row.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(TokenFloats::new(floats, rounded))
    }

    /// Replaces each of a token's `streams`, which lie one after another, by the sum of them all and
    /// of the token's row of `update`, a stream's row of `weights` holding the weight of each stream
    /// and then that of the update.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the streams are not as many for each float of `update`, or more than [`MOST_STREAMS`],
    /// or `weights` are of another count.
    pub fn write_streams(
        &self,
        streams: &mut Slice<f32>,
        update: &Slice<f32>,
        weights: &Slice<f32>,
        width: usize,
    ) -> Result<(), GpuError> {
        let count = streams.len() / update.len();
        assert!(count <= MOST_STREAMS, "streams the kernel holds");
        assert!(update.len().is_multiple_of(width), "whole rows");
        assert_eq!(streams.len(), count * update.len(), "as many streams");
        assert_eq!(weights.len(), count * (count + 1), "a weight for each");
        assert!(width.is_multiple_of(WRITTEN_AT_ONCE), "whole threads");
        let floats = update.len();
        let config = written(floats);
        let [count, n] = [count, width].map(int);
        let mut launch = self.gpu.launcher(&self.functions.write_streams);
        launch.arg(streams).arg(update).arg(weights);
        launch.arg(&count).arg(&n).arg(&floats);
        self.gpu.timed(c"write_streams", 0, || {
            // SAFETY: a thread reads its floats of the update and of each of the token's streams, and
            // writes those of the streams.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The blocks that share a token in [`RowKernels::write_and_read_streams`] until those are timed, and the most that
    /// it helps: `floats` floats of streams, and rows of `write` and `reads`.
    pub(crate) fn parts_of_write(
        &self,
        floats: usize,
        write: &StreamWrite,
        reads: &[(StreamRead, Forms)],
    ) -> [usize; 2] {
        let n = reads[0].0.norm.len();
        let tokens = write.update.len() / n;
        let steps = (n / READ_AT_ONCE).div_ceil(THREADS as usize);
        let idle = self.gpu.multiprocessors() as usize / tokens.max(1);
        let read = reads.iter().map(|&(_, forms)| forms.bytes(tokens, n).0);
        let added = write.update.len() + write.beside.map_or(0, Slice::len);
        let touched = touched(floats, added, Bytes(read.sum()));
        let most = self.gpu.backend().joined_in_parts();
        [
            joined_parts(idle, steps, touched, most),
            fewest_parts(idle, steps),
        ]
    }

    /// Whether a cluster of blocks can share a token of rows of `n` floats in [`RowKernels::write_and_read_streams`].
    pub(crate) fn writes_in_cluster(&self, n: usize) -> bool {
        let steps = (n / READ_AT_ONCE).div_ceil(THREADS as usize);
        self.write_and_read_in_cluster.is_some() && (2..=CLUSTER as usize).contains(&steps)
    }

    /// [`RowKernels::write_streams`] of `write`, then [`RowKernels::read_streams`] for each of `reads`, in one
    /// launch, a token being shared as `shared` says. Where that is among parts, `streams` holds other memory afterwards.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As the two, or when [`RowKernels::writes_in_cluster`] denies a cluster.
    pub(crate) fn write_and_read_streams<const READS: usize>(
        &self,
        streams: &mut Buffer<f32>,
        write: &StreamWrite,
        reads: [(StreamRead, Forms); READS],
        shared: SharedToken,
    ) -> Result<[Formed; READS], GpuError> {
        const { assert!(READS == 1 || READS == 2, "as many as the kernel takes") };
        let (gpu, (first, _)) = (self.gpu, &reads[0]);
        let (count, n) = (first.weights.len(), first.norm.len());
        let &StreamWrite {
            update,
            beside,
            weights,
        } = write;
        assert!(
            beside.is_none_or(|rows| rows.len().is_multiple_of(update.len())),
            "as many rows beside each"
        );
        for (read, _) in &reads {
            let shape = (read.weights.len(), read.norm.len());
            assert_eq!(shape, (count, n), "reads of the same streams");
        }
        assert!(count <= MOST_STREAMS, "streams the kernel holds");
        assert!(update.len().is_multiple_of(n), "whole rows");
        assert_eq!(streams.len(), count * update.len(), "as many streams");
        assert_eq!(weights.len(), count * (count + 1), "a weight for each");
        assert!(n.is_multiple_of(READ_AT_ONCE), "whole threads");
        let tokens = update.len() / n;
        // SAFETY: write_and_read_streams writes every value of the rows in each form.
        let room = |&(_, forms): &_| unsafe { Formed::unwritten(gpu, tokens, n, forms) };
        let mut rows = reads.iter().map(room).collect::<Result<Vec<_>, _>>()?;
        // Blocks that share a token read the streams that the others write, so those go elsewhere.
        // SAFETY: write_and_read_streams writes every value of every stream.
        let apart = || unsafe { gpu.unwritten::<f32>(streams.len()) };
        let among_parts = matches!(shared, SharedToken::Parts(parts) if parts > 1);
        let mut fresh = among_parts.then(apart).transpose()?;
        let (mut launch, config, label) = match shared {
            SharedToken::Parts(parts) => (
                gpu.launcher(&self.functions.write_and_read_streams),
                blocks((tokens, parts)),
                c"write_and_read_streams",
            ),
            SharedToken::Cluster => {
                assert!(self.writes_in_cluster(n), "rows that a cluster shares");
                let function = self.write_and_read_in_cluster.as_ref();
                let steps = int((n / READ_AT_ONCE).div_ceil(THREADS as usize)).cast_unsigned();
                let blocks = gpu.cluster(steps);
                let config = LaunchConfig {
                    grid_dim: (blocks, int(tokens).cast_unsigned(), 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: summed_in_cluster(int(READS).cast_unsigned(), steps),
                };
                let launch =
                    gpu.clustered_launcher(function.expect("a kernel in clusters"), blocks);
                (launch, config, c"write_and_read_in_cluster")
            }
        };
        let [count, n, rows_beside] = [count, n, write.rows_beside()].map(int);
        let (null, no_eps) = (0_u64, 0.0_f32);
        let queue = streams.queue();
        let (from, to, access) = if let Some(fresh) = fresh.as_mut() {
            let (from, read) = streams.device_ptr(&queue);
            let (to, written) = fresh.device_ptr_mut(&queue);
            (from, to, (Some(read), written))
        } else {
            let (at, written) = streams.device_ptr_mut(&queue);
            (at, at, (None, written))
        };
        launch.arg(&from).arg(&to);
        launch.arg(update).arg(beside).arg(&rows_beside);
        launch.arg(weights);
        launch.arg(&count).arg(&n);
        for ((read, _), rows) in reads.iter().zip(&mut rows) {
            launch.arg(read.weights).arg(read.norm).arg(&read.eps);
            rows.push_to(&mut launch);
        }
        if READS == 1 {
            launch.arg(&null).arg(&null).arg(&no_eps);
            for _ in 0..4 {
                launch.arg(&null);
            }
        }
        gpu.timed(label, 0, || {
            // SAFETY: a block reads its token's streams, rows to write, weights and norms, and writes its part of the
            // streams and of each read's rows; blocks that share a token write streams that none reads, or in a cluster
            // read their part alone. That kernel's shared memory holds four sums a thread, step and read.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(access);
        if let Some(fresh) = fresh {
            *streams = fresh;
        }
        let rows = rows.try_into();
        Ok(rows.unwrap_or_else(|_| unreachable!("rows for each read")))
    }

    /// Launches `norm_rows` over the `len` floats at `from` into those at `to`, the same or others,
    /// a block for each of a row's `parts`, with int8 rows into `rounded` when given.
    fn queue_norm(
        &self,
        from: u64,
        to: u64,
        len: usize,
        parts: usize,
        norm: &Norm,
        rounded: Option<&mut Buffer<u8>>,
    ) -> Result<(), GpuError> {
        let (weight, n) = (norm.weight, norm.width);
        let groups = weight.len() / n;
        assert_eq!(weight.len(), groups * n, "whole parts of the weight");
        assert!(len.is_multiple_of(weight.len()), "whole rows");
        let blocks = |count| u32::try_from(count).expect("blocks fit in u32");
        let config = LaunchConfig {
            grid_dim: (blocks(len / n), blocks(parts), 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let as_host = usize::from(norm.squares == Squares::AsHost);
        let [n, groups, as_host] = [n, groups, as_host].map(int);
        let null = 0_u64;
        let mut launch = self.gpu.launcher(&self.functions.norm_rows);
        launch.arg(&from).arg(&to).arg(weight).arg(&n).arg(&groups);
        launch.arg(&norm.eps).arg(&as_host);
        match rounded {
            Some(rounded) => launch.arg(rounded),
            None => launch.arg(&null),
        };
        self.gpu.timed(c"norm_rows", 0, || {
            // SAFETY: a block reads its row at `from` and its part of `weight` and writes its part
            // of the row at `to` and of the int8 row when given; where the two are the same rows,
            // a row is one block's.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Each row of `x` convolved with the row before it by the convolution `which` of the two in `base`
    /// and `gates`, into `out`, or added to it where `adds`: a value times its weight, plus the one of
    /// the row before, which the first row lacks, times its own, each weight with the gate of the
    /// value's group added. A convolution has a row of weights for the row and one for the row before
    /// it in `base`, and a gate for each `group` values of the two in each row of `gates`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole rows of a quarter of `base`, `out` is not as long, the gates are not a row
    /// for each of `x`, or a group is not whole fours that divide a row.
    pub fn convolve_rows(
        &self,
        x: &Slice<f32>,
        (base, gates): (&Slice<f32>, &Slice<f32>),
        which: usize,
        group: usize,
        out: &mut Slice<f32>,
        adds: bool,
    ) -> Result<(), GpuError> {
        let dim = base.len() / 4;
        let rows = x.len() / dim;
        assert!(x.len() == rows * dim && out.len() == x.len(), "whole rows");
        assert!(
            group.is_multiple_of(NEIGHBOURS) && dim.is_multiple_of(group),
            "whole groups"
        );
        let stride = 4 * (dim / group);
        assert_eq!(gates.len(), rows * stride, "a gate for each group");
        let base = base.slice(2 * which * dim..2 * (which + 1) * dim);
        let gates = gates.slice(which * stride / 2..);
        let threads = dim / NEIGHBOURS;
        let config = blocks((rows, threads.div_ceil(THREADS as usize)));
        let [dim, group, stride] = [dim, group, stride].map(int);
        let adds = i32::from(adds);
        let mut launch = self.gpu.launcher(&self.functions.convolve_rows);
        launch.arg(x).arg(&base).arg(&gates).arg(out);
        launch.arg(&dim).arg(&group).arg(&stride).arg(&adds);
        self.gpu.timed(c"convolve_rows", 0, || {
            // SAFETY: a thread reads its values of a row and of the one before it, their weights and
            // gates, and writes those of the row in `out`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The mean of each token's streams of `dim` floats, `copies` a token, at the start of the token's
    /// row of `out`, rows of `stride` floats of which the last may end early.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the streams are not whole tokens, or `out` lacks a place for one.
    pub fn mean_streams(
        &self,
        streams: &View<f32>,
        copies: usize,
        dim: usize,
        out: &mut ViewMut<f32>,
        stride: usize,
    ) -> Result<(), GpuError> {
        let tokens = streams.len() / (copies * dim);
        assert_eq!(streams.len(), tokens * copies * dim, "whole tokens");
        assert!(dim <= stride, "rows apart");
        assert!(
            tokens == 0 || out.len() >= (tokens - 1) * stride + dim,
            "a place for each"
        );
        if tokens == 0 {
            return Ok(());
        }
        let config = parts_of_rows(self.parts(tokens, dim), tokens);
        let [copies, dim, stride] = [copies, dim, stride].map(int);
        let mut launch = self.gpu.launcher(&self.functions.mean_streams);
        launch.arg(streams).arg(out);
        launch.arg(&copies).arg(&dim).arg(&stride);
        self.gpu.timed(c"mean_streams", 0, || {
            // SAFETY: a thread reads its floats of each of a token's streams and writes the token's.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The rows of `from`, `width` values each, that `rows` names, in its order.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not whole rows, or a row's bytes no multiple of 4.
    pub fn gather_rows<T: DeviceRepr>(
        &self,
        from: &Slice<T>,
        rows: &View<u32>,
        width: usize,
    ) -> Result<Buffer<T>, GpuError> {
        assert!(from.len().is_multiple_of(width), "whole rows");
        let bytes = width * size_of::<T>();
        assert!(bytes.is_multiple_of(4), "rows of whole words");
        // SAFETY: the kernel writes every value.
        let mut to = unsafe { self.gpu.unwritten(rows.len() * width) }?;
        if rows.is_empty() {
            return Ok(to);
        }
        let words = bytes / 4;
        let config = spread(rows.len() * words);
        let [count, width] = [rows.len(), words].map(int);
        let mut launch = self.gpu.launcher(&self.functions.gather_rows);
        launch
            .arg(from)
            .arg(rows)
            .arg(&mut to)
            .arg(&count)
            .arg(&width);
        self.gpu.timed(c"gather_rows", 0, || {
            // SAFETY: a thread copies a word of a listed row, each a row of `from`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(to)
    }

    /// The bits of the picks `ids`, their `weights` and then the values of `rows`, on their way to the host together, which
    /// learns of them as `told`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When there are not as many weights as picks.
    pub(crate) fn picks_and_rows(
        &self,
        ids: &Slice<u32>,
        weights: &Slice<f32>,
        rows: Option<&Slice<f32>>,
        told: ToldBy,
    ) -> Result<Download<'g, f32>, GpuError> {
        assert_eq!(ids.len(), weights.len(), "a weight for each pick");
        let after = rows.map_or(0, Slice::len);
        let rows = rows.unwrap_or(weights);
        let all = 2 * ids.len() + after;
        self.gpu.queue_written(all, told, |to| {
            let [picks, n] = [ids.len(), after].map(int);
            let mut launch = self.gpu.launcher(&self.functions.picks_and_rows);
            launch.arg(ids).arg(weights).arg(rows);
            launch.arg(&picks).arg(&n).arg(&to);
            self.gpu
                .timed(c"picks_and_rows", all * size_of::<f32>(), || {
                    // SAFETY: a thread copies a word of one of the three to its place at `to`, for which `queue_written`
                    // holds room.
                    unsafe { launch.launch(spread(all)) }?;
                    Ok(())
                })
        })
    }

    /// Each row of `from`, `width` floats, `copies` times, one after another.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not whole rows.
    pub fn repeat_rows(
        &self,
        from: &Slice<f32>,
        width: usize,
        copies: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        assert!(from.len().is_multiple_of(width), "whole rows");
        let n = from.len() * copies;
        // SAFETY: the kernel writes every value.
        let mut to = unsafe { self.gpu.unwritten(n) }?;
        let [width, copies] = [width, copies].map(int);
        let mut launch = self.gpu.launcher(&self.functions.repeat_rows);
        launch.arg(from).arg(&mut to).arg(&width).arg(&copies);
        launch.arg(&n);
        self.gpu.timed(c"repeat_rows", 0, || {
            // SAFETY: a thread copies a float of a row of `from` to one of the row's copies.
            unsafe { launch.launch(spread(n)) }?;
            Ok(())
        })?;
        Ok(to)
    }

    /// Adds each row of `from` to the row of `to` that `rows` names in its place; no two name the
    /// same row.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` is not a row per name, or `to` not whole rows as wide.
    pub fn scatter_add_rows(
        &self,
        from: &Slice<f32>,
        rows: &View<u32>,
        to: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        if rows.is_empty() {
            assert!(from.is_empty(), "a row per name");
            return Ok(());
        }
        let width = from.len() / rows.len();
        assert_eq!(from.len(), rows.len() * width, "a row per name");
        assert!(to.len().is_multiple_of(width), "whole rows");
        let config = spread(from.len());
        let [count, width] = [rows.len(), width].map(int);
        let mut launch = self.gpu.launcher(&self.functions.scatter_add_rows);
        launch.arg(from).arg(rows).arg(to).arg(&count).arg(&width);
        self.gpu.timed(c"scatter_add_rows", 0, || {
            // SAFETY: a thread adds a float to a named row of `to`, which no other thread writes.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Each token's `used` experts of the router's `logits`, highest biased score first, and their
    /// weights: a row of ids and a row of weights a token. Scores are as `score` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the tokens need more blocks than a launch takes, a token uses more than 32 experts, or
    /// there are more experts than a block has threads.
    pub fn route(
        &self,
        logits: &Slice<f32>,
        by: (&Slice<f32>, Option<&Lifted>),
        used: usize,
        normalize: bool,
        scale: f32,
        score: Score,
    ) -> Result<(Buffer<u32>, Buffer<f32>), GpuError> {
        let tokens = logits.len() / by.0.len();
        // SAFETY: route writes each token's ids and weights, a thread each.
        let (mut ids, mut weights) = unsafe {
            (
                self.gpu.unwritten::<u32>(tokens * used)?,
                self.gpu.unwritten::<f32>(tokens * used)?,
            )
        };
        let queue = ids.queue();
        let (ids_at, ids_written) = ids.device_ptr_mut(&queue);
        let (weights_at, weights_written) = weights.device_ptr_mut(&queue);
        let to = [ids_at, weights_at];
        self.queue_route(&logits.slice(..), by, used, normalize, scale, score, to)?;
        drop((ids_written, weights_written));
        Ok((ids, weights))
    }

    /// [`RowKernels::route`] into host memory, `by` telling the bias of all tokens in their order: every
    /// token's experts, then the bits of their weights.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`RowKernels::route`] does, and when `by` is empty.
    pub fn route_to_host(
        &self,
        logits: &Slice<f32>,
        by: &[RoutedBy],
        used: usize,
        normalize: bool,
        scale: f32,
        score: Score,
    ) -> Result<Download<'g, u32>, GpuError> {
        let experts = by[0].bias.len();
        let all = logits.len() / experts * used;
        self.gpu.queue_written(2 * all, ToldBy::Itself, |at| {
            for RoutedBy { tokens, bias } in by {
                let to = picks_at(at, all, tokens.start * used);
                let logits = logits.slice(tokens.start * experts..tokens.end * experts);
                self.queue_route(&logits, (bias, None), used, normalize, scale, score, to)?;
            }
            Ok(())
        })
    }

    /// Launches `route`, or `route_steered` under a bonus, the tokens' experts to the first address of `to`, their weights
    /// to the second.
    #[expect(clippy::too_many_arguments, reason = "the kernel's arguments")]
    fn queue_route(
        &self,
        logits: &View<f32>,
        (bias, lifted): (&Slice<f32>, Option<&Lifted>),
        used: usize,
        normalize: bool,
        scale: f32,
        score: Score,
        to: [u64; 2],
    ) -> Result<(), GpuError> {
        let experts = bias.len();
        let tokens = logits.len() / experts;
        assert!(used <= MOST_USED, "a lane for each expert a token uses");
        assert!(experts <= MOST_EXPERTS, "a thread for each expert");
        let config = LaunchConfig {
            grid_dim: (u32::try_from(tokens).expect("blocks fit in u32"), 1, 1),
            block_dim: (int(experts.next_multiple_of(32)).cast_unsigned(), 1, 1),
            shared_mem_bytes: 0,
        };
        let [experts, used, normalize, score] =
            [experts, used, usize::from(normalize), score.number()].map(int);
        // TODO: route in the launch of the router's product in short passes, as Qwen4's read does.
        let (function, name) = match lifted {
            None => (&self.functions.route, c"route"),
            Some(_) => (&self.functions.route_steered, c"route_steered"),
        };
        let mut launch = self.gpu.launcher(function);
        launch
            .arg(logits)
            .arg(bias)
            .arg(&to[0])
            .arg(&to[1])
            .arg(&experts)
            .arg(&used)
            .arg(&normalize)
            .arg(&scale)
            .arg(&score);
        if let Some(Lifted { share, on }) = lifted {
            launch.arg(share).arg(on);
        }
        self.gpu.timed(name, 0, || {
            // SAFETY: a block reads its token's logits and writes its token's ids and weights, for
            // which the callers hold room at `to`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// The kernel that routes `tokens` tokens from f16 logits of `router`, scored by `score`, where
    /// there is one.
    fn near_route(&self, router: &GpuMatrix, tokens: usize, score: Score) -> Option<&Function> {
        let ManyRoutes::Near { bf16, .. } = &self.many_routes else {
            return None;
        };
        let (cols, most) = (router.cols(), NEAR_CHAIN * NEAR_CHAINS);
        let fits = cols.is_multiple_of(4 * NEAR_CHAIN) && cols <= most;
        // A share of the softmax takes every logit.
        let takes = fits && score != Score::Softmax && router.kind() == Some(WeightType::BF16);
        // The kernel adds up its logits in f32 in the order of the tiles.
        // TODO: time `route_near_bf16` from 256 tokens: the router's f16 product takes 95 us, its tiles 126 (A40).
        let as_tiles = router.takes_tiles(self.gpu, tokens);
        (takes && as_tiles && router.takes_halves(self.gpu, tokens)).then_some(bf16)
    }

    /// Whether [`RowKernels::route_near_to_host`] takes `tokens` tokens of `router`, scored by `score`.
    pub(crate) fn routes_near(&self, router: &GpuMatrix, tokens: usize, score: Score) -> bool {
        self.near_route(router, tokens, score).is_some()
    }

    /// The norm of each row of `cols` values of `weights`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the GPU routes no tokens from f16 logits.
    pub(crate) fn row_norms(
        &self,
        weights: &Slice<f16>,
        cols: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let ManyRoutes::Near { norms: kernel, .. } = &self.many_routes else {
            panic!("a GPU that routes from f16 logits");
        };
        let rows = weights.len() / cols;
        let config = LaunchConfig {
            grid_dim: (u32::try_from(rows).expect("blocks fit in u32"), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: a block writes the norm of its row.
        let mut norms = unsafe { self.gpu.unwritten(rows) }?;
        let cols = int(cols);
        let mut launch = self.gpu.launcher(kernel);
        launch.arg(weights).arg(&mut norms).arg(&cols);
        self.gpu.timed(c"row_norms", 0, || {
            // SAFETY: a block reads its row of `cols` values and writes its norm.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(norms)
    }

    /// [`RowKernels::route_to_host`] of the logits that f32 products of `near`'s router and tokens
    /// give, to the same bits.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`RowKernels::routes_near`] is not so for the router, the tokens and `score`, and as
    /// [`RowKernels::route`] does.
    pub(crate) fn route_near_to_host(
        &self,
        near: NearLogits,
        by: &[RoutedBy],
        used: usize,
        normalize: bool,
        scale: f32,
        score: Score,
    ) -> Result<Download<'g, u32>, GpuError> {
        let NearLogits {
            router,
            norms,
            x,
            logits,
        } = near;
        let (experts, cols) = (router.rows(), router.cols());
        let tokens = x.len() / cols;
        let kernel = (self.near_route(router, tokens, score)).expect("a kernel for the router");
        assert_eq!(logits.len(), tokens * experts, "a logit an expert");
        assert_eq!(norms.len(), experts, "one an expert");
        assert!(
            by.iter().all(|by| by.bias.len() == experts),
            "one an expert"
        );
        assert!(used <= MOST_USED, "a lane for each expert a token uses");
        assert!(experts <= MOST_EXPERTS, "a thread for each expert");
        let threads = experts.max(cols / NEAR_CHAIN).next_multiple_of(32);
        let all = tokens * used;
        let [of, wide, picks, normalize, score] =
            [experts, cols, used, usize::from(normalize), score.number()].map(int);
        let rows = router.bytes();
        self.gpu.queue_written(2 * all, ToldBy::Itself, |at| {
            for RoutedBy { tokens, bias } in by {
                let blocks = u32::try_from(tokens.len()).expect("blocks fit in u32");
                let config = LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (int(threads).cast_unsigned(), 1, 1),
                    shared_mem_bytes: 0,
                };
                let [ids, weights] = picks_at(at, all, tokens.start * used);
                let logits = logits.slice(tokens.start * experts..tokens.end * experts);
                let x = x.slice(tokens.start * cols..tokens.end * cols);
                let mut launch = self.gpu.launcher(kernel);
                launch
                    .arg(&logits)
                    .arg(&x)
                    .arg(&rows)
                    .arg(norms)
                    .arg(*bias)
                    .arg(&ids)
                    .arg(&weights)
                    .arg(&of)
                    .arg(&wide)
                    .arg(&picks)
                    .arg(&normalize)
                    .arg(&scale)
                    .arg(&score);
                self.gpu.timed(c"route_near", 0, || {
                    // SAFETY: a block reads its token, its logits and the router's rows, norms and bias,
                    // and writes its token's ids and weights, for which there is room.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })?;
            }
            Ok(())
        })
    }

    /// Adds to each token's row of `to` the rows of `from` its `per_token` entries of `picks`
    /// name, in order; an entry past the rows of `from` ends a token's.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn add_picks<'o>(
        &self,
        from: &Slice<f32>,
        picks: impl Into<PickOrder<'o>>,
        to: &mut Slice<f32>,
        per_token: usize,
    ) -> Result<(), GpuError> {
        let picks = picks.into();
        let tokens = picks.len() / per_token;
        let width = to.len() / tokens;
        let count = from.len() / width;
        let config = spread(to.len());
        let [per_token, count, width, tokens] = [per_token, count, width, tokens].map(int);
        let mut launch = self.gpu.launcher(match &picks {
            PickOrder::Sent(_) => &self.functions.add_picks,
            PickOrder::Given(..) => &self.functions.add_given_picks,
        });
        launch.arg(from);
        match &picks {
            PickOrder::Sent(picks) => launch.arg(picks),
            PickOrder::Given(picks, _) => launch.arg(*picks),
        };
        launch
            .arg(to)
            .arg(&per_token)
            .arg(&count)
            .arg(&width)
            .arg(&tokens);
        self.gpu.timed(c"add_picks", 0, || {
            // SAFETY: a thread reads its token's picked rows of `from` and writes one value of `to`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Activates each row of `first`, the products of an expert's first inner matrix: its `weights` entry
    /// times the `activation` of it and, for a gate, the row of `up`, as the host does, written `to`
    /// where they are read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `up` is missing for a gate, the products are not a row per weight of whole fours, or `to`
    /// does not hold them, int8 rows in whole groups.
    pub(crate) fn activate<'w>(
        &self,
        first: &mut ViewMut<f32>,
        up: Option<&View<f32>>,
        weights: impl Into<RowWeights<'w>>,
        activation: Activation,
        to: Activated,
    ) -> Result<(), GpuError> {
        self.activate_named(first, up, weights, None, activation, to)
    }

    /// [`RowKernels::activate`] for the rows alone that `named` names, where given.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`RowKernels::activate`], and when weights or roundings of rows lie on the GPU beside others that are given.
    pub(crate) fn activate_named<'w>(
        &self,
        first: &mut ViewMut<f32>,
        up: Option<&View<f32>>,
        weights: impl Into<RowWeights<'w>>,
        named: Option<&View<u32>>,
        activation: Activation,
        to: Activated,
    ) -> Result<(), GpuError> {
        let weights = weights.into();
        let given = matches!(weights, RowWeights::Given(..));
        let (rows, len) = (weights.len(), first.len());
        let hidden = len / rows;
        assert_eq!(len, rows * hidden, "a row per weight");
        assert!(hidden.is_multiple_of(ACTIVATED_AT_ONCE), "whole threads");
        let threads = hidden / ACTIVATED_AT_ONCE;
        // TODO: time it in the launch of the product after it at one token: 0.02 ms a pass less (Qwen4-35B, A40, calculated), more from 4 on.
        let launched = named.map_or(rows, View::len);
        // TODO: time blocks of 128 threads: a row of 4,096 0.16 us less on an A40 and a 2080 Ti, there 2,048 rows 5% more.
        let config = blocks((launched, threads.div_ceil(THREADS as usize)));
        let functions = &self.functions;
        let (function, limit) = match (activation, given) {
            (Activation::SwiGlu { limit }, false) => (&functions.activate, limit),
            (Activation::SwiGlu { limit }, true) => (&functions.activate_given, limit),
            (Activation::SquaredRelu { limit }, false) => (&functions.activate_squared, limit),
            (Activation::SquaredRelu { limit }, true) => (&functions.activate_squared_given, limit),
        };
        let mut launch = self.gpu.launcher(function);
        launch.arg(first);
        if activation.inner() > 1 {
            let up = up.expect("the gate's up");
            assert_eq!(up.len(), len, "a row per weight");
            launch.arg(up);
        }
        let int_hidden = int(hidden);
        match &weights {
            RowWeights::Sent(weights) => launch.arg(weights),
            RowWeights::Given(rows, _) => launch.arg(*rows),
        };
        launch.arg(&int_hidden).arg(&limit);
        let holds = |rounded: &EachRounding<Buffer<u8>>| {
            let bytes = rows * int8_row_bytes(hidden);
            let each = [Rounding::Plain, Rounding::Rotated].map(|by| rounded.find(by));
            for held in each.into_iter().flatten() {
                assert!(hidden.is_multiple_of(INT8_GROUP), "whole groups");
                assert!(held.len() >= bytes, "the int8 rows");
            }
        };
        let (null, yes, no) = (0_u64, 1_i32, 0_i32);
        let mut by_row = None;
        match to {
            Activated::InPlace => {
                launch.arg(&yes).arg(&null).arg(&null).arg(&null);
            }
            Activated::Half(halves) => {
                assert!(halves.len() >= len, "a half for each value");
                launch.arg(&no).arg(halves).arg(&null).arg(&null);
            }
            Activated::Int8(rounded, taken) => {
                holds(rounded);
                launch.arg(&no).arg(&null);
                let [plain, rotated] = rounded.both_mut();
                launch.arg(plain).arg(rotated);
                by_row = taken;
            }
            Activated::Formed { to, in_place } => {
                assert!(to.len() == len && to.floats.is_none(), "as the products");
                holds(&to.int8);
                launch.arg(if in_place { &yes } else { &no });
                let [plain, rotated] = to.int8.both_mut();
                launch.arg(to.halves.as_mut()).arg(plain).arg(rotated);
            }
        }
        if given {
            assert!(by_row.is_none() && named.is_none(), "all of it given");
        } else {
            match by_row {
                Some(taken) => {
                    assert_eq!(taken.len(), rows, "a rounding for each row");
                    launch.arg(taken)
                }
                None => launch.arg(&null),
            };
            match named {
                Some(named) => launch.arg(named),
                None => launch.arg(&null),
            };
        }
        self.gpu.timed(c"activate", 0, || {
            // SAFETY: a thread reads its values of `first` and `up` before it writes the same places of
            // those that `to` names, each of which holds a row for each weight; `named` names such rows.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds to each token's row of `to`, `width` floats, its rows of `from`, which lie one after another's, in order.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` does not hold as many rows for each token.
    pub fn add_rows(
        &self,
        to: &mut Slice<f32>,
        from: &Slice<f32>,
        width: usize,
    ) -> Result<(), GpuError> {
        assert!(from.len().is_multiple_of(to.len()), "as many rows for each");
        let (each, rows) = (from.len() / to.len(), from.len() / width);
        if each == 1 {
            return self.add(to, from);
        }
        let order = 0..int(rows).cast_unsigned();
        if let Some(given) = GivenOrder::of(order.clone()) {
            return self.add_picks(from, PickOrder::Given(&given, rows), to, each);
        }
        let order = self.gpu.upload(&order.collect::<Vec<_>>())?;
        self.add_picks(from, &order.slice(..), to, each)
    }

    /// Adds `from` to `to` in place.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When the two differ in length.
    pub fn add(&self, to: &mut Slice<f32>, from: &Slice<f32>) -> Result<(), GpuError> {
        add(self.gpu, &self.functions.add, to, from)
    }

    /// The likeliest token of each of the `rows` rows of `logits`, `bias` added to each in place
    /// first where given: the first of a row's largest, as the host's greedy pick.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `logits` is not `rows` whole rows, or `bias` not as long as one.
    pub fn likeliest(
        &self,
        logits: &mut ViewMut<f32>,
        rows: usize,
        bias: Option<&Slice<f32>>,
    ) -> Result<Vec<TokenId>, GpuError> {
        let (keys, _) = self.keys_and_shares(logits, rows, bias, None)?;
        Ok(self.gpu.download(&keys)?.into_iter().map(token).collect())
    }

    /// [`RowKernels::likeliest`] with each token's chance, none where no logit of its row is
    /// finite.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`RowKernels::likeliest`].
    pub fn likeliest_with_chances(
        &self,
        logits: &mut ViewMut<f32>,
        rows: usize,
        bias: Option<&Slice<f32>>,
    ) -> Result<Vec<Likeliest>, GpuError> {
        let parts = (logits.len() / rows).div_ceil(SHARE_SPAN).min(MOST_SHARES);
        let (keys, shares) = self.keys_and_shares(logits, rows, bias, Some(parts))?;
        let shares = shares.expect("shares of each part");
        let (keys, shares) = (self.gpu.download(&keys)?, self.gpu.download(&shares)?);
        let likeliest = |(key, shares): (u64, &[f32])| {
            let sum: f32 = shares.iter().sum();
            let chance = if key == 0 || sum <= 0.0 {
                0.0
            } else {
                1.0 / sum
            };
            Likeliest {
                token: token(key),
                chance,
            }
        };
        let rows = keys.into_iter().zip(shares.chunks_exact(parts));
        Ok(rows.map(likeliest).collect())
    }

    /// The keys of the ids that lead each part of a row of rough `logits`, [`candidates`] in all,
    /// whose rows of `from` go to the last ones of `to`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `from` has not a row for each logit, or `to` fewer than the ids or of another width.
    pub(crate) fn candidate_rows(
        &self,
        logits: &Slice<f32>,
        from: &GpuMatrix,
        to: &mut GpuMatrix,
    ) -> Result<Buffer<u64>, GpuError> {
        let n = logits.len();
        assert_eq!(from.rows(), n, "a row for each logit");
        let width = from.bytes().len() / n;
        assert_eq!(to.bytes().len() / to.rows(), width, "rows as wide");
        assert!(width.is_multiple_of(2), "whole 16-bit words");
        // SAFETY: each block writes its part's keys.
        let mut keys = unsafe { self.gpu.unwritten::<u64>(candidates(n)) }?;
        let (count, bytes) = (int(n), int(width));
        let (from, mut to) = (from.bytes(), to.last_rows_mut(candidates(n)));
        let mut launch = self.gpu.launcher(&self.functions.candidate_rows);
        launch.arg(logits).arg(&count).arg(&from).arg(&mut to);
        launch.arg(&bytes).arg(&mut keys);
        self.gpu.timed(c"candidate_rows", 0, || {
            // SAFETY: a block reads its part of the logits and the rows of `from` it picks, one for each
            // logit, and writes its keys and as many rows of `to`, which has one for each key.
            unsafe { launch.launch(parts_of_rows(n.div_ceil(LIKELIEST_PART), 1)) }?;
            Ok(())
        })?;
        Ok(keys)
    }

    /// The likeliest of the ids that `keys` names of a row of rough `logits`, as
    /// [`RowKernels::candidate_rows`] gives them, and of those after the row's: by their logits in
    /// `exact`, which holds the later ids' before the named ones'. Its chance is over all the ids,
    /// those not named by their rough logits.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `keys` are not those of a row as long, or `exact` holds fewer logits.
    pub(crate) fn likeliest_candidate(
        &self,
        logits: &Slice<f32>,
        keys: &Slice<u64>,
        exact: &Slice<f32>,
    ) -> Result<Likeliest, GpuError> {
        let choice = Choice::LikeliestCandidate {
            logits: int(logits.len()).cast_unsigned(),
        };
        let clustered = self.likeliest_candidate_in_cluster.as_ref();
        let runs = |way| way == Way::Spread || (way == Way::InCluster && clustered.is_some());
        let picked = (self.gpu).choose(choice, 1, Way::Spread, runs, |way| {
            let clustered = clustered.filter(|_| way == Way::InCluster);
            self.queue_candidate(clustered, logits, keys, exact)
        })?;
        let picked = picked.read()?;
        let (&id, shares) = picked.split_first().expect("the id");
        let sum: f32 = shares.iter().copied().map(f32::from_bits).sum();
        Ok(if id == u32::MAX || sum <= 0.0 {
            Likeliest {
                token: TokenId(0),
                chance: 0.0,
            }
        } else {
            Likeliest {
                token: TokenId(id),
                chance: 1.0 / sum,
            }
        })
    }

    /// Queues to the host the id of [`RowKernels::likeliest_candidate`], all ones for none, and each part's share of the
    /// sum its chance is over, by `clustered` in a cluster of blocks where given.
    fn queue_candidate(
        &self,
        clustered: Option<&Function>,
        logits: &Slice<f32>,
        keys: &Slice<u64>,
        exact: &Slice<f32>,
    ) -> Result<Download<'g, u32>, GpuError> {
        let n = logits.len();
        assert_eq!(keys.len(), candidates(n), "the keys of the row");
        let later = (exact.len().checked_sub(keys.len())).expect("a logit for each id named");
        let parts = n.div_ceil(LIKELIEST_PART);
        let [n, later, count] = [n, later, parts].map(int);
        self.gpu
            .queue_written::<u32>(1 + parts, ToldBy::Itself, |pick| {
                let blocks = self.gpu.cluster(CLUSTER);
                let (mut launch, config) = if let Some(function) = clustered {
                    let config = LaunchConfig {
                        grid_dim: (blocks, 1, 1),
                        block_dim: (CLUSTER_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    (self.gpu.clustered_launcher(function, blocks), config)
                } else {
                    let function = &self.functions.likeliest_candidate;
                    (self.gpu.launcher(function), parts_of_rows(parts, 1))
                };
                launch.arg(logits).arg(&n).arg(keys).arg(exact);
                launch.arg(&later).arg(&pick);
                if clustered.is_some() {
                    launch.arg(&count);
                }
                self.gpu.timed(c"likeliest_candidate", 0, || {
                    // SAFETY: the blocks read the logits, the keys and `exact`, and write the id and each part's
                    // share at `pick`, for which `queue_written` holds room.
                    unsafe { launch.launch(config) }?;
                    Ok(())
                })
            })
    }

    /// Queues to the host what `needs` names of each of the `rows` rows of `logits`, or all where the
    /// kernel picks no such number of tokens.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `logits` is not `rows` whole rows, one at least.
    pub fn queue_logits(
        &self,
        logits: &Slice<f32>,
        rows: usize,
        needs: Needs,
    ) -> Result<QueuedLogits<'g>, GpuError> {
        assert!(rows > 0 && logits.len().is_multiple_of(rows), "whole rows");
        let n = logits.len() / rows;
        let most = match needs {
            Needs::Greedy => 1,
            Needs::Likeliest(most) if most <= MOST_LIKELIEST.min(n) => most,
            Needs::Likeliest(_) | Needs::All => {
                let queued = Queued::All(self.gpu.queue_download(logits)?);
                return Ok(QueuedLogits { queued, rows });
            }
        };
        let parts = n.div_ceil(LIKELIEST_PART);
        let keys = self
            .gpu
            .queue_written(rows * parts * most, ToldBy::Itself, |to| {
                let [n, most] = [n, most].map(int);
                let mut launch = self.gpu.launcher(&self.functions.part_likeliest);
                launch.arg(logits).arg(&n).arg(&most).arg(&to);
                self.gpu.timed(c"part_likeliest", 0, || {
                    // SAFETY: a block reads its part of its row and writes that part's `most` keys, for
                    // which `queue_written` holds room at `to`.
                    unsafe { launch.launch(parts_of_rows(parts, rows)) }?;
                    Ok(())
                })
            })?;
        let queued = Queued::Likeliest { keys, most };
        Ok(QueuedLogits { queued, rows })
    }

    /// The key `likeliest` gives each of the `rows` rows of `logits`, `bias` added where given, and what
    /// `likeliest_shares` gives for each of its `parts` where given, by the kernels that are the sooner ones.
    pub(crate) fn keys_and_shares(
        &self,
        logits: &mut ViewMut<f32>,
        rows: usize,
        bias: Option<&Slice<f32>>,
        parts: Option<usize>,
    ) -> Result<(Buffer<u64>, Option<Buffer<f32>>), GpuError> {
        assert!(rows > 0 && logits.len().is_multiple_of(rows), "whole rows");
        let choice = Choice::LikeliestToken {
            logits: int(logits.len() / rows).cast_unsigned(),
            chance: parts.is_some(),
        };
        let clustered = self.likeliest_in_cluster.as_ref();
        let begun = if clustered.is_some() {
            Way::InCluster
        } else {
            Way::Spread
        };
        let runs = |way| way == Way::Spread || (way == Way::InCluster && clustered.is_some());
        (self.gpu).choose(choice, rows, begun, runs, |way| match clustered {
            Some(function) if way == Way::InCluster => {
                self.in_cluster(function, (logits, rows), bias, parts)
            }
            _ => {
                let keys = self.likeliest_keys(logits, rows, bias)?;
                let shares = parts.map(|parts| self.likeliest_shares(logits, &keys, parts));
                Ok((keys, shares.transpose()?))
            }
        })
    }

    /// [`RowKernels::keys_and_shares`] in one launch of `function`, a cluster of blocks to each row.
    fn in_cluster(
        &self,
        function: &Function,
        (logits, rows): (&mut ViewMut<f32>, usize),
        bias: Option<&Slice<f32>>,
        parts: Option<usize>,
    ) -> Result<(Buffer<u64>, Option<Buffer<f32>>), GpuError> {
        let n = int(logits.len() / rows);
        // SAFETY: a cluster writes its row's key and the share of each part.
        let (mut keys, mut shares) = unsafe {
            let shares = parts.map(|parts| self.gpu.unwritten::<f32>(rows * parts));
            (self.gpu.unwritten::<u64>(rows)?, shares.transpose()?)
        };
        let (null, count) = (0_u64, int(parts.unwrap_or(0)));
        let blocks = self.gpu.cluster(CLUSTER);
        let mut launch = self.gpu.clustered_launcher(function, blocks);
        launch.arg(logits);
        match bias {
            Some(bias) => {
                assert_eq!(int(bias.len()), n, "a bias for each logit of a row");
                launch.arg(bias)
            }
            None => launch.arg(&null),
        };
        launch.arg(&n).arg(&mut keys);
        match &mut shares {
            Some(shares) => launch.arg(shares),
            None => launch.arg(&null),
        };
        launch.arg(&count);
        let config = LaunchConfig {
            grid_dim: (blocks, int(rows).cast_unsigned(), 1),
            block_dim: (CLUSTER_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        self.gpu.timed(c"likeliest_in_cluster", 0, || {
            // SAFETY: one thread reads and writes each logit, all read those of their row once the cluster has
            // written them, and its first block writes the row's key and each group of threads its part's share.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok((keys, shares))
    }

    /// What `likeliest_shares` gives for each of the `parts` of each row of `logits`, by the rows' `keys`.
    fn likeliest_shares(
        &self,
        logits: &ViewMut<f32>,
        keys: &Buffer<u64>,
        parts: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let rows = keys.len();
        // SAFETY: each block writes its part's share.
        let mut shares = unsafe { self.gpu.unwritten::<f32>(rows * parts) }?;
        let n = int(logits.len() / rows);
        let mut launch = self.gpu.launcher(&self.functions.likeliest_shares);
        let row = logits.as_view();
        launch.arg(&row).arg(&n).arg(keys).arg(&mut shares);
        self.gpu.timed(c"likeliest_shares", 0, || {
            // SAFETY: a block reads its part of its row and its row's key, and writes its share.
            unsafe { launch.launch(parts_of_rows(parts, rows)) }?;
            Ok(())
        })?;
        Ok(shares)
    }

    /// The key `likeliest` gives each of the `rows` rows of `logits`, `bias` added where given.
    fn likeliest_keys(
        &self,
        logits: &mut ViewMut<f32>,
        rows: usize,
        bias: Option<&Slice<f32>>,
    ) -> Result<Buffer<u64>, GpuError> {
        assert!(rows > 0 && logits.len().is_multiple_of(rows), "whole rows");
        let n = logits.len() / rows;
        let config = parts_of_rows(n.div_ceil(LIKELIEST_SPAN), rows);
        let mut keys = self.gpu.zeroed::<u64>(rows)?;
        let (n, null) = (int(n), 0_u64);
        let mut launch = self.gpu.launcher(&self.functions.likeliest);
        launch.arg(logits);
        match bias {
            Some(bias) => {
                assert_eq!(int(bias.len()), n, "a bias for each logit of a row");
                launch.arg(bias)
            }
            None => launch.arg(&null),
        };
        launch.arg(&n).arg(&mut keys);
        self.gpu.timed(c"likeliest", 0, || {
            // SAFETY: one thread reads and writes each logit, and a block raises its row's key.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        Ok(keys)
    }
}

/// The fewest blocks, `idle` at most, that leave a block as few of a row's `steps` steps to store as `idle` do.
fn fewest_parts(idle: usize, steps: usize) -> usize {
    let stored = steps.div_ceil(idle.clamp(1, steps));
    steps.div_ceil(stored)
}

/// What a launch of several blocks a token touches: `streams` floats read and written, `update` floats, `rows` read.
fn touched(streams: usize, update: usize, rows: Bytes) -> Bytes {
    Bytes((2 * streams + update) * size_of::<f32>() + rows.0)
}

/// The blocks a token of a write joined with its reads: [`fewest_parts`], or one where those touch more than `most`.
fn joined_parts(idle: usize, steps: usize, touched: Bytes, most: Bytes) -> usize {
    if touched > most {
        1
    } else {
        fewest_parts(idle, steps)
    }
}

/// A block of [`THREADS`] threads for each of `parts` parts of each of `rows` rows.
fn parts_of_rows(parts: usize, rows: usize) -> LaunchConfig {
    let blocks = |count| u32::try_from(count).expect("blocks fit in u32");
    LaunchConfig {
        grid_dim: (blocks(parts), blocks(rows), 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The token of a key of `likeliest`, whose low half is the complement of its index; a zero key
/// stands for the first token.
fn token(key: u64) -> TokenId {
    let low = u32::try_from(key & u64::from(u32::MAX)).expect("half a key");
    TokenId(if key == 0 { 0 } else { !low })
}

/// The logit of a key of `likeliest`, whose high half is the logit's place in the order of floats; a
/// zero key stands for minus infinity.
fn logit(key: u64) -> f32 {
    const POSITIVE: u32 = 1 << 31;
    let order = u32::try_from(key >> 32).expect("half a key");
    f32::from_bits(match order {
        0 => return f32::NEG_INFINITY,
        POSITIVE.. => order ^ POSITIVE,
        _ => !order,
    })
}
