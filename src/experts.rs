//! The feed-forward layer: a router sends each token to a few experts, and a shared expert sees
//! every token.

pub(crate) mod placement;
pub mod profile;
#[cfg(test)]
mod tests;
use crate::gpu::{
    Arena, Buffer, Bytes, CopyMemory, Download, Form, Gpu, GpuError, GpuMatrix, Int8Rows,
    TokenFloats, TokenRows, Tokens as GpuTokens, int8_row_bytes,
};
use crate::matrix::{Matrix, Region, Resident, Split, Tokens};
use crate::quant::WeightType;
use crate::rows::{RowKernels, Score};
use crate::threads::crew;
use crate::weights::Weights;
use crate::{probes, products};
use cudarc::driver::{CudaSlice, CudaView};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock, RwLockReadGuard};
use std::{io, mem, ptr, thread};

/// An expert's index within its layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(transparent)]
pub struct ExpertId(pub usize);

/// A place experts lie in: the cards in the order of `--gpu`, then the host's memory as the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaceId(pub usize);

/// How often an expert was picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picks(pub u32);

/// An expert a pass picked, and how many of the pass's tokens did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picked {
    pub expert: ExpertId,
    pub tokens: Picks,
}

/// The most tokens of a step, a token and its drafts; their experts off the GPUs run on the host.
pub(crate) const STEP_TOKENS: usize = 8;

/// The picks one in a pass of up to [`STEP_TOKENS`] counts as: its miss costs about as much as these.
pub(crate) const DECODED: Picks = Picks(16);

/// The home of an expert that only a kept copy holds.
const NOWHERE: usize = usize::MAX;

/// An expert's memory, which another expert of the layer may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Home(usize);

/// An expert only a kept copy holds, on the GPU it runs on.
#[derive(Debug)]
pub struct Alone<'a> {
    pub id: ExpertId,
    pub copy: Expert<'a>,
    /// The bytes of its matrices.
    pub sizes: [Bytes; 3],
}

/// How many of a token's highest picks a bonus leaves as routed.
const KEPT_PICKS: usize = 2;

/// The share, from 0 to 1, of the range of a token's scores that the experts on the GPU gain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertBonus(f32);

/// Why a value is not an expert bonus.
#[derive(Debug, thiserror::Error)]
#[error("an expert bonus is a share from 0 to 1, not {0:?}")]
pub struct BonusError(String);

impl TryFrom<f32> for ExpertBonus {
    type Error = BonusError;

    fn try_from(share: f32) -> Result<Self, BonusError> {
        if (0.0..=1.0).contains(&share) {
            Ok(Self(share))
        } else {
            Err(BonusError(share.to_string()))
        }
    }
}

impl FromStr for ExpertBonus {
    type Err = BonusError;

    fn from_str(share: &str) -> Result<Self, BonusError> {
        let float: f32 = share.parse().map_err(|_| BonusError(share.to_owned()))?;
        Self::try_from(float)
    }
}

/// An expert a token goes to, and the weight of its output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub expert: ExpertId,
    pub weight: f32,
}

/// Scores the experts for each token and picks the ones it goes to.
#[derive(Debug)]
pub struct Router<'a> {
    project: Weights<'a>,
    /// Steers which experts are picked, leaving their weights alone.
    bias: Vec<f32>,
    /// `bias` on the GPU that runs the blocks, once it routes there.
    bias_on_gpu: OnceLock<Buffer<f32>>,
    picking: Picking,
}

/// How a router scores experts, how many it picks for a token and how it weighs their outputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Picking {
    pub score: Score,
    pub used: usize,
    /// Factor on the weights.
    pub scale: f32,
    /// Whether a token's weights are scaled to sum to one first.
    pub normalize: bool,
}

/// The types and shapes of an expert's gate, up and down matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape([(WeightType, usize, usize); 3]);

/// Page-locked places, freed or mapped, for experts that leave the GPU.
#[derive(Debug, Default)]
pub struct Spare {
    free: Vec<Resident>,
    mapped: usize,
}

/// Why an expert cannot move between the GPU and memory.
#[derive(Debug, thiserror::Error)]
pub enum MoveError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error("cannot map memory for experts off the GPU: {0}")]
    Memory(#[from] io::Error),
    #[error("no hole of the arena holds the expert's matrices")]
    NoRoom,
}

impl Spare {
    /// The memory it has mapped.
    #[must_use]
    pub fn mapped(&self) -> Bytes {
        Bytes(self.mapped)
    }

    /// Places for matrices of `shape`: free ones, else memory mapped and locked for `gpu`.
    fn take(&mut self, gpu: &Gpu, shape: Shape) -> Result<[Resident; 3], MoveError> {
        let mut taken: [Option<Resident>; 3] = [None, None, None];
        let mut missing = Vec::new();
        for (place, &(kind, rows, cols)) in taken.iter_mut().zip(&shape.0) {
            let fits = |free: &Resident| {
                let matrix = free.matrix();
                (matrix.kind(), matrix.rows(), matrix.cols()) == (kind, rows, cols)
            };
            match self.free.iter().position(fits) {
                Some(i) => *place = Some(self.free.swap_remove(i)),
                None => missing.push((kind, rows, cols)),
            }
        }
        if !missing.is_empty() {
            let mapped = match Self::map(gpu, &missing) {
                Ok(mapped) => mapped,
                Err(err) => {
                    self.free.extend(taken.into_iter().flatten());
                    return Err(err);
                }
            };
            let empty = taken.iter_mut().filter(|place| place.is_none());
            for (place, new) in empty.zip(mapped) {
                self.mapped += new.matrix().bytes().len();
                *place = Some(new);
            }
        }
        Ok(taken.map(|place| place.expect("a place for each matrix")))
    }

    /// Places for matrices of `shapes`, in memory mapped and locked for `gpu`.
    fn map(gpu: &Gpu, shapes: &[(WeightType, usize, usize)]) -> Result<Vec<Resident>, MoveError> {
        let mut region = Region::blank(shapes)?;
        let locked = gpu.lock(region.bytes_mut())?;
        Ok(region.seal(Some(locked))?)
    }

    /// Keeps `places` for experts that leave `gpu` later, those locked for it.
    fn give(&mut self, gpu: &Gpu, places: [Resident; 3]) {
        let locked = |place: &Resident| gpu.is_locked(place.matrix().bytes());
        self.free.extend(places.into_iter().filter(locked));
    }
}

/// A gated feed-forward network whose activations are clamped to `limit`, when positive.
#[derive(Debug)]
pub struct Expert<'a> {
    gate: Weights<'a>,
    up: Weights<'a>,
    down: Weights<'a>,
    limit: f32,
}

/// The routed experts of a layer and its shared expert, unless the model runs that itself.
#[derive(Debug)]
pub struct Moe<'a> {
    router: Router<'a>,
    experts: Vec<Expert<'a>>,
    /// Whose weights in `experts` are each expert's: its own, unless experts traded their places in
    /// memory; [`NOWHERE`] for one that only a kept copy holds.
    homes: Vec<AtomicUsize>,
    shared: Option<Expert<'a>>,
    /// Each cache GPU's copies of experts, which run there when no GPU before it holds one.
    caches: RwLock<Vec<Cache<'a>>>,
    /// Each expert's picks since they were last taken.
    picked: Vec<AtomicU32>,
    /// Each expert's picks taken so far.
    taken: Vec<AtomicU64>,
    /// The bonus that steers a step's picks to the experts on its GPU, if any.
    bonus: Option<ExpertBonus>,
}

/// The sums of a cache GPU's experts' outputs, queued there, a token's after another's.
struct Queued<'k, 'a> {
    kernels: &'k RowKernels<'a>,
    tokens: Vec<usize>,
    sums: Buffer<f32>,
}

/// A cache GPU's copies of a layer's experts, and the kernels they run with there.
#[derive(Debug)]
struct Cache<'a> {
    kernels: Arc<RowKernels<'a>>,
    copies: Prefetched<'a>,
}

/// The first of `caches` with a copy of expert `id`.
fn cache_of<'c, 'a>(caches: &'c [Cache<'a>], id: ExpertId) -> Option<&'c Cache<'a>> {
    caches.iter().find(|cache| cache.copies.holds(id))
}

impl<'a> Router<'a> {
    /// # Panics
    ///
    /// When `project` and `bias` score different numbers of experts, or when `picking.used` is not
    /// between one and that.
    #[must_use]
    pub fn new(project: Weights<'a>, bias: Vec<f32>, picking: Picking) -> Self {
        assert_eq!(project.rows(), bias.len(), "a score per expert");
        assert!((1..=bias.len()).contains(&picking.used), "experts used");
        Self {
            project,
            bias,
            bias_on_gpu: OnceLock::new(),
            picking,
        }
    }

    /// The experts each token of `x` goes to, highest biased score first.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    #[must_use]
    pub fn route(&self, x: &[f32]) -> Vec<Vec<Choice>> {
        let mut logits = vec![0.0; x.len() / self.project.cols() * self.bias.len()];
        self.project.apply(x, &mut logits);
        self.routes(&logits)
    }

    /// [`Router::routes`] on the GPU of `kernels`, which holds the `logits`: queued, for the
    /// GPU to run on while they come back.
    fn routes_on_gpu<'g>(
        &self,
        kernels: &RowKernels<'g>,
        logits: &CudaSlice<f32>,
    ) -> Result<Routes<'g>, GpuError> {
        let gpu = kernels.gpu;
        let bias = match self.bias_on_gpu.get() {
            Some(bias) => bias,
            None => self
                .bias_on_gpu
                .get_or_init(|| gpu.upload(&self.bias).expect("the GPU holds the bias")),
        };
        let Picking {
            score,
            used,
            scale,
            normalize,
        } = self.picking;
        let chosen = kernels.route_to_host(logits, bias, used, normalize, scale, score)?;
        Ok(Routes { chosen, used })
    }

    /// The experts each token goes to, from its row of the router's `logits`.
    fn routes(&self, logits: &[f32]) -> Vec<Vec<Choice>> {
        logits
            .chunks_exact(self.bias.len())
            .map(|logits| self.choose(&scores(self.picking.score, logits)))
            .collect()
    }

    /// Picks the `used` experts with the highest biased `scores`, weighed by their unbiased ones.
    fn choose(&self, scores: &[f32]) -> Vec<Choice> {
        let biased: Vec<f32> = scores.iter().zip(&self.bias).map(|(s, b)| s + b).collect();
        let higher = |a: &ExpertId, b: &ExpertId| biased[b.0].total_cmp(&biased[a.0]);
        let mut order: Vec<ExpertId> = (0..scores.len()).map(ExpertId).collect();
        order.select_nth_unstable_by(self.picking.used - 1, higher);
        order.truncate(self.picking.used);
        order.sort_unstable_by(higher);
        self.weighed(scores, &order)
    }

    /// A token's choices under `bonus`: its [`KEPT_PICKS`] highest picks as routed, then the
    /// experts highest once the bonus's share of the scores' range lifts those `on` the GPU.
    fn steered(
        &self,
        logits: &[f32],
        bonus: ExpertBonus,
        on: impl Fn(ExpertId) -> bool,
    ) -> Vec<Choice> {
        let scores = scores(self.picking.score, logits);
        let biased: Vec<f32> = scores.iter().zip(&self.bias).map(|(s, b)| s + b).collect();
        let ends = |(low, high): (f32, f32), b: &f32| (low.min(*b), high.max(*b));
        let (low, high) = (biased.iter()).fold((f32::INFINITY, f32::NEG_INFINITY), ends);
        let lift = bonus.0 * (high - low);
        let lifted = |(e, b): (usize, &f32)| if on(ExpertId(e)) { b + lift } else { *b };
        let lifted: Vec<f32> = biased.iter().enumerate().map(lifted).collect();
        // Equal scores pick the lower expert first, as the GPU's kernel does.
        let higher =
            |a: &ExpertId, b: &ExpertId| biased[b.0].total_cmp(&biased[a.0]).then(a.cmp(b));
        // Lifted scores that round to one float keep the order of their biased scores.
        let lifted_higher = |a: &ExpertId, b: &ExpertId| {
            (lifted[b.0].total_cmp(&lifted[a.0])).then_with(|| higher(a, b))
        };
        let kept = KEPT_PICKS.min(self.picking.used);
        let mut order: Vec<ExpertId> = (0..scores.len()).map(ExpertId).collect();
        order.select_nth_unstable_by(kept - 1, higher);
        order[..kept].sort_unstable_by(higher);
        let rest = self.picking.used - kept;
        if rest > 0 {
            let others = &mut order[kept..];
            others.select_nth_unstable_by(rest - 1, lifted_higher);
            others[..rest].sort_unstable_by(lifted_higher);
        }
        order.truncate(self.picking.used);
        self.weighed(&scores, &order)
    }

    /// `picked` as a token's choices, in their order, each weighed by its unbiased score.
    fn weighed(&self, scores: &[f32], picked: &[ExpertId]) -> Vec<Choice> {
        let total: f32 = picked.iter().map(|e| scores[e.0]).sum();
        let divisor = if self.picking.normalize && self.picking.used > 1 {
            total + 1e-20
        } else {
            1.0
        };
        picked
            .iter()
            .map(|&expert| Choice {
                expert,
                weight: scores[expert.0] / divisor * self.picking.scale,
            })
            .collect()
    }
}

/// The experts' scores by a token's `logits`.
fn scores(score: Score, logits: &[f32]) -> Vec<f32> {
    match score {
        Score::SqrtSoftplus => logits.iter().copied().map(sqrt_softplus).collect(),
        Score::Softmax => {
            let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let powers: Vec<f32> = logits.iter().map(|l| (l - highest).exp()).collect();
            let total: f32 = powers.iter().sum();
            powers.iter().map(|power| power / total).collect()
        }
    }
}

/// `sqrt(softplus(logit))`, with softplus taken as the identity past 20 as torch does.
fn sqrt_softplus(logit: f32) -> f32 {
    let softplus = if logit > 20.0 {
        logit
    } else {
        logit.exp().ln_1p()
    };
    softplus.sqrt()
}

impl<'a> Expert<'a> {
    /// # Panics
    ///
    /// When the matrices do not chain from the model width to a hidden width and back.
    #[must_use]
    pub fn new(gate: Weights<'a>, up: Weights<'a>, down: Weights<'a>, limit: f32) -> Self {
        assert!(
            gate.rows() == up.rows() && gate.rows() == down.cols(),
            "hidden width"
        );
        assert!(
            gate.cols() == up.cols() && gate.cols() == down.rows(),
            "model width"
        );
        Self {
            gate,
            up,
            down,
            limit,
        }
    }

    /// Writes into `out` each token's output, scaled by its entry in `weights`.
    ///
    /// # Panics
    ///
    /// When `x` and `out` are not a token per weight.
    pub fn apply(&self, x: &[f32], weights: &[f32], out: &mut [f32]) {
        let (dim, hidden) = (self.gate.cols(), self.gate.rows());
        assert!(
            x.len() == weights.len() * dim && out.len() == x.len(),
            "a token per weight"
        );
        let mut gate = vec![0.0; weights.len() * hidden];
        let mut up = vec![0.0; gate.len()];
        self.gate.apply(x, &mut gate);
        self.up.apply(x, &mut up);
        activate(&mut gate, &up, weights, self.limit);
        self.down.apply(&gate, out);
    }

    /// [`Expert::apply`] for the tokens of `x` on the GPU of `kernels`, with `weights` there;
    /// gives their outputs there.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not a token per weight.
    pub fn apply_on_gpu<'t>(
        &self,
        kernels: &RowKernels,
        x: impl Into<GpuTokens<'t>>,
        weights: &CudaView<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, x) = (kernels.gpu, x.into());
        assert_eq!(
            x.len(),
            weights.len() * self.gate.cols(),
            "a token per weight"
        );
        let [mut gate, up] = products::of_each(gpu, [&self.gate, &self.up], x)?;
        // The activation writes the int8 rows the down reads.
        let bytes = weights.len() * int8_row_bytes(self.gate.rows());
        let mut rounded = (self.down.takes_int8(gpu, weights.len()))
            // SAFETY: the activation writes every byte before the product reads it.
            .then(|| unsafe { gpu.unwritten::<u8>(bytes) })
            .transpose()?;
        kernels.activate(
            &mut gate.slice_mut(..),
            &up.slice(..),
            weights,
            self.limit,
            (rounded.as_mut().map(|rows| rows.slice_mut(..))).as_mut(),
        )?;
        let floats = gate;
        (self.down).apply_on_gpu(gpu, TokenFloats { floats, rounded }.tokens())
    }

    /// Its gate, up and down weights.
    pub(crate) fn weights_mut(&mut self) -> [&mut Weights<'a>; 3] {
        [&mut self.gate, &mut self.up, &mut self.down]
    }

    /// Moves it from `gpu` into `places`, as [`Moe::evict`]; gives the GPU memory it leaves.
    fn evict(&mut self, gpu: &Gpu, places: [Resident; 3]) -> Result<[GpuMatrix; 3], GpuError> {
        let leaving = self.matrices_on(gpu).expect("an expert on the GPU");
        for (matrix, place) in leaving.into_iter().zip(&places) {
            // SAFETY: `&mut self` keeps the expert's readers away until the copies are done below.
            unsafe { gpu.copy_back(matrix, place.matrix().bytes()) }?;
        }
        gpu.synchronize()?;
        let mut places = places.into_iter();
        Ok(self.weights_mut().map(|weights| {
            let place = places.next().expect("a place for each matrix");
            let Weights::Gpu(_, left) = mem::replace(weights, Weights::Host(place)) else {
                panic!("an expert on the GPU");
            };
            left
        }))
    }

    /// Moves it from memory onto `gpu` into a range of `arena`, as [`Moe::admit`]; gives the
    /// memory it leaves.
    fn admit(&mut self, gpu: &'a Gpu, arena: &mut Arena) -> Result<[Resident; 3], MoveError> {
        assert!(
            self.streams(),
            "an expert in memory that streams to the GPU"
        );
        let residents = (self.residents()).map(|residents| residents.map(Resident::clone));
        let residents = residents.expect("an expert in memory");
        let matrices = residents.each_ref().map(Resident::matrix);
        // SAFETY: the residents keep their bytes until the copies are done below.
        let copies = unsafe { arena.copy_in(gpu, &matrices) }?.ok_or(MoveError::NoRoom)?;
        gpu.synchronize()?;
        for (weights, copy) in self.weights_mut().into_iter().zip(copies) {
            *weights = Weights::Gpu(gpu, copy);
        }
        Ok(residents)
    }

    /// Its matrices' types and shapes.
    fn shape(&self) -> Shape {
        let shape = |weights: &Weights| {
            let kind = match weights {
                Weights::Host(resident) => resident.matrix().kind(),
                Weights::Mapped(matrix) => matrix.kind(),
                Weights::Gpu(_, matrix) => matrix.kind(),
            };
            (kind, weights.rows(), weights.cols())
        };
        Shape([shape(&self.gate), shape(&self.up), shape(&self.down)])
    }

    /// Whether its matrices are in memory, so it can pass through a GPU.
    fn streams(&self) -> bool {
        self.in_memory().is_some()
    }

    /// A copy of the expert on `gpu`, its matrices in memory queued on the GPU's copies.
    ///
    /// # Safety
    ///
    /// The expert's memory stays until the GPU has done the copies.
    unsafe fn copied<'g>(&self, gpu: &'g Gpu) -> Result<Expert<'g>, GpuError> {
        debug_assert!(
            gpu.tracks(),
            "an untracked pass copies only over kept copies"
        );
        let [gate, up, down] = self
            .in_memory()
            .expect("an expert in memory")
            .map(|matrix| {
                // SAFETY: the caller keeps the memory until the GPU has done the copy.
                unsafe { gpu.copy_matrix(&matrix) }.map(|copy| Weights::Gpu(gpu, copy))
            });
        Ok(Expert::new(gate?, up?, down?, self.limit))
    }

    /// Its gate, up and down matrices in memory, when all three are there.
    fn residents(&self) -> Option<[&Resident; 3]> {
        Some([
            self.gate.resident()?,
            self.up.resident()?,
            self.down.resident()?,
        ])
    }

    /// Its gate, up and down matrices, when all three are in memory.
    fn in_memory(&self) -> Option<[Matrix<'_>; 3]> {
        Some([
            self.gate.in_memory()?,
            self.up.in_memory()?,
            self.down.in_memory()?,
        ])
    }

    /// Its matrices, when all three are on `gpu`.
    fn matrices_on(&self, gpu: &Gpu) -> Option<[&GpuMatrix; 3]> {
        fn on<'w>(weights: &'w Weights, gpu: &Gpu) -> Option<&'w GpuMatrix> {
            match weights {
                Weights::Gpu(on, matrix) if std::ptr::eq(*on, gpu) => Some(matrix),
                _ => None,
            }
        }
        Some([
            on(&self.gate, gpu)?,
            on(&self.up, gpu)?,
            on(&self.down, gpu)?,
        ])
    }

    /// Its matrices, when all three are on `gpu`, to move within its memory.
    fn matrices_on_mut(&mut self, gpu: &Gpu) -> Option<[&mut GpuMatrix; 3]> {
        fn on<'w>(weights: &'w mut Weights, gpu: &Gpu) -> Option<&'w mut GpuMatrix> {
            match weights {
                Weights::Gpu(on, matrix) if std::ptr::eq(*on, gpu) => Some(matrix),
                _ => None,
            }
        }
        Some([
            on(&mut self.gate, gpu)?,
            on(&mut self.up, gpu)?,
            on(&mut self.down, gpu)?,
        ])
    }

    /// Whether its three matrices are on `gpu`.
    fn is_on(&self, gpu: &Gpu) -> bool {
        [&self.gate, &self.up, &self.down]
            .iter()
            .all(|weights| weights.is_on(gpu))
    }

    /// Its matrices on `gpu`, when its gate and up multiply `tokens` tokens in one launch there,
    /// and its down in another.
    fn few_matrices(&self, gpu: &Gpu, tokens: usize) -> Option<[&GpuMatrix; 3]> {
        let [gate, up, down] = self.matrices_on(gpu)?;
        let few = gpu.multiplies_few(&[gate, up], tokens) && gpu.multiplies_few(&[down], tokens);
        few.then_some([gate, up, down])
    }

    /// [`Expert::apply_on_gpu`] for a few tokens whose int8 rows are `rounded`, on the GPU of
    /// `kernels`, with their `weights` there: its gate and up in one launch.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When [`Expert::few_matrices`] gives none there.
    fn few_on_gpu(
        &self,
        kernels: &RowKernels,
        rounded: &CudaSlice<u8>,
        weights: &CudaView<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let tokens = weights.len();
        let matrices = self.few_matrices(gpu, tokens);
        let [gate, up, down] = matrices.expect("a few tokens' matrices");
        let hidden = gate.rows();
        // SAFETY: the products write every float before the activation reads it.
        let mut both = unsafe { gpu.unwritten::<f32>(2 * tokens * hidden) }?;
        if tokens == 1 {
            gpu.single_int8_products(&[gate, up], rounded, 0, &mut both.slice_mut(..))?;
        } else {
            let spans = [(0, tokens), (tokens, tokens)];
            let rows: Vec<u32> = (0..2 * tokens)
                .map(|i| u32::try_from(i % tokens).expect("a few tokens"))
                .collect();
            gpu.few_grouped_products(&[gate, up], &spans, rounded, Some(&rows), &mut both)?;
        }
        let row = int8_row_bytes(hidden);
        // SAFETY: the activation writes every byte before the product reads it.
        let mut activated = unsafe { gpu.unwritten::<u8>(tokens * row) }?;
        {
            let (mut gates, ups) = both.split_at_mut(tokens * hidden);
            let (ups, rows) = (ups.as_view(), &mut activated.slice_mut(..));
            kernels.activate(&mut gates, &ups, weights, self.limit, Some(rows))?;
        }
        drop(both);
        // SAFETY: the product writes every float.
        let mut out = unsafe { gpu.unwritten::<f32>(tokens * down.rows()) }?;
        gpu.few_int8_products(&[down], &activated, row, tokens, &mut out.slice_mut(..))?;
        Ok(out)
    }

    /// Its outputs, whole, for the tokens of `x` on the GPU of `kernels`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub(crate) fn alone_on_gpu(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
    ) -> Result<Buffer<f32>, GpuError> {
        let tokens = x.len() / self.gate.cols();
        let ones = kernels.ones(tokens)?;
        self.weighed_on_gpu(kernels, x, &ones.slice(..tokens))
    }

    /// [`Expert::apply_on_gpu`], a few tokens in the fewest launches.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub(crate) fn weighed_on_gpu(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        weights: &CudaView<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        if self.few_matrices(gpu, weights.len()).is_none() {
            return self.apply_on_gpu(kernels, x, weights);
        }
        let rounded = x.int8_rows(gpu, self.gate.cols())?;
        self.few_on_gpu(kernels, &rounded, weights)
    }
}

/// Turns each row of `gate` into its token's `weights` entry times `silu(gate) * up`, the two
/// clamped to `limit` when it is positive.
pub(crate) fn activate(gate: &mut [f32], up: &[f32], weights: &[f32], limit: f32) {
    let hidden = gate.len() / weights.len();
    let rows = gate.chunks_exact_mut(hidden).zip(up.chunks_exact(hidden));
    for ((gate, up), &weight) in rows.zip(weights) {
        for (gate, &up) in gate.iter_mut().zip(up) {
            *gate = activated(*gate, up, weight, limit);
        }
    }
}

/// `weight` times `silu(gate) * up`, the two clamped to `limit` when it is positive.
fn activated(gate: f32, up: f32, weight: f32, limit: f32) -> f32 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    weight * (g / (1.0 + (-g).exp()) * u)
}

/// Tokens below which an expert in memory runs on the host beside the GPU's work instead of
/// being copied to the GPU.
const HOST_TOKENS: usize = 4;

/// Passes of up to this many tokens send all their rows to the host while their routes come back.
const EARLY_TOKENS: usize = 8;

/// The most products whose memory stays for the next crew job: more than a few tokens' picks have.
const KEPT_PRODUCTS: usize = 1 << 20;

/// What the steps of one crew job share: a step that fails fails the steps waiting on it, so the
/// job ends.
#[derive(Default)]
struct Steps {
    failed: AtomicBool,
}

impl Steps {
    /// Runs `step`, marking the job failed if it unwinds.
    fn run<T>(&self, step: impl FnOnce() -> T) -> T {
        let _failing = Failing(&self.failed);
        step()
    }

    /// The value an earlier step sets in `value`, once it has.
    fn wait<'v, T>(&self, value: &'v OnceLock<T>) -> &'v T {
        loop {
            if let Some(value) = value.get() {
                return value;
            }
            assert!(
                !self.failed.load(Ordering::Acquire),
                "a step this one waits on failed"
            );
            std::hint::spin_loop();
        }
    }
}

/// Marks a job failed when dropped by a step that unwinds.
struct Failing<'f>(&'f AtomicBool);

impl Drop for Failing<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

/// The experts and weights the router picked for each token, on their way from the GPU.
struct Routes<'g> {
    /// Every token's experts, then the bits of their weights.
    chosen: Download<'g, u32>,
    /// Experts a token uses.
    used: usize,
}

impl Routes<'_> {
    /// Each token's choices, once they are on the host.
    fn choices(self) -> Result<Vec<Vec<Choice>>, GpuError> {
        let chosen = self.chosen.values()?;
        let (ids, weights) = chosen.split_at(chosen.len() / 2);
        let choices = ids
            .chunks_exact(self.used)
            .zip(weights.chunks_exact(self.used));
        Ok(choices
            .map(|(ids, weights)| {
                (ids.iter().zip(weights))
                    .map(|(&id, &weight)| Choice {
                        expert: ExpertId(id as usize),
                        weight: f32::from_bits(weight),
                    })
                    .collect()
            })
            .collect())
    }
}

/// A pass's routes on their way from the GPU, or a step's logits to steer on the host.
enum Routing<'g> {
    Picked(Routes<'g>),
    Steered(Download<'g, f32>, ExpertBonus),
}

/// The work of a layer's experts queued ahead of its routes, and what comes back of it.
pub struct Early<'g> {
    routing: Routing<'g>,
    /// A few tokens' rows, on their way to the host.
    row: Option<Download<'g, f32>>,
    /// A few tokens' shared expert's outputs, which the routed experts' are added to.
    shared: Option<Buffer<f32>>,
}

impl Early<'_> {
    /// The outputs the routed experts' are added to, once queued.
    #[must_use]
    pub fn output(&self) -> Option<&Buffer<f32>> {
        self.shared.as_ref()
    }

    /// Has the routed experts' outputs added to `output`, a row for each token.
    pub fn add_to(&mut self, output: Buffer<f32>) {
        self.shared = Some(output);
    }
}

/// The weights of a pass's picks and the order their outputs add up in, sent to a GPU in one copy.
struct Weighed {
    /// The weights' bits, then the order.
    sent: Buffer<u32>,
    picks: usize,
}

impl Weighed {
    fn sent(
        gpu: &Gpu,
        weights: impl IntoIterator<Item = f32>,
        order: impl IntoIterator<Item = u32>,
    ) -> Result<Self, GpuError> {
        let mut values: Vec<u32> = weights.into_iter().map(f32::to_bits).collect();
        let picks = values.len();
        values.extend(order);
        let sent = gpu.upload(&values)?;
        Ok(Self { sent, picks })
    }

    /// The weight of each pick.
    fn weights(&self) -> CudaView<'_, f32> {
        let bits = self.sent.slice(..self.picks);
        // SAFETY: the values are the weights' bits.
        unsafe { bits.transmute(self.picks) }.expect("an f32 for each u32")
    }

    /// Each token's picks in the order they add up, as [`crate::rows::Rows::add_picks`] reads them.
    fn picks(&self) -> CudaView<'_, u32> {
        self.sent.slice(self.picks..)
    }
}

/// The rows of a chunk's tokens that the host's experts read, fetched from the GPU.
struct OnHost<'g> {
    rows: HostRows<'g>,
    /// The tokens the rows are of, in order, here and on the GPU; every token when none.
    listed: Option<(Vec<u32>, Buffer<u32>)>,
}

/// Rows on the host: a few tokens' where the GPU's copy put them, a chunk's in memory of their own.
enum HostRows<'g> {
    Landed(Download<'g, f32>),
    Copied(Vec<f32>),
}

impl HostRows<'_> {
    /// The rows, once they are on the host.
    fn read(&self) -> Result<&[f32], GpuError> {
        match self {
            Self::Landed(rows) => rows.read(),
            Self::Copied(rows) => Ok(rows),
        }
    }
}

impl OnHost<'_> {
    /// The rows of `x`, `dim` floats each, of the tokens `groups` pick, from the GPU of `kernels`.
    fn fetched(
        kernels: &RowKernels,
        x: &CudaSlice<f32>,
        dim: usize,
        groups: &[&[Pick]],
    ) -> Result<Self, GpuError> {
        let gpu = kernels.gpu;
        let token = |(_, token, _): &Pick| u32::try_from(*token).expect("tokens fit in u32");
        let mut listed: Vec<u32> = groups.iter().flat_map(|g| g.iter().map(token)).collect();
        listed.sort_unstable();
        listed.dedup();
        if listed.len() == x.len() / dim {
            return Ok(Self {
                rows: HostRows::Copied(gpu.download(x)?),
                listed: None,
            });
        }
        let on_gpu = gpu.upload(&listed)?;
        let rows = gpu.download(&*kernels.gather_rows(x, &on_gpu.slice(..), dim)?)?;
        Ok(Self {
            rows: HostRows::Copied(rows),
            listed: Some((listed, on_gpu)),
        })
    }

    /// Which of the rows is token `token`'s.
    fn row(&self, token: usize) -> usize {
        let Some((listed, _)) = &self.listed else {
            return token;
        };
        let token = u32::try_from(token).expect("tokens fit in u32");
        listed.binary_search(&token).expect("a row for each token")
    }
}

/// Copies on a GPU of experts of a layer that stream there, by id.
#[derive(Debug)]
pub struct Prefetched<'g> {
    experts: Vec<Option<Expert<'g>>>,
}

impl<'g> Prefetched<'g> {
    /// No copies, for a layer of `experts` experts.
    #[must_use]
    pub fn none(experts: usize) -> Self {
        Self {
            experts: (0..experts).map(|_| None).collect(),
        }
    }

    /// Whether it holds a copy of expert `id`.
    #[must_use]
    pub fn holds(&self, id: ExpertId) -> bool {
        self.experts[id.0].is_some()
    }

    /// Lets go of the copy of expert `id`.
    pub fn take(&mut self, id: ExpertId) -> Option<Expert<'g>> {
        self.experts[id.0].take()
    }

    /// The copy of expert `id`.
    #[must_use]
    pub fn get(&self, id: ExpertId) -> Option<&Expert<'g>> {
        self.experts[id.0].as_ref()
    }

    /// Holds `copy` as expert `id`'s.
    pub fn put(&mut self, id: ExpertId, copy: Expert<'g>) {
        self.experts[id.0] = Some(copy);
    }

    /// Lets go of the copies of experts that do not `stay`.
    pub fn retain(&mut self, stay: impl Fn(ExpertId) -> bool) {
        for (id, copy) in self.experts.iter_mut().enumerate() {
            copy.take_if(|_| !stay(ExpertId(id)));
        }
    }
}

/// Where a layer's experts that stream to the GPU come from: copies queued ahead of the layer,
/// those kept there before, and memory to copy the others its routes pick into, or each on its own
/// without it.
#[derive(Debug)]
pub struct Streamed<'p, 'g> {
    pub ahead: &'p Prefetched<'g>,
    pub kept: Option<&'p Prefetched<'g>>,
    pub routed: Option<&'p mut CopyMemory>,
}

impl<'p, 'g> Streamed<'p, 'g> {
    /// The copy of expert `id` queued ahead or kept.
    fn copy(&self, id: ExpertId) -> Option<&'p Expert<'g>> {
        let copy = |from: &'p Prefetched<'g>| from.experts[id.0].as_ref();
        copy(self.ahead).or_else(|| self.kept.and_then(copy))
    }
}

impl<'a> Moe<'a> {
    /// Whether [`Moe::apply_on_gpu`] runs on `gpu`: its router and shared expert are there.
    #[must_use]
    pub fn routes_on(&self, gpu: &Gpu) -> bool {
        self.router.project.is_on(gpu) && self.shared.iter().all(|shared| shared.is_on(gpu))
    }

    /// The bytes of each matrix of expert `id`, when it streams to `gpu`.
    #[must_use]
    pub fn streamed_sizes(&self, gpu: &Gpu, id: ExpertId) -> Option<[Bytes; 3]> {
        let expert = self.expert(id)?;
        let matrices = expert.in_memory()?;
        (!expert.is_on(gpu) && expert.streams()).then(|| matrices.map(|m| Bytes(m.bytes().len())))
    }

    /// A copy on `gpu` of expert `id`, which streams there, over the memory of `old`, a copy of an
    /// expert whose matrices are as large, queued on its copies once the work queued so far is
    /// done; work reads it once a [`Marker`](crate::gpu::Marker) after it is reached.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the copies.
    ///
    /// # Panics
    ///
    /// When the expert is not in memory, `old` is not on the GPU, or their matrices differ in size.
    pub fn copy_over<'g>(
        &self,
        gpu: &'g Gpu,
        id: ExpertId,
        old: Expert<'g>,
    ) -> Result<Expert<'g>, GpuError> {
        let expert = self.expert(id).expect("an expert in memory");
        let [gate, up, down] = expert.in_memory().expect("an expert in memory");
        let [gate, up, down] =
            [(gate, old.gate), (up, old.up), (down, old.down)].map(|(m, old)| {
                let Weights::Gpu(_, old) = old else {
                    panic!("a copy on the GPU");
                };
                // SAFETY: the expert's memory is the model's, which outlives the copy.
                unsafe { gpu.copy_over(&m, old) }.map(|copy| Weights::Gpu(gpu, copy))
            });
        Ok(Expert::new(gate?, up?, down?, expert.limit))
    }

    /// Expert `id`'s weights, unless only a kept copy holds it.
    fn expert(&self, id: ExpertId) -> Option<&Expert<'a>> {
        self.experts.get(self.homes[id.0].load(Ordering::Acquire))
    }

    /// Hands the experts on `gpu` over to kept copies, which alone hold them from then on; `mapped`
    /// is each expert's matrices in the model's file.
    pub fn hand_over(&mut self, gpu: &Gpu, mapped: &[[Matrix<'a>; 3]]) -> Vec<Alone<'a>> {
        let mut alone = Vec::new();
        for (id, (expert, mapped)) in self.experts.iter_mut().zip(mapped).enumerate() {
            if !expert.is_on(gpu) {
                continue;
            }
            let [gate, up, down] = mapped.map(Weights::Mapped);
            let in_file = Expert::new(gate, up, down, expert.limit);
            self.homes[id].store(NOWHERE, Ordering::Release);
            alone.push(Alone {
                id: ExpertId(id),
                copy: mem::replace(expert, in_file),
                sizes: mapped.map(|matrix| Bytes(matrix.bytes().len())),
            });
        }
        alone
    }

    /// Queues `copy`, kept on `gpu`, over the memory of expert `from`, which only a kept copy holds
    /// from then on; gives that memory, for [`Moe::settle`] once the copy is done.
    ///
    /// # Safety
    ///
    /// The GPU is done copying out of `from`'s memory, and `copy` stays as it is until it is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the copies.
    ///
    /// # Panics
    ///
    /// When `from` is not in memory, `copy` is not on `gpu`, or their matrices differ in size.
    pub unsafe fn copy_home(
        &self,
        gpu: &Gpu,
        copy: &Expert,
        from: ExpertId,
    ) -> Result<Home, GpuError> {
        let home = self.homes[from.0].swap(NOWHERE, Ordering::AcqRel);
        let places = self.experts.get(home).and_then(Expert::in_memory);
        let places = places.expect("an expert in memory");
        let matrices = copy.matrices_on(gpu).expect("a copy on the GPU");
        for (matrix, place) in matrices.into_iter().zip(places) {
            // SAFETY: the memory is no expert's until it is settled, and the caller keeps the rest.
            unsafe { gpu.copy_back(matrix, place.bytes()) }?;
        }
        Ok(Home(home))
    }

    /// Makes `home`, which holds expert `id`'s matrices by now, its memory.
    pub fn settle(&self, id: ExpertId, home: Home) {
        self.homes[id.0].store(home.0, Ordering::Release);
    }

    /// Whether expert `id`'s own weights are on `gpu`.
    #[must_use]
    pub fn is_on(&self, gpu: &Gpu, id: ExpertId) -> bool {
        self.expert(id).is_some_and(|expert| expert.is_on(gpu))
    }

    /// The layer's experts on `gpu`.
    pub fn on(&self, gpu: &Gpu) -> impl Iterator<Item = ExpertId> {
        (self.experts.iter().enumerate())
            .filter(|(_, expert)| expert.is_on(gpu))
            .map(|(id, _)| ExpertId(id))
    }

    /// Moves expert `id` from `gpu` into memory, into places `spare` gives, by copies on the GPU's
    /// stream of copies once the work queued so far is done, which are done when this returns;
    /// `arena`, which holds it, takes back the range it leaves.
    ///
    /// # Errors
    ///
    /// [`MoveError`] when the places cannot be mapped or locked, or the GPU cannot do the copies,
    /// which leaves the expert on the GPU.
    ///
    /// # Panics
    ///
    /// When the expert is not on `gpu` in `arena`.
    pub fn evict(
        &mut self,
        gpu: &Gpu,
        id: ExpertId,
        spare: &mut Spare,
        arena: &mut Arena,
    ) -> Result<(), MoveError> {
        let expert = &mut self.experts[id.0];
        let places = spare.take(gpu, expert.shape())?;
        match expert.evict(gpu, places.clone()) {
            Ok(left) => {
                arena.free(left);
                Ok(())
            }
            Err(err) => {
                spare.give(gpu, places);
                Err(err.into())
            }
        }
    }

    /// Moves expert `id`, in memory that streams to `gpu`, onto it, into the shortest hole of
    /// `arena` that holds it, by copies queued after the work so far, which are done when this
    /// returns; `spare` keeps the memory it leaves.
    ///
    /// # Errors
    ///
    /// [`MoveError::NoRoom`] when no hole holds the expert's matrices, which leaves it in memory
    /// and the holes as they were; [`MoveError::Gpu`] when the GPU cannot copy it, which leaves it
    /// in memory.
    ///
    /// # Panics
    ///
    /// When the expert does not stream to `gpu`.
    pub fn admit(
        &mut self,
        gpu: &'a Gpu,
        id: ExpertId,
        spare: &mut Spare,
        arena: &mut Arena,
    ) -> Result<(), MoveError> {
        let left = self.experts[id.0].admit(gpu, arena)?;
        spare.give(gpu, left);
        Ok(())
    }

    /// Expert `id`'s matrices' bytes, when it is on `gpu` or streams there.
    #[must_use]
    pub fn sizes(&self, gpu: &Gpu, id: ExpertId) -> Option<[Bytes; 3]> {
        let expert = &self.experts[id.0];
        if let Some(on) = expert.matrices_on(gpu) {
            return Some(on.map(|matrix| Bytes(matrix.bytes().len())));
        }
        let matrices = expert.in_memory()?;
        Some(matrices.map(|matrix| Bytes(matrix.bytes().len())))
    }

    /// The matrices of the experts on `gpu`, to move within its memory.
    pub fn matrices_on_mut<'m>(
        &'m mut self,
        gpu: &'m Gpu,
    ) -> impl Iterator<Item = [&'m mut GpuMatrix; 3]> + 'm {
        (self.experts.iter_mut()).filter_map(move |expert| expert.matrices_on_mut(gpu))
    }

    /// The layer's experts that stream to `gpu`.
    pub fn streamed(&self, gpu: &Gpu) -> impl Iterator<Item = ExpertId> {
        let streams = |expert: &Expert| !expert.is_on(gpu) && expert.streams();
        (0..self.experts.len())
            .map(ExpertId)
            .filter(move |&id| self.expert(id).is_some_and(streams))
    }

    /// Copies on `gpu` of the experts `ids`, which stream there, queued on its copies into
    /// `memory`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or queue them.
    pub fn prefetch<'g>(
        &self,
        gpu: &'g Gpu,
        ids: impl IntoIterator<Item = ExpertId>,
        memory: &mut CopyMemory,
    ) -> Result<Prefetched<'g>, GpuError> {
        let mut prefetched = prefetch_layers(gpu, &[(self, ids.into_iter().collect())], memory)?;
        Ok(prefetched.swap_remove(0))
    }

    /// # Panics
    ///
    /// When there is not an expert per router score, or the experts differ in model width.
    #[must_use]
    pub fn new(router: Router<'a>, experts: Vec<Expert<'a>>, shared: Option<Expert<'a>>) -> Self {
        assert_eq!(experts.len(), router.bias.len(), "an expert per score");
        let dim = router.project.cols();
        assert!(
            experts.iter().chain(&shared).all(|e| e.gate.cols() == dim),
            "model width"
        );
        Self {
            router,
            caches: RwLock::default(),
            picked: experts.iter().map(|_| AtomicU32::new(0)).collect(),
            taken: experts.iter().map(|_| AtomicU64::new(0)).collect(),
            homes: (0..experts.len()).map(AtomicUsize::new).collect(),
            experts,
            shared,
            bonus: None,
        }
    }

    /// Steers the picks of each step's tokens to the experts on its GPU by `bonus`.
    pub fn steer(&mut self, bonus: Option<ExpertBonus>) {
        self.bonus = bonus;
    }

    /// How often each expert was picked since the last call.
    #[must_use]
    pub fn take_picks(&self) -> Vec<Picks> {
        let taken = |(picked, taken): (&AtomicU32, &AtomicU64)| {
            let picks = picked.swap(0, Ordering::Relaxed);
            taken.fetch_add(u64::from(picks), Ordering::Relaxed);
            Picks(picks)
        };
        self.picked.iter().zip(&self.taken).map(taken).collect()
    }

    /// Each expert's share of the layer's picks since the layer was loaded, none in a layer
    /// without picks.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "a layer's picks stay far below 2^53"
    )]
    pub fn picked(&self) -> Vec<f64> {
        let picks = |(picked, taken): (&AtomicU32, &AtomicU64)| {
            taken.load(Ordering::Relaxed) + u64::from(picked.load(Ordering::Relaxed))
        };
        let picks: Vec<u64> = self.picked.iter().zip(&self.taken).map(picks).collect();
        let total: u64 = picks.iter().sum();
        let share = |picks: &u64| match total {
            0 => 0.0,
            total => *picks as f64 / total as f64,
        };
        picks.iter().map(share).collect()
    }

    /// The cache GPU that keeps a copy of expert `id`, when one does.
    #[must_use]
    pub fn cached_on(&self, id: ExpertId) -> Option<&'a Gpu> {
        cache_of(&self.cache_gpus(), id).map(|cache| cache.kernels.gpu)
    }

    fn cache_gpus(&self) -> RwLockReadGuard<'_, Vec<Cache<'a>>> {
        self.caches.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Every token's picks of `routes`, as [`picks`] lists them, each expert's counted: a step's as
    /// [`DECODED`] picks each.
    fn counted(&self, routes: &[Vec<Choice>]) -> Vec<Pick> {
        let picks = picks(routes, self.experts.len());
        let each = if routes.len() <= STEP_TOKENS {
            DECODED.0
        } else {
            1
        };
        for group in picks.chunk_by(|a, b| a.0 == b.0) {
            let picked = u32::try_from(group.len()).expect("a pass's tokens fit in u32");
            self.picked[group[0].0.0].fetch_add(each * picked, Ordering::Relaxed);
        }
        picks
    }

    /// Queues the routes of the `tokens` tokens of `logits` on the GPU of `kernels`; a step under a
    /// bonus is picked on the host, which knows the experts on the GPU.
    fn routing<'g>(
        &self,
        kernels: &RowKernels<'g>,
        logits: &CudaSlice<f32>,
        tokens: usize,
    ) -> Result<Routing<'g>, GpuError> {
        Ok(match self.bonus.filter(|_| tokens <= STEP_TOKENS) {
            Some(bonus) => Routing::Steered(kernels.gpu.queue_download(logits)?, bonus),
            None => Routing::Picked(self.router.routes_on_gpu(kernels, logits)?),
        })
    }

    /// Each token's choices of `routing`, once it is back; a steered step's bonus goes to the
    /// experts `gpu` runs, held there or copied ahead in `streamed`.
    fn choices(
        &self,
        routing: Routing,
        gpu: &Gpu,
        streamed: Option<&Streamed>,
    ) -> Result<Vec<Vec<Choice>>, GpuError> {
        match routing {
            Routing::Picked(routes) => routes.choices(),
            Routing::Steered(logits, bonus) => {
                let held = |id: ExpertId| {
                    let copy = streamed.and_then(|streamed| streamed.copy(id));
                    (copy.or_else(|| self.expert(id))).is_some_and(|expert| expert.is_on(gpu))
                };
                let logits = logits.values()?;
                let rows = logits.chunks_exact(self.experts.len());
                Ok(rows
                    .map(|row| self.router.steered(row, bonus, held))
                    .collect())
            }
        }
    }

    /// Takes the GPUs of `kernels` as cache GPUs, in their order, without copies yet.
    pub fn keep_caches(&mut self, kernels: &[Arc<RowKernels<'a>>]) {
        let cache = |kernels: &Arc<RowKernels<'a>>| Cache {
            kernels: Arc::clone(kernels),
            copies: Prefetched::none(self.experts.len()),
        };
        self.caches = RwLock::new(kernels.iter().map(cache).collect());
    }

    /// Keeps a copy of expert `id` on the cache GPU `gpu`, `weights` its gate, up and down there.
    ///
    /// # Panics
    ///
    /// When `gpu` is no cache GPU.
    pub fn cache(&self, gpu: &Gpu, id: ExpertId, weights: [Weights<'a>; 3]) {
        let [gate, up, down] = weights;
        let copy = Expert::new(gate, up, down, self.experts[id.0].limit);
        self.cache_mut(gpu, |copies| copies.put(id, copy));
    }

    /// Keeps `copy`, of expert `id`, on the cache GPU `gpu`.
    ///
    /// # Panics
    ///
    /// When `gpu` is no cache GPU.
    pub fn put_cached(&self, gpu: &Gpu, id: ExpertId, copy: Expert<'a>) {
        self.cache_mut(gpu, |copies| copies.put(id, copy));
    }

    /// Lets go of the copy of expert `id` on the cache GPU `gpu`.
    ///
    /// # Panics
    ///
    /// When `gpu` is no cache GPU.
    pub fn take_cached(&self, gpu: &Gpu, id: ExpertId) -> Option<Expert<'a>> {
        self.cache_mut(gpu, |copies| copies.take(id))
    }

    /// The experts the cache GPU `gpu` keeps copies of.
    #[must_use]
    pub fn cached(&self, gpu: &Gpu) -> Vec<ExpertId> {
        let ids = (0..self.experts.len()).map(ExpertId);
        ids.filter(|&id| self.caches(gpu, id)).collect()
    }

    /// Whether the cache GPU `gpu` keeps a copy of expert `id`.
    #[must_use]
    pub fn caches(&self, gpu: &Gpu, id: ExpertId) -> bool {
        let here = |cache: &Cache| ptr::eq(cache.kernels.gpu, gpu) && cache.copies.holds(id);
        self.cache_gpus().iter().any(here)
    }

    /// What `change` gives for the copies on the cache GPU `gpu`.
    fn cache_mut<R>(&self, gpu: &Gpu, change: impl FnOnce(&mut Prefetched<'a>) -> R) -> R {
        let mut caches = self.caches.write().unwrap_or_else(PoisonError::into_inner);
        let cache = (caches.iter_mut()).find(|cache| ptr::eq(cache.kernels.gpu, gpu));
        change(&mut cache.expect("a cache GPU").copies)
    }

    /// The matrices every token is multiplied with, the router's and any shared expert's; and
    /// each routed expert's three.
    pub fn weights_mut(
        &mut self,
    ) -> (
        impl Iterator<Item = &mut Weights<'a>>,
        impl Iterator<Item = [&mut Weights<'a>; 3]>,
    ) {
        let shared = self.shared.iter_mut().flat_map(Expert::weights_mut);
        let always = std::iter::once(&mut self.router.project).chain(shared);
        (always, self.experts.iter_mut().map(Expert::weights_mut))
    }

    /// Writes into `out` the experts' weighted outputs for each token of `x`, plus any shared one.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens or `out` differs from it in length.
    pub fn apply(&self, x: &[f32], out: &mut [f32]) {
        let dim = self.router.project.cols();
        assert!(
            x.len().is_multiple_of(dim) && out.len() == x.len(),
            "whole tokens"
        );
        let picks = self.counted(&self.router.route(x));
        out.fill(0.0);
        self.add_routed(
            picks.chunk_by(|a, b| a.0 == b.0),
            x,
            |token| token,
            out,
            || (),
        );
        let Some(expert) = &self.shared else {
            return;
        };
        let mut shared = vec![0.0; x.len()];
        probes::expert_start(self.experts.len(), x.len() / dim);
        expert.apply(x, &vec![1.0; x.len() / dim], &mut shared);
        probes::expert_done(self.experts.len());
        for (out, shared) in out.iter_mut().zip(&shared) {
            *out += shared;
        }
    }

    /// [`Moe::apply`] for the tokens of `x` on the GPU of `kernels`; gives their outputs there and
    /// the experts they picked, each with how many of them did. The routed experts held there run
    /// there, queued before the host runs the others.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    pub fn apply_on_gpu<'t>(
        &self,
        kernels: &RowKernels,
        x: impl Into<GpuTokens<'t>>,
        streamed: Option<Streamed>,
    ) -> Result<(Buffer<f32>, Vec<Picked>), GpuError> {
        let x = x.into();
        let early = self.start_on_gpu(kernels, x)?;
        self.finish_on_gpu(kernels, x, early, streamed)
    }

    /// The work of [`Moe::apply_on_gpu`] that waits for no routes, queued on the GPU of `kernels`:
    /// the router's and the routes' way back; a few tokens' rows on their way to the host too, and
    /// their shared expert.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    pub fn start_on_gpu<'g>(
        &self,
        kernels: &RowKernels<'g>,
        x: GpuTokens,
    ) -> Result<Early<'g>, GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.project.cols();
        let tokens = x.len() / dim;
        assert_eq!(x.len(), tokens * dim, "whole tokens");
        let logits = || self.router.project.apply_on_gpu(gpu, x);
        if tokens > EARLY_TOKENS {
            let logits = logits()?;
            return Ok(Early {
                routing: self.routing(kernels, &logits, tokens)?,
                row: None,
                shared: None,
            });
        }
        // A few tokens' rows go to the host whole, and their shared expert runs while the routes
        // are picked and come back.
        let floats = x.floats().expect("the tokens in f32");
        let row = gpu.fork(|| gpu.queue_download(floats))?;
        let logits = logits()?;
        let routing = gpu.fork(|| self.routing(kernels, &logits, tokens))?;
        let shared = (self.shared.as_ref())
            .map(|shared| shared.alone_on_gpu(kernels, x))
            .transpose()?;
        Ok(Early {
            routing: routing.join()?,
            row: Some(row.join()?),
            shared,
        })
    }

    /// The rest of [`Moe::apply_on_gpu`] for the tokens of `x`, after the work `early`: once the
    /// routes are back, the routed experts' work, on the GPU and on the host.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `streamed` has no copy of an expert that only a kept copy holds.
    pub fn finish_on_gpu(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        early: Early,
        streamed: Option<Streamed>,
    ) -> Result<(Buffer<f32>, Vec<Picked>), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.project.cols();
        let tokens = x.len() / dim;
        let Early {
            routing,
            row,
            mut shared,
        } = early;
        let floats = x.floats().expect("the tokens in f32");
        let picks = self.counted(&self.choices(routing, gpu, streamed.as_ref())?);
        let picked = (picks.chunk_by(|a, b| a.0 == b.0)).map(|group| Picked {
            expert: group[0].0,
            tokens: Picks(u32::try_from(group.len()).unwrap_or(u32::MAX)),
        });
        let picked = picked.collect();
        let mut streamed = streamed;
        let routed = match streamed.as_mut().and_then(|s| s.routed.take()) {
            Some(routed) if tokens > 1 => {
                // The picked experts without a copy are copied while the GPU runs the others.
                let late = (picks.chunk_by(|a, b| a.0 == b.0)).map(|group| group[0].0);
                let late = late.filter(|&id| {
                    let copy = streamed.as_ref().and_then(|s| s.copy(id));
                    let streams = |expert: &Expert| !expert.is_on(gpu) && expert.streams();
                    copy.is_none() && self.expert(id).is_some_and(streams)
                });
                Some(self.prefetch(gpu, late, routed)?)
            }
            _ => None,
        };
        let (routed, streamed) = (routed.as_ref(), streamed.as_ref());
        let copy = |id: ExpertId| {
            (routed.and_then(|r| r.experts[id.0].as_ref()))
                .or_else(|| streamed.and_then(|s| s.copy(id)))
        };
        let on = |id: ExpertId| {
            let expert = copy(id).or_else(|| self.expert(id));
            expert.expect("a copy of an expert memory does not hold")
        };
        // A chunk's experts in memory pass through the GPU while the queues are tracked; a single
        // token's are quicker on the host, and an untracked pass copies only over kept copies.
        let streams = |expert: &Expert| tokens > 1 && gpu.tracks() && expert.streams();
        let (here, elsewhere): (Vec<&[Pick]>, Vec<&[Pick]>) =
            picks.chunk_by(|a, b| a.0 == b.0).partition(|group| {
                let expert = on(group[0].0);
                expert.is_on(gpu) || (streams(expert) && group.len() >= HOST_TOKENS)
            });
        // The host's experts read their tokens' rows: a few tokens' as queued above, a chunk's
        // fetched while the GPU waits on the routes anyway.
        let on_host = match row {
            _ if elsewhere.is_empty() => None,
            Some(row) => Some(OnHost {
                rows: HostRows::Landed(row),
                listed: None,
            }),
            None => Some(OnHost::fetched(kernels, floats, dim, &elsewhere)?),
        };
        // A chunk's experts on the GPU run together, a launch for each step and type of matrix.
        let grouped = |group: &&[Pick]| {
            let matrices = on(group[0].0).matrices_on(gpu);
            tokens > 1 && matrices.is_some_and(|m| m.iter().all(|m| gpu.groups(m)))
        };
        // The GPU's experts are queued while the crew starts on the host's.
        let on_gpu = || {
            let (resident, here): (Vec<&[Pick]>, Vec<&[Pick]>) =
                here.into_iter().partition(grouped);
            let mut out = match (shared.take(), &self.shared) {
                (Some(out), _) => out,
                (None, Some(shared)) => shared.alone_on_gpu(kernels, x)?,
                (None, None) => gpu.zeros(x.len())?,
            };
            // The experts copied after routing run last, so the others hide their copies.
            let (arriving, held): (Vec<&[Pick]>, Vec<&[Pick]>) = (resident.into_iter())
                .partition(|group| routed.is_some_and(|r| r.experts[group[0].0.0].is_some()));
            let capacity = picks.len();
            if !held.is_empty() {
                self.grouped_on_gpu(kernels, x, &held, capacity, on, &mut out)?;
            }
            if !arriving.is_empty() {
                // Waited for between the calls, as the pool takes back a call's buffers only when
                // their work waits on no other stream between their taking and their freeing.
                gpu.wait_for_copies()?;
                self.grouped_on_gpu(kernels, x, &arriving, capacity, on, &mut out)?;
            }
            // A single token's experts on the GPU run together, a launch for each step, where
            // their matrices allow.
            if tokens == 1 && together_on(gpu, &here, on) {
                self.single_grouped_on_gpu(kernels, x, &here, on, &mut out)?;
            } else {
                self.each_on_gpu(kernels, floats, &here, on, &mut out)?;
            }
            Ok::<_, GpuError>(out)
        };
        let Some(on_host) = on_host else {
            return Ok((on_gpu()?, picked));
        };
        let mut sums = vec![0.0; on_host.rows.read()?.len()];
        let mut out = self.add_routed(
            elsewhere.into_iter(),
            on_host.rows.read()?,
            |t| on_host.row(t),
            &mut sums,
            on_gpu,
        )?;
        let sums = gpu.upload_filled(sums.len(), |to| to.copy_from_slice(&sums))?;
        match &on_host.listed {
            Some((_, listed)) => kernels.scatter_add_rows(&sums, &listed.slice(..), &mut out),
            None => kernels.add(&mut out, &sums),
        }?;
        Ok((out, picked))
    }

    /// Whether products of `tokens` tokens' rows read them in int8 on `gpu`.
    #[must_use]
    pub fn reads_int8(&self, gpu: &Gpu, tokens: usize) -> bool {
        let experts = self.shared.iter().chain(&self.experts);
        let mut reads = experts.flat_map(|expert| [&expert.gate, &expert.up]);
        reads.any(|weights| weights.takes_int8(gpu, tokens))
    }

    /// Adds into `out` the weighted outputs on the GPU of the experts of `groups`, each an
    /// expert's picks, with launches of its own; those elsewhere are copied there first.
    fn each_on_gpu<'e>(
        &self,
        kernels: &RowKernels,
        x: &CudaSlice<f32>,
        groups: &[&[Pick]],
        on: impl Fn(ExpertId) -> &'e Expert<'e>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.project.cols();
        let token = |(_, token, _): &Pick| u32::try_from(*token).expect("tokens fit in u32");
        let rows: Vec<u32> = groups.iter().flat_map(|g| g.iter().map(token)).collect();
        let weights: Vec<f32> = groups.iter().flat_map(|g| g.iter().map(|p| p.2)).collect();
        let (rows, weights) = (gpu.upload(&rows)?, gpu.upload(&weights)?);
        let mut copies = groups.iter().map(|group| {
            let expert = on(group[0].0);
            // SAFETY: the experts' memory is the model's, which outlives the copies.
            (!expert.is_on(gpu))
                .then(|| unsafe { expert.copied(gpu) })
                .transpose()
        });
        // The next expert's copy is queued before this one's work, so the GPU copies meanwhile.
        let mut next = copies.next().transpose()?;
        let mut at = 0;
        for group in groups {
            let copy = next.take().flatten();
            next = copies.next().transpose()?;
            let span = at..at + group.len();
            at = span.end;
            let rows = rows.slice(span.clone());
            let inputs = kernels.gather_rows(x, &rows, dim)?;
            let expert = copy.as_ref().unwrap_or_else(|| on(group[0].0));
            let outputs = expert.apply_on_gpu(kernels, &inputs, &weights.slice(span))?;
            kernels.scatter_add_rows(&outputs, &rows, out)?;
        }
        Ok(())
    }

    /// Adds into `out` the weighted outputs of a single token's experts of `groups`, each an
    /// expert's pick, which [`together_on`] runs together: a launch for each step, the outputs
    /// added in the groups' order.
    fn single_grouped_on_gpu<'e>(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        groups: &[&[Pick]],
        on: impl Fn(ExpertId) -> &'e Expert<'e>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.project.cols();
        assert!(groups.iter().all(|g| g.len() == 1), "a pick an expert");
        let matrices: Vec<[&GpuMatrix; 3]> = (groups.iter())
            .map(|g| on(g[0].0).matrices_on(gpu).expect("an expert on the GPU"))
            .collect();
        // The gates, then the ups, which read the token's one int8 row.
        let both: Vec<&GpuMatrix> = (matrices.iter().map(|m| m[0]))
            .chain(matrices.iter().map(|m| m[1]))
            .collect();
        let downs: Vec<&GpuMatrix> = matrices.iter().map(|m| m[2]).collect();
        let limit = on(groups[0][0].0).limit;
        let (count, hidden) = (groups.len(), both[0].rows());
        let weights = groups.iter().map(|g| g[0].2);
        let in_order = (0..count).map(|i| u32::try_from(i).expect("picks fit in u32"));
        let sent = Weighed::sent(gpu, weights, in_order)?;
        let rounded = x.int8_rows(gpu, dim)?;
        // SAFETY: the products write every float before the activation reads it.
        let mut hiddens = unsafe { gpu.unwritten::<f32>(2 * count * hidden) }?;
        gpu.single_int8_products(&both, &rounded, 0, &mut hiddens.slice_mut(..))?;
        drop(rounded);
        // Each down reads its expert's int8 row of activations.
        // SAFETY: the activation writes every byte before the products read it.
        let mut activated = unsafe { gpu.unwritten::<u8>(count * int8_row_bytes(hidden)) }?;
        {
            let (mut gates, ups) = hiddens.split_at_mut(count * hidden);
            let (ups, rows) = (ups.as_view(), &mut activated.slice_mut(..));
            kernels.activate(&mut gates, &ups, &sent.weights(), limit, Some(rows))?;
        }
        drop(hiddens);
        // SAFETY: the products write every float before the sum reads it.
        let mut products = unsafe { gpu.unwritten::<f32>(count * dim) }?;
        let out_rows = &mut products.slice_mut(..);
        gpu.single_int8_products(&downs, &activated, int8_row_bytes(hidden), out_rows)?;
        drop(activated);
        kernels.add_picks(&products, &sent.picks(), out, count)
    }

    /// Adds into `out` the weighted outputs of the experts on the GPU of `groups`, each an
    /// expert's picks, with a launch for each step and type of matrix, in buffers for `capacity`
    /// picks.
    fn grouped_on_gpu<'e>(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        groups: &[&[Pick]],
        capacity: usize,
        on: impl Fn(ExpertId) -> &'e Expert<'e>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.project.cols();
        let tokens = x.len() / dim;
        let matrices: Vec<[&GpuMatrix; 3]> = (groups.iter())
            .map(|g| on(g[0].0).matrices_on(gpu).expect("an expert on the GPU"))
            .collect();
        let limit = on(groups[0][0].0).limit;
        let mut spans = Vec::with_capacity(groups.len());
        let (mut rows, mut weights) = (Vec::new(), Vec::new());
        let mut per_token = vec![Vec::new(); tokens];
        for group in groups {
            spans.push((rows.len(), group.len()));
            for &(_, token, weight) in *group {
                per_token[token].push(u32::try_from(rows.len()).expect("picks fit in u32"));
                rows.push(u32::try_from(token).expect("tokens fit in u32"));
                weights.push(weight);
            }
        }
        let most = per_token.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let picks = per_token.iter().flat_map(|p| {
            p.iter()
                .copied()
                .chain(std::iter::repeat(u32::MAX))
                .take(most)
        });
        let count = rows.len();
        let capacity = capacity.max(count);
        let sent = Weighed::sent(gpu, weights, picks)?;
        let hidden = matrices[0][0].rows();
        // Most experts of a few tokens read one, whose gate and up the few-token kernels outrun.
        let few =
            |which: usize| which < 2 && matrices.iter().all(|m| gpu.takes_few(m[which], tokens));
        // A step multiplies in f16 where its type's f16 kernels are the quicker.
        let halves =
            |which: usize| !few(which) && matrices.iter().all(|m| gpu.halves(m[which].kind()));
        // The tokens' rows in the forms the gate and up take, which each pick reads through `rows`.
        let floats = x.floats().expect("tokens in f32");
        let half = (halves(0) || halves(1))
            .then(|| gpu.halved(&floats.slice(..), floats.len()))
            .transpose()?;
        let rounded = (!(halves(0) && halves(1)))
            .then(|| x.int8_rows(gpu, dim))
            .transpose()?;
        // The gates and their products, then the ups and theirs, in one launch for each type where
        // both read the tokens alike.
        let alike = halves(0) == halves(1) && few(0) == few(1);
        let at_once = if alike {
            2 * groups.len()
        } else {
            groups.len()
        };
        let both: Vec<&GpuMatrix> = (matrices.iter().map(|m| m[0]))
            .chain(matrices.iter().map(|m| m[1]))
            .collect();
        let both_spans: Vec<(usize, usize)> = (spans.iter().copied())
            .chain(spans.iter().map(|&(first, picks)| (count + first, picks)))
            .collect();
        let both_rows = rows.repeat(2);
        // Buffers of one size whatever the count, so the pool takes back the same blocks, each
        // let go once read.
        // SAFETY: the products write the first `2 * count` rows; only those are read.
        let mut hiddens = unsafe { gpu.unwritten::<f32>(2 * capacity * hidden) }?;
        let each = both.chunks(at_once).zip(both_spans.chunks(at_once));
        for (which, (matrices, spans)) in each.enumerate() {
            let (listed, out) = (Some(&both_rows[..]), &mut hiddens);
            match (&half, &rounded) {
                (Some(x), _) if halves(which) => {
                    gpu.grouped_half_products(matrices, spans, x, listed, out)?;
                }
                (_, Some(x)) if few(which) => {
                    gpu.few_grouped_products(matrices, spans, x, listed, out)?;
                }
                (_, rounded) => {
                    let x = rounded
                        .as_ref()
                        .expect("int8 rows for products outside f16");
                    gpu.grouped_products(matrices, spans, x, listed, out)?;
                }
            }
        }
        drop((half, rounded));
        let (mut gates, ups) = hiddens.split_at_mut(count * hidden);
        let (ups, row) = (ups.slice(..count * hidden), int8_row_bytes(hidden));
        let mut rows = (!halves(2))
            // SAFETY: the activation writes the first `count` rows; only those are read.
            .then(|| unsafe { gpu.unwritten::<u8>(capacity * row) })
            .transpose()?;
        let mut written = rows.as_mut().map(|rows| rows.slice_mut(..count * row));
        kernels.activate(&mut gates, &ups, &sent.weights(), limit, written.as_mut())?;
        let activated = match rows {
            Some(rows) => TokenRows::Int8(Int8Rows::Own(rows)),
            None => gpu.token_rows(&gates.as_view(), hidden, capacity, Form::Half)?,
        };
        drop(hiddens);
        // SAFETY: the products write the first `count` rows; only those are read.
        let mut products = unsafe { gpu.unwritten::<f32>(capacity * dim) }?;
        let downs: Vec<&GpuMatrix> = matrices.iter().map(|m| m[2]).collect();
        gpu.grouped(&downs, &spans, &activated, None, &mut products)?;
        drop(activated);
        kernels.add_picks(&products, &sent.picks(), out, most)
    }

    /// Adds into `out` the weighted outputs of the experts of `groups`, each an expert's picks,
    /// for their tokens of `x`, in the groups' order: a token's row of `x` and of `out` is the one
    /// `row` gives. The experts held in memory run together, the calling thread running `beside`
    /// as the crew starts on them; gives what `beside` gives.
    fn add_routed<'p, R>(
        &self,
        groups: impl Iterator<Item = &'p [Pick]>,
        x: &[f32],
        row: impl Fn(usize) -> usize + Sync,
        out: &mut [f32],
        beside: impl FnOnce() -> R,
    ) -> R {
        let dim = self.router.project.cols();
        let groups: Vec<&[Pick]> = groups.collect();
        let at = |token: usize| row(token) * dim..(row(token) + 1) * dim;
        // A single token's row is read where it lies, sparing a slow copy across cores.
        let rows = |group: &[Pick]| -> Cow<'_, [f32]> {
            match group {
                [(_, token, _)] => Cow::Borrowed(&x[at(*token)]),
                _ => Cow::Owned(
                    group
                        .iter()
                        .flat_map(|(_, token, _)| &x[at(*token)])
                        .copied()
                        .collect(),
                ),
            }
        };
        // An expert with a copy on a cache GPU runs there rather than on the host.
        let caches = &*self.cache_gpus();
        let on_cache = |group: &[Pick]| cache_of(caches, group[0].0).is_some();
        let on_host = |group: &[Pick]| {
            (!on_cache(group))
                .then(|| self.expert(group[0].0)?.in_memory())
                .flatten()
        };
        let held: Vec<_> = (groups.iter())
            .filter_map(|group| Some((*group, on_host(group)?)))
            .collect();
        // With every expert in memory the crew adds up their products too.
        let whole = held.len() == groups.len();
        let adds = if whole {
            adds_of(&held, &row, dim, out)
        } else {
            Vec::new()
        };
        // The crew starts on the host's experts; the cache GPUs get theirs after `beside`, which
        // queues the GPU with the most of them.
        let (by_row, (value, queued)) = self.run_in_memory(&rows, &held, adds, || {
            let value = beside();
            let queued = self.queue_cached(caches, &groups, x, &row);
            (value, queued.expect("the cache GPUs run their experts"))
        });
        if whole {
            return value;
        }
        let mut by_row = by_row.into_iter();
        for Queued {
            kernels,
            tokens,
            sums,
        } in queued
        {
            let sums = (kernels.gpu.download(&sums)).expect("the cache GPU gives the sums");
            for (token, sums) in tokens.iter().zip(sums.chunks_exact(dim)) {
                for (out, sum) in out[at(*token)].iter_mut().zip(sums) {
                    *out += sum;
                }
            }
        }
        for group in groups {
            let tokens = group.len();
            if on_cache(group) {
                continue;
            }
            if on_host(group).is_some() {
                let products = by_row
                    .next()
                    .expect("products of each expert held in memory");
                for (i, (_, token, _)) in group.iter().enumerate() {
                    let out = &mut out[at(*token)];
                    for (out, y) in out.iter_mut().zip(products[i..].iter().step_by(tokens)) {
                        *out += y;
                    }
                }
            } else {
                let weights: Vec<f32> = group.iter().map(|(_, _, weight)| *weight).collect();
                let mut outputs = vec![0.0; tokens * dim];
                probes::expert_start(group[0].0.0, tokens);
                let expert = self.expert(group[0].0).expect("an expert's weights");
                expert.apply(&rows(group), &weights, &mut outputs);
                probes::expert_done(group[0].0.0);
                for ((_, token, _), y) in group.iter().zip(outputs.chunks_exact(dim)) {
                    for (out, y) in out[at(*token)].iter_mut().zip(y) {
                        *out += y;
                    }
                }
            }
        }
        value
    }

    /// Queues on each GPU of `caches` the weighted outputs of the experts of `groups` it is the
    /// first with a copy of, together, for their tokens' rows of `x`, a token's row the one `row`
    /// gives.
    fn queue_cached<'c>(
        &self,
        caches: &'c [Cache<'a>],
        groups: &[&[Pick]],
        x: &[f32],
        row: &impl Fn(usize) -> usize,
    ) -> Result<Vec<Queued<'c, 'a>>, GpuError> {
        let dim = self.router.project.cols();
        let mut queued = Vec::new();
        for cache in caches {
            let here = |group: &&&[Pick]| {
                cache_of(caches, group[0].0).is_some_and(|first| ptr::eq(first, cache))
            };
            let here: Vec<&[Pick]> = groups.iter().filter(here).copied().collect();
            if here.is_empty() {
                continue;
            }
            let kernels = &*cache.kernels;
            let gpu = kernels.gpu;
            let picks = || here.iter().copied().flatten();
            let mut tokens: Vec<usize> = picks().map(|(_, token, _)| *token).collect();
            tokens.sort_unstable();
            tokens.dedup();
            // The picks with their tokens' rows of the inputs in place of the tokens.
            let local: Vec<Pick> = picks()
                .map(|&(id, token, weight)| {
                    let at = tokens.binary_search(&token).expect("a row for each token");
                    (id, at, weight)
                })
                .collect();
            let inputs: Vec<f32> = (tokens.iter())
                .flat_map(|&token| &x[row(token) * dim..(row(token) + 1) * dim])
                .copied()
                .collect();
            let inputs = gpu.upload(&inputs)?;
            let mut sums = gpu.zeros(tokens.len() * dim)?;
            let groups: Vec<&[Pick]> = local.chunk_by(|a, b| a.0 == b.0).collect();
            let copy = |id: ExpertId| cache.copies.get(id).expect("a cached expert");
            // A single token's experts there run together, a launch for each step, where their
            // matrices allow.
            if tokens.len() == 1 && local.len() == groups.len() && together_on(gpu, &groups, copy) {
                self.single_grouped_on_gpu(kernels, (&inputs).into(), &groups, copy, &mut sums)?;
            } else {
                // A chunk's experts there run together, a launch for each step and type, where
                // their matrices allow; the others run each alone.
                let grouped = |group: &&[Pick]| {
                    let matrices = copy(group[0].0).matrices_on(gpu);
                    tokens.len() > 1 && matrices.is_some_and(|m| m.iter().all(|m| gpu.groups(m)))
                };
                let (together, alone): (Vec<&[Pick]>, Vec<&[Pick]>) =
                    groups.into_iter().partition(grouped);
                if !together.is_empty() {
                    self.grouped_on_gpu(
                        kernels,
                        (&inputs).into(),
                        &together,
                        local.len(),
                        copy,
                        &mut sums,
                    )?;
                }
                if !alone.is_empty() {
                    self.each_on_gpu(kernels, &inputs, &alone, copy, &mut sums)?;
                }
            }
            queued.push(Queued {
                kernels,
                tokens,
                sums,
            });
        }
        Ok(queued)
    }

    /// The weighted outputs of experts held in memory for their tokens' `rows`, each expert's a
    /// row's products together, none when `adds` add them up: all their steps run as one job over
    /// the crew, beside which the calling thread runs `beside`. Gives what `beside` gives too.
    fn run_in_memory<'x, R>(
        &self,
        rows: &(impl Fn(&[Pick]) -> Cow<'x, [f32]> + Sync),
        held: &[(&[Pick], [Matrix; 3])],
        adds: Vec<Add>,
        beside: impl FnOnce() -> R,
    ) -> (Vec<Vec<f32>>, R) {
        if held.is_empty() {
            return (Vec::new(), beside());
        }
        let added = !adds.is_empty();
        let (mut steps, split) = steps_of(held);
        let downs = AtomicUsize::new(
            steps
                .iter()
                .filter(|s| matches!(s, Step::Down { .. }))
                .count(),
        );
        let all_down = OnceLock::new();
        steps.extend(adds.into_iter().map(Step::Add));
        // Per expert, its tasks of gate and up rows still to run.
        let left: Vec<AtomicUsize> = (held.iter())
            .map(|(group, [gate, ..])| {
                AtomicUsize::new(gate.rows().div_ceil(split.rows(gate, group.len())))
            })
            .collect();
        let (inputs, hidden) = (
            unset::<Cow<[f32]>>(held.len()),
            unset::<Vec<f32>>(held.len()),
        );
        let prepared = unset::<(Tokens, Option<Tokens>)>(held.len());
        let down_tokens = unset::<Tokens>(held.len());
        let mut kept = PRODUCTS.take();
        let outs = products_in(&mut kept, held);
        let job = Steps::default();
        let task = |step: Step| {
            job.run(|| match step {
                Step::Prepare(e) => {
                    let (group, [gate, up, _]) = &held[e];
                    let x = inputs[e].get_or_init(|| rows(group));
                    let up = (up.kind() != gate.kind()).then(|| up.prepare(x));
                    let _ = prepared[e].set((gate.prepare(x), up));
                }
                Step::GateUp { expert: e, first } => {
                    let (group, [gate, up, down]) = &held[e];
                    let (gate_tokens, up_tokens) = job.wait(&prepared[e]);
                    let tokens = (gate_tokens, up_tokens.as_ref().unwrap_or(gate_tokens));
                    let count = split.rows(gate, group.len()).min(gate.rows() - first);
                    let limit = self.experts[group[0].0.0].limit;
                    activate_rows(
                        [*gate, *up],
                        first,
                        count,
                        tokens,
                        group,
                        limit,
                        &outs[e][0],
                    );
                    // The task of an expert's last gate and up rows makes its down's input.
                    if left[e].fetch_sub(1, Ordering::AcqRel) == 1 {
                        let h = hidden[e]
                            .get_or_init(|| by_token(&outs[e][0].read(), gate.rows(), group.len()));
                        let _ = down_tokens[e].set(down.prepare(h));
                    }
                }
                Step::Down { expert: e, first } => {
                    let (group, [.., down]) = &held[e];
                    let tokens = job.wait(&down_tokens[e]);
                    let count = split.rows(down, group.len()).min(down.rows() - first);
                    multiply_rows(*down, first, count, tokens, &outs[e][1]);
                    if downs.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let _ = all_down.set(());
                    }
                }
                Step::Add(add) => {
                    job.wait(&all_down);
                    add.run(held, &outs);
                }
            });
        };
        let (total_rows, cols, tokens, bytes) = traced(held);
        probes::matrix_start(total_rows, cols, tokens, bytes);
        let value = crew().for_each_beside(steps, task, beside);
        probes::matrix_done(total_rows);
        let downs = if added {
            Vec::new()
        } else {
            downs_in(&mut kept, held)
        };
        if kept.len() <= KEPT_PRODUCTS {
            PRODUCTS.set(kept);
        }
        (downs, value)
    }
}

/// Copies on `gpu` of each of `layers`' experts named beside it, which stream there, queued on its
/// copies into `memory` one after another.
///
/// # Errors
///
/// [`GpuError::Driver`] when the GPU cannot hold or queue them.
pub fn prefetch_layers<'g>(
    gpu: &'g Gpu,
    layers: &[(&Moe, Vec<ExpertId>)],
    memory: &mut CopyMemory,
) -> Result<Vec<Prefetched<'g>>, GpuError> {
    let mut residents: Vec<(usize, ExpertId, usize, &Resident)> = Vec::new();
    for (layer, (moe, ids)) in layers.iter().enumerate() {
        for &id in ids {
            let Some(matrices) = moe.expert(id).and_then(Expert::residents) else {
                continue;
            };
            residents.extend((matrices.into_iter().enumerate()).map(|(m, r)| (layer, id, m, r)));
        }
    }
    let mut parts: Vec<Vec<[Option<Weights<'g>>; 3]>> = (layers.iter())
        .map(|(moe, _)| moe.experts.iter().map(|_| [None, None, None]).collect())
        .collect();
    if !residents.is_empty() {
        let region = |r: &Resident| r.in_region().0.as_ptr();
        residents.sort_by_key(|(.., r)| (region(r), r.in_region().1));
        // Matrices back to back in one region of memory go over in one copy.
        let mut spans: Vec<&[u8]> = Vec::new();
        let mut run: Option<(&[u8], usize, usize)> = None;
        for (.., r) in &residents {
            let (bytes, at) = r.in_region();
            let end = at + r.matrix().bytes().len();
            run = match run {
                Some((held, start, last)) if ptr::eq(held, bytes) && last == at => {
                    Some((held, start, end))
                }
                Some((held, start, last)) => {
                    spans.push(&held[start..last]);
                    Some((bytes, at, end))
                }
                None => Some((bytes, at, end)),
            };
        }
        spans.extend(run.map(|(held, start, last)| &held[start..last]));
        let matrices: Vec<Matrix> = residents.iter().map(|(.., r)| r.matrix()).collect();
        // SAFETY: the experts' memory is the model's, which outlives the copies.
        let copies = unsafe { gpu.copy_within(&spans, &matrices, memory) }?;
        for ((layer, id, m, _), copy) in residents.iter().zip(copies) {
            parts[*layer][id.0][*m] = Some(Weights::Gpu(gpu, copy));
        }
    }
    let prefetched = (layers.iter().zip(parts)).map(|((moe, _), parts)| {
        let experts = (moe.experts.iter().zip(parts))
            .map(|(expert, [gate, up, down])| Some(Expert::new(gate?, up?, down?, expert.limit)))
            .collect();
        Prefetched { experts }
    });
    Ok(prefetched.collect())
}

/// Whether a single token's experts of `groups`, each an expert's pick, run together on `gpu`:
/// all there with one limit, each step's matrices ones that [`Gpu::single_int8_products`] takes.
fn together_on<'e>(gpu: &Gpu, groups: &[&[Pick]], on: impl Fn(ExpertId) -> &'e Expert<'e>) -> bool {
    let experts: Vec<&Expert> = groups.iter().map(|group| on(group[0].0)).collect();
    let Some(matrices) = (experts.iter())
        .map(|expert| expert.matrices_on(gpu))
        .collect::<Option<Vec<[&GpuMatrix; 3]>>>()
    else {
        return false;
    };
    let limit = |expert: &&Expert| expert.limit.to_bits() == experts[0].limit.to_bits();
    let step =
        |s: usize| gpu.multiplies_singles(&matrices.iter().map(|m| m[s]).collect::<Vec<_>>());
    experts.iter().all(limit) && (0..3).all(step)
}

/// `count` values yet to be set.
fn unset<T>(count: usize) -> Vec<OnceLock<T>> {
    (0..count).map(|_| OnceLock::new()).collect()
}

/// A step of the crew job of the experts held in memory.
enum Step<'o> {
    /// An expert's input, prepared for its gate and up.
    Prepare(usize),
    /// An expert's gate and up products from row `first` on, activated as its down's input.
    GateUp { expert: usize, first: usize },
    /// An expert's down products from row `first` on.
    Down { expert: usize, first: usize },
    /// The sums of some of a token's floats, once every down product is there.
    Add(Add<'o>),
}

/// The floats of a token that one step of a crew job adds up.
const ADDED: usize = 256;

/// The products to add into some of a token's floats.
struct Add<'o> {
    out: &'o mut [f32],
    /// Which of the token's floats `out` starts at.
    first: usize,
    /// The token's experts, each by its place in the job and the token's among its tokens.
    places: Arc<[(usize, usize)]>,
}

impl Add<'_> {
    /// Adds the down products `outs` of the experts `held`, in the experts' order.
    fn run(self, held: &[(&[Pick], [Matrix; 3])], outs: &[[Floats; 2]]) {
        for &(expert, token) in &*self.places {
            let tokens = held[expert].0.len();
            let products = &outs[expert][1].0[self.first * tokens..][..self.out.len() * tokens];
            for (out, y) in self
                .out
                .iter_mut()
                .zip(products[token..].iter().step_by(tokens))
            {
                *out += f32::from_bits(y.load(Ordering::Relaxed));
            }
        }
    }
}

/// The sums of the products of the experts `held` into `out`, `dim` floats a token, a token's
/// floats the ones `row` gives.
fn adds_of<'o>(
    held: &[(&[Pick], [Matrix; 3])],
    row: &impl Fn(usize) -> usize,
    dim: usize,
    out: &'o mut [f32],
) -> Vec<Add<'o>> {
    let mut places = vec![Vec::new(); out.len() / dim];
    for (expert, (group, _)) in held.iter().enumerate() {
        for (i, (_, token, _)) in group.iter().enumerate() {
            places[row(*token)].push((expert, i));
        }
    }
    let mut adds = Vec::with_capacity(out.len().div_ceil(ADDED));
    for (places, out) in places.into_iter().zip(out.chunks_mut(dim)) {
        let places: Arc<[_]> = places.into();
        for (i, out) in out.chunks_mut(ADDED).enumerate() {
            let (first, places) = (i * ADDED, places.clone());
            adds.push(Add { out, first, places });
        }
    }
    adds
}

/// The steps of the job of the experts `held` in memory, each expert's gate and up rows before
/// any down rows, and how the rows split into tasks.
fn steps_of<'o>(held: &[(&[Pick], [Matrix; 3])]) -> (Vec<Step<'o>>, Split) {
    let shapes = held
        .iter()
        .flat_map(|(group, m)| m.map(|m| (m, group.len())));
    let split = Split::new(shapes);
    let mut steps: Vec<Step> = (0..held.len()).map(Step::Prepare).collect();
    let firsts = |expert: usize, matrix: usize| {
        let (group, all) = &held[expert];
        (0..all[matrix].rows()).step_by(split.rows(&all[matrix], group.len()))
    };
    for expert in 0..held.len() {
        steps.extend(firsts(expert, 0).map(|first| Step::GateUp { expert, first }));
    }
    for expert in 0..held.len() {
        steps.extend(firsts(expert, 2).map(|first| Step::Down { expert, first }));
    }
    (steps, split)
}

/// The rows, columns of the first matrix, tokens and bytes of the matrices of experts `held`
/// in memory, as the tracing shows them.
fn traced(held: &[(&[Pick], [Matrix; 3])]) -> (usize, usize, usize, usize) {
    let all = || {
        held.iter()
            .flat_map(|(group, m)| m.map(|m| (m, group.len())))
    };
    let rows = all().map(|(m, _)| m.rows()).sum();
    let tokens = all().map(|(_, tokens)| tokens).sum();
    let bytes = all().map(|(m, _)| m.bytes().len()).sum();
    (rows, held[0].1[0].cols(), tokens, bytes)
}

/// Writes the products of `count` rows of `matrix` from row `first` on with `tokens` into `out`.
fn multiply_rows(matrix: Matrix, first: usize, count: usize, tokens: &Tokens, out: &Floats) {
    let per_row = out.len() / matrix.rows();
    probes::rows_start(first, count, count * matrix.bytes().len() / matrix.rows());
    SCRATCH.with_borrow_mut(|[products, _]| {
        products.clear();
        products.resize(count * per_row, 0.0);
        matrix.products(first, tokens, products);
        out.write(first * per_row, products);
    });
    probes::rows_done(first);
}

/// Writes into `out` the products of `count` rows of `gate` and `up` from row `first` on with
/// their `tokens`, activated and weighted by the picks of `group`, a token of it each.
fn activate_rows(
    [gate, up]: [Matrix; 2],
    first: usize,
    count: usize,
    tokens: (&Tokens, &Tokens),
    group: &[Pick],
    limit: f32,
    out: &Floats,
) {
    let per_row = group.len();
    let bytes = count * (gate.bytes().len() / gate.rows() + up.bytes().len() / up.rows());
    probes::rows_start(first, count, bytes);
    SCRATCH.with_borrow_mut(|[gates, ups]| {
        for products in [&mut *gates, &mut *ups] {
            products.clear();
            products.resize(count * per_row, 0.0);
        }
        gate.products(first, tokens.0, gates);
        up.products(first, tokens.1, ups);
        let weights = group.iter().map(|(_, _, weight)| *weight).cycle();
        for ((gate, up), weight) in gates.iter_mut().zip(&*ups).zip(weights) {
            *gate = activated(*gate, *up, weight, limit);
        }
        out.write(first * per_row, gates);
    });
    probes::rows_done(first);
}

thread_local! {
    /// Products of a task's rows, reused across tasks on this thread.
    static SCRATCH: RefCell<[Vec<f32>; 2]> = const { RefCell::new([Vec::new(), Vec::new()]) };
    /// Memory for the products of a crew job, kept from job to job by the thread that runs them.
    static PRODUCTS: Cell<Vec<AtomicU32>> = const { Cell::new(Vec::new()) };
}

/// Floats that tasks of a crew job write in parts, read once the tasks are done.
struct Floats<'k>(&'k [AtomicU32]);

impl Floats<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    /// Writes `values` from `at` on.
    fn write(&self, at: usize, values: &[f32]) {
        for (out, value) in self.0[at..at + values.len()].iter().zip(values) {
            out.store(value.to_bits(), Ordering::Relaxed);
        }
    }

    fn read(&self) -> Vec<f32> {
        (self.0.iter())
            .map(|value| f32::from_bits(value.load(Ordering::Relaxed)))
            .collect()
    }
}

/// How many activated gate and up products and how many down products an expert held in memory has
/// for its tokens.
fn products((group, [gate, _, down]): &(&[Pick], [Matrix; 3])) -> [usize; 2] {
    [gate, down].map(|m| m.rows() * group.len())
}

/// Places in `kept`, which grows to hold them, for the [`products`] of each of the experts `held`.
fn products_in<'k>(
    kept: &'k mut Vec<AtomicU32>,
    held: &[(&[Pick], [Matrix; 3])],
) -> Vec<[Floats<'k>; 2]> {
    let len = held.iter().flat_map(products).sum();
    if kept.len() < len {
        kept.resize_with(len, AtomicU32::default);
    }
    let mut rest = &kept[..];
    let mut take = |len| {
        let (floats, after) = rest.split_at(len);
        rest = after;
        Floats(floats)
    };
    (held.iter())
        .map(|held| products(held).map(&mut take))
        .collect()
}

/// Each of the experts `held`'s down products, from their [`products_in`] `kept` once no task
/// writes them: read as plain values, many at a time.
fn downs_in(kept: &mut [AtomicU32], held: &[(&[Pick], [Matrix; 3])]) -> Vec<Vec<f32>> {
    let mut rest = kept;
    let downs = held.iter().map(|held| {
        let [gate, down] = products(held);
        let (mine, after) = mem::take(&mut rest).split_at_mut(gate + down);
        rest = after;
        (mine[gate..].iter_mut())
            .map(|value| f32::from_bits(*value.get_mut()))
            .collect()
    });
    downs.collect()
}

/// `by_row`'s products, `tokens` a row for `rows` rows, a token's products together.
fn by_token(by_row: &[f32], rows: usize, tokens: usize) -> Vec<f32> {
    let mut out = vec![0.0; by_row.len()];
    for (r, products) in by_row.chunks_exact(tokens).enumerate() {
        for (t, &product) in products.iter().enumerate() {
            out[t * rows + r] = product;
        }
    }
    out
}

/// An expert, a token that picked it, and the weight of its output for the token.
type Pick = (ExpertId, usize, f32);

/// Every token's picks of `routes`, of experts with ids below `experts`, by expert and then by token.
fn picks(routes: &[Vec<Choice>], experts: usize) -> Vec<Pick> {
    // Each expert runs once on all its tokens; adding in expert order matches the reference.
    let mut starts = vec![0; experts + 1];
    for choice in routes.iter().flatten() {
        starts[choice.expert.0 + 1] += 1;
    }
    for e in 1..=experts {
        starts[e] += starts[e - 1];
    }
    let mut picks = vec![(ExpertId(0), 0, 0.0); starts[experts]];
    for (token, choices) in routes.iter().enumerate() {
        for c in choices {
            let at = &mut starts[c.expert.0];
            picks[*at] = (c.expert, token, c.weight);
            *at += 1;
        }
    }
    picks
}
