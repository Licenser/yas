//! The feed-forward layer: a router sends each token to a few experts, and a shared expert sees
//! every token.

pub mod activation;
mod added;
mod ahead;
mod besides;
mod card;
mod costs;
#[cfg(test)]
mod fixture;
pub(crate) mod guessed;
mod heat;
pub(crate) mod limits;
mod lists;
pub mod matrices;
pub mod pictured;
pub(crate) mod placement;
pub mod places;
pub mod profile;
mod routed;
mod squared;
pub(crate) mod table;
#[cfg(test)]
mod tests;
use crate::experts::activation::Activation;
use crate::experts::ahead::{Ahead, Handing, Next};
use crate::experts::card::Card;
use crate::experts::costs::{Beside, Copying, Costs, Loose, Prices, Rows, Sharing, Timed, Told};
use crate::experts::guessed::Guessed;
use crate::experts::limits::{EARLY_TOKENS, SPARE};
use crate::experts::lists::{List, PickedTokens, PicksByExpert, by_expert};
use crate::experts::matrices::Matrices;
use crate::experts::pictured::Pictured;
use crate::experts::placement::room_in_both;
use crate::experts::places::disk::Fetch;
use crate::experts::routed::{Routed, copy_layers};
use crate::experts::squared::Squared;
use crate::gpu::per_gpu::PerGpu;
use crate::gpu::{
    self, Buffer, Bytes, CopyMemory, Download, EachRounding, Form, Formed, Forms, Gpu, GpuError,
    GpuMatrix, Int8Rows, Lane, PickedInStq, Roundings, Running, Slice, TokenRows,
    Tokens as GpuTokens, View, Way, int8_row_bytes, stq_product_bytes,
};
use crate::matrix::{Matrix, Split, Tasks, Tokens, tasks};
use crate::ops::sigmoid;
use crate::pass::length::SLACK;
use crate::probes::{self, Lay, Placed, Ran};
use crate::products;
#[cfg(feature = "glados-program")]
use crate::program;
use crate::quant::int8::{BLOCK, Q8Blocks};
use crate::quant::{Rounding, WeightType};
use crate::rows::given::{GivenOrder, GivenRows, PickOrder, RowWeights};
use crate::rows::{Activated, Biased, Lifted, NearLogits, RoutedBy, RowKernels, Score};
use crate::stats::ExpertCount;
use crate::threads::crew;
use crate::tokens::TokenCount;
use crate::weights::Weights;
pub use costs::Lanes;
use half::f16;
pub(crate) use limits::{DECODED, STEP_TOKENS};
pub use places::{Contents, Planning};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::hint::spin_loop;
use std::ops::Range;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use std::{cmp, fmt, iter, mem, ptr, thread};

/// An expert's index within its layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(transparent)]
pub struct ExpertId(pub usize);

/// An expert: the row of its layer in a profile, and its id there.
pub(crate) type Owner = (usize, ExpertId);

/// A run of a layer's experts in a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Run {
    /// Its row among the pass's.
    row: usize,
    /// The row of the layer that has the experts: the same, unless the run is one more of that layer.
    owner: usize,
}

/// A place experts lie in: the GPUs in the order of `--gpu`, then the host's memory, then disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(transparent)]
pub struct PlaceId(pub usize);

/// How often an expert was picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picks(pub u32);

/// The passes whose picks are counted apart: steps of a token and its drafts, as decoding takes,
/// and longer ones, as reading prompts takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PickedIn {
    Steps = 0,
    Passes = 1,
}

impl PickedIn {
    /// Those of a pass of `tokens` tokens.
    #[must_use]
    pub(crate) fn of(tokens: usize) -> Self {
        if tokens <= STEP_TOKENS {
            Self::Steps
        } else {
            Self::Passes
        }
    }
}

/// An expert a pass picked, and how many of the pass's tokens did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picked {
    pub expert: ExpertId,
    pub tokens: Picks,
    pub first: FirstTokens,
}

/// Some of a pass's first 64 tokens, a bit each, the first token's the lowest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirstTokens(pub u64);

impl FirstTokens {
    /// Those of `tokens`, which are in order.
    pub(crate) fn of(tokens: impl Iterator<Item = usize>) -> Self {
        let first = tokens.take_while(|token| *token < 64);
        Self(first.fold(0, |all, token| all | 1 << token))
    }
}

/// How many of a token's highest picks a bonus leaves as routed.
const KEPT_PICKS: usize = 2;

/// The share, from 0 to 1, of the range of a token's scores that the experts on the GPU gain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f32", into = "f32")]
pub struct ExpertBonus(f32);

impl From<ExpertBonus> for f32 {
    fn from(ExpertBonus(share): ExpertBonus) -> Self {
        share
    }
}

impl fmt::Display for ExpertBonus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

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

/// The bonus that all layers of a model steer their steps by, if any, which changes between passes alone.
#[derive(Debug)]
pub(crate) struct Steering(AtomicU32);

impl Steering {
    /// Steers by `bonus` from the start.
    fn by(bonus: Option<ExpertBonus>) -> Self {
        let steering = Self(AtomicU32::default());
        steering.set(bonus);
        steering
    }

    /// Steers by `bonus` from the next pass on.
    fn set(&self, bonus: Option<ExpertBonus>) {
        let share = bonus.map_or(f32::NAN, |bonus| bonus.0);
        self.0.store(share.to_bits(), Ordering::Relaxed);
    }

    /// The bonus in use.
    fn bonus(&self) -> Option<ExpertBonus> {
        let share = f32::from_bits(self.0.load(Ordering::Relaxed));
        (!share.is_nan()).then_some(ExpertBonus(share))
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
    bias: Bias,
    /// The bias for the tokens of a picture, where they have one of their own.
    of_pictures: Option<Bias>,
    /// The norms of the rows of `project` on the GPU that holds it, once it routes many tokens.
    norms_on_gpu: OnceLock<Buffer<f32>>,
    picking: Picking,
}

/// Steers which experts are picked, leaving their weights alone.
#[derive(Debug)]
struct Bias {
    values: Vec<f32>,
    /// `values` on each GPU that routes.
    on_gpu: PerGpu<Buffer<f32>>,
}

impl Bias {
    fn new(values: Vec<f32>) -> Self {
        Self {
            values,
            on_gpu: PerGpu::default(),
        }
    }

    fn on(&self, gpu: &Gpu) -> Result<&Buffer<f32>, GpuError> {
        (self.on_gpu).get(gpu.ordinal(), || gpu.upload(&self.values))
    }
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

/// A feed-forward network.
#[derive(Debug)]
pub struct Expert<'a> {
    matrices: Matrices<Weights<'a>>,
    activation: Activation,
}

/// The routed experts of a layer and its shared expert, unless the model runs that itself.
#[derive(Debug)]
pub struct Moe<'a> {
    router: Arc<Router<'a>>,
    routed: Arc<Routed<'a>>,
    shared: Option<Arc<Expert<'a>>>,
    /// Its run in a pass, once it joined its [`places::Places`].
    run: Run,
    /// What steers a step's picks to the experts on the GPUs, the same for all layers that joined.
    steering: Arc<Steering>,
}

/// Where the copies of a layer's experts lie as a pass runs them.
#[derive(Debug, Default)]
pub(crate) struct Spread<'p, 'a> {
    /// The cards in their order, and which of them the pass runs on.
    cards: &'p [Card<'a>],
    here: usize,
    /// The layer's row.
    row: usize,
    /// Copies queued ahead of the layer on the pass's card.
    ahead: Option<&'p Copies<'a>>,
    /// Two memories for copies of the picked experts that no card holds.
    routed: Option<&'p mut [CopyMemory; 2]>,
    /// The other cards that a prompt's pass may copy some of them to, by their places among the cards, and their
    /// memory for those.
    beside: Vec<(usize, &'p mut CopyMemory)>,
    /// What decides which of them the host runs, where the pass may copy them.
    costs: Option<Costs<'p>>,
    /// What brings those on disk into memory, where some lie there.
    disk: Option<Fetch<'p, 'a>>,
    /// Takes the experts copied for the layer alone and the place of their card, where a page watches.
    watched: Option<&'p mut Vec<(usize, Vec<ExpertId>)>>,
    /// The graph of the layer's work up to its routes, beside whose end the experts on the pass's card may run.
    running: Option<Running<'a>>,
    /// The likely experts of the layer that were copied to cards before its picks were known.
    guessed: Option<&'p mut Guessed<'a>>,
    /// The same once it is known which of them the cards run.
    came: Option<&'p Guessed<'a>>,
    /// What the host takes for a step's experts, by the bytes it goes over.
    steps: Option<&'p Prices>,
}

impl<'p, 'a> Spread<'p, 'a> {
    /// Shows a page that watches the experts copied for the layer alone, `over` to the pass's card and those
    /// `beside` to others.
    fn show(&mut self, over: &[ExpertId], beside: &[(usize, Vec<ExpertId>)]) {
        if let Some(watched) = &mut self.watched {
            watched.push((self.here, over.to_vec()));
            watched.extend_from_slice(beside);
        }
    }

    /// Has memory hold the picked experts of `groups` that no card runs.
    fn bring(&mut self, groups: &[&[Pick]]) -> Result<(), GpuError> {
        let ids = groups.iter().map(|group| group[0].0);
        (self.disk.take()).map_or(Ok(()), |mut disk| disk.bring(self.row, ids))
    }

    /// The copies `card` runs of the layer of row `row`, for work of its own.
    fn on(card: &'p Card<'a>, row: usize) -> Self {
        Self {
            cards: std::slice::from_ref(card),
            row,
            ..Self::default()
        }
    }

    /// The copy of expert `id` on the pass's card.
    fn here(&self, id: ExpertId) -> Option<&'p Expert<'a>> {
        let ahead = self.ahead.and_then(|ahead| ahead.get(id));
        ahead.or_else(|| self.cards.get(self.here)?.copies(self.row).get(id))
    }

    /// The other cards, in their order.
    fn others(&self) -> impl Iterator<Item = &'p Card<'a>> + use<'p, 'a> {
        self.others_placed().map(|(_, card)| card)
    }

    /// The other cards and their places among all, in their order.
    fn others_placed(&self) -> impl Iterator<Item = (usize, &'p Card<'a>)> + use<'p, 'a> {
        let here = self.here;
        let cards = self.cards.iter().enumerate();
        cards.filter(move |(c, _)| *c != here)
    }

    /// The place among the cards of the one that runs expert `id`: the pass's, or else the first other.
    fn runs_on(&self, id: ExpertId) -> Option<usize> {
        let runs = |&c: &usize| c != self.here && self.cards[c].copies(self.row).get(id).is_some();
        (self.here(id).map(|_| self.here)).or_else(|| (0..self.cards.len()).find(runs))
    }

    /// The first other card that runs expert `id`.
    fn other(&self, id: ExpertId) -> Option<&'p Card<'a>> {
        let holds = |card: &Card| card.copies(self.row).get(id).is_some();
        let came = |c: usize| self.came.is_some_and(|guessed| guessed.runs(c, id));
        let mut others = self.others_placed();
        others
            .find(|&(c, card)| holds(card) || came(c))
            .map(|(_, card)| card)
    }
}

/// The sums of another card's experts' outputs on their way back, a token's after another's.
struct Queued<'c, 'a> {
    card: &'c Card<'a>,
    /// Whether it waits for copies of experts.
    waits: bool,
    /// The bytes it goes over, and when the rows began their way to it.
    bytes: Bytes,
    began: Instant,
    tokens: Vec<usize>,
    sums: Download<'a, f32>,
}

/// The experts of a chunk's picks that another card runs, and their tokens' rows on the way to it.
struct Apart<'c, 'g, 'a, 'p> {
    /// Its place among the cards.
    c: usize,
    card: &'c Card<'a>,
    groups: Vec<&'p [Pick]>,
    rows: OnHost<'g>,
    /// Those of the experts that go over for the layer alone, and their memory; once queued, their copies.
    over: Option<(Vec<ExpertId>, &'c mut CopyMemory)>,
    coming: Option<Copies<'a>>,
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
            bias: Bias::new(bias),
            of_pictures: None,
            norms_on_gpu: OnceLock::new(),
            picking,
        }
    }

    /// The router with `bias` for the tokens of a picture.
    ///
    /// # Panics
    ///
    /// When it is not for as many experts.
    #[must_use]
    pub fn with_pictures(self, bias: Vec<f32>) -> Self {
        assert_eq!(bias.len(), self.experts(), "a score per expert");
        Self {
            of_pictures: Some(Bias::new(bias)),
            ..self
        }
    }

    /// How many experts it scores.
    fn experts(&self) -> usize {
        self.bias.values.len()
    }

    /// The bias for a token that is a `picture`'s or not.
    fn bias_of(&self, picture: bool) -> &Bias {
        let own = self.of_pictures.as_ref().filter(|_| picture);
        own.unwrap_or(&self.bias)
    }

    /// The bias on `gpu` for each of `tokens` tokens, `pictured` those of a picture.
    fn biases_on(
        &self,
        gpu: &Gpu,
        tokens: usize,
        pictured: &Pictured,
    ) -> Result<Vec<RoutedBy<'_>>, GpuError> {
        let by = |(tokens, picture)| {
            let bias = self.bias_of(picture).on(gpu)?;
            Ok(RoutedBy { tokens, bias })
        };
        pictured.runs(tokens).map(by).collect()
    }

    /// The experts each token of `x` goes to, highest biased score first, `pictured` those of a picture.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    #[must_use]
    pub fn route(&self, x: &[f32], pictured: &Pictured) -> Vec<Vec<Choice>> {
        let mut logits = vec![0.0; x.len() / self.project.cols() * self.experts()];
        self.project.apply(x, &mut logits);
        self.routes(&logits, pictured)
    }

    /// [`Router::routes`] on the GPU of `kernels`, which holds the `logits`: queued, for the
    /// GPU to run on while they come back.
    fn routes_on_gpu<'g>(
        &self,
        kernels: &RowKernels<'g>,
        logits: &Slice<f32>,
        pictured: &Pictured,
    ) -> Result<Routes<'g>, GpuError> {
        let by = self.biases_on(kernels.gpu, logits.len() / self.experts(), pictured)?;
        let Picking {
            score,
            used,
            scale,
            normalize,
        } = self.picking;
        let chosen = kernels.route_to_host(logits, &by, used, normalize, scale, score)?;
        Ok(Routes { chosen, used })
    }

    /// [`Router::routes_on_gpu`] of the logits in f32 of many tokens `x`, by products in f16 and only
    /// the logits in f32 that may be among the picked, where the GPU of `kernels` has kernels for it.
    fn near_routes_on_gpu<'g>(
        &self,
        kernels: &RowKernels<'g>,
        x: GpuTokens,
        pictured: &Pictured,
    ) -> Result<Option<Routes<'g>>, GpuError> {
        let gpu = kernels.gpu;
        let Picking {
            score,
            used,
            scale,
            normalize,
        } = self.picking;
        let (Some(router), Some(floats)) = (self.matrix_on(gpu), x.floats()) else {
            return Ok(None);
        };
        let (cols, tokens) = (router.cols(), floats.len() / router.cols());
        if !kernels.routes_near(router, tokens, score) {
            return Ok(None);
        }
        let norms = if let Some(norms) = self.norms_on_gpu.get() {
            norms
        } else {
            let rows = GpuMatrix::decoded(gpu, &[router], 1)?;
            let norms = kernels.row_norms(&rows, cols)?;
            self.norms_on_gpu.get_or_init(|| norms)
        };
        let converted = match x.halves() {
            Some(_) => None,
            None => Some(gpu.halved(&floats.slice(..), floats.len())?),
        };
        let halves = (x.halves().or(converted.as_deref())).expect("tokens in f16 or converted");
        // SAFETY: the products write every logit.
        let mut logits = unsafe { gpu.unwritten(tokens * router.rows()) }?;
        GpuMatrix::products_in_half(gpu, &[router], halves, &mut [&mut logits])?;
        let near = NearLogits {
            router,
            norms,
            x: floats,
            logits: &logits,
        };
        let by = self.biases_on(gpu, tokens, pictured)?;
        let chosen = kernels.route_near_to_host(near, &by, used, normalize, scale, score)?;
        Ok(Some(Routes { chosen, used }))
    }

    /// The logits that `tokens` tokens are routed from soonest on the GPU of `kernels`, as far as known.
    fn quicker_logits(&self, kernels: &RowKernels, tokens: usize) -> Way {
        match self.matrix_on(kernels.gpu) {
            Some(router) if self.routes_near(kernels, tokens) => {
                let choice = gpu::Choice::many_routes(router);
                (kernels.gpu).way(choice, tokens, Way::FromF16, |_| true)
            }
            _ => Way::FromF32,
        }
    }

    /// Whether [`Router::near_routes_on_gpu`] can route `tokens` tokens on the GPU of `kernels`.
    fn routes_near(&self, kernels: &RowKernels, tokens: usize) -> bool {
        let router = self.matrix_on(kernels.gpu);
        router.is_some_and(|router| kernels.routes_near(router, tokens, self.picking.score))
    }

    /// Runs `route`, which routes `tokens` tokens on the GPU of `kernels` and has the routes sent, from the logits that
    /// are the quicker ones to route by.
    fn by_quicker_logits<T>(
        &self,
        kernels: &RowKernels,
        tokens: usize,
        route: impl FnOnce(Way) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        match self.matrix_on(kernels.gpu) {
            Some(router) if self.routes_near(kernels, tokens) => {
                let either = |_| true;
                let choice = gpu::Choice::many_routes(router);
                (kernels.gpu).choose(choice, tokens, Way::FromF16, either, route)
            }
            _ => route(Way::FromF32),
        }
    }

    /// The bias on `gpu`, which routes the tokens of text.
    pub(crate) fn bias_on(&self, gpu: &Gpu) -> Result<&Buffer<f32>, GpuError> {
        self.bias.on(gpu)
    }

    /// The matrix that scores the experts, when it is on `gpu`.
    pub(crate) fn matrix_on(&self, gpu: &Gpu) -> Option<&GpuMatrix> {
        self.project.matrix_on(gpu)
    }

    /// How many experts a token goes to.
    pub(crate) fn used(&self) -> usize {
        self.picking.used
    }

    /// The forms in which it reads `tokens` tokens on `gpu` to score them.
    pub(crate) fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        if self.project.holds_floats(gpu) {
            Forms::FLOATS
        } else {
            self.project.reads(gpu, tokens)
        }
    }

    /// The score of every expert for each token of `x`, on `gpu`. Float matrices score in f32 in
    /// passes of any length, as rounding to f16 changes which experts are picked.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn scores_on_gpu(&self, gpu: &Gpu, x: GpuTokens) -> Result<Buffer<f32>, GpuError> {
        let in_floats = self.project.holds_floats(gpu);
        let full = x.floats().filter(|_| in_floats).map(GpuTokens::Full);
        self.project.apply_on_gpu(gpu, full.unwrap_or(x))
    }

    /// The experts each token of `x` goes to and the weights of their outputs, on the GPU of
    /// `kernels`, under the bonus of `lifted` where there is one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn pick_on_gpu(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        lifted: Option<&Lifted>,
    ) -> Result<(Buffer<u32>, Buffer<f32>), GpuError> {
        let scores = self.scores_on_gpu(kernels.gpu, x)?;
        self.pick_by(kernels, &scores, lifted)
    }

    /// [`Router::pick_on_gpu`] from the tokens' `scores` by [`Router::scores_on_gpu`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn pick_by(
        &self,
        kernels: &RowKernels,
        scores: &Slice<f32>,
        lifted: Option<&Lifted>,
    ) -> Result<(Buffer<u32>, Buffer<f32>), GpuError> {
        let Picking {
            score,
            used,
            scale,
            normalize,
        } = self.picking;
        let bias = self.bias_on(kernels.gpu)?;
        kernels.route(scores, (bias, lifted), used, normalize, scale, score)
    }

    /// The experts each token goes to, from its row of the router's `logits`, `pictured` those of a picture.
    fn routes(&self, logits: &[f32], pictured: &Pictured) -> Vec<Vec<Choice>> {
        let rows = logits.chunks_exact(self.experts()).enumerate();
        rows.map(|(token, logits)| {
            let scores = scores(self.picking.score, logits);
            let bias = self.bias_of(pictured.holds(token));
            self.choose(&scores, &self.biased(bias, logits, &scores))
        })
        .collect()
    }

    /// What ranks a token's experts: their `logits` or `scores`, whichever `bias` is added to, with
    /// it added.
    fn biased(&self, bias: &Bias, logits: &[f32], scores: &[f32]) -> Vec<f32> {
        let by = match self.picking.score {
            Score::Sigmoid(Biased::Logit) => logits,
            Score::SqrtSoftplus | Score::Softmax | Score::Sigmoid(Biased::Score) => scores,
        };
        by.iter().zip(&bias.values).map(|(r, b)| r + b).collect()
    }

    /// Picks the `used` experts highest in `biased`, weighed by their `scores`.
    fn choose(&self, scores: &[f32], biased: &[f32]) -> Vec<Choice> {
        let higher = |a: &ExpertId, b: &ExpertId| ranked(biased, *a, *b);
        let mut order: Vec<ExpertId> = (0..scores.len()).map(ExpertId).collect();
        order.select_nth_unstable_by(self.picking.used - 1, higher);
        order.truncate(self.picking.used);
        order.sort_unstable_by(higher);
        self.weighed(scores, &order)
    }

    /// A token's choices by `bias` under `bonus`: its [`KEPT_PICKS`] highest picks as routed, then the
    /// experts highest once the bonus's share of the biased range lifts those `on` the GPU.
    fn steered(
        &self,
        logits: &[f32],
        bias: &Bias,
        bonus: ExpertBonus,
        on: impl Fn(ExpertId) -> bool,
    ) -> Vec<Choice> {
        let scores = scores(self.picking.score, logits);
        let biased = self.biased(bias, logits, &scores);
        let ends = |(low, high): (f32, f32), b: &f32| (low.min(*b), high.max(*b));
        let (low, high) = (biased.iter()).fold((f32::INFINITY, f32::NEG_INFINITY), ends);
        let lift = bonus.0 * (high - low);
        let lifted = |(e, b): (usize, &f32)| if on(ExpertId(e)) { b + lift } else { *b };
        let lifted: Vec<f32> = biased.iter().enumerate().map(lifted).collect();
        let higher = |a: &ExpertId, b: &ExpertId| ranked(&biased, *a, *b);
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

/// The order of `a` and `b` by their values in `by`: the higher first, and of equal ones the lower
/// expert, as the GPU's kernel picks them.
fn ranked(by: &[f32], a: ExpertId, b: ExpertId) -> cmp::Ordering {
    by[b.0].total_cmp(&by[a.0]).then(a.cmp(&b))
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
        Score::Sigmoid(_) => logits.iter().copied().map(sigmoid).collect(),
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
    /// When the matrices do not chain from a width to a hidden width and back, or are not those the
    /// activation takes.
    #[must_use]
    pub fn new(matrices: Matrices<Weights<'a>>, activation: Activation) -> Self {
        let expert = Self::between(matrices, activation);
        assert_eq!(expert.width(), expert.matrices.down.rows(), "width");
        expert
    }

    /// A network that may give rows of another width than those it takes.
    ///
    /// # Panics
    ///
    /// When the matrices do not chain from a width over a hidden width to another, or are not those the activation
    /// takes.
    #[must_use]
    pub fn between(matrices: Matrices<Weights<'a>>, activation: Activation) -> Self {
        let hidden = matrices.down.cols();
        let inner = matrices.inner();
        assert_eq!(inner.len(), activation.inner(), "the activation's matrices");
        assert!(inner.iter().all(|m| m.rows() == hidden), "hidden width");
        let width = inner[0].cols();
        assert!(inner.iter().all(|m| m.cols() == width), "width");
        Self {
            matrices,
            activation,
        }
    }

    /// The width of the rows it takes.
    fn width(&self) -> usize {
        self.matrices.inner()[0].cols()
    }

    /// The matrix that gives its outputs.
    pub(crate) fn down(&self) -> &Weights<'a> {
        &self.matrices.down
    }

    /// How many activations a token has in it.
    fn hidden(&self) -> usize {
        self.matrices.down.cols()
    }

    /// Writes into `out` each token's output, scaled by its entry in `weights`.
    ///
    /// # Panics
    ///
    /// When `x` and `out` are not a token per weight.
    pub fn apply(&self, x: &[f32], weights: &[f32], out: &mut [f32]) {
        let (dim, hidden) = (self.width(), self.hidden());
        let gives = self.matrices.down.rows();
        assert!(
            x.len() == weights.len() * dim && out.len() == weights.len() * gives,
            "a token per weight"
        );
        let products = |matrix: &Weights| {
            let mut products = vec![0.0; weights.len() * hidden];
            matrix.apply(x, &mut products);
            products
        };
        let mut products = self.matrices.inner().iter().map(products);
        let mut first = products.next().expect("an inner matrix");
        let up = products.next();
        self.activation.apply(&mut first, up.as_deref(), weights);
        self.matrices.down.apply(&first, out);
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
        weights: &View<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, x) = (kernels.gpu, x.into());
        assert_eq!(x.len(), weights.len() * self.width(), "a token per weight");
        let inner: Vec<&Weights> = self.matrices.inner().iter().collect();
        let mut products = products::of_all(gpu, &inner, x)?.into_iter();
        let mut first = products.next().expect("an inner matrix");
        let up = products.next();
        // The activation writes the rows in the forms the down reads.
        let reads = self.matrices.down.reads(gpu, weights.len());
        let beside = Forms {
            floats: false,
            ..reads
        };
        // SAFETY: the activation writes every row before the product reads it.
        let mut rows = unsafe { Formed::unwritten(gpu, weights.len(), self.hidden(), beside) }?;
        let to = Activated::Formed {
            to: &mut rows,
            in_place: reads.floats,
        };
        kernels.activate(
            &mut first.slice_mut(..),
            up.as_ref().map(|up| up.slice(..)).as_ref(),
            weights,
            self.activation,
            to,
        )?;
        rows.floats = reads.floats.then_some(first);
        drop(up);
        self.matrices.down.apply_on_gpu(gpu, rows.tokens())
    }

    /// The forms in which [`Expert::weighed_on_gpu`] reads `tokens` tokens on `gpu`.
    pub(crate) fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        if let Some(matrices) = self.few_matrices(gpu, tokens) {
            return Forms {
                int8: Roundings::taken_by(matrices.inner().iter().copied()),
                ..Forms::NONE
            };
        }
        let inner: Vec<&Weights> = self.matrices.inner().iter().collect();
        products::forms(gpu, &inner, tokens)
    }

    /// Its weights, those of the down matrix last.
    pub(crate) fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        self.matrices.iter_mut()
    }

    /// Whether its matrices are on `gpu`, one of them or more in STQ or EXL3.
    fn is_in_stq(&self, gpu: &Gpu) -> bool {
        (self.matrices_on(gpu)).is_some_and(|m| m.iter().any(|matrix| matrix.is_in_stq()))
    }

    /// Its matrices, when all of them are on `gpu`.
    fn matrices_on(&self, gpu: &Gpu) -> Option<Matrices<&GpuMatrix>> {
        fn on<'w>(weights: &'w Weights, gpu: &Gpu) -> Option<&'w GpuMatrix> {
            match weights {
                Weights::Gpu(on, matrix) if std::ptr::eq(*on, gpu) => Some(matrix),
                _ => None,
            }
        }
        self.matrices.each_ref().map(|matrix| on(matrix, gpu)).all()
    }

    /// Its matrices on `gpu`, when the inner ones multiply `tokens` tokens in one launch there, and
    /// the down one in another.
    fn few_matrices(&self, gpu: &Gpu, tokens: usize) -> Option<Matrices<&GpuMatrix>> {
        let matrices = self.matrices_on(gpu)?;
        let few = |matrices: &[&GpuMatrix]| gpu.multiplies_few(matrices, tokens);
        (few(matrices.inner()) && few(&[matrices.down])).then_some(matrices)
    }

    /// [`Expert::apply_on_gpu`] for a few tokens whose int8 rows, by each rounding the inner matrices take, are
    /// `rounded`, on the GPU of
    /// `kernels`, with their `weights` there: its inner matrices in one launch.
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
        rounded: &EachRounding<Int8Rows>,
        weights: &View<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let tokens = weights.len();
        let matrices = self.few_matrices(gpu, tokens);
        let matrices = matrices.expect("a few tokens' matrices");
        let (inner, down, hidden) = (matrices.inner(), matrices.down, self.hidden());
        // TODO: time a launch for each beside the other's: 8.2 us for 9.3 in one launch of `one_row_int8_products` at 3 tokens, 8.7 for 10.9 at 5 (A40), 12.6 for 11.4 at 5 (RTX 2080 Ti).
        // SAFETY: the products write every float before the activation reads it.
        let mut hiddens = unsafe { gpu.unwritten::<f32>(inner.len() * tokens * hidden) }?;
        if tokens == 1 {
            gpu.single_int8_products(inner, rounded, 0, &mut hiddens.slice_mut(..))?;
        } else {
            let spans: Vec<(usize, usize)> =
                (0..inner.len()).map(|m| (m * tokens, tokens)).collect();
            let rows: Vec<u32> = (0..inner.len() * tokens)
                .map(|i| u32::try_from(i % tokens).expect("a few tokens"))
                .collect();
            gpu.few_grouped_products(inner, &spans, rounded, Some(&rows), &mut hiddens)?;
        }
        let activated = activated_to_int8(
            kernels,
            &mut hiddens,
            hidden,
            weights,
            self.activation,
            Roundings::taken_by([down]),
            None,
            tokens,
        )?;
        drop(hiddens);
        // SAFETY: the product writes every float.
        let mut out = unsafe { gpu.unwritten::<f32>(tokens * down.rows()) }?;
        let row = int8_row_bytes(hidden);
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
        let tokens = x.len() / self.width();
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
        weights: &View<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let Some(matrices) = self.few_matrices(gpu, weights.len()) else {
            return self.apply_on_gpu(kernels, x, weights);
        };
        let roundings = Roundings::taken_by(matrices.inner().iter().copied());
        let rounded = roundings.each(|rounding| x.int8_rows(gpu, self.width(), rounding))?;
        self.few_on_gpu(kernels, &rounded, weights)
    }
}

/// [`RowKernels::activate`] on the products of `hidden` wide rows, a row for each of `weights`, that
/// lie in `hiddens` by inner matrix, one's after another's.
fn activate_steps<'w>(
    kernels: &RowKernels,
    hiddens: &mut Slice<f32>,
    hidden: usize,
    weights: impl Into<RowWeights<'w>>,
    activation: Activation,
    to: Activated,
) -> Result<(), GpuError> {
    let weights = weights.into();
    let len = weights.len() * hidden;
    let (mut first, rest) = hiddens.split_at_mut(len);
    let up = (activation.inner() > 1).then(|| rest.slice(..len));
    kernels.activate(&mut first, up.as_ref(), weights, activation, to)
}

/// The activated rows of the products in `hiddens`, as [`activate_steps`] takes them, rounded to int8 by
/// each of `roundings`, or each row only by the one it has in `taken`, in buffers for `capacity` of them.
#[expect(
    clippy::too_many_arguments,
    reason = "the products and how they are read"
)]
fn activated_to_int8<'w>(
    kernels: &RowKernels,
    hiddens: &mut Slice<f32>,
    hidden: usize,
    weights: impl Into<RowWeights<'w>>,
    activation: Activation,
    roundings: Roundings,
    taken: Option<&View<u32>>,
    capacity: usize,
) -> Result<EachRounding<Int8Rows<'static>>, GpuError> {
    let row = int8_row_bytes(hidden);
    // SAFETY: the activation writes the row of each weight that is read.
    let mut rows = roundings.each(|_| unsafe { kernels.gpu.unwritten::<u8>(capacity * row) })?;
    let to = Activated::Int8(&mut rows, taken);
    activate_steps(kernels, hiddens, hidden, weights, activation, to)?;
    Ok(rows.map(Int8Rows::Own))
}

/// As [`activated_to_int8`] with the weights and roundings of `weighed`, the rows in `form`.
fn activated_rows(
    kernels: &RowKernels,
    hiddens: &mut Slice<f32>,
    hidden: usize,
    weighed: &WeighedPicks,
    activation: Activation,
    form: Form,
    capacity: usize,
) -> Result<TokenRows<'static>, GpuError> {
    let gpu = kernels.gpu;
    let (weights, taken) = (weighed.weights(), weighed.roundings());
    let len = weights.len() * hidden;
    match form {
        Form::Int8(roundings) => activated_to_int8(
            kernels,
            hiddens,
            hidden,
            weights,
            activation,
            roundings,
            taken.as_ref(),
            capacity,
        )
        .map(TokenRows::Int8),
        Form::Half | Form::Fp8 => {
            // SAFETY: the activation writes the row of each weight; only those are read.
            let mut halves = unsafe { gpu.unwritten::<f16>(capacity * hidden) }?;
            let to = Activated::Half(&mut halves.slice_mut(..));
            activate_steps(kernels, hiddens, hidden, weights, activation, to)?;
            if form == Form::Half {
                return Ok(TokenRows::Half(halves));
            }
            // TODO: round to FP8 in the activation's launch, as Aether's `swiglu_clamped_mxfp8_kernel` does.
            let activated = halves.slice(..len);
            Ok(TokenRows::Fp8(
                gpu.rows_in_fp8(&activated, hidden, capacity)?,
            ))
        }
        Form::Floats => {
            let to = Activated::InPlace;
            activate_steps(kernels, hiddens, hidden, weights, activation, to)?;
            let activated = hiddens.slice(..len);
            gpu.token_rows(&activated, hidden, capacity, form)
        }
    }
}

/// Products whose memory stays for the next crew job after any: more than a few tokens' picks have.
const KEPT_PRODUCTS: usize = 1 << 20;

/// How many times the last job's products the kept memory may hold, as a read's layers differ.
const KEPT_OVER: usize = 8;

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

    /// The value an earlier step sets in `value`, once it has, `idle` run over and over until then.
    // TODO: read the next layer's weights into the card's L2 while it waits for the host's experts: about 0.05 ms of a drafted DeepSeek pass of 30 ms (calculated, A40).
    fn wait<'v, T>(&self, value: &'v OnceLock<T>, idle: impl Fn()) -> &'v T {
        loop {
            if let Some(value) = value.get() {
                return value;
            }
            assert!(
                !self.failed.load(Ordering::Acquire),
                "a step this one waits on failed"
            );
            idle();
        }
    }
}

/// The steps of a kind that a crew job has left.
struct Left {
    steps: AtomicUsize,
    /// When the last was done.
    done: OnceLock<Instant>,
}

impl Left {
    fn of(steps: usize) -> Self {
        Self {
            steps: AtomicUsize::new(steps),
            done: OnceLock::new(),
        }
    }

    /// Counts a step as done; whether it was the last.
    fn one_done(&self) -> bool {
        let last = self.steps.fetch_sub(1, Ordering::AcqRel) == 1;
        if last {
            let _ = self.done.set(Instant::now());
        }
        last
    }
}

/// Counts the rows that several tasks write, in chunks that are read once they are complete.
struct RowChunks {
    rows: usize,
    /// Rows of each chunk but the last, which may have fewer.
    chunk: usize,
    /// How many of its rows each chunk still waits for.
    unwritten: Vec<AtomicUsize>,
}

impl RowChunks {
    fn new(rows: usize, chunk: usize) -> Self {
        let unwritten = |first| AtomicUsize::new(chunk.min(rows - first));
        Self {
            rows,
            chunk,
            unwritten: (0..rows).step_by(chunk).map(unwritten).collect(),
        }
    }

    /// Counts `rows` as written and calls `on_complete` with the rows of each chunk they complete.
    fn written(&self, rows: Range<usize>, mut on_complete: impl FnMut(Range<usize>)) {
        for at in rows.start / self.chunk..rows.end.div_ceil(self.chunk) {
            let chunk = at * self.chunk..((at + 1) * self.chunk).min(self.rows);
            let here = rows.end.min(chunk.end) - rows.start.max(chunk.start);
            if self.unwritten[at].fetch_sub(here, Ordering::AcqRel) == here {
                on_complete(chunk);
            }
        }
    }
}

/// The rows that experts in memory read.
#[derive(Clone, Copy)]
enum Inputs<'x> {
    There(&'x [f32]),
    /// On their way, and what waits for them.
    Coming(&'x (dyn Fn() -> Result<&'x [f32], GpuError> + Sync)),
}

impl<'x> Inputs<'x> {
    /// The rows, once they are there.
    fn read(self) -> Result<&'x [f32], GpuError> {
        match self {
            Self::There(rows) => Ok(rows),
            Self::Coming(read) => read(),
        }
    }
}

/// The rows a crew job reads, and since when they are there.
struct Landed<'x> {
    inputs: Inputs<'x>,
    there: OnceLock<Result<(&'x [f32], Instant), GpuError>>,
}

impl<'x> Landed<'x> {
    fn of(inputs: Inputs<'x>) -> Self {
        let there = OnceLock::new();
        if let Inputs::There(rows) = inputs {
            let _ = there.set(Ok((rows, Instant::now())));
        }
        Self { inputs, there }
    }

    /// The rows for a step of `job`, none if they failed; the `first` waits for them, the others for it.
    fn rows(&self, job: &Steps, first: bool) -> Option<&'x [f32]> {
        if let (Inputs::Coming(read), true) = (self.inputs, first) {
            let _ = self.there.set(read().map(|rows| (rows, Instant::now())));
        }
        let there = job.wait(&self.there, thread::yield_now);
        there.as_ref().ok().map(|(rows, _)| *rows)
    }

    /// Since when they are there, once the job is done.
    fn since(self) -> Result<Instant, GpuError> {
        let there = self.there.into_inner();
        Ok(there.expect("the first step waited for the rows")?.1)
    }
}

/// Rows that experts' outputs add up in, a token each.
enum Sums<'o> {
    /// Added to what the rows hold.
    Onto(&'o mut [f32]),
    /// Written over what the rows hold.
    Over(&'o mut [f32]),
}

/// What a crew job of the experts held in memory gives.
struct InMemory<R> {
    /// Each expert's products, a row's together, unless the job added them up.
    products: Vec<Vec<f32>>,
    /// What the work beside it gave.
    beside: R,
    /// How long the crew took once the rows were there.
    took: Duration,
}

impl<R> InMemory<R> {
    /// What no experts give.
    fn none(beside: R) -> Self {
        let (products, took) = (Vec::new(), Duration::ZERO);
        Self {
            products,
            beside,
            took,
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
    /// Every token's picks in the tokens' order, once they are on the host.
    fn picks(&self) -> Result<impl Iterator<Item = Pick> + Clone, GpuError> {
        let chosen = self.chosen.read()?;
        let (ids, weights) = chosen.split_at(chosen.len() / 2);
        let tokens = (ids.chunks_exact(self.used)).zip(weights.chunks_exact(self.used));
        Ok((tokens.enumerate()).flat_map(|(token, (ids, weights))| {
            let pick = move |(&id, &bits)| (ExpertId(id as usize), token, f32::from_bits(bits));
            ids.iter().zip(weights).map(pick)
        }))
    }
}

/// A pass's routes on their way from the GPU, or a step's logits to steer on the host.
enum Routing<'g> {
    Picked(Routes<'g>),
    /// With the tokens of a picture among the step's.
    Steered(Download<'g, f32>, ExpertBonus, Pictured),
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

impl PicksByExpert {
    /// Adds to each token's row of `out` what its picks give for its row of `x`, the experts' `matrices` all in STQ or
    /// EXL3 and their activation [`Activation::SwiGlu`] with `limit`.
    fn run_in_stq(
        &self,
        gpu: &Gpu,
        matrices: &[Matrices<&GpuMatrix>],
        limit: f32,
        x: &Slice<f32>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let tokens = x.len() / matrices[0].down.rows();
        let (order, per_token) = self.by_token(TokenCount::of(tokens));
        let weights = self.weights.iter().copied();
        // TODO: give a few picks' as launch arguments: an upload less, 2.3 us of a layer (A40).
        let sent = Weighed::sent(gpu, weights, [], order.iter().copied())?;
        let experts = (matrices.iter()).map(|m| [m.inner()[0], m.inner()[1], m.down]);
        let picks = PickedInStq {
            experts: &experts.zip(self.spans.iter().copied()).collect::<Vec<_>>(),
            tokens: &self.rows,
            weights: &sent.weights(),
            order: &sent.picks(),
            per_token,
            limit,
        };
        gpu.stq_experts(&picks, x, out)
    }
}

/// The rounding of each pick's activated row, by the matrix of `downs` whose span of `spans` holds it, where `form` has
/// several.
fn roundings_by_pick(
    form: Form,
    downs: &[&GpuMatrix],
    spans: &[(usize, usize)],
) -> impl Iterator<Item = Rounding> + Clone {
    let several = matches!(form, Form::Int8(taken) if taken.several());
    (downs.iter().zip(spans).filter(move |_| several))
        .filter_map(|(down, &(_, picks))| Some(std::iter::repeat_n(down.rounding()?, picks)))
        .flatten()
}

/// The weights of a pass's picks and the order their outputs add up in, sent to a GPU in one copy.
struct Weighed {
    /// The weights' bits, then the rounding of each where its matrices take several, then the order.
    sent: Buffer<u32>,
    picks: usize,
    rounded: bool,
}

impl Weighed {
    fn sent(
        gpu: &Gpu,
        weights: impl IntoIterator<Item = f32>,
        roundings: impl IntoIterator<Item = Rounding>,
        order: impl IntoIterator<Item = u32>,
    ) -> Result<Self, GpuError> {
        let mut values = List::of_words();
        values.extend(weights.into_iter().map(f32::to_bits));
        let picks = values.len();
        values.extend(roundings.into_iter().map(|rounding| rounding as u32));
        let rounded = values.len() > picks;
        assert!(values.len() == picks << u32::from(rounded), "one a pick");
        values.extend(order);
        // TODO: copy a long pass's beside the work, about 460 KB at 7,172 tokens of 8 picks.
        let sent = gpu.upload(&values)?;
        Ok(Self {
            sent,
            picks,
            rounded,
        })
    }

    /// The rounding of the activated row of each pick, where they were given.
    fn roundings(&self) -> Option<View<'_, u32>> {
        (self.rounded).then(|| self.sent.slice(self.picks..2 * self.picks))
    }

    /// The weight of each pick.
    fn weights(&self) -> View<'_, f32> {
        let bits = self.sent.slice(..self.picks);
        // SAFETY: the values are the weights' bits.
        unsafe { bits.transmute(self.picks) }.expect("an f32 for each u32")
    }

    /// Each token's picks in the order they add up, as [`crate::rows::Rows::add_picks`] reads them.
    fn picks(&self) -> View<'_, u32> {
        self.sent.slice(self.picks << u32::from(self.rounded)..)
    }
}

/// The weights of a pass's picks and the order their outputs add up in, as the launches that read them take them.
#[expect(
    clippy::large_enum_variant,
    reason = "a layer has one, which its launches copy from"
)]
enum WeighedPicks {
    /// Among a launch's arguments: those of so many picks, in an order of so many places.
    Given(GivenRows, usize, GivenOrder, usize),
    Sent(Weighed),
}

impl WeighedPicks {
    /// Those of [`Weighed::sent`], which a few picks' launches take among their arguments.
    fn of(
        gpu: &Gpu,
        weights: impl IntoIterator<Item = f32, IntoIter: ExactSizeIterator> + Clone,
        roundings: impl IntoIterator<Item = Rounding> + Clone,
        order: impl IntoIterator<Item = u32, IntoIter: ExactSizeIterator> + Clone,
    ) -> Result<Self, GpuError> {
        let (picks, places) = (
            weights.clone().into_iter().len(),
            order.clone().into_iter().len(),
        );
        let given = GivenRows::of(weights.clone(), roundings.clone());
        if let (Some(rows), Some(order)) = (given, GivenOrder::of(order.clone())) {
            return Ok(Self::Given(rows, picks, order, places));
        }
        Weighed::sent(gpu, weights, roundings, order).map(Self::Sent)
    }

    /// The weight of each pick, and its rounding where they are given.
    fn weights(&self) -> RowWeights<'_> {
        match self {
            Self::Given(rows, picks, ..) => RowWeights::Given(rows, *picks),
            Self::Sent(sent) => RowWeights::Sent(sent.weights()),
        }
    }

    /// The rounding of the activated row of each pick, where they were sent.
    fn roundings(&self) -> Option<View<'_, u32>> {
        match self {
            Self::Given(..) => None,
            Self::Sent(sent) => sent.roundings(),
        }
    }

    /// Each token's picks in the order they add up.
    fn picks(&self) -> PickOrder<'_> {
        match self {
            Self::Given(.., order, places) => PickOrder::Given(order, *places),
            Self::Sent(sent) => PickOrder::Sent(sent.picks()),
        }
    }
}

/// What a layer's experts give on its card, a row for each token.
struct Outputs {
    rows: Buffer<f32>,
    /// What is still to be added to the rows, while a graph may yet write them.
    left: Option<Vec<PickedRows>>,
}

/// The output of each pick, and which of them each token adds up in its `per_token` places.
struct PickedRows {
    rows: Buffer<f32>,
    picks: WeighedPicks,
    per_token: usize,
}

impl PickedRows {
    /// Adds to each token's row of `to` those it picked, in order.
    fn add_to(&self, kernels: &RowKernels, to: &mut Slice<f32>) -> Result<(), GpuError> {
        kernels.add_picks(&self.rows, self.picks.picks(), to, self.per_token)
    }
}

impl Outputs {
    fn of(rows: Buffer<f32>) -> Self {
        Self { rows, left: None }
    }

    /// Adds each pick's output of `rows` to its token's row, once this is written.
    fn add(
        &mut self,
        kernels: &RowKernels,
        rows: Buffer<f32>,
        picks: WeighedPicks,
        per_token: usize,
    ) -> Result<(), GpuError> {
        let picked = PickedRows {
            rows,
            picks,
            per_token,
        };
        if let Some(left) = &mut self.left {
            left.push(picked);
            return Ok(());
        }
        picked.add_to(kernels, &mut self.rows)
    }

    /// Runs `work`, which adds to the rows, beside the end of the graph `running`, which may yet write them, where given.
    fn beside(
        &mut self,
        kernels: &RowKernels,
        running: Option<Running>,
        work: impl FnOnce(&mut Self) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let Some(running) = running else {
            return work(self);
        };
        self.left = Some(Vec::new());
        running.beside(|| work(self))?;
        let left = self.left.take().unwrap_or_default();
        (left.iter()).try_for_each(|picked| picked.add_to(kernels, &mut self.rows))
    }
}

/// What became of a layer once its routes were back.
struct Finished<'a> {
    /// The outputs on the GPU.
    out: Buffer<f32>,
    /// The experts the tokens picked.
    picked: Vec<Picked>,
    timed: Timed,
    /// The copies ahead of the next layer, where a wait began to queue them.
    ahead: Option<Ahead<'a>>,
}

/// Hands the copies of `ahead` over until `values` landed.
fn hand_over(ahead: Option<&mut Handing>, values: &Download<f32>) -> Result<(), GpuError> {
    ahead.map_or(Ok(()), |ahead| ahead.until(|| values.landed()))
}

/// The rows that experts in another place read, on their way to the host.
struct OnHost<'g> {
    rows: Download<'g, f32>,
    listed: Listed,
}

impl<'g> OnHost<'g> {
    /// The rows of `x`, `dim` floats each, of the tokens `groups` pick, queued from the GPU of
    /// `kernels`.
    fn queued(
        kernels: &RowKernels<'g>,
        x: GpuTokens,
        dim: usize,
        groups: &[&[Pick]],
    ) -> Result<Self, GpuError> {
        let gpu = kernels.gpu;
        let floats = x.floats().expect("the tokens in f32");
        let tokens = x.len() / dim;
        let listed = PickedTokens::of(groups, TokenCount::of(tokens));
        if listed.tokens.len() == tokens {
            let rows = gpu.queue_download(floats)?;
            let listed = Listed(None);
            return Ok(Self { rows, listed });
        }
        let on_gpu = gpu.upload(&listed.tokens)?;
        let rows = gpu.queue_download(&*kernels.gather_rows(floats, &on_gpu.slice(..), dim)?)?;
        let listed = Listed(Some((listed, on_gpu)));
        Ok(Self { rows, listed })
    }
}

/// The tokens some rows are of, in order, here and on the GPU; every token when none.
struct Listed(Option<(PickedTokens, Buffer<u32>)>);

impl Listed {
    /// How many rows they are, of `tokens` tokens in all.
    fn count(&self, tokens: usize) -> usize {
        (self.0.as_ref()).map_or(tokens, |(listed, _)| listed.tokens.len())
    }

    /// Which of the rows is token `token`'s.
    fn row(&self, token: usize) -> usize {
        (self.0.as_ref()).map_or(token, |(listed, _)| listed.row(token))
    }

    /// Adds `sums`, a row for each of the tokens, to their rows of `out` on the GPU of `kernels`.
    fn add(
        &self,
        kernels: &RowKernels,
        sums: &Buffer<f32>,
        out: &mut Buffer<f32>,
    ) -> Result<(), GpuError> {
        match &self.0 {
            Some((_, listed)) => kernels.scatter_add_rows(sums, &listed.slice(..), out),
            None => kernels.add(out, sums),
        }
    }
}

/// Copies of a layer's experts on a GPU, by id.
#[derive(Debug)]
pub struct Copies<'g> {
    experts: Vec<Option<Expert<'g>>>,
    count: usize,
}

impl<'g> Copies<'g> {
    /// No copies, for a layer of `experts` experts.
    fn none(experts: usize) -> Self {
        Self {
            experts: (0..experts).map(|_| None).collect(),
            count: 0,
        }
    }

    /// How many there are.
    fn count(&self) -> usize {
        self.count
    }

    /// The copy of expert `id`.
    fn get(&self, id: ExpertId) -> Option<&Expert<'g>> {
        self.experts[id.0].as_ref()
    }

    /// Lets go of the copy of expert `id`.
    fn take(&mut self, id: ExpertId) -> Option<Expert<'g>> {
        let copy = self.experts[id.0].take();
        self.count -= usize::from(copy.is_some());
        copy
    }

    /// Holds the copies of `others` too.
    fn join(&mut self, others: Self) {
        for (id, copy) in others.experts.into_iter().enumerate() {
            if let Some(copy) = copy {
                self.put(ExpertId(id), copy);
            }
        }
    }

    /// Holds `copy` as expert `id`'s.
    fn put(&mut self, id: ExpertId, copy: Expert<'g>) {
        let before = self.experts[id.0].replace(copy);
        self.count += usize::from(before.is_none());
    }
}

/// What is in `shared`, which no other run of its layer shares yet.
fn own<T>(shared: &mut Arc<T>) -> &mut T {
    Arc::get_mut(shared).expect("weights of one run alone")
}

impl<'a> Moe<'a> {
    /// # Panics
    ///
    /// When there is not an expert per router score, an expert is not in the model's file, or they
    /// differ in width.
    #[must_use]
    pub fn new(router: Router<'a>, experts: &[Expert<'a>], shared: Option<Expert<'a>>) -> Self {
        assert_eq!(experts.len(), router.experts(), "an expert per score");
        let mut widths = experts.iter().chain(&shared).map(Expert::width);
        let width = widths.next();
        assert!(widths.all(|other| Some(other) == width), "one width");
        Self {
            router: Arc::new(router),
            routed: Arc::new(Routed::new(experts)),
            shared: shared.map(Arc::new),
            run: Run::default(),
            steering: Arc::new(Steering::by(None)),
        }
    }

    /// The layer as it runs once more in a pass, as the run of row `row`.
    fn again(&self, row: usize) -> Self {
        Self {
            router: Arc::clone(&self.router),
            routed: Arc::clone(&self.routed),
            shared: self.shared.clone(),
            run: Run { row, ..self.run },
            steering: Arc::clone(&self.steering),
        }
    }

    /// How many experts it picks from.
    #[must_use]
    pub(crate) fn count(&self) -> usize {
        self.routed.count()
    }

    /// Its run in a pass.
    pub(crate) const fn run(&self) -> Run {
        self.run
    }

    pub(crate) fn router(&self) -> &Router<'a> {
        &self.router
    }

    /// The width of the rows its experts run; its router may read others.
    pub(crate) fn width(&self) -> usize {
        self.routed.width()
    }

    /// The picks of `tokens` tokens that `chosen` gives in their order, as [`by_expert`] lists them, each
    /// expert's counted with those of its kind of pass.
    fn counted(
        &self,
        chosen: impl Iterator<Item = Pick> + Clone,
        tokens: TokenCount,
    ) -> List<Pick> {
        let picks = by_expert(chosen, self.routed.count());
        let pass = PickedIn::of(tokens.0 as usize);
        for group in picks.chunk_by(|a, b| a.0 == b.0) {
            let picked = u32::try_from(group.len()).expect("a pass's tokens fit in u32");
            self.routed.count_picks(group[0].0, Picks(picked), pass);
        }
        picks
    }

    /// Queues the routes of the `tokens` tokens of `logits` on the GPU of `kernels`; a step under a
    /// bonus is picked on the host, which knows the experts on the GPUs, unless this one runs the
    /// `whole` layer. Those of `pictured` are a picture's.
    fn routing<'g>(
        &self,
        kernels: &RowKernels<'g>,
        logits: &Slice<f32>,
        tokens: usize,
        whole: bool,
        pictured: &Pictured,
    ) -> Result<Routing<'g>, GpuError> {
        let bonus = self.steering.bonus();
        Ok(match bonus.filter(|_| tokens <= STEP_TOKENS && !whole) {
            Some(bonus) => {
                let logits = kernels.gpu.queue_download(logits)?;
                Routing::Steered(logits, bonus, pictured.clone())
            }
            None => Routing::Picked(self.router.routes_on_gpu(kernels, logits, pictured)?),
        })
    }

    /// The picks of `routing` for `tokens` tokens, [`Moe::counted`] once it is back; a steered step's
    /// bonus goes to the experts the cards of `spread` run.
    fn picks_of(
        &self,
        routing: Routing,
        tokens: TokenCount,
        spread: &Spread,
    ) -> Result<List<Pick>, GpuError> {
        match routing {
            Routing::Picked(routes) => Ok(self.counted(routes.picks()?, tokens)),
            Routing::Steered(logits, bonus, pictured) => {
                let on = |id| spread.here(id).is_some() || spread.other(id).is_some();
                let rows = logits.read()?.chunks_exact(self.routed.count());
                let steered = rows.enumerate().map(|(token, row)| {
                    let bias = self.router.bias_of(pictured.holds(token));
                    self.router.steered(row, bias, bonus, on)
                });
                let steered: Vec<Vec<Choice>> = steered.collect();
                Ok(self.counted(each_pick(&steered), tokens))
            }
        }
    }

    /// The matrix that scores the experts.
    ///
    /// # Panics
    ///
    /// When another run of the layer shares it.
    pub(crate) fn router_mut(&mut self) -> &mut Weights<'a> {
        &mut own(&mut self.router).project
    }

    /// The matrices every token is multiplied with, the router's and any shared expert's.
    ///
    /// # Panics
    ///
    /// When another run of the layer shares them.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let shared = self.shared.iter_mut().map(own);
        std::iter::once(&mut own(&mut self.router).project)
            .chain(shared.flat_map(Expert::weights_mut))
    }

    /// Writes into `out` the experts' weighted outputs for each token of `x`, plus any shared one, all
    /// run on the host, the tokens routed by their rows `by`, those of `pictured` as a picture's; `spread`
    /// brings those on disk into memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Disk`] when an expert cannot be read from there.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens, `out` differs from it in length, or an expert is not in memory.
    fn apply(
        &self,
        by: &[f32],
        x: &[f32],
        out: &mut [f32],
        pictured: &Pictured,
        mut spread: Spread<'_, 'a>,
    ) -> Result<(), GpuError> {
        let dim = self.width();
        assert!(
            x.len().is_multiple_of(dim) && out.len() == x.len(),
            "whole tokens"
        );
        // TODO: have the router give flat picks, as here a read without a GPU makes a list a token.
        let routes = self.router.route(by, pictured);
        let picks = self.counted(each_pick(&routes), TokenCount::of(routes.len()));
        out.fill(0.0);
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        spread.bring(&groups)?;
        let rows = Inputs::There(x);
        let sums = Sums::Onto(out);
        self.add_routed(&groups, rows, |token| token, sums, &spread, || Ok(()))?;
        let Some(expert) = &self.shared else {
            return Ok(());
        };
        let mut shared = vec![0.0; x.len()];
        probes::expert_start(self.routed.count(), x.len() / dim);
        expert.apply(x, &vec![1.0; x.len() / dim], &mut shared);
        probes::expert_done(self.routed.count());
        for (out, shared) in out.iter_mut().zip(&shared) {
            *out += shared;
        }
        Ok(())
    }

    /// The work of [`Moe::apply`] for the tokens of `x` on the GPU of `kernels` that waits for no
    /// routes: the router's and the routes' way back, a few tokens' shared expert, and their rows on
    /// their way to the host unless the GPU runs the `whole` layer. The router reads the rows `by`, those of
    /// `pictured` as a picture's.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When `x` is not whole tokens.
    fn start_on_gpu<'g>(
        &self,
        kernels: &RowKernels<'g>,
        by: GpuTokens,
        x: GpuTokens,
        whole: bool,
        pictured: &Pictured,
    ) -> Result<Early<'g>, GpuError> {
        let gpu = kernels.gpu;
        let dim = self.width();
        let tokens = x.len() / dim;
        assert_eq!(x.len(), tokens * dim, "whole tokens");
        let logits = || self.router.scores_on_gpu(gpu, by);
        if tokens > EARLY_TOKENS {
            let routing = self.router.by_quicker_logits(kernels, tokens, |way| {
                let near = match way {
                    Way::FromF16 => self.router.near_routes_on_gpu(kernels, by, pictured)?,
                    _ => None,
                };
                match near {
                    Some(routes) => Ok(Routing::Picked(routes)),
                    None => self.routing(kernels, &*logits()?, tokens, whole, pictured),
                }
            })?;
            return Ok(Early {
                routing,
                row: None,
                shared: None,
            });
        }
        // A few tokens' rows go to the host whole, and their shared expert runs while the routes
        // are picked and come back.
        let floats = x.floats().expect("the tokens in f32");
        let row = (!whole)
            .then(|| gpu.fork(|| gpu.queue_download(floats)))
            .transpose()?;
        let logits = logits()?;
        let routing = gpu.fork(|| self.routing(kernels, &logits, tokens, whole, pictured))?;
        let shared = (self.shared.as_ref())
            .map(|shared| shared.alone_on_gpu(kernels, x))
            .transpose()?;
        Ok(Early {
            routing: routing.join()?,
            row: match row {
                Some(row) => Some(row.join()?),
                None => None,
            },
            shared,
        })
    }

    /// The rest of [`Moe::apply`] on the GPU of `kernels` for the tokens of `x`, after the work
    /// `early`: once the routes are back, the picked experts run where `spread` says they lie, those
    /// on no card on the host, or, many tokens', from copies on the GPU. While it waits for other
    /// places, the copies go over that `next` gives for what the layer told.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    fn finish_on_gpu<'s>(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        early: Early,
        mut spread: Spread<'_, 'a>,
        next: impl FnOnce(Option<Told>) -> Option<Handing<'s, 'a>>,
    ) -> Result<Finished<'a>, GpuError>
    where
        'a: 's,
    {
        let gpu = kernels.gpu;
        let tokens = x.len() / self.width();
        let Early {
            routing,
            row,
            shared,
        } = early;
        #[cfg(feature = "glados-program")]
        program::queued(gpu);
        let picks = self.picks_of(routing, TokenCount::of(tokens), &spread)?;
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        let picked = picked_of(&groups);
        spread.bring(&groups)?;
        #[cfg(feature = "glados-program")]
        program::queues(gpu);
        let memories = spread.routed.take();
        // The experts that are copied over for this layer alone.
        let room = (memories.as_ref()).map(|both| self.room_in(both, &groups));
        // TODO: find what takes 2 ms a layer from the routes to here where copies went ahead, 0.03 where none did.
        let Sharing { over, beside, told } = self.sharing(&groups, tokens, &spread, room);
        self.tell_placed(&groups, tokens, &spread, &over, &beside);
        spread.show(&over, &beside);
        let (here, elsewhere): (Vec<&[Pick]>, Vec<&[Pick]>) = (groups.iter()).partition(|group| {
            let id = group[0].0;
            spread.here(id).is_some() || over.binary_search(&id).is_ok()
        });
        // The other places' experts read their tokens' rows: a few tokens' as queued above, a
        // chunk's each place its own, on their way before the work here.
        let early = row.is_some();
        let (mut apart, elsewhere) = if early {
            (Vec::new(), elsewhere)
        } else {
            self.apart(kernels, x, elsewhere, &mut spread, beside)?
        };
        let on_host = match row {
            _ if elsewhere.is_empty() => None,
            Some(rows) => Some(OnHost {
                rows,
                listed: Listed(None),
            }),
            None => Some(OnHost::queued(kernels, x, self.width(), &elsewhere)?),
        };
        let bytes = over.iter().map(|&id| self.routed.apart(id).0).sum();
        let running = spread.running.take();
        let queue = || {
            let coming = memories.map(|memories| self.routed.copy_into(gpu, over, memories));
            let coming = coming.transpose()?;
            let coming = coming.as_ref();
            // A run that waits for copies does not tell what its experts take.
            let alone = !told.as_ref().is_some_and(Told::late);
            let capacity = picks.len();
            self.run_here(
                kernels, x, shared, &here, capacity, &spread, coming, alone, running,
            )
        };
        let work = || {
            if bytes == 0 {
                return Ok((queue()?, Vec::new()));
            }
            let (bytes, at) = (Bytes(bytes), Instant::now());
            let (out, timed) = gpu.time(Lane::Copies, queue)?;
            Ok::<_, GpuError>((out, vec![(spread.here, Copying { bytes, at, timed })]))
        };
        let mut ahead = None;
        let beside = || {
            let mut here = work()?;
            self.copy_apart(&mut apart, &mut here.1)?;
            ahead = next(told);
            if let Some(OnHost { rows, .. }) = &on_host {
                hand_over(ahead.as_mut(), rows)?;
            }
            let back = self.run_apart(apart, spread.row, ahead.as_mut())?;
            #[cfg(feature = "glados-program")]
            program::queued(gpu);
            Ok((here, back))
        };
        let finished = |out, copies, host, ahead: Option<Handing<'_, 'a>>| Finished {
            out,
            picked,
            timed: Timed { copies, host },
            ahead: ahead.and_then(|handing| handing.ahead),
        };
        let Some(OnHost { rows, listed }) = &on_host else {
            let ((mut out, copies), back) = beside()?;
            #[cfg(feature = "glados-program")]
            program::queues(gpu);
            Self::add_back(kernels, back, ahead.as_mut(), &mut out)?;
            return Ok(finished(out, copies, None, ahead));
        };
        // The crew starts while this thread queues the GPUs' work, and waits by itself for a chunk's rows.
        let read = || rows.read();
        let x = if early {
            Inputs::There(read()?)
        } else {
            Inputs::Coming(&read)
        };
        let mut sums = gpu.filling(listed.count(tokens) * self.width())?;
        let (row, over) = (|token| listed.row(token), Sums::Over(sums.values()?));
        let (((mut out, copies), back), took) =
            self.add_routed(&elsewhere, x, row, over, &spread, beside)?;
        #[cfg(feature = "glados-program")]
        program::queues(gpu);
        listed.add(kernels, &sums.sent()?, &mut out)?;
        Self::add_back(kernels, back, ahead.as_mut(), &mut out)?;
        let host = self.hosted(&elsewhere, &spread).map(|bytes| (bytes, took));
        Ok(finished(out, copies, host, ahead))
    }

    /// The bytes that experts of `groups` find room for in both `memories`, whichever they are.
    fn room_in(&self, memories: &[CopyMemory; 2], groups: &[&[Pick]]) -> Bytes {
        let sizes = groups.iter().map(|group| self.routed.apart(group[0].0));
        let largest = sizes.max().unwrap_or(Bytes(0));
        room_in_both(memories.each_ref().map(CopyMemory::size), largest)
    }

    /// Those of `groups`, a chunk's picks of experts elsewhere, that each other card of `spread`
    /// runs, as it holds them or gets them `over`, the rows of `x` they read queued on their way there; and
    /// those left to the host.
    fn apart<'c, 'g, 'p>(
        &self,
        kernels: &RowKernels<'g>,
        x: GpuTokens,
        groups: Vec<&'p [Pick]>,
        spread: &mut Spread<'c, 'a>,
        mut over: Vec<(usize, Vec<ExpertId>)>,
    ) -> Result<(Vec<Apart<'c, 'g, 'a, 'p>>, Vec<&'p [Pick]>), GpuError> {
        let (mut apart, mut left) = (Vec::new(), groups);
        let mut memories = mem::take(&mut spread.beside);
        for (c, card) in spread.others_placed() {
            let gets = over.iter().position(|(to, _)| *to == c);
            let gets = gets.map(|at| over.swap_remove(at).1);
            let goes = |id| (gets.as_ref()).is_some_and(|ids| ids.binary_search(&id).is_ok());
            let groups: Vec<&[Pick]>;
            (groups, left) = (left.into_iter()).partition(|group| {
                let id = group[0].0;
                card.copies(spread.row).get(id).is_some() || goes(id)
            });
            if !groups.is_empty() {
                let rows = OnHost::queued(kernels, x, self.width(), &groups)?;
                let memory = memories.iter().position(|(of, _)| *of == c);
                let memory = memory.map(|at| memories.swap_remove(at).1);
                apart.push(Apart {
                    c,
                    card,
                    groups,
                    rows,
                    over: gets.zip(memory),
                    coming: None,
                });
            }
        }
        Ok((apart, left))
    }

    /// Queues the copies of the experts of `apart` that go over for the layer alone, each on its card's link, and
    /// adds them to those `queued`.
    fn copy_apart(
        &self,
        apart: &mut [Apart<'_, '_, 'a, '_>],
        queued: &mut Vec<(usize, Copying)>,
    ) -> Result<(), GpuError> {
        for of in apart {
            let Some((ids, memory)) = of.over.take() else {
                continue;
            };
            let bytes = Bytes(ids.iter().map(|&id| self.routed.apart(id).0).sum());
            let (gpu, at) = (of.card.gpu, Instant::now());
            let layers = [(&*self.routed, ids)];
            let copy = || copy_layers(gpu, &layers, memory);
            let (mut copies, timed) = gpu.time(Lane::Copies, copy)?;
            of.coming = copies.pop();
            queued.push((of.c, Copying { bytes, at, timed }));
        }
        Ok(())
    }

    /// Queues the experts of `apart`, of the layer of row `row`, on their cards, which take their
    /// rows in from where they landed, `ahead` handed over until then; gives their sums on their way
    /// back.
    fn run_apart(
        &self,
        apart: Vec<Apart<'_, '_, 'a, '_>>,
        row: usize,
        mut ahead: Option<&mut Handing>,
    ) -> Result<Vec<(Listed, Download<'a, f32>)>, GpuError> {
        let queued = apart.into_iter().map(|of| {
            let OnHost { rows, listed } = of.rows;
            hand_over(ahead.as_deref_mut(), &rows)?;
            let inputs = of.card.gpu.take_in(rows)?;
            let (coming, at) = (of.coming.as_ref(), |token| listed.row(token));
            let sums = self.queue_on(&Spread::on(of.card, row), &inputs, &of.groups, coming, at)?;
            Ok((listed, sums))
        });
        queued.collect()
    }

    /// Adds the sums `back` from other cards to their tokens' rows of `out` on the GPU of
    /// `kernels`, which takes them in from where they landed, `ahead` handed over until then.
    fn add_back(
        kernels: &RowKernels,
        back: Vec<(Listed, Download<f32>)>,
        mut ahead: Option<&mut Handing>,
        out: &mut Buffer<f32>,
    ) -> Result<(), GpuError> {
        for (listed, sums) in back {
            hand_over(ahead.as_deref_mut(), &sums)?;
            listed.add(kernels, &kernels.gpu.take_in(sums)?, out)?;
        }
        Ok(())
    }

    /// The layer, for copies of its experts to go over ahead of it.
    fn next(&self) -> Next<'a> {
        Next {
            run: self.run,
            routed: Arc::clone(&self.routed),
            used: ExpertCount(self.router.used()),
        }
    }

    /// Tells a tracer where the picked experts of `groups`, of `tokens` tokens, lay as the layer ran
    /// them, and which place ran each: the pass's card those it holds and those copied `over`, else
    /// the first other card of `spread` that holds one or gets it, one of those `beside`, else the host.
    fn tell_placed(
        &self,
        groups: &[&[Pick]],
        tokens: usize,
        spread: &Spread,
        over: &[ExpertId],
        beside: &[(usize, Vec<ExpertId>)],
    ) {
        probes::experts_placed(tokens, || {
            Placed::of(groups.iter().map(|group| {
                let id = group[0].0;
                let here = spread.here(id).is_some();
                let holds = |card: &&Card| card.copies(spread.row).get(id).is_some();
                let others = spread.others().filter(holds).count();
                let gets = || beside.iter().any(|(_, ids)| ids.contains(&id));
                let ran = if here || over.contains(&id) {
                    Ran::Here
                } else if others > 0 || gets() {
                    Ran::Other
                } else {
                    Ran::Host
                };
                let memory = self.routed.space(id).is_some();
                Lay {
                    here,
                    others,
                    memory,
                    ran,
                }
            }))
        });
    }

    /// The experts of `groups` that no card of `spread` holds.
    fn loose(&self, groups: &[&[Pick]], spread: &Spread) -> Vec<Loose> {
        let off = |id| spread.here(id).is_none() && spread.other(id).is_none();
        (groups.iter().filter(|group| off(group[0].0)))
            .map(|group| self.picked(group))
            .collect()
    }

    /// The bytes the host goes over for the experts of `groups` that no card of `spread` holds, if
    /// any.
    fn hosted(&self, groups: &[&[Pick]], spread: &Spread) -> Option<Bytes> {
        let ran = self.loose(groups, spread);
        let bytes = ran.iter().map(|expert| expert.on_host().0).sum();
        (!ran.is_empty()).then_some(Bytes(bytes))
    }

    /// The expert that the picks of `group` are of.
    fn picked(&self, group: &[Pick]) -> Loose {
        Loose {
            id: group[0].0,
            tokens: group.len(),
            bytes: self.routed.apart(group[0].0),
        }
    }

    /// The bytes a card goes over for the experts of `groups`.
    fn on_card<'g>(&self, groups: impl Iterator<Item = &'g [Pick]>) -> Bytes {
        Bytes(groups.map(|group| self.picked(group).on_card().0).sum())
    }

    /// Which experts of `groups`, the picks of `tokens` tokens, that no card holds are copied over,
    /// into `room` where it is bounded. A single token's are quicker on the host, and an untracked
    /// pass copies only into slots.
    fn sharing(
        &self,
        groups: &[&[Pick]],
        tokens: usize,
        spread: &Spread<'_, 'a>,
        room: Option<Bytes>,
    ) -> Sharing {
        let Some(costs) = spread.costs else {
            return Sharing::default();
        };
        let loose = self.loose(groups, spread);
        // A chunk's rows go to each place apart.
        let anyway = tokens <= EARLY_TOKENS
            && (groups.iter()).any(|group| {
                spread.here(group[0].0).is_none() && spread.other(group[0].0).is_some()
            });
        let row = Bytes(self.width() * size_of::<f32>());
        let (rows, room) = (
            Rows {
                tokens,
                row,
                anyway,
            },
            room.unwrap_or(Bytes(usize::MAX)),
        );
        let beside: Vec<Beside> = (spread.beside.iter())
            .map(|(card, memory)| self.beside(*card, memory.size(), groups, tokens, spread))
            .collect();
        let sharing = costs.share(&loose, rows, room, &beside, Instant::now());
        let held = || {
            let held = groups.iter().copied();
            self.on_card(held.filter(|group| spread.here(group[0].0).is_some()))
        };
        let copied = sharing.over.len();
        let host = || {
            let beside = sharing.beside.iter().map(|(_, ids)| ids);
            let copied: Vec<&Vec<ExpertId>> = iter::once(&sharing.over).chain(beside).collect();
            let kept = (loose.iter())
                .filter(|e| copied.iter().all(|ids| ids.binary_search(&e.id).is_err()));
            Bytes(kept.map(|expert| expert.on_host().0).sum())
        };
        probes::experts_split(tokens, loose.len(), copied, held, || costs.timed(), host);
        sharing
    }

    /// The card at place `card` of `spread`, with `room` for copies, as one that may run some of the experts of
    /// `groups`, the picks of `tokens` tokens, beside those it holds.
    fn beside<'p>(
        &self,
        card: usize,
        room: Bytes,
        groups: &[&[Pick]],
        tokens: usize,
        spread: &Spread<'p, 'a>,
    ) -> Beside<'p> {
        let held = groups.iter().copied();
        let held = held.filter(|group| spread.runs_on(group[0].0) == Some(card));
        let held = self.on_card(held);
        let of = &spread.cards[card];
        Beside {
            card,
            link: &of.link,
            runs: &of.timings(tokens).prices,
            held,
            room,
        }
    }

    /// The outputs `shared` or else of the shared expert for the tokens of `x` on the GPU of
    /// `kernels`, plus the weighted ones of the experts of `groups`: those `coming` onto it after
    /// those of `spread` that run there already, and those still in memory each from a copy of its
    /// own. A chunk has `capacity` picks. The run of those of `spread` is timed now and then, where
    /// they run `alone`. Those that run together do so beside the end of the graph `running`, which may
    /// still write the shared expert's outputs: the host knows their picks, so the tokens are there.
    #[expect(
        clippy::too_many_arguments,
        reason = "the layer's work and where its experts lie"
    )]
    fn run_here(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        shared: Option<Buffer<f32>>,
        groups: &[&[Pick]],
        capacity: usize,
        spread: &Spread,
        coming: Option<&Copies>,
        alone: bool,
        running: Option<Running>,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let tokens = x.len() / self.width();
        let arrives = |id: ExpertId| coming.and_then(|coming| coming.get(id));
        let on = |id: ExpertId| arrives(id).or_else(|| spread.here(id));
        // A chunk's experts on the GPU run together, and so do a single token's in STQ or EXL3.
        let at_once = |expert: &Expert| tokens > 1 || expert.is_in_stq(gpu);
        let (together, rest): (Vec<&[Pick]>, Vec<&[Pick]>) =
            (groups.iter()).partition(|group| on(group[0].0).is_some_and(at_once));
        let run = |groups: &[&[Pick]], out: &mut Outputs| {
            let grouped = |group: &&[Pick]| {
                let matrices = on(group[0].0).and_then(|expert| expert.matrices_on(gpu));
                matrices.is_some_and(|m| m.iter().all(|m| gpu.groups(m)))
            };
            // Matrices that take a launch each run apart from those of a launch for each type.
            let (grouped, others): (Vec<&[Pick]>, Vec<&[Pick]>) =
                groups.iter().partition(|group| grouped(group));
            for groups in [grouped, others].iter().filter(|groups| !groups.is_empty()) {
                self.grouped_on_gpu(kernels, x, groups, capacity, on, out)?;
            }
            Ok::<_, GpuError>(())
        };
        let mut out = Outputs::of(match (shared, &self.shared) {
            (Some(out), _) => out,
            (None, Some(shared)) => shared.alone_on_gpu(kernels, x)?,
            (None, None) => gpu.zeros(x.len())?,
        });
        // The experts copied after routing run last, so the others hide their copies.
        let (arriving, held): (Vec<&[Pick]>, Vec<&[Pick]>) =
            (together.into_iter()).partition(|group| arrives(group[0].0).is_some());
        // A single token's experts on the GPU run together, a launch for each step, where
        // their matrices allow.
        let single = tokens == 1 && together_on(gpu, &rest, on);
        // TODO: have STQ's launch write rows of its own, to run beside the graph too: 8 us of a layer in other types (A40), in STQ not timed.
        let in_stq = |group: &&[Pick]| on(group[0].0).is_some_and(|expert| expert.is_in_stq(gpu));
        let apart = coming.is_none() && !groups.is_empty() && (single || rest.is_empty());
        let running = running.filter(|_| apart && !groups.iter().any(in_stq));
        let timings = (spread.cards.get(spread.here)).filter(|_| alone);
        let timings = timings.map(|card| card.timings(tokens));
        out.beside(kernels, running, |out| {
            self.timed(gpu, timings, &held, || run(&held, out))?;
            if !arriving.is_empty() {
                // Waited for between the calls, as the pool takes back a call's buffers only when
                // their work waits on no other stream between their taking and their freeing.
                gpu.wait_for_copies()?;
                run(&arriving, out)?;
            }
            if single {
                let together = || self.single_grouped_on_gpu(kernels, x, &rest, on, out);
                return self.timed(gpu, timings, &rest, together);
            }
            if rest.is_empty() {
                return Ok(());
            }
            let floats = x.floats().expect("the tokens in f32");
            self.each_on_gpu(kernels, floats, &rest, on, &mut out.rows)
        })?;
        Ok(out.rows)
    }

    /// Runs `work`, which queues the experts of `groups` on `gpu`, timed among `timings` where given.
    fn timed(
        &self,
        gpu: &Gpu,
        timings: Option<&costs::Runs>,
        groups: &[&[Pick]],
        work: impl FnOnce() -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        match timings.filter(|_| !groups.is_empty()) {
            Some(timings) => {
                let bytes = self.on_card(groups.iter().copied());
                timings.time(gpu, Lane::Work, bytes, work)
            }
            None => work(),
        }
    }

    /// Whether products of `tokens` tokens' rows read them in int8 on `gpu`.
    // TODO: let DeepSeek's norms, which ask this alone, write the forms of `Moe::reads`.
    #[must_use]
    pub fn reads_int8(&self, gpu: &Gpu, tokens: usize) -> bool {
        let inner = |id| self.routed.file(ExpertId(id)).inner();
        let routed = (0..self.routed.count()).flat_map(inner);
        let shared = (self.shared.iter()).flat_map(|expert| expert.matrices.inner());
        shared
            .into_iter()
            .any(|weights| weights.takes_int8(gpu, tokens))
            || routed
                .into_iter()
                .filter_map(|m| Some((WeightType::of(m.kind())?, m.cols())))
                .any(|(kind, cols)| gpu.reads_int8(kind, cols, tokens))
    }

    /// The forms in which a pass takes `tokens` tokens' rows on the GPU of `kernels`, where it holds the experts:
    /// what their matrices and the router read, and f32, which the routed experts' launches take beside them.
    pub(crate) fn reads(&self, kernels: &RowKernels, tokens: usize) -> Forms {
        let gpu = kernels.gpu;
        let halves = match self.router.quicker_logits(kernels, tokens) {
            Way::FromF16 => Forms::HALVES,
            _ => Forms::NONE,
        };
        let routing = Forms::FLOATS | halves | self.router.reads(gpu, tokens);
        let shared = self.shared.iter().map(|expert| expert.reads(gpu, tokens));
        let grouped = |&(kind, cols): &_| gpu.grouped_reads(kind, cols, tokens);
        let each = shared.chain(self.routed.inner().iter().map(grouped));
        each.fold(routing, |all, own| all | own)
    }

    /// Adds into `out` the weighted outputs on the GPU of the experts of `groups`, each an
    /// expert's picks, with launches of its own; those `on` gives no copy of are copied there from
    /// memory first.
    fn each_on_gpu<'e>(
        &self,
        kernels: &RowKernels,
        x: &Slice<f32>,
        groups: &[&[Pick]],
        on: impl Fn(ExpertId) -> Option<&'e Expert<'e>>,
        out: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.width();
        let token = |(_, token, _): &Pick| u32::try_from(*token).expect("tokens fit in u32");
        let rows: Vec<u32> = groups.iter().flat_map(|g| g.iter().map(token)).collect();
        let weights: Vec<f32> = groups.iter().flat_map(|g| g.iter().map(|p| p.2)).collect();
        let (rows, weights) = (gpu.upload(&rows)?, gpu.upload(&weights)?);
        let mut copies = groups.iter().map(|group| {
            let id = group[0].0;
            // SAFETY: the experts' memory is the model's, which outlives the copies.
            (on(id).is_none())
                .then(|| unsafe { self.routed.copied(gpu, id) })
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
            let expert = copy.as_ref().or_else(|| on(group[0].0));
            let expert = expert.expect("a copy of each expert");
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
        on: impl Fn(ExpertId) -> Option<&'e Expert<'e>>,
        out: &mut Outputs,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.width();
        assert!(groups.iter().all(|g| g.len() == 1), "a pick an expert");
        let matrices: Vec<Matrices<&GpuMatrix>> = (groups.iter())
            .map(|g| on(g[0].0).and_then(|expert| expert.matrices_on(gpu)))
            .map(|matrices| matrices.expect("an expert on the GPU"))
            .collect();
        // Each inner step's matrices in turn, which read the token's one int8 row.
        let inner: Vec<&GpuMatrix> = steps_in(&matrices).concat();
        let downs: Vec<&GpuMatrix> = matrices.iter().map(|m| m.down).collect();
        let activation = self.routed.activation(groups[0][0].0);
        let (count, hidden) = (groups.len(), inner[0].rows());
        let weights = groups.iter().map(|g| g[0].2);
        let in_order = (0..count).map(|i| u32::try_from(i).expect("picks fit in u32"));
        let taken = Roundings::taken_by(downs.iter().copied());
        let by_pick = (downs.iter().filter(|_| taken.several())).filter_map(|down| down.rounding());
        let weighed = WeighedPicks::of(gpu, weights, by_pick, in_order)?;
        let roundings = Roundings::taken_by(inner.iter().copied());
        let rounded = roundings.each(|rounding| x.int8_rows(gpu, dim, rounding))?;
        // SAFETY: the products write every float before the activation reads it.
        let mut hiddens = unsafe { gpu.unwritten::<f32>(inner.len() * hidden) }?;
        gpu.single_int8_products(&inner, &rounded, 0, &mut hiddens.slice_mut(..))?;
        drop(rounded);
        // Each down reads its expert's int8 row of activations.
        let activated = activated_to_int8(
            kernels,
            &mut hiddens,
            hidden,
            weighed.weights(),
            activation,
            taken,
            weighed.roundings().as_ref(),
            count,
        )?;
        drop(hiddens);
        // SAFETY: the products write every float before the sum reads it.
        let mut products = unsafe { gpu.unwritten::<f32>(count * dim) }?;
        let out_rows = &mut products.slice_mut(..);
        gpu.single_int8_products(&downs, &activated, int8_row_bytes(hidden), out_rows)?;
        drop(activated);
        out.add(kernels, products, weighed, count)
    }

    /// Adds into `out` the weighted outputs of the experts on the GPU of `groups`, each an
    /// expert's picks, with a launch for each step and type of matrix or, where a type has none, for
    /// each matrix, in buffers for `capacity` picks.
    fn grouped_on_gpu<'e>(
        &self,
        kernels: &RowKernels,
        x: GpuTokens,
        groups: &[&[Pick]],
        capacity: usize,
        on: impl Fn(ExpertId) -> Option<&'e Expert<'e>>,
        out: &mut Outputs,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.width();
        let tokens = x.len() / dim;
        let matrices: Vec<Matrices<&GpuMatrix>> = (groups.iter())
            .map(|g| on(g[0].0).and_then(|expert| expert.matrices_on(gpu)))
            .map(|matrices| matrices.expect("an expert on the GPU"))
            .collect();
        let activation = self.routed.activation(groups[0][0].0);
        let floats = x.floats().expect("tokens in f32");
        let picks = PicksByExpert::of(groups);
        // TODO: time the steps below against this on the card that runs them, for yas to pick the sooner.
        if let Activation::SwiGlu { limit } = activation
            && (matrices.iter()).all(|m| m.iter().all(|matrix| matrix.is_in_stq()))
        {
            return picks.run_in_stq(gpu, &matrices, limit, floats, &mut out.rows);
        }
        let (spans, count) = (&picks.spans, picks.rows.len());
        let capacity = capacity.max(count);
        let downs: Vec<&GpuMatrix> = matrices.iter().map(|m| m.down).collect();
        let hidden = matrices[0].down.cols();
        let steps = steps_in(&matrices);
        let inner = steps.concat();
        let roundings = Roundings::taken_by(inner.iter().copied());
        let form = |step: &Vec<&GpuMatrix>| form_of_step(gpu, step, tokens, roundings);
        let forms: Vec<(Form, bool)> = steps.iter().map(form).collect();
        let any = |form| forms.iter().any(|&(taken, _)| taken == form);
        let converted = ((any(Form::Half) || any(Form::Fp8)) && x.halves().is_none())
            .then(|| gpu.halved(&floats.slice(..), floats.len()))
            .transpose()?;
        let half = x.halves().or(converted.as_deref());
        let in_fp8 = (half.filter(|_| any(Form::Fp8)))
            .map(|half| gpu.rows_in_fp8(&half.slice(..), dim, tokens))
            .transpose()?;
        let rounded = (any(Form::Int8(roundings)))
            .then(|| roundings.each(|rounding| x.int8_rows(gpu, dim, rounding)))
            .transpose()?;
        // A step's matrices and their products after another's, in one launch for each type where
        // all steps read the tokens alike.
        // TODO: an expert's gate and up one after the other, for yas to time against all gates first.
        let alike = forms.iter().all(|form| *form == forms[0]);
        let at_once = if alike { steps.len() } else { 1 } * groups.len();
        let inner_spans: Vec<(usize, usize)> = (0..steps.len())
            .flat_map(|step| {
                spans
                    .iter()
                    .map(move |&(first, n)| (step * count + first, n))
            })
            .collect();
        let mut inner_rows = List::of_words();
        for _ in &steps {
            inner_rows.extend_from_slice(&picks.rows);
        }
        // TODO: ask for these before the routes are back: the calls take 17 ms of Flash-Next's read of 7,161 tokens (A40, traced).
        // Buffers of one size whatever the count, so the pool takes back the same blocks, each
        // let go once read.
        // SAFETY: the products write the first `count` rows of each step; only those are read.
        let mut hiddens = unsafe { gpu.unwritten::<f32>(steps.len() * capacity * hidden) }?;
        let form = gpu.form(&downs, tokens);
        let by_pick = roundings_by_pick(form, &downs, spans);
        let mut squared = match forms[..] {
            [(Form::Int8(_), false)] => {
                let (from, to) = ((&inner[..], &picks), (form, by_pick.clone()));
                Squared::of(gpu, activation, from, to, (capacity, hidden))?
            }
            _ => None,
        };
        let each = inner.chunks(at_once).zip(inner_spans.chunks(at_once));
        for ((matrices, spans), &(form, few)) in each.zip(&forms) {
            let (listed, out) = (Some(&inner_rows[..]), &mut hiddens);
            match (form, half, &rounded) {
                (Form::Fp8, ..) => {
                    let x = in_fp8.as_ref().expect("the tokens in FP8");
                    gpu.grouped_fp8_products(matrices, spans, x, listed, out)?;
                }
                (Form::Half, Some(x), _) => {
                    gpu.grouped_half_products(matrices, spans, x, listed, out)?;
                }
                (Form::Int8(_), _, Some(x)) if few => {
                    gpu.few_grouped_products(matrices, spans, x, listed, out)?;
                }
                (Form::Int8(_), _, Some(x)) => match &mut squared {
                    Some(squared) => squared.multiply(gpu, (matrices, spans), x, listed, out)?,
                    None => gpu.grouped_products(matrices, spans, x, listed, out)?,
                },
                _ => gpu.each_product(matrices, spans, floats, listed, out)?,
            }
        }
        drop((converted, rounded, in_fp8));
        // The GPU runs the products above while the host lists what is read after them.
        let (order, per_token) = picks.by_token(TokenCount::of(tokens));
        let order = order.iter().copied();
        let (activated, weighed) = if let Some(squared) = squared {
            let activated = squared.finish(kernels, &mut hiddens, hidden)?;
            (activated, WeighedPicks::of(gpu, [], [], order)?)
        } else {
            let weights = picks.weights.iter().copied();
            let weighed = WeighedPicks::of(gpu, weights, by_pick, order)?;
            let hiddens = &mut hiddens;
            let activated = activated_rows(
                kernels, hiddens, hidden, &weighed, activation, form, capacity,
            )?;
            (activated, weighed)
        };
        drop(hiddens);
        // SAFETY: the products write the first `count` rows; only those are read.
        let mut products = unsafe { gpu.unwritten::<f32>(capacity * dim) }?;
        gpu.grouped(&downs, spans, &activated, None, &mut products)?;
        drop(activated);
        out.add(kernels, products, weighed, per_token)
    }

    /// Adds into `out` the weighted outputs of the experts of `groups`, each an expert's picks,
    /// for their tokens of `x`, those of the other cards of `spread` first, then the host's in the
    /// groups' order: a token's row of `x` and of `out` is the one `row` gives. The crew starts on
    /// the host's while the calling thread runs `beside` and then queues the cards' work; gives what
    /// `beside` gives, and how long the host's took.
    ///
    /// # Errors
    ///
    /// Those of `x` and `beside`, and [`GpuError::Driver`] when a card cannot do the work.
    fn add_routed<'x, R>(
        &self,
        groups: &[&[Pick]],
        x: Inputs<'x>,
        row: impl Fn(usize) -> usize + Sync,
        out: Sums,
        spread: &Spread<'_, 'a>,
        beside: impl FnOnce() -> Result<R, GpuError>,
    ) -> Result<(R, Duration), GpuError> {
        let dim = self.width();
        let at = |token: usize| row(token) * dim..(row(token) + 1) * dim;
        // A single token's row is read where it lies, sparing a slow copy across cores.
        let rows = |x: &'x [f32], group: &[Pick]| -> Cow<'x, [f32]> {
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
        let in_memory = |id| (self.routed.in_memory(id)).expect("an expert on no card in memory");
        let held: Vec<_> = (groups.iter())
            .filter(|group| spread.other(group[0].0).is_none())
            .map(|group| (*group, in_memory(group[0].0)))
            .collect();
        // With every expert on the host the crew adds up their products too.
        // TODO: let the crew add another card's sums too: 0.2 ms less of a drafted DeepSeek pass of 30 (calculated).
        let whole = !held.is_empty() && held.len() == groups.len();
        let (out, fresh) = match out {
            Sums::Onto(out) => (out, false),
            Sums::Over(out) => (out, true),
        };
        let adds = if whole {
            adds_of(&held, &row, dim, out, fresh)
        } else {
            if fresh {
                out.fill(0.0);
            }
            Vec::new()
        };
        let ran = self.run_in_memory(x, &rows, &held, adds, || {
            Ok::<_, GpuError>((beside()?, self.queue_others(spread, groups, x, &row)?))
        })?;
        let (took, (value, queued)) = (ran.took, ran.beside?);
        if whole {
            return Ok((value, took));
        }
        // Behind the host's experts or another card's, the wait would not be the trip's.
        let alone = held.is_empty() && queued.len() == 1;
        let rows = out.len() / dim;
        for queued in queued {
            let Queued { tokens, sums, .. } = queued;
            let sums = sums.read()?;
            if alone && !queued.waits {
                (queued.card).came_back(rows, queued.bytes, queued.began.elapsed());
            }
            for (token, sums) in tokens.iter().zip(sums.chunks_exact(dim)) {
                for (out, sum) in out[at(*token)].iter_mut().zip(sums) {
                    *out += sum;
                }
            }
        }
        for ((group, _), products) in held.iter().zip(ran.products) {
            let tokens = group.len();
            for (i, (_, token, _)) in group.iter().enumerate() {
                let out = &mut out[at(*token)];
                for (out, y) in out.iter_mut().zip(products[i..].iter().step_by(tokens)) {
                    *out += y;
                }
            }
        }
        Ok((value, took))
    }

    /// Queues on each other card of `spread` the weighted outputs of the experts of `groups` it is
    /// the first to run, together, for their tokens' rows of `x`, a token's row the one `row` gives,
    /// and their sums' way back.
    fn queue_others<'c>(
        &self,
        spread: &Spread<'c, 'a>,
        groups: &[&[Pick]],
        x: Inputs,
        row: &impl Fn(usize) -> usize,
    ) -> Result<Vec<Queued<'c, 'a>>, GpuError> {
        let dim = self.width();
        let mut queued = Vec::new();
        for (c, card) in spread.others_placed() {
            let here = |group: &&&[Pick]| {
                (spread.other(group[0].0)).is_some_and(|first| ptr::eq(first, card))
            };
            let here: Vec<&[Pick]> = groups.iter().filter(here).copied().collect();
            if here.is_empty() {
                continue;
            }
            let picks = here.iter().copied().flatten();
            let mut tokens: Vec<usize> = picks.map(|(_, token, _)| *token).collect();
            tokens.sort_unstable();
            tokens.dedup();
            let (x, began) = (x.read()?, Instant::now());
            let inputs = card
                .gpu
                .upload_filled(tokens.len() * dim, |to: &mut [f32]| {
                    for (to, &token) in to.chunks_exact_mut(dim).zip(&tokens) {
                        to.copy_from_slice(&x[row(token) * dim..(row(token) + 1) * dim]);
                    }
                })?;
            let at = |token| tokens.binary_search(&token).expect("a row for each token");
            let came = spread
                .came
                .and_then(|came| Some((came.copies(c), came.end_on(c)?)));
            let waits = match came {
                Some((_, end)) => !end.reached()?,
                None => false,
            };
            if let Some((_, end)) = came {
                card.gpu.work_waits_for(end)?;
            }
            let on = Spread {
                ahead: came.map(|(copies, _)| copies),
                ..Spread::on(card, spread.row)
            };
            let sums = self.queue_on(&on, &inputs, &here, None, at)?;
            queued.push(Queued {
                card,
                waits,
                bytes: self.on_card(here.iter().copied()),
                began,
                tokens,
                sums,
            });
        }
        Ok(queued)
    }

    /// Queues on the card of `here`, which holds the experts of `groups` or gets them as `coming`, their weighted
    /// outputs for the rows `inputs`, a token's the one `at` gives, and their sums' way back.
    fn queue_on(
        &self,
        here: &Spread<'_, 'a>,
        inputs: &Buffer<f32>,
        groups: &[&[Pick]],
        coming: Option<&Copies>,
        at: impl Fn(usize) -> usize,
    ) -> Result<Download<'a, f32>, GpuError> {
        let mut picks = List::of_picks();
        for group in groups {
            picks.extend(
                group
                    .iter()
                    .map(|&(id, token, weight)| (id, at(token), weight)),
            );
        }
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        let card = &here.cards[here.here];
        // TODO: sum the first picks from zero in their launch: a fill less, 2.6 us of a layer with experts there (A40, calculated).
        let mut sums = card.gpu.zeros(inputs.len())?;
        let dim = self.width();
        let hidden = self.routed.file(groups[0][0].0).down.cols();
        let in_stq = |group: &&[Pick]| {
            let coming = coming.and_then(|coming| coming.get(group[0].0));
            let expert = coming.or_else(|| here.here(group[0].0));
            expert.is_some_and(|expert| expert.is_in_stq(card.gpu))
        };
        let in_stq = groups.iter().any(in_stq);
        let most = picks_at_once(inputs.len() / dim, (dim, hidden), in_stq);
        for groups in runs_of(&groups, most) {
            let capacity = groups.iter().map(|group| group.len()).sum();
            sums = self.run_here(
                &card.kernels,
                inputs.into(),
                Some(sums),
                groups,
                capacity,
                here,
                coming,
                true,
                None,
            )?;
        }
        card.gpu.queue_download(&sums)
    }

    /// Runs the experts `held` in memory on their `rows` of `x`, then `adds`, as one job beside `beside`.
    ///
    /// # Errors
    ///
    /// Those of `x`, once `beside` ran.
    fn run_in_memory<'x, R>(
        &self,
        x: Inputs<'x>,
        rows: &(impl Fn(&'x [f32], &[Pick]) -> Cow<'x, [f32]> + Sync),
        held: &[(&[Pick], Matrices<Matrix>)],
        adds: Vec<Add>,
        beside: impl FnOnce() -> R,
    ) -> Result<InMemory<R>, GpuError> {
        if held.is_empty() {
            return Ok(InMemory::none(beside()));
        }
        // TODO: read the next layer's likely ones ahead: 0.4 ms a token less on long DeepSeek prompts with drafts, 0.3 more on short.
        let landed = Landed::of(x);
        let added = !adds.is_empty();
        let mut steps = steps_of(held);
        let is_down = |step: &&Step| matches!(step, Step::Down { .. });
        let downs = Left::of(steps.iter().filter(is_down).count());
        let adding = Left::of(adds.len());
        steps.extend(adds.into_iter().map(Step::Add));
        let (inputs, hidden) = (
            unset::<Cow<[f32]>>(held.len()),
            unset::<Vec<f32>>(held.len()),
        );
        let prepared = unset::<(Tokens, Option<Tokens>)>(held.len());
        // Chunks of a block of inner rows where the down takes its input in blocks, else one chunk.
        let inner_chunks = unset::<(RowChunks, Option<Q8Blocks>)>(held.len());
        let down_tokens = unset::<Tokens>(held.len());
        let runs = Runs::of(held);
        let mut kept = PRODUCTS.take();
        let outs = products_in(&mut kept, held);
        let job = Steps::default();
        let task = |step: Step| {
            job.run(|| {
                let Some(x) = landed.rows(&job, matches!(step, Step::Prepare(0))) else {
                    return;
                };
                match step {
                    Step::Prepare(e) => {
                        let (group, matrices) = &held[e];
                        let (first, up) = (&matrices.inner()[0], matrices.inner().get(1));
                        let x = inputs[e].get_or_init(|| rows(x, group));
                        let up = up.filter(|up| !up.reads_as(first));
                        // TODO: round this input in blocks too, as the down's; one thread does it whole.
                        let _ = prepared[e].set((first.prepare(x), up.map(|up| up.prepare(x))));
                        let tokens = TokenCount::of(group.len());
                        let blocks = matrices.down.prepared_in_blocks(tokens);
                        let rows = first.rows();
                        let chunk = if blocks.is_some() { BLOCK } else { rows };
                        let _ = inner_chunks[e].set((RowChunks::new(rows, chunk), blocks));
                    }
                    Step::Inner { expert: e, rows } => {
                        let (group, matrices) = &held[e];
                        let (tokens, up_tokens) = job.wait(&prepared[e], spin_loop);
                        let inner = InnerRows {
                            matrices,
                            tokens: [tokens, up_tokens.as_ref().unwrap_or(tokens)],
                            group,
                            activation: self.routed.activation(group[0].0),
                            outs: &outs[e],
                        };
                        // The task that completes a chunk prepares it as the down's input.
                        let (chunks, blocks) = job.wait(&inner_chunks[e], spin_loop);
                        let complete = |chunk| {
                            let tokens = inner.tokens_of(chunk, blocks.as_ref(), &hidden[e]);
                            if let Some(tokens) = tokens {
                                let _ = down_tokens[e].set(tokens);
                            }
                        };
                        let written = |rows| chunks.written(rows, complete);
                        inner.run(rows, runs.inner(e), written);
                    }
                    Step::Down { expert: e, rows } => {
                        let tokens = job.wait(&down_tokens[e], spin_loop);
                        down_rows(&held[e].1.down, rows, tokens, runs.down(e), &outs[e][1]);
                        downs.one_done();
                    }
                    Step::Add(add) => {
                        job.wait(&downs.done, spin_loop);
                        add.run(held, &outs);
                        adding.one_done();
                    }
                }
            });
        };
        let (total_rows, cols, tokens, bytes) = traced(held);
        probes::matrix_start(total_rows, cols, tokens, bytes);
        let beside = crew().for_each_beside(steps, task, beside);
        probes::matrix_done(total_rows);
        let products = if added {
            Vec::new()
        } else {
            downs_in(&mut kept, held)
        };
        if kept.len() <= KEPT_PRODUCTS.max(KEPT_OVER * products_of(held)) {
            PRODUCTS.set(kept);
        }
        let began = landed.since()?;
        #[cfg(feature = "glados-program")]
        program::host_ran(began);
        let ended = adding.done.into_inner().or(downs.done.into_inner());
        let took = ended.expect("every step ran").duration_since(began);
        Ok(InMemory {
            products,
            beside,
            took,
        })
    }
}

/// Whether a single token's experts of `groups`, each an expert's pick, run together on `gpu`:
/// all there with one activation, each step's matrices ones that [`Gpu::single_int8_products`] takes.
fn together_on<'e>(
    gpu: &Gpu,
    groups: &[&[Pick]],
    on: impl Fn(ExpertId) -> Option<&'e Expert<'e>>,
) -> bool {
    let experts = groups.iter().map(|group| on(group[0].0));
    let Some(experts) = experts.collect::<Option<Vec<&Expert>>>() else {
        return false;
    };
    let Some(matrices) = (experts.iter())
        .map(|expert| expert.matrices_on(gpu))
        .collect::<Option<Vec<Matrices<&GpuMatrix>>>>()
    else {
        return false;
    };
    let alike = |expert: &&Expert| expert.activation == experts[0].activation;
    let downs: Vec<&GpuMatrix> = matrices.iter().map(|m| m.down).collect();
    let mut steps = steps_in(&matrices).into_iter().chain([downs]);
    experts.iter().all(alike) && steps.all(|step| gpu.multiplies_singles(&step))
}

/// The form in which the matrices of an inner `step` take the rows of `tokens` tokens, int8 in all of `roundings`, and
/// whether the few-token kernels outrun the others, as most experts then read one token.
fn form_of_step(
    gpu: &Gpu,
    step: &[&GpuMatrix],
    tokens: usize,
    roundings: Roundings,
) -> (Form, bool) {
    let few = step.iter().all(|m| gpu.takes_few(m, tokens));
    match gpu.form(step, tokens) {
        _ if few => (Form::Int8(roundings), true),
        Form::Int8(_) => (Form::Int8(roundings), false),
        form => (form, false),
    }
}

/// The inner matrices of `matrices`, an expert's each, by what they do: the gates, then the ups.
fn steps_in<'m>(matrices: &[Matrices<&'m GpuMatrix>]) -> Vec<Vec<&'m GpuMatrix>> {
    (0..matrices.first().map_or(0, |m| m.inner().len()))
        .map(|step| matrices.iter().map(|m| m.inner()[step]).collect())
        .collect()
}

/// GPU memory that a token's picks take while they run: `used` experts of `hidden` activations, for
/// rows `dim` wide, some of them `in_stq` or none.
pub(crate) fn token_bytes(dim: usize, hidden: usize, used: usize, in_stq: bool) -> usize {
    let floats = |count: usize| count * size_of::<f32>();
    let each = if in_stq {
        // The gate and the up run together, the down after them.
        let inner = 2 * (stq_product_bytes(hidden, dim) + floats(hidden));
        let down = floats(hidden) + stq_product_bytes(dim, hidden) + floats(dim);
        inner.max(down)
    } else {
        floats(2 * hidden + dim) + int8_row_bytes(hidden)
    };
    used * each
}

/// The most picks that a GPU which runs only experts runs at once in the [`SPARE`] memory it has beside them, for the
/// rows of `tokens` tokens: picks of experts of `hidden` activations, for rows `dim` wide, some `in_stq` or none.
fn picks_at_once(tokens: usize, (dim, hidden): (usize, usize), in_stq: bool) -> usize {
    SPARE.0.saturating_sub(SLACK.0 + rows_bytes(tokens, dim)) / token_bytes(dim, hidden, 1, in_stq)
}

/// GPU memory that the rows of `tokens` tokens take on a GPU which runs only experts: as they come, as the experts
/// read them, and their sums.
fn rows_bytes(tokens: usize, dim: usize) -> usize {
    tokens * 3 * dim * size_of::<f32>()
}

/// What a pass of `tokens` tokens takes of a GPU that runs only experts where they pick no others: `used` each of
/// `hidden` activations, for rows `dim` wide, some `in_stq` or none.
fn pass_beside(tokens: usize, (dim, hidden): (usize, usize), used: usize, in_stq: bool) -> Bytes {
    let picks = tokens * token_bytes(dim, hidden, used, in_stq);
    Bytes(SLACK.0 + rows_bytes(tokens, dim) + picks)
}

/// The experts of `groups` in runs of at most `most` picks, one with more alone, in their order.
fn runs_of<'g, 'p>(
    mut groups: &'g [&'p [Pick]],
    most: usize,
) -> impl Iterator<Item = &'g [&'p [Pick]]> {
    std::iter::from_fn(move || {
        let mut picks = 0;
        let fits = |group: &&&[Pick]| {
            picks += group.len();
            picks <= most
        };
        let count = groups.iter().take_while(fits).count().max(1);
        let (run, rest) = groups.split_at_checked(count)?;
        groups = rest;
        Some(run)
    })
}

/// The expert of each of `groups` and how many tokens picked it.
fn picked_of(groups: &[&[Pick]]) -> Vec<Picked> {
    let picked = |group: &&[Pick]| Picked {
        expert: group[0].0,
        tokens: Picks(u32::try_from(group.len()).unwrap_or(u32::MAX)),
        first: FirstTokens::of(group.iter().map(|pick| pick.1)),
    };
    groups.iter().map(picked).collect()
}

/// `count` values yet to be set.
fn unset<T>(count: usize) -> Vec<OnceLock<T>> {
    (0..count).map(|_| OnceLock::new()).collect()
}

/// A step of the crew job of the experts held in memory.
enum Step<'o> {
    /// An expert's input, prepared for its inner matrices.
    Prepare(usize),
    /// An expert's inner products of `rows`, activated as its down's input.
    Inner { expert: usize, rows: Range<usize> },
    /// An expert's down products of `rows`.
    Down { expert: usize, rows: Range<usize> },
    /// The sums of some of a token's floats, once every down product is there.
    Add(Add<'o>),
}

/// The fewest floats of a token that one step of a crew job adds up.
const ADDED: usize = 256;

/// How many of a token's `dim` floats a step adds up, for `tokens` tokens in about `tasks` steps.
fn added_at_once(dim: usize, tokens: TokenCount, tasks: Tasks) -> usize {
    let steps = tasks.0.div_ceil(tokens.0.max(1) as usize);
    dim.div_ceil(steps).max(ADDED)
}

/// The products to add into some of a token's floats.
struct Add<'o> {
    out: &'o mut [f32],
    /// Which of the token's floats `out` starts at.
    first: usize,
    /// The token's experts, each by its place in the job and the token's among its tokens.
    places: Arc<[(usize, usize)]>,
    /// Whether the sums start from zero, whatever `out` holds.
    fresh: bool,
}

impl Add<'_> {
    /// Adds the down products `outs` of the experts `held`, in the experts' order.
    fn run(self, held: &[(&[Pick], Matrices<Matrix>)], outs: &[[Floats; 2]]) {
        if self.fresh {
            self.out.fill(0.0);
        }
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

/// The steps that add up the products of `held` in `out`, a token's `dim` floats in the row `row` gives.
fn adds_of<'o>(
    held: &[(&[Pick], Matrices<Matrix>)],
    row: &impl Fn(usize) -> usize,
    dim: usize,
    out: &'o mut [f32],
    fresh: bool,
) -> Vec<Add<'o>> {
    let tokens = out.len() / dim;
    let mut places = vec![Vec::new(); tokens];
    for (expert, (group, _)) in held.iter().enumerate() {
        for (i, (_, token, _)) in group.iter().enumerate() {
            places[row(*token)].push((expert, i));
        }
    }
    let at_once = added_at_once(dim, TokenCount::of(tokens), tasks());
    let mut adds = Vec::with_capacity(tokens * dim.div_ceil(at_once));
    for (places, out) in places.into_iter().zip(out.chunks_mut(dim)) {
        let places: Arc<[_]> = places.into();
        for (i, out) in out.chunks_mut(at_once).enumerate() {
            let (first, places) = (i * at_once, places.clone());
            adds.push(Add {
                out,
                first,
                places,
                fresh,
            });
        }
    }
    adds
}

/// The one of the inner `matrices` whose rows are cut for all: one that is finished in runs, where there is any.
fn inner_cut<'m, 'a>(matrices: &'m Matrices<Matrix<'a>>) -> &'m Matrix<'a> {
    let inner = matrices.inner();
    let in_runs = inner.iter().find(|matrix| matrix.finished().is_some());
    in_runs.unwrap_or(&inner[0])
}

/// The inner rows and the down rows of each expert that wait for the last of their run's sums.
struct Runs(Vec<[Option<RowChunks>; 2]>);

impl Runs {
    /// Those of the experts `held`, an empty list where every matrix gives its products at once, so that a pass
    /// pays for them only where it uses them.
    fn of(held: &[(&[Pick], Matrices<Matrix>)]) -> Self {
        let mut matrices = held.iter().flat_map(|(_, matrices)| matrices.iter());
        if matrices.all(|matrix| matrix.finished().is_none()) {
            return Self(Vec::new());
        }
        let runs = |matrix: &Matrix| Some(RowChunks::new(matrix.rows(), matrix.finished()?));
        let runs = held.iter().map(|(_, m)| [inner_cut(m), &m.down].map(runs));
        Self(runs.collect())
    }

    fn inner(&self, expert: usize) -> Option<&RowChunks> {
        self.0.get(expert)?[0].as_ref()
    }

    fn down(&self, expert: usize) -> Option<&RowChunks> {
        self.0.get(expert)?[1].as_ref()
    }
}

/// The steps of the job of the experts `held` in memory, each expert's inner rows before any
/// down rows.
fn steps_of<'o>(held: &[(&[Pick], Matrices<Matrix>)]) -> Vec<Step<'o>> {
    let tokens = |group: &[Pick]| TokenCount::of(group.len());
    let all = (held.iter()).flat_map(|(group, m)| m.iter().map(|m| (*m, tokens(group))));
    let split = Split::new(all);
    let mut steps: Vec<Step> = (0..held.len()).map(Step::Prepare).collect();
    // A task's limits count one inner matrix: with the other beside it, it reads about twice as much.
    let inners: Vec<_> = (held.iter().map(|(group, m)| (*inner_cut(m), tokens(group)))).collect();
    let downs: Vec<_> = (held.iter().map(|(group, m)| (m.down, tokens(group)))).collect();
    let inner = |(expert, rows)| Step::Inner { expert, rows };
    let down = |(expert, rows)| Step::Down { expert, rows };
    // TODO: gate and up in STQ as steps of their own, each with its tokens: a lone expert waits less.
    steps.extend(split.cut(&inners).into_iter().map(inner));
    steps.extend(split.cut(&downs).into_iter().map(down));
    steps
}

/// The rows, columns of the first matrix, tokens and bytes of the matrices of experts `held`
/// in memory, as the tracing shows them.
fn traced(held: &[(&[Pick], Matrices<Matrix>)]) -> (usize, usize, usize, usize) {
    let all = || {
        held.iter()
            .flat_map(|(group, m)| m.iter().map(|m| (*m, group.len())))
    };
    let rows = all().map(|(m, _)| m.rows()).sum();
    let tokens = all().map(|(_, tokens)| tokens).sum();
    let bytes = all().map(|(m, _)| m.size().0).sum();
    (rows, held[0].1.down.rows(), tokens, bytes)
}

/// Writes the [sums](Matrix::sums) of `rows` of `matrix` with `tokens` into `out`.
fn multiply_rows(matrix: &Matrix, rows: Range<usize>, tokens: &Tokens, out: &Floats) {
    let (first, count) = (rows.start, rows.len());
    let per_row = out.len() / matrix.rows();
    probes::rows_start(first, count, count * matrix.size().0 / matrix.rows());
    SCRATCH.with_borrow_mut(|[products, _]| {
        products.clear();
        products.resize(count * per_row, 0.0);
        matrix.sums(first, tokens, products);
        out.write(first * per_row, products);
    });
    probes::rows_done(first);
}

/// Writes the products of `rows` of `down` with `tokens` into `out`, those of a run with the last of its sums where
/// `runs` wait for them.
fn down_rows(
    down: &Matrix,
    rows: Range<usize>,
    tokens: &Tokens,
    runs: Option<&RowChunks>,
    out: &Floats,
) {
    multiply_rows(down, rows.clone(), tokens, out);
    let Some(runs) = runs else { return };
    let tokens = out.len() / down.rows();
    runs.written(rows, |run| {
        SCRATCH.with_borrow_mut(|[products, _]| {
            out.read_into(run.start * tokens..run.end * tokens, products);
            down.finish(run.start, tokens, products);
            out.write(run.start * tokens, products);
        });
    });
}

/// What the tasks of an expert's inner rows share.
struct InnerRows<'s> {
    matrices: &'s Matrices<Matrix<'s>>,
    /// Those of each inner matrix.
    tokens: [&'s Tokens<'s>; 2],
    /// The expert's picks, a token each.
    group: &'s [Pick],
    activation: Activation,
    /// The expert's [`products`].
    outs: &'s [Floats<'s>; 2],
}

impl InnerRows<'_> {
    /// Writes the products of `rows`, activated and weighted by their picks, those of a run with the last of its
    /// sums where `runs` wait for them, and calls `written` with the rows that are there.
    fn run(
        &self,
        rows: Range<usize>,
        runs: Option<&RowChunks>,
        mut written: impl FnMut(Range<usize>),
    ) {
        let Some(runs) = runs else {
            self.multiply(rows.clone());
            return written(rows);
        };
        let matrices = self.matrices.inner().iter().zip(self.tokens);
        for (at, (matrix, tokens)) in matrices.enumerate() {
            multiply_rows(matrix, rows.clone(), tokens, &self.sums(at));
        }
        runs.written(rows, |run| {
            self.finish(run.clone());
            written(run);
        });
    }

    fn multiply(&self, rows: Range<usize>) {
        let (first, count) = (rows.start, rows.len());
        let row_bytes = |matrix: &Matrix| matrix.size().0 / matrix.rows();
        let bytes = count * self.matrices.inner().iter().map(row_bytes).sum::<usize>();
        probes::rows_start(first, count, bytes);
        SCRATCH.with_borrow_mut(|scratch| {
            let matrices = self.matrices.inner().iter().zip(self.tokens);
            for ((matrix, tokens), products) in matrices.zip(&mut *scratch) {
                products.clear();
                products.resize(count * self.group.len(), 0.0);
                matrix.products(first, tokens, products);
            }
            self.activate(first, scratch);
        });
        probes::rows_done(first);
    }

    /// Makes the sums of the run `rows` their products.
    fn finish(&self, rows: Range<usize>) {
        let tokens = self.group.len();
        SCRATCH.with_borrow_mut(|scratch| {
            let matrices = self.matrices.inner().iter().zip(&mut *scratch);
            for (at, (matrix, products)) in matrices.enumerate() {
                let sums = self.sums(at);
                sums.read_into(rows.start * tokens..rows.end * tokens, products);
                matrix.finish(rows.start, tokens, products);
            }
            self.activate(rows.start, scratch);
        });
    }

    /// The sums of inner matrix `at`: the activated products take the place of the first one's.
    fn sums(&self, at: usize) -> Floats<'_> {
        let len = self.matrices.down.cols() * self.group.len();
        Floats(&self.outs[0].0[at * len..][..len])
    }

    /// Writes the activated `products` of each matrix's rows from `first` on.
    fn activate(&self, first: usize, [products, ups]: &mut [Vec<f32>; 2]) {
        let weights = self.group.iter().map(|(_, _, weight)| *weight);
        self.activation.apply_by_row(products, ups, weights);
        self.outs[0].write(first * self.group.len(), products);
    }

    /// The tokens that the down matrix multiplies, once the activated products of the last chunk are written, of which
    /// `chunk` is one: rounded into `blocks` chunk by chunk, or prepared whole from `hidden`.
    fn tokens_of<'h>(
        &self,
        chunk: Range<usize>,
        blocks: Option<&Q8Blocks>,
        hidden: &'h OnceLock<Vec<f32>>,
    ) -> Option<Tokens<'h>> {
        let tokens = self.group.len();
        let by_row = self.outs[0].read(chunk.start * tokens..chunk.end * tokens);
        let h = by_token(&by_row, chunk.len(), tokens);
        match blocks {
            Some(blocks) => {
                let rounded = blocks.round(chunk.start / BLOCK, &h);
                rounded.map(Tokens::Quantized)
            }
            None => Some(self.matrices.down.prepare(hidden.get_or_init(|| h))),
        }
    }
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

    /// The floats `at`.
    fn read(&self, at: Range<usize>) -> Vec<f32> {
        let mut values = Vec::new();
        self.read_into(at, &mut values);
        values
    }

    /// Has `values` hold the floats `at`.
    fn read_into(&self, at: Range<usize>, values: &mut Vec<f32>) {
        values.clear();
        let floats = self.0[at].iter();
        values.extend(floats.map(|value| f32::from_bits(value.load(Ordering::Relaxed))));
    }
}

/// How many activated products, with the sums of the other inner matrix behind them where the inner ones are
/// finished in runs, and how many down products an expert held in memory has for its tokens.
fn products((group, matrices): &(&[Pick], Matrices<Matrix>)) -> [usize; 2] {
    let in_runs = inner_cut(matrices).finished().is_some();
    let inner = if in_runs { matrices.inner().len() } else { 1 };
    let down = &matrices.down;
    [inner * down.cols(), down.rows()].map(|rows| rows * group.len())
}

/// How many products the experts `held` have in all.
fn products_of(held: &[(&[Pick], Matrices<Matrix>)]) -> usize {
    held.iter().flat_map(products).sum()
}

/// Places in `kept`, which grows to hold them, for the [`products`] of each of the experts `held`.
fn products_in<'k>(
    kept: &'k mut Vec<AtomicU32>,
    held: &[(&[Pick], Matrices<Matrix>)],
) -> Vec<[Floats<'k>; 2]> {
    let len = products_of(held);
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
fn downs_in(kept: &mut [AtomicU32], held: &[(&[Pick], Matrices<Matrix>)]) -> Vec<Vec<f32>> {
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
// TODO: hold both numbers in 32 bits, half the bytes to sort: at most 3 ms less of Qwen4-35B's read of 7,172 tokens.
type Pick = (ExpertId, usize, f32);

/// Every token's picks of `routes`, a token's together, the tokens in order.
fn each_pick(routes: &[Vec<Choice>]) -> impl Iterator<Item = Pick> + Clone {
    (routes.iter().enumerate()).flat_map(|(token, choices)| {
        (choices.iter()).map(move |choice| (choice.expert, token, choice.weight))
    })
}
