//! How a pass runs through the layers of a model, whatever model it is of.

pub mod family;
pub mod length;
pub mod reach;

use crate::experts::Moe;
use crate::experts::guessed::{EARLIEST, Foreseen};
use crate::experts::limits::STEP_TOKENS;
use crate::experts::places::Held;
use crate::gpu::{Buffer, Choice, Gpu, GpuError, Graph};
use crate::lookup::LookedUp;
use crate::pass::reach::Reach;
use crate::rows::Lifted;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The experts that a router picks for a few tokens, each token's together, and their weights, on the pass's card.
pub type Foretold = (Buffer<u32>, Buffer<f32>);

/// The layers of a model in a pass on a GPU, which [`run`] takes through them.
pub trait Layers<'a> {
    /// A layer queued up to its routes.
    type Started;

    /// How many there are.
    fn count(&self) -> usize;

    /// The routed experts of `layer`.
    fn moe(&self, layer: usize) -> &Moe<'a>;

    /// How many of the pass's last tokens run through `layer`.
    fn reach(&self, layer: usize) -> Reach;

    /// Whether a fork lasts through most of each layer, so that all others there run in turn while one runs aside at a time.
    fn within_a_fork(&self) -> bool;

    /// Queues what comes before `layer` once the one before it is queued whole, on the rows it looked
    /// up where it has a table.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    fn ready(&mut self, layer: usize, looked_up: &mut LookedUp) -> Result<(), GpuError>;

    /// Queues the work of `layer` that waits for no routes, all of it where none does, `after` the one
    /// before it where the rest of that one is still to be queued.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    fn start(
        &mut self,
        layer: usize,
        after: Option<&Self::Started>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Self::Started, GpuError>;

    /// The experts that the router of `layer` picks for a few tokens by the streams' rows as they are once the layer before it
    /// is started, under the bonus of `lifted` where there is one, and their weights; none where the model does not tell.
    /// Where that layer started its picks by [`Held::beside_picks`], this waits for no work it queued since.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    fn foresee(
        &mut self,
        _layer: usize,
        _lifted: Option<&Lifted>,
    ) -> Result<Option<Foretold>, GpuError> {
        Ok(None)
    }

    /// Queues the rest of `layer` after the work `started`, once its routes are back.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    fn finish(
        &mut self,
        layer: usize,
        started: Self::Started,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError>;

    /// Queues what of `layer` later passes read, without its experts.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    fn keep(&mut self, layer: usize) -> Result<(), GpuError>;
}

/// What came of launches of a long pass that were to run by themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zeros {
    Ran,
    /// No pass so long has any that are timed that way.
    NoReads,
    /// The GPU had no room for a pass so long.
    NoRoom,
}

/// Each layer's work up to its routes, captured, for passes of each count of a few tokens.
#[derive(Debug)]
pub struct Graphs(Vec<Mutex<Vec<Graph>>>);

impl Graphs {
    /// For a model of `layers` layers.
    #[must_use]
    pub fn new(layers: usize) -> Self {
        let each = || Mutex::new((0..layers).map(|_| Graph::default()).collect());
        Self((0..STEP_TOKENS).map(|_| each()).collect())
    }

    /// Drops all of them.
    pub fn clear(&self) {
        for of in &self.0 {
            let mut graphs = of.lock().unwrap_or_else(PoisonError::into_inner);
            graphs
                .iter_mut()
                .for_each(|graph| *graph = Graph::default());
        }
    }

    /// Each layer's for a pass of `tokens` tokens.
    ///
    /// # Panics
    ///
    /// When `tokens` is none or more than [`STEP_TOKENS`].
    pub fn of(&self, tokens: usize) -> MutexGuard<'_, Vec<Graph>> {
        self.0[tokens - 1]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Takes a pass on `gpu` through `layers`, up to the last whose output is read and what later passes
/// read of the one after it, the experts where `held` has them. With `graphs`, each layer's work up to its routes goes into its graph while
/// the one before waits for its own, and is launched once that one is queued whole.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
pub fn run<'a, L: Layers<'a>>(
    gpu: &Gpu,
    layers: &mut L,
    looked_up: &mut LookedUp,
    held: &mut Held<'_, 'a>,
    graphs: Option<&mut Vec<Graph>>,
) -> Result<(), GpuError> {
    // The first layer is queued as it is, so that the GPU starts at once.
    // TODO: time it captured too: up to 0.35% less of Qwen4-35B's passes without drafts, 0.4% more of those with (A40).
    let mut graphs = graphs.into_iter().flatten().skip(1);
    let mut captured = None;
    // TODO: a layer in at most 3 launches, the next weights loading across their ends: at most 0.9 ms of Mistral 5 Nano's 9.79 a token (A40, calculated).
    for layer in 0..layers.count() {
        let reach = layers.reach(layer);
        if reach.tokens == 0 {
            break;
        }
        held.enter(Some(layers.moe(layer)))?;
        looked_up.copy(layer)?;
        // A large pass's streamed experts are copied a layer ahead, beside the work before them.
        held.copy_ahead(layers.moe(layer), reach.experts)?;
        layers.ready(layer, looked_up)?;
        if reach.experts == 0 {
            gpu.gets_work()?;
            return layers.keep(layer);
        }
        let started = if let Some((started, graph)) = captured.take() {
            held.launch(layers.moe(layer), reach.experts, graph)?;
            started
        } else {
            gpu.gets_work()?;
            let router = layers.moe(layer).router().matrix_on(gpu);
            let (choice, within) = (router.map(Choice::forked_work), layers.within_a_fork());
            let start = || start(layers, layer, None, held);
            gpu.forking(choice, reach.tokens, within, start)?
        };
        // The link is idle until the layer's routes are back.
        let next = (layer + 1 < layers.count()).then(|| layers.moe(layer + 1));
        held.copy_guessed(layers.moe(layer), next)?;
        gpu.has_all_work()?;
        // A layer whose experts still move is queued once they are there.
        let ahead = layer + 1 < layers.count()
            && held.captures(layers.moe(layer + 1), layers.reach(layer + 1).experts);
        if let Some(graph) = graphs.next().filter(|_| ahead) {
            // Its copies go on other queues, which a capture does not take in.
            held.keep_up()?;
            let work = || start(layers, layer + 1, Some(&started), held);
            captured = Some((gpu.capture(graph, work)?, graph));
        }
        // Their copies go over while the layer waits for its other places.
        if layer + 1 < layers.count() {
            held.announce(layers.moe(layer + 1), layers.reach(layer + 1).experts);
        }
        gpu.gets_work()?;
        layers.finish(layer, started, held)?;
        gpu.has_all_work()?;
        // The next table's rows go over before the next layer's experts, which would hold them up.
        looked_up.copy(layer + 1)?;
        // Queued after the layer's uploads, which would otherwise wait behind the copy.
        if layer + 1 < layers.count() {
            held.copy_ahead(layers.moe(layer + 1), layers.reach(layer + 1).experts)?;
        }
    }
    held.enter(None)?;
    gpu.gets_work()
}

/// Queues the work of `layer` that waits for no routes, as [`Layers::start`] does, and what its rows tell of the picks of the
/// next ones, where copies ahead of those may save the host some.
fn start<'a, L: Layers<'a>>(
    layers: &mut L,
    layer: usize,
    after: Option<&L::Started>,
    held: &mut Held<'_, 'a>,
) -> Result<L::Started, GpuError> {
    let started = layers.start(layer, after, held)?;
    let sent = held.picks_sent();
    let earliest = if held.guesses_early() { EARLIEST } else { 1 };
    let guessed: Vec<(usize, Option<Lifted>)> = (1..=earliest)
        .filter(|early| {
            let next = layer + early;
            next < layers.count()
                && (layers.reach(layer).foretells(layers.reach(next)))
                    .is_some_and(|tokens| held.guesses(layers.moe(next), tokens))
        })
        .map(|early| (early, held.lifted(layers.moe(layer + early))))
        .collect();
    if !guessed.is_empty() {
        held.beside_sent(sent, || {
            let mut foreseen = Vec::new();
            for (early, lifted) in guessed {
                let Some((ids, weights)) = layers.foresee(layer + early, lifted.as_ref())? else {
                    continue;
                };
                let moe = layers.moe(layer + early);
                foreseen.push(Foreseen {
                    run: moe.run(),
                    used: moe.router().used(),
                    early,
                    ids,
                    weights,
                });
            }
            Ok(foreseen)
        })?;
    }
    Ok(started)
}
