//! How a pass runs through the layers of a model, whatever model it is of.

pub mod family;
pub mod length;
pub mod reach;

use crate::experts::Moe;
use crate::experts::limits::STEP_TOKENS;
use crate::experts::places::Held;
use crate::gpu::{Choice, Gpu, GpuError, Graph};
use crate::lookup::LookedUp;
use crate::pass::reach::Reach;
#[cfg(feature = "glados-program")]
use crate::program;
use std::sync::{Mutex, MutexGuard, PoisonError};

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
            return layers.keep(layer);
        }
        let started = if let Some((started, graph)) = captured.take() {
            // TODO: launch it early, behind a word the host sets: 0.2 ms less of a drafted DeepSeek pass of 30 (A40, calculated).
            held.launch(layers.moe(layer), reach.experts, graph)?;
            started
        } else {
            let router = layers.moe(layer).router().matrix_on(gpu);
            let (choice, within) = (router.map(Choice::forked_work), layers.within_a_fork());
            let start = || layers.start(layer, None, held);
            gpu.forking(choice, reach.tokens, within, start)?
        };
        #[cfg(feature = "glados-program")]
        program::queued(gpu);
        // A layer whose experts still move is queued once they are there.
        let ahead = layer + 1 < layers.count()
            && held.captures(layers.moe(layer + 1), layers.reach(layer + 1).experts);
        if let Some(graph) = graphs.next().filter(|_| ahead) {
            // Its copies go on other queues, which a capture does not take in.
            held.keep_up()?;
            let work = || layers.start(layer + 1, Some(&started), held);
            captured = Some((gpu.capture(graph, work)?, graph));
        }
        // Their copies go over while the layer waits for its other places.
        if layer + 1 < layers.count() {
            held.announce(layers.moe(layer + 1), layers.reach(layer + 1).experts);
        }
        layers.finish(layer, started, held)?;
        // The next table's rows go over before the next layer's experts, which would hold them up.
        looked_up.copy(layer + 1)?;
        // Queued after the layer's uploads, which would otherwise wait behind the copy.
        if layer + 1 < layers.count() {
            held.copy_ahead(layers.moe(layer + 1), layers.reach(layer + 1).experts)?;
        }
    }
    held.enter(None)
}
