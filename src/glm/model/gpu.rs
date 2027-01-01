//! Passes of [`Model`] on the GPU that runs its layers.

use super::{Feed, Layer, Model};
use crate::attention::AttentionKernels;
use crate::attention::latent::LatentKernels;
use crate::experts::limits::LENT_AHEAD;
use crate::experts::places::{Blocks, Held, Lending};
use crate::experts::table::Picking;
use crate::experts::{Early, Expert, Moe, STEP_TOKENS};
use crate::glm::attention::Run;
use crate::glm::attention::gpu::{self, Kernels, Lists, Norms};
use crate::glm::config::{Config, LayerRun};
use crate::glm::gate::GateOnGpu;
use crate::glm::load::Next;
use crate::glm::memory::{self, LayerRows, Sequence};
use crate::gpu::{Buffer, Bytes, Formed, Forms, Gpu, GpuError};
use crate::index::IndexKernels;
use crate::logits::{Logits, Needs};
use crate::lookup::{self, LookedUp};
use crate::nemochonk::streams::{Read, TokenStreams, Write};
use crate::pass::reach::{Reach, Rows, reaches};
use crate::pass::{self, Foretold, Graphs, Layers};
use crate::probes;
use crate::quant::Rounding;
use crate::rows::{Lifted, RowKernels};
use crate::sequence::STEP;
use crate::tokens::{Position, TokenId};
use std::ops::Range;

/// What the model has on the GPU that runs its layers, beside its matrices.
pub(super) struct OnGpu<'a> {
    pub gpu: &'a Gpu,
    pub kernels: Kernels<'a>,
    /// Those of each layer, a next-token layer's the last.
    layers: Vec<LayerOnGpu>,
    gates: Vec<GateOnGpu>,
    pub next: Option<NextOnGpu>,
    /// How the head reads what the last layer leaves.
    pub head: Read,
    /// Adds an update to a token's row.
    add: Write,
    /// The tokens of the pass that the GPU was to keep room for.
    pub pass: usize,
    /// What passes and conversations have of the GPU's memory together.
    pub room: Bytes,
    /// Each layer's work up to its routes, captured.
    pub graphs: Graphs,
}

/// The norms that the next-token layer has beside a layer's own.
pub(super) struct NextOnGpu {
    /// Those of its pairs: of a token's embedding, and of the trunk's row before it.
    pub pair: [Buffer<f32>; 2],
    /// How the head reads what it gives.
    pub head: Read,
}

/// How a layer reads its tokens.
struct LayerOnGpu {
    attention: Read,
    norms: Norms,
    feed: Read,
}

impl<'a> OnGpu<'a> {
    /// What a model of `config` has on `gpu`: the `norms` before its head and those of `layers`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it, or has no kernels for the model's sizes.
    pub fn new(
        gpu: &'a Gpu,
        config: &Config,
        layers: &[Layer],
        gates: &[crate::glm::gate::Gate],
        norm: &[f32],
        next: Option<&Next>,
    ) -> Result<Self, GpuError> {
        let sizes = &config.attention;
        GpuError::unless(gpu::takes(sizes), format_args!("attention of {sizes:?}"))?;
        RowKernels::routes(config.moe.experts, config.moe.used)?;
        let read = |norm: &[f32]| {
            Ok::<_, GpuError>(Read {
                weights: gpu.upload(&[1.0])?,
                norm: gpu.upload(norm)?,
                eps: config.norm_eps,
            })
        };
        let each = |layer: &Layer| {
            Ok(LayerOnGpu {
                attention: read(&layer.attention_norm)?,
                norms: layer.attention.norms_on(gpu)?,
                feed: read(&layer.feed_norm)?,
            })
        };
        let on = |next: &Next| {
            Ok::<_, GpuError>(NextOnGpu {
                pair: [gpu.upload(&next.enorm)?, gpu.upload(&next.hnorm)?],
                head: read(&next.norm)?,
            })
        };
        Ok(Self {
            gpu,
            kernels: Kernels {
                rows: RowKernels::new(gpu)?,
                attention: AttentionKernels::new(gpu)?,
                latent: LatentKernels::new(gpu)?,
                index: IndexKernels::new(gpu)?,
            },
            layers: layers.iter().map(each).collect::<Result<_, GpuError>>()?,
            gates: gates
                .iter()
                .map(|gate| gate.on(gpu))
                .collect::<Result<_, _>>()?,
            next: next.map(on).transpose()?,
            head: read(norm)?,
            add: Write(gpu.upload(&[1.0, 1.0])?),
            pass: 0,
            room: Bytes(0),
            graphs: Graphs::new(config.routed().count()),
        })
    }

    /// What the places are told of the passes it runs.
    pub fn blocks(&self, config: &Config) -> Blocks<'a> {
        let lengths = memory::lengths(config, self.pass);
        Blocks {
            gpu: self.gpu,
            pass: lengths.longest(0, config.context),
            dim: config.dim,
            looked_up: 0,
            room: lengths.room(),
            unused: lengths.unused(1, LENT_AHEAD),
            foresees: true,
        }
    }
}

impl<'a> Model<'a> {
    /// Runs `tokens` after those of `sequence` on the GPU of `on_gpu`, in as few passes as fit; the logits after its
    /// `rows`, as far as `needs` says.
    pub(super) fn forward_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        needs: Needs,
    ) -> Result<Vec<Logits>, GpuError> {
        let few = tokens.len() <= STEP;
        if !few {
            on_gpu.gpu.free_spare();
        }
        let mut logits = Vec::new();
        let mut rest = tokens;
        while !rest.is_empty() {
            let lengths = self.lengths_on(on_gpu);
            let next = lengths.next_pass((on_gpu.gpu, &self.places), sequence, rest.len())?;
            assert!(next > 0, "the sequence fits the context");
            let (pass, after) = rest.split_at(next);
            logits.extend(self.pass(on_gpu, pass, sequence, rows, after.len(), needs)?);
            rest = after;
        }
        Ok(logits)
    }

    /// Readies the experts of `rows` for a pass of `tokens` tokens of `sequence` on the GPU of `on_gpu`.
    pub(super) fn hold(
        &self,
        on_gpu: &OnGpu<'a>,
        rows: Range<usize>,
        tokens: usize,
        sequence: &mut Sequence,
    ) -> Result<Held<'_, 'a>, GpuError> {
        let lengths = self.lengths_on(on_gpu);
        let lending = Lending {
            room: sequence.stays(tokens),
            unused: &mut |beside| lengths.free_beside(on_gpu.gpu, sequence, beside),
        };
        let places = &self.places;
        let mut held = places.pass(Some(on_gpu.gpu), rows.clone(), tokens, Some(lending))?;
        if tokens <= STEP_TOKENS {
            let runs = self.config.routed().chain(self.config.next_run());
            let runs = runs.skip(rows.start).take(rows.len());
            held.ready(runs.map(|run| self.moe(run)))?;
        }
        Ok(held)
    }

    /// The routed experts of `run`.
    fn moe(&self, LayerRun { layer, again }: LayerRun) -> &Moe<'a> {
        let Feed::Routed {
            moe, again: second, ..
        } = &self.layers[layer].feed
        else {
            unreachable!("a layer with experts");
        };
        second.as_ref().filter(|_| again).unwrap_or(moe)
    }

    /// Runs the pass `tokens`, `ahead` more of the prompt after them, on the GPU of `on_gpu`; the logits after its `rows`,
    /// none where more of the prompt follows and only the last are read.
    fn pass(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        ahead: usize,
        needs: Needs,
    ) -> Result<Vec<Logits>, GpuError> {
        let (gpu, kernels, count) = (on_gpu.gpu, &on_gpu.kernels.rows, tokens.len());
        let few = count <= STEP_TOKENS;
        let mut held = self.hold(on_gpu, self.rows(), count, sequence)?;
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = few.then(|| unsafe { gpu.untracked() });
        self.catch_up(on_gpu, sequence)?;
        sequence.begin(Some(gpu), tokens, rows == Rows::Each)?;
        let start = sequence.next();
        let x =
            lookup::embeddings_on_gpu(gpu, &self.embedding.matrix(), sequence.entering(tokens))?;
        // Uploaded before a graph captures the work that reads them.
        kernels.ones(count)?;
        let captures = few && gpu.captures();
        let mut graphs = captures.then(|| on_gpu.graphs.of(count));
        let order: Vec<LayerRun> = self.config.order().collect();
        let read_after = Rows::read_after(rows == Rows::Each, self.next.is_some());
        let reaches = reaches(&self.config.keeps(), read_after, count, ahead);
        let kept = &mut sequence.parts_mut().layers;
        let mut pass = Pass::new(self, on_gpu, (&order, reaches), (x, start), kept);
        let mut none = LookedUp::new(gpu, held.lane(), []);
        pass::run(gpu, &mut pass, &mut none, &mut held, graphs.as_deref_mut())?;
        let after = Position::after(start.0 as usize + count);
        let silent = ahead > 0 && rows == Rows::Last;
        if silent && self.next.is_none() {
            held.end()?;
            sequence.read_to(after);
            return Ok(Vec::new());
        }
        pass.end_round(order.len())?;
        if silent {
            let x = pass.streams.settled(kernels)?;
            self.keep_for_next(on_gpu, tokens, &x, None, sequence, false)?;
            held.end()?;
            sequence.read_to(after);
            return Ok(Vec::new());
        }
        probes::head_start();
        let x = pass.streams.settled(kernels)?;
        let first = rows.first(count);
        let read = gpu.suffix(&x, first * self.config.dim)?;
        let whole = first == 0 && self.next.is_some();
        let kept = if whole { Forms::FLOATS } else { Forms::NONE };
        let forms = self.head.reads(gpu, count - first) | kept;
        let read = on_gpu.head.of(kernels, &read, forms)?;
        let logits = self.head.apply_on_gpu(gpu, read.tokens())?;
        // The logits go over while the host readies the experts for the next pass.
        let logits = kernels.queue_logits(&logits, count - first, needs)?;
        // Queued behind the logits, as only later tokens wait for it.
        let normed = whole.then(|| read.floats());
        let back = rows == Rows::Each && few && count > 1;
        self.keep_for_next(on_gpu, tokens, &x, normed, sequence, back)?;
        held.end()?;
        sequence.read_to(after);
        let logits = logits.read()?;
        probes::head_done();
        Ok(logits)
    }

    /// By layer, the last run of `order` that attends over the rows it picked.
    fn last_read(&self, order: &[LayerRun]) -> Vec<usize> {
        let mut last = vec![0; self.layers.len()];
        for (at, run) in order.iter().enumerate() {
            last[self.config.picked_by(run.layer)] = at;
        }
        last
    }
}

/// A layer queued up to its routes: its routed experts' work.
pub(super) enum Waiting<'g> {
    /// The routes on their way to the host, and the rows the experts run.
    Routed { early: Early<'g>, x: Box<Formed> },
    /// The picks of a few tokens, of which the GPU runs those it holds by itself, the shared expert's output, and the rows
    /// the experts run.
    Picked {
        picking: Picking<'g>,
        shared: Buffer<f32>,
        x: Box<Formed>,
    },
}

/// A pass through the layers of `model` on the GPU of `on_gpu`.
pub(super) struct Pass<'p, 'a> {
    model: &'p Model<'a>,
    on_gpu: &'p OnGpu<'a>,
    /// The layers in its order, and how many without experts come first.
    order: &'p [LayerRun],
    dense: usize,
    /// By layer, the last of them that attends over the rows it picked.
    last_read: Vec<usize>,
    /// By place in the order, how many tokens run through it.
    reaches: Vec<Reach>,
    /// Where it starts.
    start: Position,
    /// By layer, what the conversation keeps.
    rows: &'p mut [LayerRows],
    lists: Lists,
    /// The tokens as they were before the round of layers that is under way.
    before: Option<Buffer<f32>>,
    pub streams: TokenStreams<'p>,
}

impl<'p, 'a> Pass<'p, 'a> {
    /// The pass of the tokens `x`, which stand from `start` on, through the layers of `order` as far as its reaches say, for
    /// a conversation that keeps `rows`.
    pub fn new(
        model: &'p Model<'a>,
        on_gpu: &'p OnGpu<'a>,
        (order, reaches): (&'p [LayerRun], Vec<Reach>),
        (x, start): (Buffer<f32>, Position),
        rows: &'p mut [LayerRows],
    ) -> Self {
        let layers = &model.layers;
        let dense = |run: &&LayerRun| matches!(layers[run.layer].feed, Feed::Dense(_));
        Self {
            model,
            on_gpu,
            dense: order.iter().take_while(dense).count(),
            last_read: model.last_read(order),
            order,
            reaches,
            start,
            rows,
            lists: Lists::new(layers.len()),
            before: None,
            streams: TokenStreams::new(x, model.config.dim),
        }
    }

    /// Whether a round of layers ends before place `at` of the order or begins there.
    fn turns(&self, at: usize) -> bool {
        self.model.config.looped.as_ref().is_some_and(|looped| {
            let layer = |at: usize| self.order.get(at).map(|run| run.layer);
            layer(at).is_some_and(|layer| looped.begins(layer))
                || at
                    .checked_sub(1)
                    .and_then(layer)
                    .is_some_and(|layer| looped.ends(layer))
        })
    }

    /// Makes the write that waits where a round turns before place `at` of the order: the layer there may be captured
    /// before the turn, and leaves a write of its own waiting.
    fn settle_for_turn(&mut self, at: usize) -> Result<(), GpuError> {
        if self.turns(at) {
            self.streams.settle(&self.on_gpu.kernels.rows)?;
        }
        Ok(())
    }

    /// Ends the round of layers under way, where one ends before place `at` of the order.
    fn end_round(&mut self, at: usize) -> Result<(), GpuError> {
        let kernels = &self.on_gpu.kernels.rows;
        let ran = at.checked_sub(1).map(|ran| self.order[ran]);
        let looped = self.model.config.looped.as_ref();
        let ended = ran.filter(|run| looped.is_some_and(|looped| looped.ends(run.layer)));
        if let Some(run) = ended {
            let before = self.before.take().expect("a round that began");
            let gate = &self.on_gpu.gates[usize::from(run.again)];
            gate.keep_shares(kernels, &before, self.streams.made())?;
        }
        Ok(())
    }

    /// Ends the round of layers before place `at` of the order, and begins one that starts there.
    fn turn(&mut self, at: usize) -> Result<(), GpuError> {
        self.end_round(at)?;
        let (gpu, looped) = (self.on_gpu.gpu, self.model.config.looped.as_ref());
        if looped.is_some_and(|looped| looped.begins(self.order[at].layer)) {
            self.before = Some(gpu.suffix(self.streams.made(), 0)?);
        }
        Ok(())
    }

    /// Runs the attention of the layer at place `at` of the order.
    fn attend(&mut self, at: usize) -> Result<Buffer<f32>, GpuError> {
        let LayerRun { layer, again } = self.order[at];
        let (kernels, on_gpu) = (&self.on_gpu.kernels, &self.on_gpu.layers[layer]);
        let attention = &self.model.layers[layer].attention;
        let tokens = self.streams.tokens();
        probes::mixer_start(c"attention", layer, tokens);
        let forms = attention.reads(self.on_gpu.gpu, again, self.start, tokens);
        let x = self.streams.read(&kernels.rows, &on_gpu.attention, forms)?;
        let picked_by = self.model.config.picked_by(layer);
        let run = Run {
            picked_by,
            again,
            rows: &mut self.rows[layer],
            picks: &mut self.lists,
        };
        let out = attention.forward_on_gpu(kernels, &on_gpu.norms, x.tokens(), self.start, run)?;
        if self.last_read[picked_by] == at {
            self.lists.drop_of(picked_by);
        }
        probes::mixer_done(layer);
        Ok(out)
    }

    /// Adds `update`, and the rows `beside` it, to the tokens.
    fn add(&mut self, update: Buffer<f32>, beside: Option<Buffer<f32>>) -> Result<(), GpuError> {
        let kernels = &self.on_gpu.kernels.rows;
        self.streams
            .write(kernels, update, beside, &self.on_gpu.add)
    }

    /// Runs the layer without experts at place `at` of the order.
    fn run_dense(&mut self, at: usize) -> Result<(), GpuError> {
        let layer = self.order[at].layer;
        let Feed::Dense(network) = &self.model.layers[layer].feed else {
            unreachable!("a layer without experts");
        };
        let attended = self.attend(at)?;
        self.add(attended, None)?;
        let rows = &self.on_gpu.kernels.rows;
        let forms = network.reads(rows.gpu, self.streams.tokens());
        let x = self
            .streams
            .read(rows, &self.on_gpu.layers[layer].feed, forms)?;
        let update = network.alone_on_gpu(rows, x.tokens())?;
        self.add(update, None)?;
        self.settle_for_turn(at + 1)
    }

    /// The experts of the run at place `at` of the order, and the shared one of its layer.
    fn experts(&self, at: usize) -> (&'p Moe<'a>, &'p Expert<'a>) {
        let run = self.order[at];
        let Feed::Routed { shared, .. } = &self.model.layers[run.layer].feed else {
            unreachable!("a layer with experts");
        };
        (self.model.moe(run), shared)
    }

    /// Queues the experts of the run at place `at` of the order as far as they wait for no routes.
    fn start_experts(&mut self, at: usize, held: &Held<'_, 'a>) -> Result<Waiting<'a>, GpuError> {
        let (moe, shared) = self.experts(at);
        let (gpu, rows, tokens) = (
            self.on_gpu.gpu,
            &self.on_gpu.kernels.rows,
            self.streams.tokens(),
        );
        let picks = held.picks_here(moe, tokens);
        let reads = if picks {
            Forms::int8(Rounding::Plain) | moe.router().reads(gpu, tokens)
        } else {
            moe.reads(rows, tokens)
        };
        let forms = reads | shared.reads(gpu, tokens) | Forms::FLOATS;
        let layer = self.order[at].layer;
        probes::moe_start(layer, tokens);
        let x = self
            .streams
            .read(rows, &self.on_gpu.layers[layer].feed, forms)?;
        let run_shared = || shared.alone_on_gpu(rows, x.tokens());
        if picks {
            let lifted = held.lifted(moe);
            let (shared, picking) = held.beside_picks(moe, run_shared, || {
                let (ids, weights) =
                    (moe.router()).pick_on_gpu(rows, x.tokens(), lifted.as_ref())?;
                held.start_picks(moe, x.tokens(), (&ids, &weights))
            })?;
            let x = Box::new(x);
            return Ok(Waiting::Picked { picking, shared, x });
        }
        let mut early = held.start(moe, x.tokens(), x.tokens())?;
        // The shared expert runs while the host waits for the routes.
        early.add_to(run_shared()?);
        let x = Box::new(x);
        Ok(Waiting::Routed { early, x })
    }

    /// The rest of the run at place `at` of the order after the work `waiting`.
    fn gather(
        &mut self,
        at: usize,
        waiting: Waiting<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let (moe, _) = self.experts(at);
        let (update, picked) = match waiting {
            Waiting::Routed { early, x } => (held.finish(moe, x.tokens(), early)?, None),
            Waiting::Picked { picking, shared, x } => {
                let picked = held.finish_picks(moe, picking, x.tokens())?;
                (shared, Some(picked))
            }
        };
        self.add(update, picked)?;
        self.settle_for_turn(at + 1)?;
        probes::moe_done(self.order[at].layer);
        Ok(())
    }
}

impl<'a> Layers<'a> for Pass<'_, 'a> {
    /// What is left of a layer, nothing where it waits for no routes.
    type Started = Option<Waiting<'a>>;

    fn count(&self) -> usize {
        self.order.len() - self.dense
    }

    fn moe(&self, row: usize) -> &Moe<'a> {
        self.model.moe(self.order[self.dense + row])
    }

    fn reach(&self, row: usize) -> Reach {
        self.reaches[self.dense + row]
    }

    fn within_a_fork(&self) -> bool {
        false
    }

    /// Runs the layers without experts before the first, and what a round of layers ends and begins with.
    fn ready(&mut self, row: usize, _: &mut LookedUp) -> Result<(), GpuError> {
        if row == 0 {
            for at in 0..self.dense {
                self.run_dense(at)?;
            }
        }
        self.turn(self.dense + row)
    }

    fn start(
        &mut self,
        row: usize,
        after: Option<&Self::Started>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Self::Started, GpuError> {
        // A layer that waits for its routes writes to the tokens after this one's work is captured.
        let ahead = after.is_some_and(Option::is_some);
        self.streams.write_at_once(ahead);
        let at = self.dense + row;
        let attended = self.attend(at)?;
        self.add(attended, None)?;
        let waiting = self.start_experts(at, held)?;
        let waits = match &waiting {
            Waiting::Routed { .. } => true,
            Waiting::Picked { picking, .. } => picking.waits(),
        };
        if waits {
            return Ok(Some(waiting));
        }
        self.gather(at, waiting, held)?;
        Ok(None)
    }

    fn foresee(
        &mut self,
        row: usize,
        lifted: Option<&Lifted>,
    ) -> Result<Option<Foretold>, GpuError> {
        let at = self.dense + row;
        let (gpu, rows) = (self.on_gpu.gpu, &self.on_gpu.kernels.rows);
        let (router, feed) = (
            self.experts(at).0.router(),
            &self.on_gpu.layers[self.order[at].layer].feed,
        );
        let forms = router.reads(gpu, self.streams.tokens()) | Forms::FLOATS;
        let x = self.streams.read(rows, feed, forms)?;
        router.pick_on_gpu(rows, x.tokens(), lifted).map(Some)
    }

    fn finish(
        &mut self,
        row: usize,
        started: Self::Started,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        if let Some(waiting) = started {
            self.gather(self.dense + row, waiting, held)?;
        }
        // The work captured ahead is launched next, so what is queued from here on runs in its order.
        self.streams.write_at_once(false);
        Ok(())
    }

    fn keep(&mut self, row: usize) -> Result<(), GpuError> {
        let LayerRun { layer, again } = self.order[self.dense + row];
        let (kernels, on_gpu) = (&self.on_gpu.kernels, &self.on_gpu.layers[layer]);
        let attention = &self.model.layers[layer].attention;
        let tokens = self.streams.tokens();
        probes::mixer_start(c"attention", layer, tokens);
        let forms = attention.keep_reads(self.on_gpu.gpu, again, tokens);
        let x = self.streams.read(&kernels.rows, &on_gpu.attention, forms)?;
        let (norms, rows) = (&on_gpu.norms, &mut self.rows[layer]);
        attention.keep_on_gpu(kernels, norms, x.tokens(), self.start, again, rows)?;
        probes::mixer_done(layer);
        Ok(())
    }
}
