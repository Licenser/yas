//! Passes of [`Model`] on the GPU that runs its layers.

use super::{Feed, Handout, Layer, Model, Sublayer};
use crate::attention::AttentionKernels;
use crate::attention::at::{Standing, Stands};
use crate::attention::latent::LatentKernels;
use crate::experts::limits::LENT_AHEAD;
use crate::experts::places::{Blocks, Held, Lending};
use crate::experts::table::Picking;
use crate::experts::{Early, STEP_TOKENS};
use crate::gated_streams::{GatedStreams, WriteGates};
use crate::gpu::{Buffer, Bytes, Forms, Gpu, GpuError};
use crate::hy::attention::gpu::{self, Constants, Kernels};
use crate::hy::config::Config;
use crate::hy::memory::{self, LayerRows, Sequence};
use crate::index::IndexKernels;
use crate::logits::{Logits, Needs};
use crate::lookup::{self, LookedUp};
use crate::ngram::Hashes;
use crate::pass::reach::{Reach, Rows, reaches};
use crate::pass::{self, Foretold, Graphs, Layers};
use crate::probes;
use crate::rows::{Lifted, Norm, RowKernels};
use crate::sequence::STEP;
use crate::stream_parts::COPIES;
use crate::tokens::{Position, TokenId};

/// What the model has on the GPU that runs its layers, beside its matrices.
pub(super) struct OnGpu<'a> {
    pub gpu: &'a Gpu,
    kernels: Kernels<'a>,
    layers: Vec<LayerOnGpu>,
    /// The norm before the head.
    norm: Buffer<f32>,
    /// The numbers from none on, by which a few tokens' picked experts are summed in order.
    in_order: Buffer<u32>,
    /// The tokens of the pass that the GPU was to keep room for.
    pub pass: usize,
    /// What passes and conversations have of the GPU's memory together.
    pub room: Bytes,
    /// Each layer's work up to its routes, captured.
    pub graphs: Graphs,
}

/// The norms of a layer and what its attention adds.
struct LayerOnGpu {
    attention: NormsOnGpu,
    constants: Constants,
    feed: NormsOnGpu,
}

/// The norms of what a sublayer reads and of what it gives.
struct NormsOnGpu {
    before: Buffer<f32>,
    after: Buffer<f32>,
}

impl Sublayer<'_> {
    fn norms_on(&self, gpu: &Gpu) -> Result<NormsOnGpu, GpuError> {
        Ok(NormsOnGpu {
            before: gpu.upload(&self.before)?,
            after: gpu.upload(&self.after)?,
        })
    }
}

impl<'a> OnGpu<'a> {
    /// What a model of `config` has on `gpu`: the `norm` before its head and what is beside the matrices of `layers`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold it, or has no kernels for the model's sizes.
    pub fn new(
        gpu: &'a Gpu,
        config: &Config,
        layers: &[Layer],
        norm: &[f32],
    ) -> Result<Self, GpuError> {
        let (sizes, indexer, copies) = (&config.attention, &config.indexer, config.hyper.copies);
        let takes = gpu::takes(sizes, indexer);
        GpuError::unless(takes, format_args!("attention of {sizes:?}, {indexer:?}"))?;
        GpuError::unless(copies == COPIES, format_args!("{copies} streams a token"))?;
        RowKernels::routes(config.moe.experts, config.moe.used)?;
        let latent = LatentKernels::new(gpu)?;
        (config.layers.iter()).try_for_each(|layer| latent.takes(layer.heads))?;
        let each = |layer: &Layer| {
            Ok(LayerOnGpu {
                attention: layer.around_attention.norms_on(gpu)?,
                constants: layer.attention.constants_on(gpu)?,
                feed: layer.around_feed.norms_on(gpu)?,
            })
        };
        let picks = STEP_TOKENS * config.moe.used;
        let in_order: Vec<u32> = (0..).take(picks).collect();
        Ok(Self {
            gpu,
            kernels: Kernels {
                rows: RowKernels::new(gpu)?,
                attention: AttentionKernels::new(gpu)?,
                latent,
                index: IndexKernels::new(gpu)?,
            },
            layers: layers.iter().map(each).collect::<Result<_, GpuError>>()?,
            norm: gpu.upload(norm)?,
            in_order: gpu.upload(&in_order)?,
            pass: 0,
            room: Bytes(0),
            graphs: Graphs::new(config.layers.len() - config.dense()),
        })
    }

    /// What the places are told of the passes it runs, whose layers look up rows of at most `looked_up` floats a token.
    pub fn blocks(&self, config: &Config, looked_up: usize) -> Blocks<'a> {
        let lengths = memory::lengths(config, self.pass);
        Blocks {
            gpu: self.gpu,
            pass: lengths.longest(0, config.context),
            dim: config.dim,
            looked_up,
            room: lengths.room(),
            unused: lengths.unused(1, LENT_AHEAD),
            foresees: true,
        }
    }
}

impl<'a> Model<'a> {
    /// Runs `tokens` after those of `sequence` on the GPU of `on_gpu`, in as few passes as fit; the logits after its
    /// `rows`, as far as `needs` says, and what the last pass leaves at them where a drafter reads the layers `targets`.
    pub(super) fn forward_on_gpu(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        needs: Needs,
        targets: &[usize],
    ) -> Result<(Vec<Logits>, Option<Handout>), GpuError> {
        if tokens.len() > STEP {
            on_gpu.gpu.free_spare();
        }
        let (mut logits, mut out) = (Vec::new(), None);
        let mut rest = tokens;
        while !rest.is_empty() {
            let lengths = self.lengths_on(on_gpu);
            let next = lengths.next_pass((on_gpu.gpu, &self.places), sequence, rest.len())?;
            assert!(next > 0, "the sequence fits the context");
            let (pass, after) = rest.split_at(next);
            let (read, left) =
                self.pass(on_gpu, pass, sequence, rows, after.len(), needs, targets)?;
            logits.extend(read);
            (rest, out) = (after, left);
        }
        Ok((logits, out))
    }

    /// Readies the experts for a pass of `tokens` tokens of `sequence` on the GPU of `on_gpu`.
    fn hold(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: usize,
        sequence: &mut Sequence,
    ) -> Result<Held<'_, 'a>, GpuError> {
        let lengths = self.lengths_on(on_gpu);
        let lending = Lending {
            room: sequence.stays(tokens),
            unused: &mut |beside| lengths.free_beside(on_gpu.gpu, sequence, beside),
        };
        let mut held = (self.places).pass(Some(on_gpu.gpu), self.rows(), tokens, Some(lending))?;
        if tokens <= STEP_TOKENS {
            held.ready(self.layers.iter().filter_map(Layer::experts))?;
        }
        Ok(held)
    }

    /// Runs the pass `tokens`, `ahead` more of the prompt after them, on the GPU of `on_gpu`; the logits after its `rows`,
    /// none where more of the prompt follows and only the last are read, and what it leaves at them where a drafter reads the
    /// layers `targets`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass, what is read of it and by whom"
    )]
    fn pass(
        &self,
        on_gpu: &OnGpu<'a>,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        rows: Rows,
        ahead: usize,
        needs: Needs,
        targets: &[usize],
    ) -> Result<(Vec<Logits>, Option<Handout>), GpuError> {
        let (gpu, kernels, count) = (on_gpu.gpu, &on_gpu.kernels.rows, tokens.len());
        let few = count <= STEP_TOKENS;
        let mut held = self.hold(on_gpu, count, sequence)?;
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = few.then(|| unsafe { gpu.untracked() });
        sequence.begin(Some(gpu), tokens, rows == Rows::Each)?;
        let start = sequence.next();
        let stands = Stands::of(sequence.given(), start, count, self.config.indexer.ratio);
        let stands = stands.on(gpu, self.config.attention.in_turn)?;
        let hashes = (self.ngrams).hash(tokens, &mut sequence.parts_mut().lookback);
        let embedding = self.embedding.matrix();
        let entering = sequence.entering(tokens);
        let streams = lookup::streams_on_gpu(kernels, &embedding, entering, COPIES)?;
        // Uploaded before a graph captures the work that reads them.
        kernels.ones(count)?;
        let apart = hashes.apart().map(|apart| gpu.upload(&apart)).transpose()?;
        let captures = few && gpu.captures() && stands.in_line();
        let mut graphs = captures.then(|| on_gpu.graphs.of(count));
        let dense = self.config.dense();
        let mut pass = Pass {
            model: self,
            on_gpu,
            dense,
            reaches: reaches(&self.config.keeps(), rows, count, ahead),
            stands,
            hashes: &hashes,
            apart,
            rows: &mut sequence.parts_mut().layers,
            streams: GatedStreams::new(streams, self.config.dim),
            ahead: false,
            targets,
            lists: Vec::new(),
        };
        let lookups = self.layers[dense..].iter();
        let lookups = lookups.map(|layer| Some(layer.engram.as_ref()?.lookup(&hashes)));
        let mut looked_up = LookedUp::new(gpu, held.lane(), lookups);
        let graphs = graphs.as_deref_mut();
        pass::run(gpu, &mut pass, &mut looked_up, &mut held, graphs)?;
        if ahead > 0 && rows == Rows::Last {
            held.end()?;
            sequence.read_to(Position::after(start.0 as usize + count));
            return Ok((Vec::new(), None));
        }
        probes::head_start();
        let first = rows.first(count);
        let Pass {
            mut streams, lists, ..
        } = pass;
        // TODO: have the read take the last rows alone.
        let by = (&*on_gpu.norm, self.config.norm_eps);
        let read = streams.read_last(kernels, &self.last, by)?;
        let x = read.tokens().floats().expect("rows in f32");
        let x = gpu.suffix(x, first * self.config.dim)?;
        let logits = self.head.apply_on_gpu(gpu, &x)?;
        // The logits go over while the host readies the experts for the next pass.
        let logits = kernels.queue_logits(&logits, count - first, needs)?;
        held.end()?;
        sequence.read_to(Position::after(start.0 as usize + count));
        let logits = logits.read()?;
        probes::head_done();
        if targets.is_empty() {
            return Ok((logits, None));
        }
        let picked = first * self.config.indexer.picked();
        let lists = lists.into_iter().map(|list| match list {
            Some(list) if first > 0 => gpu.suffix(&list, picked).map(Some),
            list => Ok(list),
        });
        let lists = lists.collect::<Result<_, _>>()?;
        Ok((logits, Some(Handout::Gpu { rows: x, lists })))
    }
}

/// A layer queued up to its routes: its experts' work.
struct Waiting<'g> {
    routed: Routed<'g>,
    /// The shared expert's output.
    shared: Buffer<f32>,
    /// What both are written by.
    gates: WriteGates,
}

/// The routed experts' work that waits for the host.
enum Routed<'g> {
    /// The routes on their way to it, and the rows the experts run.
    Early { early: Early<'g>, x: Buffer<f32> },
    /// The picks of a few tokens, of which the GPU runs those it holds by itself, and the rows the experts run.
    Picked {
        picking: Picking<'g>,
        x: Buffer<f32>,
    },
}

/// A pass through the layers of `model` on the GPU of `on_gpu`.
struct Pass<'p, 'a> {
    model: &'p Model<'a>,
    on_gpu: &'p OnGpu<'a>,
    /// How many layers without experts come first.
    dense: usize,
    /// By layer, how many tokens run through it.
    reaches: Vec<Reach>,
    /// Where its tokens stand.
    stands: Stands<Standing>,
    /// The rows that the tokens' n-grams look up, and a one for each token that has none.
    hashes: &'p Hashes,
    apart: Option<Buffer<u8>>,
    /// By layer, what the conversation keeps.
    rows: &'p mut [LayerRows],
    streams: GatedStreams,
    /// Whether the work of a layer is captured ahead of the rest of the one before it.
    ahead: bool,
    /// The layers that a drafter reads, and the groups that each token picked in those run so far.
    targets: &'p [usize],
    lists: Vec<Option<Buffer<u32>>>,
}

impl<'a> Pass<'_, 'a> {
    /// Adds what the n-grams of layer `l` give of the rows `looked_up`.
    fn add_ngrams(&mut self, l: usize, looked_up: &Buffer<f32>) -> Result<(), GpuError> {
        let Some(engram) = &self.model.layers[l].engram else {
            return Ok(());
        };
        let kernels = &self.on_gpu.kernels.rows;
        probes::ngrams_start(l, self.streams.tokens());
        // An output that waits is the layer's own, captured ahead: the one before it settles its own.
        let streams = self.streams.before_output();
        engram.apply_on_gpu(kernels, looked_up, self.apart.as_deref(), streams)?;
        probes::ngrams_done(l);
        Ok(())
    }

    /// Runs the attention of layer `l`, whose output, normed, joins the streams with the next read.
    fn attend(&mut self, l: usize) -> Result<(), GpuError> {
        let (kernels, on_gpu) = (&self.on_gpu.kernels, &self.on_gpu.layers[l]);
        let layer = &self.model.layers[l];
        let (tokens, eps) = (self.streams.tokens(), self.model.config.norm_eps);
        probes::mixer_start(c"attention", l, tokens);
        let forms = (layer.attention).reads(self.on_gpu.gpu, self.stands.start, tokens);
        let connection = &layer.around_attention.connection;
        let by = (&*on_gpu.attention.before, eps);
        let (x, gates) = (self.streams).read(&kernels.rows, connection, by, forms)?;
        let rows = &mut self.rows[l];
        let (mut out, list) = (layer.attention).forward_on_gpu(
            kernels,
            &on_gpu.constants,
            x.tokens(),
            &self.stands,
            rows,
        )?;
        if self.targets.contains(&l) {
            self.lists.push(list);
        }
        // TODO: norm it in the launch that adds it to the streams.
        let norm = Norm::as_host(&on_gpu.attention.after, eps);
        kernels.rows.norm_rows(&mut out, &norm)?;
        self.streams.write(out, gates.expect("gates that write"));
        probes::mixer_done(l);
        Ok(())
    }

    /// Norms `update`, what the networks of layer `l` give, and has it join the streams by `gates`: with the next read
    /// where nothing else reads or writes them before.
    fn add(
        &mut self,
        l: usize,
        mut update: Buffer<f32>,
        gates: WriteGates,
    ) -> Result<(), GpuError> {
        let after = &self.on_gpu.layers[l].feed.after;
        let norm = Norm::as_host(after, self.model.config.norm_eps);
        let rows = &self.on_gpu.kernels.rows;
        rows.norm_rows(&mut update, &norm)?;
        self.streams.write(update, gates);
        let after = self.model.layers.get(l + 1);
        if self.ahead || after.is_some_and(|layer| layer.engram.is_some()) {
            self.streams.settled(rows)?;
        }
        Ok(())
    }

    /// Runs layer `l`, which has no experts.
    fn run_dense(&mut self, l: usize) -> Result<(), GpuError> {
        let layer = &self.model.layers[l];
        let Feed::Dense(network) = &layer.feed else {
            unreachable!("a layer without experts");
        };
        let (gpu, rows) = (self.on_gpu.gpu, &self.on_gpu.kernels.rows);
        if let Some(engram) = &layer.engram {
            let lookup = engram.lookup(self.hashes);
            let mut looked_up = LookedUp::new(gpu, crate::gpu::Lane::Work, [Some(lookup)]);
            looked_up.copy(0)?;
            let looked_up = looked_up.take(0).expect("rows for an engram");
            self.add_ngrams(l, &looked_up)?;
        }
        self.attend(l)?;
        let forms = network.reads(gpu, self.streams.tokens());
        let by = (
            &*self.on_gpu.layers[l].feed.before,
            self.model.config.norm_eps,
        );
        let (x, gates) = (self.streams).read(rows, &layer.around_feed.connection, by, forms)?;
        let gates = gates.expect("gates that write");
        let update = network.alone_on_gpu(rows, x.tokens())?;
        self.add(l, update, gates)
    }

    /// Queues the experts of layer `l` as far as they wait for no routes.
    fn start_experts(&mut self, l: usize, held: &Held<'_, 'a>) -> Result<Waiting<'a>, GpuError> {
        let layer = &self.model.layers[l];
        let Feed::Experts {
            down,
            routed,
            shared,
            ..
        } = &layer.feed
        else {
            unreachable!("a layer with experts");
        };
        let (gpu, rows) = (self.on_gpu.gpu, &self.on_gpu.kernels.rows);
        let tokens = self.streams.tokens();
        probes::moe_start(l, tokens);
        let forms = down.reads(gpu, tokens)
            | routed.router().reads(gpu, tokens)
            | shared.reads(gpu, tokens);
        let by = (
            &*self.on_gpu.layers[l].feed.before,
            self.model.config.norm_eps,
        );
        let (x, gates) = (self.streams).read(rows, &layer.around_feed.connection, by, forms)?;
        let gates = gates.expect("gates that write");
        let run_shared = || shared.alone_on_gpu(rows, x.tokens());
        if held.picks_here(routed, tokens) {
            let (mut picked_rows, lifted) = (None, held.lifted(routed));
            let (shared, picking) = held.beside_picks(routed, run_shared, || {
                let narrow = down.apply_on_gpu(gpu, x.tokens())?;
                let (ids, weights) =
                    (routed.router()).pick_on_gpu(rows, x.tokens(), lifted.as_ref())?;
                let picking = held.start_picks(routed, (&narrow).into(), (&ids, &weights))?;
                picked_rows = Some(narrow);
                Ok(picking)
            })?;
            return Ok(Waiting {
                routed: Routed::Picked {
                    picking,
                    x: picked_rows.expect("the picks' rows"),
                },
                shared,
                gates,
            });
        }
        let narrow = down.apply_on_gpu(gpu, x.tokens())?;
        let early = held.start(routed, x.tokens(), (&narrow).into())?;
        // The shared expert runs while the host waits for the routes.
        Ok(Waiting {
            routed: Routed::Early { early, x: narrow },
            shared: run_shared()?,
            gates,
        })
    }

    /// The rest of layer `l` after the work `waiting`.
    fn gather(
        &mut self,
        l: usize,
        waiting: Waiting<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let Feed::Experts { routed, up, .. } = &self.model.layers[l].feed else {
            unreachable!("a layer with experts");
        };
        let (gpu, rows) = (self.on_gpu.gpu, &self.on_gpu.kernels.rows);
        let sums = match waiting.routed {
            Routed::Early { early, x } => held.finish(routed, (&x).into(), early)?,
            Routed::Picked { picking, x } => {
                let (tokens, used) = (self.streams.tokens(), routed.router().used());
                let picked = held.finish_picks(routed, picking, (&x).into())?;
                let in_order = self.on_gpu.in_order.slice(..tokens * used);
                // TODO: sum the picks in the forms that `up` reads, as Mistral 5's normed sums are.
                let mut sums = gpu.zeros(tokens * up.cols())?;
                rows.add_picks(&picked, &in_order, &mut sums, used)?;
                sums
            }
        };
        let mut update = up.apply_on_gpu(gpu, &sums)?;
        // TODO: add both and norm the sum in the launch that adds it to the streams.
        rows.add(&mut update, &waiting.shared)?;
        self.add(l, update, waiting.gates)?;
        probes::moe_done(l);
        Ok(())
    }
}

impl<'a> Layers<'a> for Pass<'_, 'a> {
    /// What is left of a layer, nothing where it waits for no routes.
    type Started = Option<Waiting<'a>>;

    fn count(&self) -> usize {
        self.model.layers.len() - self.dense
    }

    fn moe(&self, row: usize) -> &crate::experts::Moe<'a> {
        let experts = self.model.layers[self.dense + row].experts();
        experts.expect("a layer with experts")
    }

    fn reach(&self, row: usize) -> Reach {
        self.reaches[self.dense + row]
    }

    fn within_a_fork(&self) -> bool {
        false
    }

    /// Runs the layers without experts before the first, and adds what a layer's n-grams look up.
    fn ready(&mut self, row: usize, looked_up: &mut LookedUp) -> Result<(), GpuError> {
        if row == 0 {
            for l in 0..self.dense {
                self.run_dense(l)?;
            }
        }
        match looked_up.take(row) {
            Some(rows) => self.add_ngrams(self.dense + row, &rows),
            None => Ok(()),
        }
    }

    fn start(
        &mut self,
        row: usize,
        after: Option<&Self::Started>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Self::Started, GpuError> {
        // A layer that waits for its routes writes to the streams after this one's work is captured.
        self.ahead = after.is_some_and(Option::is_some);
        let l = self.dense + row;
        self.attend(l)?;
        let waiting = self.start_experts(l, held)?;
        let waits = match &waiting.routed {
            Routed::Early { .. } => true,
            Routed::Picked { picking, .. } => picking.waits(),
        };
        if waits {
            return Ok(Some(waiting));
        }
        self.gather(l, waiting, held)?;
        Ok(None)
    }

    fn foresee(
        &mut self,
        row: usize,
        lifted: Option<&Lifted>,
    ) -> Result<Option<Foretold>, GpuError> {
        let (model, l) = (self.model, self.dense + row);
        let router = (model.layers[l].experts().expect("a layer with experts")).router();
        let (gpu, rows) = (self.on_gpu.gpu, &self.on_gpu.kernels.rows);
        let forms = router.reads(gpu, self.streams.tokens()) | Forms::FLOATS;
        let connection = &model.layers[l].around_feed.connection;
        let by = (&*self.on_gpu.layers[l].feed.before, model.config.norm_eps);
        let (x, _) = self.streams.read(rows, connection, by, forms)?;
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
        self.ahead = false;
        Ok(())
    }

    fn keep(&mut self, row: usize) -> Result<(), GpuError> {
        // TODO: make the keys alone.
        self.attend(self.dense + row)
    }
}
