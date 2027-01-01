//! Layers of experts for the tests, and places to run them in.

use super::activation::Activation;
use super::matrices::Matrices;
use super::placement::Seat;
use super::places::{Blocks, Held, Places, Settings};
use super::table;
use super::{Copies, Early, Expert, ExpertId, Moe, Picking, Router};
use crate::gpu::{Buffer, Bytes, Gpu, Graph, Tokens, opened};
use crate::matrix::{Matrix, Resident};
use crate::model_files::fixture::{Spec, list_expert, model, parts, spec};
use crate::model_files::{ModelFiles, NumberFormat, Order, Source};
use crate::pass::family::Runs;
use crate::quant::fixture::{drawn_stq, drawn_within};
use crate::quant::stq::Stq;
use crate::rows::{RowKernels, Score};
use crate::weights::Weights;
use crate::weights::plan::Plan;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::{Arc, LazyLock};

/// How many experts a drawn layer picks among.
pub(super) const EXPERTS: usize = 8;

/// The width of a drawn expert's gate and up.
const HIDDEN: usize = 256;

/// On the card `c` alone.
pub(super) fn on(c: usize) -> Seat {
    Seat {
        card: Some(c),
        memory: false,
    }
}

/// On the card `c`, and in memory too.
pub(super) fn both(c: usize) -> Seat {
    Seat {
        card: Some(c),
        memory: true,
    }
}

/// In memory alone.
pub(super) const MEMORY: Seat = Seat {
    card: None,
    memory: true,
};

/// In the model's file alone.
pub(super) const DISK: Seat = Seat {
    card: None,
    memory: false,
};

/// For each architecture the machine has, two places on GPUs of it, whose memory the tests of experts
/// alone lend.
pub(super) fn cards() -> impl Iterator<Item = [&'static Gpu; 2]> {
    static CARDS: LazyLock<[Vec<Gpu>; 2]> = LazyLock::new(|| [(); 2].map(|()| opened()));
    let [firsts, seconds] = &*CARDS;
    firsts.iter().zip(seconds).map(|(a, b)| [a, b])
}

/// A drawn layer's file: experts of `kinds(e)`, the last one shared, their tensors through `map`.
fn drawn_with(
    experts: usize,
    seed: u64,
    [dim, hidden]: [usize; 2],
    kinds: impl Fn(usize) -> [NumberFormat; 3],
    map: fn(&Spec) -> Spec,
) -> &'static ModelFiles {
    let mut rng = StdRng::seed_from_u64(seed);
    let scores = (0..experts * dim).flat_map(|_| rng.random_range(-0.1_f32..0.1).to_le_bytes());
    let dims = [dim as u64, experts as u64];
    let mut tensors = vec![spec("router", NumberFormat::F32, &dims, scores.collect())];
    for e in 0..=experts {
        let shapes = [(hidden, dim), (hidden, dim), (dim, hidden)];
        for (m, (kind, (rows, cols))) in kinds(e).into_iter().zip(shapes).enumerate() {
            let bytes = if let Some(code) = kind.code() {
                let [tiles, scales] = drawn_stq(0.01, code, [cols, rows], &mut rng);
                let dims = [(cols + rows) as u64];
                let name = format!("{e}.{m}.scales");
                tensors.push(spec(&name, NumberFormat::F16, &dims, scales));
                tiles
            } else {
                drawn_within(0.01, kind, rows, cols, &mut rng)
            };
            let dims = [cols as u64, rows as u64];
            tensors.push(map(&spec(&format!("{e}.{m}"), kind, &dims, bytes)));
        }
    }
    Box::leak(Box::new(model(&[], &tensors)))
}

/// [`drawn_with`] for [`EXPERTS`] experts.
pub(super) fn drawn_as(
    seed: u64,
    dim: usize,
    kinds: impl Fn(usize) -> [NumberFormat; 3],
    map: fn(&Spec) -> Spec,
) -> &'static ModelFiles {
    drawn_with(EXPERTS, seed, [dim, HIDDEN], kinds, map)
}

/// [`drawn_with`] for [`EXPERTS`] experts of `hidden` activations, the tensors as they are.
pub(super) fn drawn_hidden(
    seed: u64,
    [dim, hidden]: [usize; 2],
    kinds: impl Fn(usize) -> [NumberFormat; 3],
) -> &'static ModelFiles {
    drawn_with(EXPERTS, seed, [dim, hidden], kinds, Spec::clone)
}

/// [`drawn_with`] for `experts` experts of one type.
pub(super) fn drawn_alike(
    experts: usize,
    seed: u64,
    dim: usize,
    kind: NumberFormat,
) -> &'static ModelFiles {
    drawn_with(experts, seed, [dim, HIDDEN], |_| [kind; 3], Spec::clone)
}

/// [`drawn_as`] with the tensors as they are.
pub(super) fn drawn(
    seed: u64,
    dim: usize,
    kinds: impl Fn(usize) -> [NumberFormat; 3],
) -> &'static ModelFiles {
    drawn_as(seed, dim, kinds, Spec::clone)
}

/// A drawn layer of experts in two files: with the matrices of each that `orders` names by their numbers in the bytes
/// of one drawn by `expert`, and in blocks.
pub(super) fn drawn_joined(
    seed: u64,
    dim: usize,
    expert: impl Fn([usize; 2], &mut StdRng) -> Vec<u8>,
    orders: &[(usize, Order)],
) -> [&'static ModelFiles; 2] {
    let mut rng = StdRng::seed_from_u64(seed);
    let (kind, _) = orders[0].1.of_expert().unwrap();
    let (settings, tensors) = parts(drawn(seed, dim, |_| [kind; 3]));
    let experts: Vec<Spec> = (0..EXPERTS)
        .map(|e| {
            let expert = expert([HIDDEN, dim], &mut rng);
            let dims = [expert.len() as u64];
            spec(&format!("{e}"), NumberFormat::I8, &dims, expert)
        })
        .collect();
    let matrices = |expert: &Spec| -> Vec<(String, Order)> {
        let named = orders
            .iter()
            .map(|&(m, order)| (format!("{}.{m}", expert.name), order));
        named.collect()
    };
    let joined: Vec<(String, Order)> = experts.iter().flat_map(matrices).collect();
    let apart = |tensor: &Spec| joined.iter().all(|(name, _)| *name != tensor.name);
    let others = tensors.into_iter().filter(apart);
    let mut packed = model(
        &settings,
        &others.chain(experts.clone()).collect::<Vec<_>>(),
    );
    for expert in &experts {
        list_expert(&mut packed, &expert.name, &matrices(expert));
    }
    let in_blocks = packed.tensors().map(|(name, tensor)| {
        let dims = tensor.shape.dims();
        spec(name, tensor.kind, dims, tensor.bytes().into_owned())
    });
    let blocks = model(&settings, &in_blocks.collect::<Vec<_>>());
    [packed, blocks].map(|file| &*Box::leak(Box::new(file)))
}

/// The matrix `tensor` holds, decoded to an `F32` one.
pub(super) fn decoded(tensor: &Spec) -> Spec {
    let matrix = Matrix::new(tensor.kind, &tensor.dims, &tensor.data).unwrap();
    let mut row = vec![0.0; matrix.cols()];
    let mut data = Vec::with_capacity(matrix.rows() * matrix.cols() * 4);
    for r in 0..matrix.rows() {
        matrix.row(r, &mut row);
        data.extend(row.iter().flat_map(|v| v.to_le_bytes()));
    }
    spec(&tensor.name, NumberFormat::F32, &tensor.dims, data)
}

/// The layer in `file` with its matrices in STQ and EXL3 decoded to `F32` ones.
pub(super) fn stq_decoded(file: &ModelFiles) -> &'static ModelFiles {
    let (settings, mut tensors) = parts(file);
    for tensor in &mut tensors {
        if let Some(code) = tensor.kind.code() {
            let sides = [1, 0].map(|dim| usize::try_from(tensor.dims[dim]).unwrap());
            let scales = file.tensor(&format!("{}.scales", tensor.name)).unwrap();
            let (of_cols, of_rows) = scales.mapped().unwrap().split_at(2 * sides[1]);
            let stq = Stq::new(code, sides, &tensor.data, [of_rows, of_cols]).unwrap();
            let mut values = vec![0.0; sides[0] * sides[1]];
            stq.decode(&mut values);
            tensor.data = values.into_iter().flat_map(f32::to_le_bytes).collect();
            tensor.kind = NumberFormat::F32;
        }
    }
    Box::leak(Box::new(model(&settings, &tensors)))
}

/// The layer in `gguf`, its matrices still there: a token goes to `used` gated experts, whose
/// activations are clamped to `limit`.
pub(super) fn layer_in(gguf: &ModelFiles, used: usize, limit: f32) -> Moe<'_> {
    layer_of(gguf, used, Activation::SwiGlu { limit })
}

/// As [`layer_in`], the experts of the matrices that `activation` takes.
pub(super) fn layer_of(gguf: &ModelFiles, used: usize, activation: Activation) -> Moe<'_> {
    let weights = |name: &str| {
        let tensor = gguf.tensor(name).unwrap();
        let dims = tensor.shape.dims();
        let matrix = match (tensor.kind, tensor.source) {
            (kind, Source::Mapped(tiles)) if let Some(code) = kind.code() => {
                let sides = [0, 1].map(|dim| usize::try_from(dims[dim]).unwrap());
                let scales = gguf.tensor(&format!("{name}.scales")).unwrap();
                Matrix::stq(code, sides, tiles, scales.mapped().unwrap())
            }
            (kind, Source::Ordered(order, bytes)) => Matrix::ordered(order, kind, dims, bytes),
            (kind, _) => Matrix::new(kind, dims, tensor.mapped().unwrap()),
        };
        Weights::Mapped(matrix.unwrap())
    };
    let picking = Picking {
        score: Score::SqrtSoftplus,
        used,
        scale: 1.5,
        normalize: true,
    };
    let router = weights("router");
    let count = router.rows();
    let router = Router::new(router, vec![0.0; count], picking);
    let expert = |e: usize| {
        let [gate, up, down] = [0, 1, 2].map(|m| weights(&format!("{e}.{m}")));
        let matrices = match activation {
            Activation::SwiGlu { .. } => Matrices::gated(gate, up, down),
            Activation::SquaredRelu { .. } => Matrices::plain(up, down),
        };
        Expert::new(matrices, activation)
    };
    let experts: Vec<Expert> = (0..count).map(expert).collect();
    Moe::new(router, &experts, Some(expert(count)))
}

/// Copies on `gpu` of the experts of `moe` that `there` names.
pub(super) fn copies_on<'a>(
    moe: &Moe<'a>,
    gpu: &'a Gpu,
    there: impl Fn(usize) -> bool,
) -> Copies<'a> {
    let mut copies = Copies::none(moe.routed.count());
    for id in (0..moe.routed.count())
        .filter(|&id| there(id))
        .map(ExpertId)
    {
        let matrices = moe.routed.file(id).map(|matrix| gpu.matrix(&matrix));
        let matrices = matrices.map(|matrix| Weights::Gpu(gpu, matrix.unwrap()));
        copies.put(id, Expert::new(matrices, moe.routed.activation(id)));
    }
    copies
}

/// Reads the matrices of `moe` that every token needs onto `gpu`, or into memory without one.
pub(super) fn read_dense<'a>(moe: &mut Moe<'a>, gpu: Option<&'a Gpu>) {
    for weights in moe.weights_mut() {
        let matrix = weights.mapped().unwrap();
        *weights = match gpu {
            Some(gpu) => Weights::Gpu(gpu, gpu.matrix(&matrix).unwrap()),
            None => Weights::Host(Resident::copy(matrix)),
        };
    }
}

/// Waits until `gpu` has done the copies queued so far.
pub(super) fn wait_for_copies(gpu: &Gpu) {
    gpu.wait_for_copies().unwrap();
    gpu.download(&gpu.upload(&[0.0_f32]).unwrap()).unwrap();
}

/// Runs the few tokens of `x` through `layers` in one pass, the GPU picking among their experts by itself,
/// as a model runs a step, each layer's work captured ahead where it can be while the
/// queues go unsynced: each layer's outputs of the picks, a row each in their order, or their sums where
/// the card has none of its experts.
pub(super) fn step<'a>(places: &Places<'a>, layers: &[Moe<'a>], x: &[f32]) -> Vec<Vec<f32>> {
    step_from(places, 0, layers, x)
}

/// As [`step`], through `layers` of the rows from `first` on.
pub(super) fn step_from<'a>(
    places: &Places<'a>,
    first: usize,
    layers: &[Moe<'a>],
    x: &[f32],
) -> Vec<Vec<f32>> {
    step_ahead(places, first, layers, x).0
}

/// A layer's work before its picks are known to the host.
enum Started<'a> {
    /// The card picks among its experts by itself.
    Picked(table::Picking<'a>),
    /// The host reads the routes.
    Routed(Early<'a>),
}

/// As [`step_from`], and how many layers were captured ahead whose experts a plan still had to move.
pub(super) fn step_ahead<'a>(
    places: &Places<'a>,
    first: usize,
    layers: &[Moe<'a>],
    x: &[f32],
) -> (Vec<Vec<f32>>, usize) {
    let gpu = places.layers_on().unwrap();
    let kernels = RowKernels::new(gpu).unwrap();
    let tokens = x.len() / layers[0].width();
    let rows = first..first + layers.len();
    let mut held = (places.pass(Some(gpu), rows, tokens, None)).unwrap();
    held.ready(layers).unwrap();
    let x = gpu.upload(x).unwrap();
    let rows = || Tokens::Floats(&x);
    let start = |moe: &Moe<'a>, held: &Held<'_, 'a>| {
        if !held.picks_here(moe, tokens) {
            return held.start(moe, rows(), rows()).map(Started::Routed);
        }
        let (ids, weights) =
            (moe.router()).pick_on_gpu(&kernels, rows(), held.lifted(moe).as_ref())?;
        (held.start_picks(moe, rows(), (&ids, &weights))).map(Started::Picked)
    };
    let mut graphs: Vec<Graph> = layers.iter().map(|_| Graph::default()).collect();
    let (mut captured, mut moving) = (None, 0);
    let outs = layers.iter().enumerate().map(|(at, moe)| {
        held.enter(Some(moe)).unwrap();
        let started = if let Some(started) = captured.take() {
            gpu.launch(&mut graphs[at]).unwrap();
            started
        } else {
            start(moe, &held).unwrap()
        };
        let next = (layers.get(at + 1))
            .filter(|next| !gpu.tracks() && gpu.captures() && held.captures(next, tokens));
        if let Some(next) = next {
            held.keep_up().unwrap();
            moving += usize::from(!held.still(next));
            let work = || start(next, &held);
            captured = Some(gpu.capture(&mut graphs[at + 1], work).unwrap());
        }
        match started {
            Started::Picked(picking) => held.finish_picks(moe, picking, rows()),
            Started::Routed(early) => held.finish(moe, rows(), early),
        }
        .unwrap()
    });
    let outs: Vec<Buffer<f32>> = outs.collect();
    held.enter(None).unwrap();
    held.end().unwrap();
    let outs = outs.iter().map(|out| gpu.download(out).unwrap());
    (outs.collect(), moving)
}

/// A layer and the places its experts lie in.
pub(super) struct Laid<'a> {
    pub(super) places: Arc<Places<'a>>,
    pub(super) moe: Moe<'a>,
    gpu: Option<&'a Gpu>,
}

impl<'a> Laid<'a> {
    /// The layer `moe` of `gguf` on the first of `cards`, or on the host without one, its experts
    /// where `seat` says.
    pub(super) fn new(
        gguf: &'a ModelFiles,
        mut moe: Moe<'a>,
        cards: impl IntoIterator<Item = &'a Gpu>,
        settings: Settings,
        seat: impl Fn(usize) -> Seat,
    ) -> Self {
        let places = Places::new(cards, settings).unwrap();
        let gpu = places.layers_on();
        places.join(gguf, 0, &mut moe, Runs::ALL);
        read_dense(&mut moe, gpu);
        places.lay(gguf, |(_, ExpertId(id))| seat(id));
        Self { places, moe, gpu }
    }

    /// The layer `moe` of `gguf` as a model of passes of up to `pass` tokens loads it.
    pub(super) fn placed(
        gguf: &'a ModelFiles,
        mut moe: Moe<'a>,
        cards: impl IntoIterator<Item = &'a Gpu>,
        settings: Settings,
        pass: usize,
    ) -> Self {
        let places = Places::new(cards, settings).unwrap();
        let gpu = places.layers_on();
        places.join(gguf, 0, &mut moe, Runs::ALL);
        read_dense(&mut moe, gpu);
        let blocks = gpu.map(|gpu| Blocks {
            gpu,
            pass,
            dim: moe.width(),
            looked_up: 0,
            room: Bytes(0),
            unused: Bytes(0),
            foresees: true,
        });
        let mut plan = Plan::new(gguf);
        let placing = places.place(gguf, &mut plan, blocks).unwrap();
        let mut read = plan.read().unwrap();
        places.settle(placing, &mut read).unwrap();
        Self { places, moe, gpu }
    }

    /// The layer's outputs for the tokens of `x`, run as one pass.
    pub(super) fn run(&self, x: &[f32]) -> Vec<f32> {
        self.run_by(x, x)
    }

    /// As [`Laid::run`], the tokens routed by their rows `by`.
    pub(super) fn run_by(&self, by: &[f32], x: &[f32]) -> Vec<f32> {
        let tokens = x.len() / self.moe.width();
        let mut held = self.places.pass(self.gpu, 0..1, tokens, None).unwrap();
        let mut out = vec![0.0; x.len()];
        held.copy_ahead(&self.moe, tokens).unwrap();
        held.apply(&self.moe, by, x, &mut out).unwrap();
        held.end().unwrap();
        out
    }

    /// As [`Laid::run`] for a few tokens whose experts the GPU picks by itself: the picks' outputs, a
    /// row each, when it can, and the experts they name.
    pub(super) fn picked(&self, x: &[f32]) -> Option<(Vec<u32>, Vec<f32>)> {
        let gpu = self.gpu.unwrap();
        let tokens = x.len() / self.moe.width();
        let mut held = self.places.pass(Some(gpu), 0..1, tokens, None).unwrap();
        held.ready([&self.moe]).unwrap();
        if !held.picks_here(&self.moe, tokens) {
            return None;
        }
        let x = gpu.upload(x).unwrap();
        let kernels = RowKernels::new(gpu).unwrap();
        let (ids, weights) = self
            .moe
            .router()
            .pick_on_gpu(
                &kernels,
                Tokens::Floats(&x),
                held.lifted(&self.moe).as_ref(),
            )
            .unwrap();
        let picking = (held.start_picks(&self.moe, Tokens::Floats(&x), (&ids, &weights))).unwrap();
        let products = held
            .finish_picks(&self.moe, picking, Tokens::Floats(&x))
            .unwrap();
        held.end().unwrap();
        Some((
            gpu.download(&ids).unwrap(),
            gpu.download(&products).unwrap(),
        ))
    }
}
