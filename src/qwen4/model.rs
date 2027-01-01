//! A Qwen4 model: its weights on a GPU, its experts among the places, a sequence's state, and the
//! pass that turns tokens into the next token's logits.

#[cfg(test)]
mod tests;

use crate::attention::at::{Standing, Stands};
use crate::attention::kept::KeyValues;
use crate::attention::{self, AttentionKernels, HeadsIn, HeadsOut, Mask, Pairs, Picks, Prepare};
use crate::delta::{
    Delta, DeltaRules, DeltaState, DeltaSteps, DeltaWeights, OutputGate, Projected,
};
use crate::drafting::behind;
use crate::drafting::next_token::{self, NextNotes, NextRows};
use crate::drafting::rough_head::{ROUGH_IDS, RoughHead};
use crate::experts::activation::Activation;
use crate::experts::limits::LENT_AHEAD;
use crate::experts::matrices::Matrices;
use crate::experts::placement::{Cut, place_routers, plan_weights};
use crate::experts::places::{Blocks, Held, Lending, Places, Settings};
use crate::experts::profile::Profile;
use crate::experts::{self, Expert, Picking, Router};
use crate::gpu::{
    self, Begun, Buffer, Bytes, Formed, Forms, Gpu, GpuError, Slice, TokenFloats, Tokens, View, Way,
};
use crate::index::{Best, Exact, IndexHeads, Seen};
use crate::logits::{Logits, Needs};
use crate::lookup::given::Given;
use crate::lookup::remembered::Lookups;
use crate::lookup::{self, LookedUp, Lookup, LookupTable};
use crate::lora::Loras;
use crate::matrix::Matrix;
use crate::model_files::ModelFiles;
use crate::ngram::{Before, HashTables, Hashes, Lookback, NgramHash, NgramRules};
use crate::pass::family::{Family, Runs};
use crate::pass::length::{Lengths, passes};
use crate::pass::reach::{self, Keeps, Reach};
use crate::pass::{self, Foretold, Graphs, Layers, Zeros};
use crate::payoff;
use crate::probes;
use crate::products::{self, Written};
use crate::quant::Rounding;
use crate::qwen4::config::{Config, ConfigError, Mixer};
use crate::qwen4::kernels::{
    BlockOutput, Kernels, MoeParts, Projections, ReadWith, Route, RoutedRead, Source, Write,
    is_at_once,
};
use crate::qwen4::memory::{self, Drafted};
use crate::qwen4::moe::{self, FEW, Gates, Moe, Output};
use crate::rows::{Lifted, Likeliest, Match, Ngrams, Norm, Score, Squares};
use crate::sequence::{self, Part, Parts, Walk};
use crate::stats::ExpertCount;
use crate::tensors::{TensorError, Tensors, dense_in_tiles};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use half::f16;
use std::ops::Range;
use std::slice;
use std::sync::Arc;
use std::time::Duration;
use yas_plan::model::LayerType;

/// Why a Qwen4 model cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("the GPU cannot take the weights: {0}")]
    Gpu(#[from] GpuError),
    #[error("the model needs a GPU")]
    NoGpu,
    #[error(transparent)]
    Read(#[from] ReadError),
}

/// The weights of a hyper-connection's read: each stream's norm, the projection to the bottleneck
/// (and to each stream's injection, where the read has a write), and back up to each stream's gates.
struct Hyper<'a> {
    norm: Buffer<f32>,
    down: Weights<'a>,
    /// The projection to the injections, where its type is not that of `down`.
    inject: Option<Weights<'a>>,
    up: Weights<'a>,
}

impl Hyper<'_> {
    /// The projections in `gpu`'s memory, if they lie there.
    fn matrices_on(&self, gpu: &Gpu) -> Option<Projections<'_>> {
        Some(Projections {
            down: self.down.matrix_on(gpu)?,
            up: self.up.matrix_on(gpu)?,
            inject: match &self.inject {
                Some(inject) => Some(inject.matrix_on(gpu)?),
                None => None,
            },
        })
    }
}

/// The projection of a delta net's tokens to its convolved channels and its output's gate.
enum Projection<'a> {
    /// To both, the channels first.
    Together(Weights<'a>),
    /// To the channels and to the gate, in types of their own.
    Apart([Weights<'a>; 2]),
}

impl<'a> Projection<'a> {
    fn matrices(&self) -> &[Weights<'a>] {
        match self {
            Self::Together(both) => slice::from_ref(both),
            Self::Apart(each) => each,
        }
    }

    fn matrices_mut(&mut self) -> &mut [Weights<'a>] {
        match self {
            Self::Together(both) => slice::from_mut(both),
            Self::Apart(each) => each,
        }
    }
}

/// A layer's token mixer.
enum Mix<'a> {
    Delta {
        projection: Projection<'a>,
        gates: Weights<'a>,
        out: Weights<'a>,
        weights: DeltaWeights,
    },
    Attention(Attention<'a>),
}

impl<'a> Mix<'a> {
    /// The forms in which it reads `tokens` tokens on `gpu`.
    fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        products::forms(gpu, &self.reading(), tokens)
    }

    /// The matrices that read its input.
    fn reading(&self) -> Vec<&Weights<'a>> {
        match self {
            Self::Delta {
                projection, gates, ..
            } => projection.matrices().iter().chain([gates]).collect(),
            Self::Attention(a) => vec![&a.q, &a.k, &a.v, &a.indexer.q, &a.indexer.k],
        }
    }
}

/// The weights of an attention layer.
struct Attention<'a> {
    q: Weights<'a>,
    k: Weights<'a>,
    v: Weights<'a>,
    out: Weights<'a>,
    q_norm: Buffer<f32>,
    k_norm: Buffer<f32>,
    indexer: Box<Indexer<'a>>,
}

impl<'a> Attention<'a> {
    /// The matrices that make what later tokens read of a token: its keys, its values and its index key.
    fn keeping(&self) -> [&Weights<'a>; 3] {
        [&self.k, &self.v, &self.indexer.k]
    }
}

/// The weights of an attention layer's indexer, which picks the blocks of rows each token attends
/// over once there are more than its budget.
struct Indexer<'a> {
    q: Weights<'a>,
    k: Weights<'a>,
    q_norm: Buffer<f32>,
    k_norm: Buffer<f32>,
}

struct Layer<'a> {
    /// Where it stands among the model's layers, the next-token layer last.
    number: usize,
    before_mix: Hyper<'a>,
    mix: Mix<'a>,
    before_moe: Hyper<'a>,
    moe: Moe<'a>,
}

/// The next-token layer: the norms of a token's embedding and of the trunk's streams before it, the
/// projection of each pair to a stream, its block, and its read of the streams for the head.
struct Next<'a> {
    enorm: Buffer<f32>,
    hnorm: Buffer<f32>,
    pair: Weights<'a>,
    layer: Layer<'a>,
    head: Hyper<'a>,
}

/// A sequence's part of the next-token layer.
struct NextState {
    layer: LayerState,
    /// The trunk's rows of streams it has yet to read.
    rows: NextRows,
}

/// The per-layer embedding: the projections of the looked-up rows to keys and values, the norms of
/// the keys, the streams and the gated values, and the convolution's taps.
struct Ple<'a> {
    key: Weights<'a>,
    value: Weights<'a>,
    norms: [Buffer<f32>; 3],
    conv: Buffer<f16>,
}

/// A Qwen4 model, its weights on one GPU, its routed experts where its places put them.
pub struct Model<'a> {
    config: Config,
    /// The tokens of the pass that the GPU was to keep room for.
    pass: usize,
    /// What passes and sequences have of the GPU's memory together.
    room: Bytes,
    gpu: &'a Gpu,
    kernels: Kernels<'a>,
    delta: Delta<'a>,
    embedding: Matrix<'a>,
    table: LookupTable<'a>,
    ngrams: NgramHash,
    ple: Ple<'a>,
    layers: Vec<Layer<'a>>,
    next: Option<Next<'a>>,
    /// What drafts for it, that layer or a network beside it.
    drafted: Drafted,
    /// Where its routed experts lie, and those of the networks beside it.
    places: Arc<Places<'a>>,
    head: Hyper<'a>,
    output: Weights<'a>,
    /// The output's first rows for the head of its next-token layer's drafts.
    rough: Option<RoughHead>,
    /// Each layer's work up to its routes, captured.
    graphs: Graphs,
}

/// A layer's part of a sequence's state.
enum LayerState {
    Delta(DeltaState),
    Attention(Box<Rows>),
}

/// An attention layer's rows: the keys and values of each position, rows of the key heads; the pooled
/// index key of each whole block of positions, and the index keys of the unfinished one.
struct Rows {
    kept: KeyValues,
    index_keys: Part<f16>,
    blocks: Part<f32>,
}

impl LayerState {
    /// The state of a layer of `mixer` in a model of `config`, before the first token.
    fn new(config: &Config, delta: &Delta, mixer: Mixer) -> Self {
        let (a, i) = (&config.attention, &config.indexer);
        match mixer {
            Mixer::Delta => Self::Delta(delta.state()),
            Mixer::Attention => Self::Attention(Box::new(Rows {
                kept: KeyValues::new(a.kept_heads(), a.kept),
                index_keys: Part::group(i.head_dim, i.ratio),
                blocks: Part::rows(i.head_dim, i.ratio),
            })),
        }
    }

    /// Shows its parts to `walk`, after the layer read `at` tokens.
    fn walk(&mut self, at: usize, walk: &mut Walk) -> Result<(), GpuError> {
        match self {
            Self::Delta(state) => state.walk(at, walk),
            Self::Attention(rows) => {
                rows.kept.walk(at, walk)?;
                walk.part(&mut rows.index_keys, at)?;
                walk.part(&mut rows.blocks, at)
            }
        }
    }
}

/// What a conversation remembers on the GPU and beside it.
pub struct Remembered {
    layers: Vec<LayerState>,
    /// The per-layer embedding's last normed rows, oldest first.
    history: Part<f32>,
    /// The normed rows that the last pass added to them, where it can be taken back.
    normed: Option<Buffer<f32>>,
    /// Each layer's room for the steps of such a pass, for its delta net.
    steps: Vec<Option<DeltaSteps>>,
    /// The next-token layer's part, where the model has the layer.
    next: Option<Box<NextState>>,
    notes: Notes,
}

impl Remembered {
    /// The part of `layer`, and its delta net's room for the steps of a pass that can be taken `back`.
    fn state(&mut self, layer: usize, back: bool) -> (&mut LayerState, Option<&mut DeltaSteps>) {
        let steps = self.steps.get_mut(layer).and_then(Option::as_mut);
        let steps = steps.and_then(|steps| steps.for_call(back));
        (&mut self.layers[layer], steps)
    }

    /// Each delta net's state, and the steps of its last pass where it has room for them.
    fn deltas(&mut self) -> impl Iterator<Item = (&mut DeltaSteps, &mut DeltaState)> {
        let layers = self.layers.iter_mut().zip(&mut self.steps);
        layers.filter_map(|(state, steps)| match (state, steps) {
            (LayerState::Delta(state), Some(steps)) => Some((steps, state)),
            _ => None,
        })
    }
}

/// What a conversation remembers in host memory alone.
#[derive(Clone, Debug)]
pub struct Notes {
    lookback: Lookback,
    next: NextNotes,
}

impl Parts for Remembered {
    type Notes = Notes;

    const BACK: usize = FEW;

    fn notes(&self) -> &Notes {
        &self.notes
    }

    fn notes_mut(&mut self) -> &mut Notes {
        &mut self.notes
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        DeltaSteps::walked(self.steps.iter_mut().flatten(), walk);
        for layer in &mut self.layers {
            layer.walk(next, walk)?;
        }
        walk.part(&mut self.history, next)?;
        if let Some(state) = &mut self.next {
            state.layer.walk(self.notes.next.read(), walk)?;
            state.rows.walk(next, walk)?;
        }
        Ok(())
    }

    fn beside(&self) -> Bytes {
        let steps = self.steps.iter().flatten().map(|steps| steps.bytes().0);
        let next = self.next.as_ref().map_or(0, |next| next.rows.beside().0);
        Bytes(steps.sum::<usize>() + next)
    }
}

/// What a conversation carries from pass to pass.
pub type Sequence = sequence::Sequence<Remembered>;

/// A conversation in host memory.
pub type Saved = sequence::Saved<Notes>;

/// The table of the rows that n-grams look up.
pub(crate) const TABLE: &str = "per_layer_token_embd.weight";

/// The GPU memory that the longest pass of the model `config` describes and its sequence take, with
/// drafts.
pub(crate) fn room(config: &Config) -> Bytes {
    memory::lengths(config, Drafted::Next, *passes(config.context).end()).room()
}

impl<'a> Model<'a> {
    /// The model in `files` alone on `gpus`, its experts placed by `profile`, as
    /// [`Model::load_among`].
    ///
    /// # Errors
    ///
    /// As [`Model::load_among`].
    pub fn load(
        files: &'a ModelFiles,
        gpus: &'a [Gpu],
        drafts: bool,
        profile: Option<&Profile>,
    ) -> Result<Self, LoadError> {
        let settings = Settings {
            profile,
            ..Settings::default()
        };
        let mut config = Config::from_metadata(files.metadata())?;
        config.moe.in_stq = files.in_stq();
        config.dense_in_tiles = dense_in_tiles(files);
        let drafted = if drafts { Drafted::Next } else { Drafted::No };
        Self::load_among(files, None, config, drafted, Places::new(gpus, settings)?)
    }

    /// The model `config` describes in `files`, changed by `loras`: its weights read onto the first GPU
    /// of `places`, those of its next-token layer too where that is what is `drafted` with and the model has one,
    /// and its experts among `places`, which it places with those of every network that joined them before.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the model's settings or tensors are not what this engine runs, it cannot take
    /// on the LoRAs, or no GPU can hold it.
    pub fn load_among(
        files: &'a ModelFiles,
        loras: Option<&'a Loras>,
        config: Config,
        drafted: Drafted,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        let gpu = places.layers_on().ok_or(LoadError::NoGpu)?;
        let kernels = Kernels::for_model(gpu, &config)?;
        let rules = DeltaRules {
            gate: OutputGate::Last,
            key_eps: config.norm_eps,
            eps: config.norm_eps,
            least_decay: f32::NEG_INFINITY,
        };
        let delta = Delta::new(gpu, config.delta, rules)?;
        let tensors = Tensors::new(files).with_loras(loras);
        let ngrams = Self::ngrams(&config);
        let p = &config.ple;
        let heads = (p.ngram - 1) * p.heads;
        let (table, biases) = tensors.table_of_heads(TABLE, p.head_dim, ngrams.reach(0), heads)?;
        let mut table = LookupTable::new(table, p.heads).with_biases(biases);
        if !files.stays_unread() {
            lookup::begin(files, [&mut table]);
        }
        let few = Arc::new(gpu.upload(&[1.0_f32; FEW])?);
        let layers = (config.layers.iter().enumerate())
            .map(|(l, &mixer)| Self::layer(&tensors, &config, l, mixer, gpu, &few))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let embedding = tensors.embedding("token_embd.weight", config.dim)?;
        let vocab = embedding.rows();
        let next = match config.next.filter(|_| drafted == Drafted::Next) {
            Some(mixer) => Some(Self::next(&tensors, &config, mixer, gpu, &few)?),
            None => None,
        };
        let drafted = match drafted {
            Drafted::Next if next.is_none() => Drafted::No,
            drafted => drafted,
        };
        let mut model = Self {
            drafted,
            ngrams,
            ple: Self::ple(&tensors, &config, gpu)?,
            head: Self::hyper(&tensors, &config, "output_hc", false, gpu)?,
            rough: None,
            output: tensors.weights("output.weight", config.dim, vocab)?,
            kernels,
            delta,
            embedding,
            table,
            layers,
            next,
            gpu,
            places,
            pass: 1,
            room: Bytes(0),
            graphs: Graphs::new(config.layers.len()),
            config,
        };
        tensors.check_loras()?;
        model.place(files)?;
        model.room = gpu.available()?;
        gpu::tell_general(model.general());
        if model.config.unused > 0 {
            let layers = model.config.unused;
            tracing::info!("drafts come from the first next-token layer; {layers} more do nothing");
        }
        if files.stays_unread() {
            return Ok(model);
        }
        lookup::settle(files, [&mut model.table]);
        Ok(model)
    }

    /// The next-token layer, its tokens mixed by `mixer`, its matrices still in the files.
    fn next(
        tensors: &Tensors<'a>,
        config: &Config,
        mixer: Mixer,
        gpu: &'a Gpu,
        few: &Arc<Buffer<f32>>,
    ) -> Result<Next<'a>, LoadError> {
        let l = config.layers.len();
        let name = |part: &str| format!("blk.{l}.nextn.{part}");
        let (dim, width) = (config.dim, config.hyper.copies * config.dim);
        let layer = Self::layer(tensors, config, l, mixer, gpu, few)?;
        let norm = |part: &str, n: usize| -> Result<Buffer<f32>, LoadError> {
            Ok(gpu.upload(&tensors.floats(&name(part), &[n])?)?)
        };
        Ok(Next {
            enorm: norm("enorm.weight", dim)?,
            hnorm: norm("hnorm.weight", width)?,
            pair: tensors.weights(&name("eh_proj.weight"), 2 * dim, dim)?,
            layer,
            head: Self::hyper(tensors, config, &name("hc_head"), false, gpu)?,
        })
    }

    /// The weights of layer `l`'s indexer.
    fn indexer(
        tensors: &Tensors<'a>,
        config: &Config,
        l: usize,
        gpu: &Gpu,
    ) -> Result<Indexer<'a>, LoadError> {
        let name = |part: &str| format!("blk.{l}.indexer.{part}");
        let i = &config.indexer;
        let up = |values: Vec<f32>| gpu.upload(&values);
        Ok(Indexer {
            q: tensors.weights(&name("q_proj.weight"), config.dim, i.heads * i.head_dim)?,
            k: tensors.weights(&name("k_proj.weight"), config.dim, i.head_dim)?,
            q_norm: up(tensors.floats(&name("q_norm.weight"), &[i.head_dim])?)?,
            k_norm: up(tensors.floats(&name("k_norm.weight"), &[i.head_dim])?)?,
        })
    }

    /// The matrix `whole` of `cols` values a row, still in the files, or where they hold its rows in
    /// the tensors of `parts`, each beside how many it has, joined on `gpu`.
    fn joined(
        tensors: &Tensors<'a>,
        whole: &str,
        parts: &[(String, usize); 2],
        cols: usize,
        gpu: &'a Gpu,
    ) -> Result<Weights<'a>, LoadError> {
        let [(first, above), (second, below)] = parts;
        let rows = above + below;
        let weights = if tensors.first(&[whole.to_owned(), first.clone()])? == whole {
            Weights::Mapped(tensors.matrix(whole, cols, rows)?)
        } else {
            let mut matrix = tensors.joined(cols, parts, |matrix| gpu.matrix(matrix))??;
            matrix.split_columns(gpu);
            Weights::Gpu(gpu, matrix)
        };
        let held = [(whole, 0..rows), (first, 0..*above), (second, *above..rows)];
        Ok(tensors.changed(weights, &held)?)
    }

    /// The weights of a hyper-connection's read, `part` naming them; with an injection where the
    /// read has a write.
    fn hyper(
        tensors: &Tensors<'a>,
        config: &Config,
        part: &str,
        inject: bool,
        gpu: &'a Gpu,
    ) -> Result<Hyper<'a>, LoadError> {
        let (rank, width) = (config.hyper.rank, config.hyper.copies * config.dim);
        let [whole, down, own] =
            ["down_inject", "down", "inject"].map(|name| format!("{part}_{name}.weight"));
        let (down, inject) = if !inject {
            (tensors.weights(&down, width, rank)?, None)
        } else if tensors.first(&[whole.clone(), down.clone()])? == whole
            || tensors.alike([&down, &own])
        {
            let parts = [(down, rank), (own, config.hyper.copies)];
            (Self::joined(tensors, &whole, &parts, width, gpu)?, None)
        } else {
            let own = tensors.weights(&own, width, config.hyper.copies)?;
            (tensors.weights(&down, width, rank)?, Some(own))
        };
        Ok(Hyper {
            norm: gpu.upload(&tensors.floats(&format!("{part}_norm.weight"), &[width])?)?,
            down,
            inject,
            up: tensors.weights(&format!("{part}_up.weight"), rank, width)?,
        })
    }

    /// Layer `l`, its tokens mixed by `mixer`, its matrices still in the files.
    fn layer(
        tensors: &Tensors<'a>,
        config: &Config,
        l: usize,
        mixer: Mixer,
        gpu: &'a Gpu,
        few: &Arc<Buffer<f32>>,
    ) -> Result<Layer<'a>, LoadError> {
        let name = |part: &str| format!("blk.{l}.{part}");
        let dim = config.dim;
        let up = |values: Vec<f32>| gpu.upload(&values);
        let mix = match mixer {
            Mixer::Delta => Self::delta_mix(tensors, config, l, gpu)?,
            Mixer::Attention => {
                let a = &config.attention;
                let (q, kv) = (a.heads * a.head_dim, a.kv_heads * a.head_dim);
                Mix::Attention(Attention {
                    q: tensors.weights(&name("attn_q.weight"), dim, 2 * q)?,
                    k: tensors.weights(&name("attn_k.weight"), dim, kv)?,
                    v: tensors.weights(&name("attn_v.weight"), dim, kv)?,
                    out: tensors.weights(&name("attn_output.weight"), q, dim)?,
                    q_norm: up(tensors.floats(&name("attn_q_norm.weight"), &[a.head_dim])?)?,
                    k_norm: up(tensors.floats(&name("attn_k_norm.weight"), &[a.head_dim])?)?,
                    indexer: Box::new(Self::indexer(tensors, config, l, gpu)?),
                })
            }
        };
        let m = &config.moe;
        let shapes = |hidden| {
            [
                ("gate", dim, hidden),
                ("up", dim, hidden),
                ("down", hidden, dim),
            ]
        };
        let [gates, ups, downs] = shapes(m.hidden).map(|(part, cols, rows)| {
            tensors.stack(
                &name(&format!("ffn_{part}_exps.weight")),
                cols,
                rows,
                m.experts,
            )
        });
        let (gates, ups, downs) = (gates?, ups?, downs?);
        let activation = Activation::SwiGlu { limit: 0.0 };
        let experts: Vec<Expert> = (0..m.experts)
            .map(|e| {
                let matrices = Matrices::gated(gates[e], ups[e], downs[e]);
                Expert::new(matrices.map(Weights::Mapped), activation)
            })
            .collect();
        let project = tensors.weights(&name("ffn_gate_inp.weight"), dim, m.experts)?;
        let picking = Picking {
            score: Score::Softmax,
            used: m.used,
            scale: 1.0,
            normalize: true,
        };
        let router = Router::new(project, vec![0.0; m.experts], picking);
        let [gate, up_shared, down] = shapes(m.shared_hidden).map(|(part, cols, rows)| {
            tensors.weights(&name(&format!("ffn_{part}_shexp.weight")), cols, rows)
        });
        Ok(Layer {
            number: l,
            before_mix: Self::hyper(tensors, config, &name("hc_attn"), true, gpu)?,
            mix,
            before_moe: Self::hyper(tensors, config, &name("hc_ffn"), true, gpu)?,
            moe: Moe {
                routed: experts::Moe::new(router, &experts, None),
                shared: Expert::new(Matrices::gated(gate?, up_shared?, down?), activation),
                shared_gate: Arc::new(up(
                    tensors.floats(&name("ffn_gate_inp_shexp.weight"), &[dim])?
                )?),
                ones: Arc::clone(few),
            },
        })
    }

    fn ple(tensors: &Tensors<'a>, config: &Config, gpu: &Gpu) -> Result<Ple<'a>, LoadError> {
        let (p, dim) = (&config.ple, config.dim);
        let width = config.hyper.copies * dim;
        let name = |part: &str| format!("blk.{}.ple_{part}.weight", p.layer);
        let norm = |part: &str| {
            gpu.upload(&tensors.floats(&name(part), &[width])?)
                .map_err(LoadError::from)
        };
        let conv = tensors.floats(&name("conv1d"), &[p.taps, width])?;
        Ok(Ple {
            key: tensors.weights(&name("key"), dim, width)?,
            value: tensors.weights(&name("value"), dim, dim)?,
            norms: [norm("norm_key")?, norm("norm_query")?, norm("norm_conv")?],
            conv: gpu.upload(&conv.iter().map(|&w| f16::from_f32(w)).collect::<Vec<_>>())?,
        })
    }

    fn delta_mix(
        tensors: &Tensors<'a>,
        config: &Config,
        l: usize,
        gpu: &'a Gpu,
    ) -> Result<Mix<'a>, LoadError> {
        let name = |part: &str| format!("blk.{l}.{part}");
        let sizes = config.delta;
        let up = |values: Vec<f32>| gpu.upload(&values);
        let (dim, heads) = (config.dim, sizes.value_heads);
        let joined = |whole, parts| Self::joined(tensors, &name(whole), parts, dim, gpu);
        let both = "attn_qkv_gate.weight";
        let parts = [
            (name("attn_qkv.weight"), sizes.channels()),
            (name("attn_gate.weight"), sizes.output()),
        ];
        let [channels, gate] = &parts;
        let projection = if tensors.has(&name(both)) || tensors.alike([&channels.0, &gate.0]) {
            Projection::Together(joined(both, &parts)?)
        } else {
            let matrix = |(name, rows): &(String, usize)| tensors.weights(name, dim, *rows);
            Projection::Apart([matrix(channels)?, matrix(gate)?])
        };
        let betas = ["ssm_beta.weight", "ssm_alpha.weight"].map(|part| (name(part), heads));
        Ok(Mix::Delta {
            projection,
            gates: joined("ssm_beta_alpha.weight", &betas)?,
            out: tensors.weights(&name("ssm_out.weight"), sizes.output(), config.dim)?,
            weights: DeltaWeights {
                conv: up(
                    tensors.floats(&name("ssm_conv1d.weight"), &[sizes.taps, sizes.channels()])?
                )?,
                dt: up(tensors.floats(&name("ssm_dt.bias"), &[heads])?)?,
                a: up(tensors.floats(&name("ssm_a"), &[heads])?)?,
                norm: up(tensors.floats(&name("ssm_norm.weight"), &[sizes.value_dim])?)?,
            },
        })
    }

    fn ngrams(config: &Config) -> NgramHash {
        let p = &config.ple;
        let tables = HashTables {
            token_map: None,
            multipliers: p.multipliers.clone(),
            primes: p.buckets.clone(),
            offsets: p.offsets.clone(),
        };
        let rules = NgramRules {
            max_ngram: p.ngram,
            heads: p.heads,
            before: Before::Cut(p.eos),
            picture: None,
            silent: Vec::new(),
        };
        NgramHash::new(tables, &rules)
    }

    /// Reads every matrix to its place in one pass over the files: the experts' where the places put
    /// them beside room for a context, the others onto the GPU.
    fn place(&mut self, files: &'a ModelFiles) -> Result<(), LoadError> {
        let (gpu, places) = (self.gpu, Arc::clone(&self.places));
        let runs: Vec<Runs> = (0..=self.layers.len()).map(|row| self.runs(row)).collect();
        let next = self.next.as_mut().map(|next| &mut next.layer);
        for (row, layer) in self.layers.iter_mut().chain(next).enumerate() {
            places.join(files, row, &mut layer.moe.routed, runs[row]);
        }
        let (config, drafted) = (self.config.clone(), self.drafted);
        let looked_up = self.ple.key.cols();
        let mut plan = Plan::new(files);
        // The weights every token needs take their memory before the experts measure theirs.
        let next = self.next.iter_mut().map(|next| &mut next.layer);
        let routers =
            (self.layers.iter_mut().chain(next)).map(|layer| layer.moe.routed.router_mut());
        place_routers(files, gpu, routers, Cut::Columns)?;
        if self.next.is_some() {
            self.rough = RoughHead::or_exact(gpu, &self.output, ROUGH_IDS)?;
        }
        let dense = plan_weights(&mut plan, Some(gpu), self.weights_mut(), Cut::Columns)?;
        let room = |pass| memory::lengths(&config, drafted, pass).room();
        let pass = places.longest_pass(gpu, passes(config.context), room, plan.in_memory())?;
        let lengths = memory::lengths(&config, drafted, pass);
        let blocks = Blocks {
            gpu,
            pass: lengths.longest(0, config.context),
            dim: config.dim,
            looked_up,
            room: lengths.room(),
            unused: lengths.unused(1, LENT_AHEAD),
            foresees: true,
        };
        let placing = places.place(files, &mut plan, Some(blocks))?;
        let mut read = plan.read()?;
        dense.settle(&mut read);
        places.settle(placing, &mut read)?;
        self.pass = pass;
        Ok(())
    }

    /// Has a read of the next pass give up waiting.
    #[cfg(test)]
    pub(crate) fn give_up(&mut self) {
        self.kernels.give_up();
    }

    /// Names a single token's reads, routes and writes that no tuned kernel fits.
    fn general(&self) -> Vec<String> {
        let (gpu, k, config) = (self.gpu, &self.kernels, &self.config);
        let (dim, copies) = (config.dim, config.hyper.copies);
        let read = |hyper: &Hyper| k.general_read(hyper.matrices_on(gpu)?, dim, copies);
        let many = |hyper: &Hyper| k.general_read_many(hyper.matrices_on(gpu)?, dim, copies);
        let mut parts = vec![read(&self.head)];
        parts.extend(self.next.iter().map(|next| read(&next.head)));
        let next = self.next.iter().map(|next| &next.layer);
        for layer in self.layers.iter().chain(next) {
            let (Mix::Delta { out, .. } | Mix::Attention(Attention { out, .. })) = &layer.mix;
            let write = (out.matrix_on(gpu)).and_then(|out| k.general_write(out, copies));
            let router = layer.moe.routed.router();
            let route = (layer.before_moe.matrices_on(gpu))
                .zip(router.matrix_on(gpu))
                .and_then(|(read, matrix)| k.general_route(read, matrix, copies, router.used()));
            parts.extend([
                read(&layer.before_mix),
                read(&layer.before_moe),
                many(&layer.before_mix),
                many(&layer.before_moe),
                write,
                route,
            ]);
        }
        parts.into_iter().flatten().collect()
    }

    /// Where its routed experts lie, and those of the networks beside it.
    #[must_use]
    pub fn places(&self) -> &Places<'a> {
        &self.places
    }

    /// The table its n-grams' rows are looked up in.
    #[must_use]
    pub fn lookups(&self) -> Lookups<'_> {
        Lookups {
            hash: &self.ngrams,
            tables: vec![&self.table],
        }
    }

    /// The rows of its layers in a profile, the next-token layer's the last.
    fn rows(&self) -> Range<usize> {
        0..self.layers.len() + usize::from(self.next.is_some())
    }

    /// Starts a pass of `tokens` tokens of `sequence` through the layers of `rows`, and readies the
    /// experts of those layers where the GPU picks among them.
    fn hold(
        &self,
        rows: Range<usize>,
        tokens: usize,
        sequence: &mut Sequence,
    ) -> Result<Held<'_, 'a>, GpuError> {
        let lengths = self.lengths();
        let lending = Lending {
            room: sequence.stays(tokens),
            unused: &mut |beside| lengths.free_beside(self.gpu, sequence, beside),
        };
        let mut held = (self.places).pass(Some(self.gpu), rows.clone(), tokens, Some(lending))?;
        if tokens <= FEW {
            let next = self.next.iter().map(|next| &next.layer);
            let layers = self.layers.iter().chain(next);
            let layers = layers.skip(rows.start).take(rows.len());
            held.ready(layers.map(|layer| &layer.moe.routed))?;
        }
        Ok(held)
    }

    /// Every matrix but the experts'.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        fn hyper<'h, 'a>(h: &'h mut Hyper<'a>) -> impl Iterator<Item = &'h mut Weights<'a>> {
            [&mut h.down, &mut h.up].into_iter().chain(&mut h.inject)
        }
        let mut all: Vec<&mut Weights<'a>> = Vec::new();
        let mut layers: Vec<&mut Layer<'a>> = self.layers.iter_mut().collect();
        if let Some(next) = &mut self.next {
            all.push(&mut next.pair);
            all.extend(hyper(&mut next.head));
            layers.push(&mut next.layer);
        }
        for layer in layers {
            all.extend(hyper(&mut layer.before_mix));
            match &mut layer.mix {
                Mix::Delta {
                    projection,
                    gates,
                    out,
                    ..
                } => {
                    all.extend(projection.matrices_mut());
                    all.extend([gates, out]);
                }
                Mix::Attention(a) => {
                    let Attention {
                        q,
                        k,
                        v,
                        out,
                        indexer,
                        ..
                    } = a;
                    all.extend([q, k, v, out, &mut indexer.q, &mut indexer.k]);
                }
            }
            all.extend(hyper(&mut layer.before_moe));
            all.extend(layer.moe.weights_mut());
        }
        all.extend([&mut self.ple.key, &mut self.ple.value]);
        all.extend(hyper(&mut self.head));
        all.push(&mut self.output);
        all.into_iter()
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The most tokens a sequence holds, prompt and answer together: the model's context, or as many
    /// as the GPU has room for the rows of beside a pass of one.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        TokenCount::of(self.lengths().context(self.config.context))
    }

    /// Lends the experts what a step of a new conversation leaves of the GPU's memory, filled with copies of the
    /// hottest; gives how many.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn fill_unused(&self) -> Result<ExpertCount, GpuError> {
        let (lengths, mut sequence) = (self.lengths(), self.sequence());
        let lending = Lending {
            room: None,
            unused: &mut |beside| lengths.free_beside(self.gpu, &mut sequence, beside),
        };
        self.places.fill_unused(lending)
    }

    /// How long its passes are.
    fn lengths(&self) -> Lengths<impl Fn(usize) -> Bytes, impl Fn(usize) -> Bytes> {
        memory::lengths(&self.config, self.drafted, self.pass).within(self.room)
    }

    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        let config = &self.config;
        let width = config.hyper.copies * config.dim;
        let state = |mixer: &Mixer| LayerState::new(config, &self.delta, *mixer);
        let next = config.next.as_ref().filter(|_| self.next.is_some());
        let held = Remembered {
            layers: config.layers.iter().map(state).collect(),
            history: Part::state_read_again(self.history_len()),
            normed: None,
            steps: Vec::new(),
            next: next.map(|mixer| {
                Box::new(NextState {
                    layer: state(mixer),
                    rows: NextRows::new(width),
                })
            }),
            notes: Notes {
                lookback: Lookback::default(),
                next: NextNotes::new(self.rough.as_ref()),
            },
        };
        Sequence::new(held, self.context()).on(Some(self.gpu))
    }

    /// What its passes of a few tokens captured.
    pub(crate) const fn captured(&self) -> &Graphs {
        &self.graphs
    }

    /// The GPU that runs it.
    pub(crate) const fn gpu(&self) -> &Gpu {
        self.gpu
    }

    /// The matrix whose products are the logits.
    pub(crate) const fn output(&self) -> &Weights<'a> {
        &self.output
    }

    /// The embedding of each of `tokens`.
    pub(crate) fn embedded(&self, tokens: &[TokenId]) -> Result<Buffer<f32>, GpuError> {
        lookup::embeddings_on_gpu(self.gpu, &self.embedding, tokens.into())
    }

    /// Whether it has the next-token layer, which drafts the token after the next.
    #[must_use]
    pub fn drafts(&self) -> bool {
        self.next.is_some()
    }

    /// Floats of the per-layer embedding's history.
    fn history_len(&self) -> usize {
        memory::history_rows(&self.config) * self.config.hyper.copies * self.config.dim
    }

    /// GPU memory lacking for `sequence` to read the positions `reads`, once the experts gave back
    /// what they were lent of it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot tell, or work queued on it before failed.
    pub fn lacks(
        &self,
        sequence: &mut Sequence,
        reads: &Range<Position>,
    ) -> Result<Bytes, GpuError> {
        let lengths = self.lengths();
        let left = (reads.end.0 - reads.start.0) as usize;
        let next = lengths.even(reads.start.0 as usize, left);
        lengths.lacks((self.gpu, &self.places), sequence, reads, next)
    }

    /// The sequence `saved` holds, on the GPU; `saved` stays its copy in host memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(&self, saved: Saved) -> Result<Sequence, GpuError> {
        let mut sequence = self.sequence();
        self.lacks(&mut sequence, &(saved.next()..saved.next()))?;
        sequence.load(Some(self.gpu), saved)?;
        Ok(sequence)
    }

    /// Runs `tokens` through the model after the sequence's earlier tokens, in as few passes as fit; the
    /// next token's logits.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work, [`GpuError::GaveUp`] when a read's blocks
    /// gave up waiting for each other; the sequence is then of no use.
    ///
    /// # Panics
    ///
    /// When the tokens take the sequence past [`Model::context`].
    pub fn forward(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
    ) -> Result<Vec<f32>, GpuError> {
        let logits = self.forward_for(tokens, sequence, Needs::All)?;
        Ok(logits.into_all())
    }

    /// [`Model::forward`], the logits as far as `needs` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_for(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        needs: Needs,
    ) -> Result<Logits, GpuError> {
        let mut rows = self.forward_rows(tokens, sequence, (false, needs), None)?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// [`Model::forward_for`] or, where `each`, [`Model::forward_each`], which hands the rows that `taps` asks for to
    /// what drafts beside the model.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`], and when the model was loaded without room for the rows.
    pub(crate) fn forward_tapped(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        (each, needs): (bool, Needs),
        taps: &mut Taps,
    ) -> Result<Vec<Logits>, GpuError> {
        assert!(
            matches!(self.drafted, Drafted::Beside(_)),
            "room for the rows"
        );
        self.forward_rows(tokens, sequence, (each, needs), Some(taps))
    }

    /// Runs `tokens` through the model after the sequence's earlier tokens, as
    /// [`Model::forward`] does; the logits after each of them, as far as `needs` says.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// As [`Model::forward`].
    pub fn forward_each(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        needs: Needs,
    ) -> Result<Vec<Logits>, GpuError> {
        let mut logits = Vec::with_capacity(tokens.len());
        let mut rest = tokens;
        while !rest.is_empty() {
            let (pass, after) = self.next_pass(rest, sequence)?;
            logits.extend(self.forward_rows(pass, sequence, (true, needs), None)?);
            rest = after;
        }
        Ok(logits)
    }

    /// The tokens of the next pass that reads `tokens` after those of `sequence`, and those after
    /// them.
    fn next_pass<'t>(
        &self,
        tokens: &'t [TokenId],
        sequence: &Sequence,
    ) -> Result<(&'t [TokenId], &'t [TokenId]), GpuError> {
        let lengths = self.lengths();
        let next = lengths.next_pass((self.gpu, &self.places), sequence, tokens.len())?;
        assert!(
            next > 0 || tokens.is_empty(),
            "the sequence fits the context"
        );
        Ok(tokens.split_at(next))
    }

    /// Rows of the vocabulary the logits hold.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.output.rows()
    }

    /// Runs `tokens` in as few passes as fit; the logits after the last token, or after each token of
    /// the last pass where `each`, as far as `needs` says; the rows that `taps` asks for go to its reader.
    fn forward_rows(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        logits: (bool, Needs),
        taps: Option<&mut Taps>,
    ) -> Result<Vec<Logits>, GpuError> {
        if !self.table.on_disk() {
            return self.run_passes(tokens, sequence, logits, taps);
        }
        let hashes = (self.ngrams).hash(tokens, &mut sequence.parts().notes.lookback.clone());
        lookup::reading_ahead(&[self.lookup(&hashes)], || {
            self.run_passes(tokens, sequence, logits, taps)
        })
    }

    /// The rows of the table that the n-grams of `hashes` name.
    fn lookup<'m>(&'m self, hashes: &'m Hashes) -> Lookup<'m> {
        Lookup {
            index: 0,
            table: &self.table,
            rows: hashes.layer(0),
            keys: hashes.keys(0),
        }
    }

    /// [`Model::forward_rows`], each row of the table read as a layer asks for it.
    fn run_passes(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        (each, needs): (bool, Needs),
        mut taps: Option<&mut Taps>,
    ) -> Result<Vec<Logits>, GpuError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        probes::forward_start(tokens.len(), sequence.next());
        let few = tokens.len() <= FEW;
        if !few {
            self.gpu.free_spare();
        }
        let (mut last, mut rest) = self.next_pass(tokens, sequence)?;
        while !rest.is_empty() {
            let mut held = self.hold(self.rows(), last.len(), sequence)?;
            let reaches = self.reaches(each, last.len(), rest.len());
            let asks = Asks {
                reaches,
                back: false,
                few: false,
                tapped: self.tapped(taps.as_deref(), last.len(), rest.len())?,
            };
            let at = sequence.next();
            let (streams, tapped) = self.pass(last, sequence, &mut held, asks)?;
            Taps::hand_out(taps.as_deref_mut(), tapped, at)?;
            self.keep_for_next(last, &streams, sequence, false)?;
            held.end()?;
            (last, rest) = self.next_pass(rest, sequence)?;
        }
        let mut held = self.hold(self.rows(), last.len(), sequence)?;
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = few.then(|| unsafe { self.gpu.untracked() });
        // A pass whose every row the caller reads can be taken back after its first token.
        let back = each && few && last.len() > 1;
        let reaches = self.reaches(each, last.len(), 0);
        let asks = Asks {
            reaches,
            back,
            few,
            tapped: self.tapped(taps.as_deref(), last.len(), 0)?,
        };
        let at = sequence.next();
        let (streams, tapped) = self.pass(last, sequence, &mut held, asks)?;
        probes::head_start();
        let width = self.config.hyper.copies * self.config.dim;
        let rows = if each { last.len() } else { 1 };
        let read = self.gpu.suffix(&streams, (last.len() - rows) * width)?;
        let forms = self.output.reads(self.gpu, rows);
        let Read { x, .. } = self.read_on(&mut read.into(), &self.head, forms, None)?;
        let logits = (self.output).apply_on_gpu(self.gpu, x.tokens())?;
        // The logits go over while the host readies the experts for the next pass.
        let logits = (self.kernels.rows).queue_logits(&logits, rows, needs)?;
        Taps::hand_out(taps, tapped, at)?;
        // Queued behind the logits, as only later tokens wait for it.
        self.keep_for_next(last, &streams, sequence, back)?;
        held.end()?;
        let logits = logits.read()?;
        // The pass that reads a step's drafts checks the reads that made them too.
        // TODO: have the logits wait for the trunk's reads alone on an OpenCL card, where this check waits for the
        // next-token layer's too: a flag of its own for those, checked before the sequence is marked.
        self.kernels.check_reads()?;
        probes::head_done();
        probes::forward_done(tokens.len());
        Ok(logits)
    }

    /// Room for the rows that `taps` asks for of a pass of `tokens` tokens, `ahead` more of the forward after them:
    /// none where the reader wants later ones alone.
    fn tapped(
        &self,
        taps: Option<&Taps>,
        tokens: usize,
        ahead: usize,
    ) -> Result<Option<Tapped>, GpuError> {
        let wanted = |taps: &Taps| tokens.min(taps.tokens.saturating_sub(ahead));
        let Some((taps, count)) = taps.map(|taps| (taps, wanted(taps))).filter(|to| to.1 > 0)
        else {
            return Ok(None);
        };
        let width = taps.layers.len() * self.config.dim;
        Ok(Some(Tapped {
            layers: taps.layers.to_vec(),
            mixed: taps.mixed,
            first: tokens - count,
            // SAFETY: each of the layers writes its part of every row.
            rows: unsafe { self.gpu.unwritten(count * width) }?,
        }))
    }

    /// By layer, how many of a pass of `tokens` tokens, `ahead` more of the forward after them, run
    /// through it to give what is read after the last layer, `each` one's logits asked for or not.
    fn reaches(&self, each: bool, tokens: usize, ahead: usize) -> Vec<Reach> {
        let rows = reach::Rows::read_after(each, self.drafts());
        reach::reaches(&self.keeps(), rows, tokens, ahead)
    }

    /// What each layer leaves for later tokens, which read every token's state or rows.
    fn keeps(&self) -> Vec<Keeps> {
        vec![Keeps::All; self.layers.len()]
    }

    /// The next-token layer's drafts after `token`, the trunk's next, with their chances among
    /// the ids its head reads: up to `most`, as far as a step of `plan` goes by the chances'
    /// product; and the time the drafts after the first took.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn draft(
        &self,
        sequence: &mut Sequence,
        token: TokenId,
        most: usize,
        plan: &payoff::Plan,
    ) -> Result<(Vec<Likeliest>, Duration), GpuError> {
        let Some(next) = self.next.as_ref().filter(|_| most > 0) else {
            return Ok((Vec::new(), Duration::ZERO));
        };
        let trunk = self.layers.len();
        self.catch_up(sequence)?;
        let at = sequence.next().0 as usize;
        sequence.make_room(Some(self.gpu), Position::after(at + most))?;
        let count = sequence.parts().notes.next.waiting() + 1;
        // TODO: enter the layer before each draft, as `pass::run` does, to tell the executor that it runs again.
        let mut held = self.hold(trunk..trunk + 1, 1, sequence)?;
        let given = sequence.given().clone();
        let parts = sequence.parts_mut();
        let Some(NextState { layer, rows }) = parts.next.as_deref_mut() else {
            return Ok((Vec::new(), Duration::ZERO));
        };
        // SAFETY: a few tokens' layer reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = (count <= FEW).then(|| unsafe { self.gpu.untracked() });
        let drafts = rows.draft(
            &self.kernels.rows,
            &mut parts.notes.next,
            token,
            most,
            plan,
            &self.output,
            self.rough.as_ref(),
            |read, kept| self.next_row(next, layer, &given, read, kept, &mut held),
            |streams| {
                let int8 = self.output.takes_int8(self.gpu, 1);
                Ok(self.read_few(streams, &next.head, int8)?.x)
            },
        )?;
        held.end()?;
        Ok(drafts)
    }

    /// Gives each delta net room in `steps`, where they have none yet, for those of any pass that
    /// can be taken back inside.
    fn make_steps(&self, steps: &mut Vec<Option<DeltaSteps>>) -> Result<(), GpuError> {
        if steps.is_empty() {
            *steps = (self.config.layers.iter())
                .map(|mixer| match mixer {
                    Mixer::Delta => self.delta.steps(FEW).map(Some),
                    Mixer::Attention => Ok(None),
                })
                .collect::<Result<_, _>>()?;
        }
        Ok(())
    }

    /// Takes `sequence` back to `to` within its last pass, as if it had read only the tokens
    /// before; whether it stands there, which needs a pass of a few tokens with every row read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the states back; the sequence is then of no
    /// use.
    pub fn cut(&self, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        let Some(kept) = sequence.cut(Some(self.gpu), to)? else {
            return Ok(to == sequence.next());
        };
        let held = sequence.parts_mut();
        (self.delta).go_back(held.deltas(), TokenCount::of(kept.len()))?;
        let width = self.config.hyper.copies * self.config.dim;
        if let Some(normed) = &held.normed {
            let normed = normed.slice(..kept.len() * width);
            (self.kernels).ple_history(held.history.on_gpu_mut(), &normed, width)?;
        }
        self.ngrams.follow(&kept, &mut held.notes.lookback);
        held.notes.next.passed(&kept);
        Ok(true)
    }

    /// Has the delta nets' states stand where `sequence` does, for what reads them but a pass.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work; the sequence is then of no use.
    pub fn settle_states(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        self.delta.settle(sequence.parts_mut().deltas())
    }

    /// Has the next-token layer read what it has yet to of the trunk's rows that `sequence` keeps,
    /// where that is a few tokens or more; the last pass then stays read.
    fn catch_up(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        sequence.settle();
        let given = sequence.given().clone();
        let Remembered { next, notes, .. } = sequence.parts_mut();
        let (Some(next), Some(state)) = (&self.next, next.as_deref_mut()) else {
            return Ok(());
        };
        let NextState { layer, rows } = state;
        rows.catch_up(self.gpu, &mut notes.next, |read, kept| {
            let streams = self.next_streams(next, &given, read, kept)?;
            let span = self.span(&given, read.start, read.tokens.len())?;
            self.keep_block(&next.layer, (layer, None), &mut streams.into(), &span)
        })
    }

    /// Keeps a trunk pass's `streams` of `tokens` for the next-token layer, which catches up on
    /// what it has yet to read once that is a few tokens or more, but for a pass that can be taken
    /// `back` with the next.
    fn keep_for_next(
        &self,
        tokens: &[TokenId],
        streams: &Slice<f32>,
        sequence: &mut Sequence,
        back: bool,
    ) -> Result<(), GpuError> {
        let given = sequence.given().clone();
        let Remembered { next, notes, .. } = sequence.parts_mut();
        let (Some(next), Some(state)) = (&self.next, next.as_deref_mut()) else {
            return Ok(());
        };
        let NextState { layer, rows } = state;
        let notes = &mut notes.next;
        rows.keep(self.gpu, notes, tokens, streams, back, |read, kept| {
            let streams = self.next_streams(next, &given, read, kept)?;
            let span = self.span(&given, read.start, read.tokens.len())?;
            self.keep_block(&next.layer, (layer, None), &mut streams.into(), &span)
        })
    }

    /// The streams from which the next-token layer reads the tokens of `read`, each made of its
    /// embedding and its row of the trunk's streams in `kept`.
    fn next_streams(
        &self,
        next: &Next<'a>,
        given: &Given,
        read: &behind::Read,
        kept: &View<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let entering = given.over(Position::after(read.start), &read.tokens);
        let embedded = lookup::embeddings_on_gpu(gpu, &self.embedding, entering)?;
        let int8 = (next.pair).takes_int8(gpu, read.tokens.len() * config.hyper.copies);
        let (rows, norms) = (&self.kernels.rows, [&*next.enorm, &*next.hnorm]);
        let paired = rows.next_rows(&embedded, kept, norms, config.norm_eps, int8)?;
        next.pair.apply_on_gpu(gpu, paired.tokens())
    }

    /// Has the next-token layer read the tokens of `read`, each beside its row of the trunk's
    /// streams in `kept`; the layer's streams after the last of them.
    fn next_row(
        &self,
        next: &Next<'a>,
        state: &mut LayerState,
        given: &Given,
        read: &behind::Read,
        kept: &View<f32>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Buffer<f32>, GpuError> {
        // TODO: capture a later draft's launches while the one before is awaited: 280 us for 298 with Qwen4-35B (A40).
        let streams = self.next_streams(next, given, read, kept)?;
        let width = self.config.hyper.copies * self.config.dim;
        // TODO: read the tokens before the last in the last one's launches, about 80 us a pass (A40).
        let (before, last) = next_token::split_last(self.gpu, streams, width)?;
        if let Some(before) = before {
            let state = (&mut *state, None);
            let span = self.span(given, read.start, read.tokens.len() - 1)?;
            self.keep_block(&next.layer, state, &mut before.into(), &span)?;
        }
        let mut streams = last.into();
        let span = self.span(given, read.start + read.tokens.len() - 1, 1)?;
        self.run_block(&next.layer, state, &mut streams, &span, held)?;
        self.settled(streams)
    }

    /// Runs one pass of `tokens`, at least one, as `asks` says, its experts where `held` has them; the streams of all of
    /// them, and the rows for what drafts beside the model.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        held: &mut Held<'_, 'a>,
        asks: Asks,
    ) -> Result<(Buffer<f32>, Option<Tapped>), GpuError> {
        let (gpu, config, count) = (self.gpu, &self.config, tokens.len());
        let Asks {
            reaches,
            back,
            few,
            tapped,
        } = asks;
        self.catch_up(sequence)?;
        sequence.begin(Some(gpu), tokens, back)?;
        let start = sequence.next().0 as usize;
        let given = sequence.given().clone();
        let entering = given.over(sequence.next(), tokens);
        let span = self.span(&given, start, count)?;
        let parts = sequence.parts_mut();
        parts.normed = None;
        if back {
            self.make_steps(&mut parts.steps)?;
        }
        let hashes = self.ngrams.hash(tokens, &mut parts.notes.lookback);
        let looks_up = |layer| (layer == config.ple.layer).then(|| self.lookup(&hashes));
        let lookups = (0..self.layers.len()).map(looks_up);
        let mut looked_up = LookedUp::new(gpu, held.lane(), lookups);
        let rows = &self.kernels.rows;
        let streams = lookup::streams_on_gpu(rows, &self.embedding, entering, config.hyper.copies)?;
        // Uploaded before a graph captures the work that reads them.
        rows.ones(count * config.indexer.heads)?;
        // A graph holds the launches of tokens that stand in a line.
        let captures = few && gpu.captures() && span.in_line();
        let mut graphs = captures.then(|| self.graphs.of(count));
        let mut pass = Pass {
            model: self,
            reaches,
            span,
            back,
            captures,
            parts,
            streams: Streams {
                tapped,
                ..streams.into()
            },
        };
        let graphs = graphs.as_deref_mut();
        pass::run(gpu, &mut pass, &mut looked_up, held, graphs)?;
        let tapped = pass.streams.tapped.take();
        let streams = self.settled(pass.streams)?;
        sequence.read_to(Position::after(start + count));
        Ok((streams, tapped))
    }

    /// The `count` tokens from position `start` on, of a sequence with the rows of `given`.
    fn span(
        &self,
        given: &Given,
        start: usize,
        count: usize,
    ) -> Result<Stands<Standing>, GpuError> {
        let stands = Stands::of(
            given,
            Position::after(start),
            count,
            self.config.indexer.ratio,
        );
        stands.on(self.gpu, self.config.attention.in_turn)
    }

    /// Runs `layer` with its part `state` of a sequence on the streams of the tokens of `span`.
    fn run_block(
        &self,
        layer: &Layer<'a>,
        state: &mut LayerState,
        streams: &mut Streams,
        span: &Stands<Standing>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        if let Some(started) = self.start_block(layer, (state, None), streams, span, held)? {
            streams.write = Some(Self::finish_block(layer, started, held)?);
        }
        Ok(())
    }

    /// Runs `layer` with its `state` on the streams of the tokens of `span` as far as it goes
    /// before its routes; gives what is left of it, nothing where no routes are waited for.
    fn start_block(
        &self,
        layer: &Layer<'a>,
        state: (&mut LayerState, Option<&mut DeltaSteps>),
        streams: &mut Streams,
        span: &Stands<Standing>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Option<Started<'a>>, GpuError> {
        let count = streams.rows.len() / (self.config.hyper.copies * self.config.dim);
        // The read routes by the plain values, so under a bonus the routing is a launch of its own.
        let routes = (held.picks_here(&layer.moe.routed, count)
            && held.lifted(&layer.moe.routed).is_none())
        .then(|| layer.moe.routed.router());
        self.mix_block(layer, state, streams, span, routes)?;
        probes::moe_start(layer.number, count);
        let forms = layer.moe.reads(&self.kernels, held, count);
        let Read {
            x,
            injections,
            route,
            begun,
        } = self.read_on(streams, &layer.before_moe, forms, routes)?;
        let experts = layer.moe.start(&self.kernels, held, &x, route)?;
        begun.map_or(Ok(()), |begun| self.gpu.end(begun))?;
        let started = Started {
            x,
            injections,
            experts,
        };
        if started.experts.waits() {
            return Ok(Some(started));
        }
        streams.write = Some(Self::finish_block(layer, started, held)?);
        Ok(None)
    }

    /// Runs the delta net or the attention of `layer` with its `state` on the streams of the tokens of
    /// `span`, whose read after it routes them by `router` where the GPU does.
    fn mix_block(
        &self,
        layer: &Layer<'a>,
        state: (&mut LayerState, Option<&mut DeltaSteps>),
        streams: &mut Streams,
        span: &Stands<Standing>,
        router: Option<&Router>,
    ) -> Result<(), GpuError> {
        let count = streams.rows.len() / (self.config.hyper.copies * self.config.dim);
        let mixer = match layer.mix {
            Mix::Delta { .. } => c"delta net",
            Mix::Attention(_) => c"attention",
        };
        probes::mixer_start(mixer, layer.number, count);
        let forms = layer.mix.reads(self.gpu, count);
        let Read { x, injections, .. } = self.read_for_mix(layer, streams, forms)?;
        let (y, out) = self.mix(&layer.mix, x.tokens(), state, span)?;
        let (gpu, k, copies) = (self.gpu, &self.kernels, self.config.hyper.copies);
        // The write goes with the products, unless the experts' read adds it.
        let write = Some(gpu::Written::Summed);
        streams.begun = self.begin_read(&layer.before_moe, count, write, router)?;
        let added = (streams.begun.as_ref())
            .is_some_and(|begun| !matches!(begun.way, Way::Apart | Way::Routed));
        let Injections { rows, from } = &injections;
        match out.matrix_on(gpu).filter(|_| !added) {
            Some(matrix) if count == 1 && k.writes_out(matrix, copies) => {
                let y = y.tokens().int8_rows(gpu, out.cols(), Rounding::Plain)?;
                k.hyper_write_out(&mut streams.rows, matrix, &y, rows, *from, copies)?;
            }
            Some(matrix) if k.writes_few_out(matrix, count, copies) => {
                let rounding = matrix.rounding().expect("a matrix multiplied in int8");
                let y = y.tokens().int8_rows(gpu, out.cols(), rounding)?;
                k.hyper_write_few_out(&mut streams.rows, matrix, &y, rows, *from, copies)?;
            }
            _ => {
                let out = Output::Summed(out.apply_on_gpu(gpu, y.tokens())?);
                streams.write = Some(Waiting { out, injections });
            }
        }
        probes::mixer_done(layer.number);
        Ok(())
    }

    /// The read of the `streams` ahead of the first part of `layer` in `forms`, which leaves what drafts beside the
    /// model its row of each token.
    fn read_for_mix(
        &self,
        layer: &Layer<'a>,
        streams: &mut Streams,
        forms: Forms,
    ) -> Result<Read<Formed>, GpuError> {
        let (rows, dim) = (&self.kernels.rows, self.config.dim);
        let Some((mut tapped, nth)) = streams.tapped_at(layer.number) else {
            return self.read_on(streams, &layer.before_mix, forms, None);
        };
        let (stride, first) = (tapped.layers.len() * dim, tapped.first);
        let read = if tapped.mixed {
            let forms = forms | Forms::FLOATS;
            let read = self.read_on(streams, &layer.before_mix, forms, None)?;
            let x = read.x.floats().slice(first * dim..);
            rows.mean_streams(&x, 1, dim, &mut tapped.rows.slice_mut(nth * dim..), stride)?;
            read
        } else {
            self.settle(streams)?;
            let copies = self.config.hyper.copies;
            let entering = streams.rows.slice(first * copies * dim..);
            let mut to = tapped.rows.slice_mut(nth * dim..);
            rows.mean_streams(&entering, copies, dim, &mut to, stride)?;
            self.read_on(streams, &layer.before_mix, forms, None)?
        };
        streams.tapped = Some(tapped);
        Ok(read)
    }

    /// [`Model::mix_block`] as far as later tokens read it, where nothing reads what it writes to the
    /// streams.
    fn keep_block(
        &self,
        layer: &Layer<'a>,
        (state, steps): (&mut LayerState, Option<&mut DeltaSteps>),
        streams: &mut Streams,
        span: &Stands<Standing>,
    ) -> Result<(), GpuError> {
        let (Mix::Attention(attention), LayerState::Attention(rows)) = (&layer.mix, &mut *state)
        else {
            // TODO: a delta net's scan without the outputs, which nothing reads here.
            self.mix_block(layer, (state, steps), streams, span, None)?;
            streams.begun = None;
            return Ok(());
        };
        let count = streams.rows.len() / (self.config.hyper.copies * self.config.dim);
        probes::mixer_start(c"attention", layer.number, count);
        let forms = products::forms(self.gpu, &attention.keeping(), count);
        let Read { x, .. } = self.read_for_mix(layer, streams, forms)?;
        self.keep_rows(attention, rows, x.tokens(), span)?;
        probes::mixer_done(layer.number);
        Ok(())
    }

    /// Takes what later tokens read of the tokens of `x`, those of `span`, into `rows`.
    fn keep_rows(
        &self,
        weights: &Attention,
        rows: &mut Rows,
        x: Tokens,
        span: &Stands<Standing>,
    ) -> Result<(), GpuError> {
        let (gpu, tokens) = (self.gpu, x.len() / self.config.dim);
        let [new_keys, new_values, index] = products::of_each(gpu, weights.keeping(), x)?;
        let blocks = rows.blocks.on_gpu_mut();
        let index_keys = &mut rows.index_keys;
        gpu.beside(
            || self.keep_index(&weights.indexer, &index, index_keys, blocks, span),
            || {
                self.keep_heads(
                    weights,
                    [&new_keys, &new_values],
                    &mut rows.kept,
                    span,
                    tokens,
                )
            },
        )?;
        Ok(())
    }

    /// Takes the heads of `tokens` tokens, those of `span`, made of their `products` with the key and
    /// value matrices of `weights`, into `kept`.
    fn keep_heads(
        &self,
        weights: &Attention,
        [keys, values]: [&Slice<f32>; 2],
        kept: &mut KeyValues,
        span: &Stands<Standing>,
        tokens: usize,
    ) -> Result<(), GpuError> {
        let a = &self.config.attention;
        let prepare = |norm, rope_dim| Prepare {
            norm,
            rope_dim,
            rope_base: a.rope_base,
            pairs: Pairs::Halves,
            at: span.tokens.at(),
            eps: self.config.norm_eps,
        };
        let new = [
            (keys, prepare(Some(&weights.k_norm), a.rope_dim)),
            (values, prepare(None, 0)),
        ];
        (self.kernels.attention).keep(new, kept, span.start.0 as usize, tokens)
    }

    /// Runs the rest of `layer` after the work `started`; gives its experts' write into the streams.
    fn finish_block(
        layer: &Layer<'a>,
        started: Started<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Waiting, GpuError> {
        let Started {
            x,
            injections,
            experts,
        } = started;
        let out = layer.moe.finish(held, x, experts)?;
        probes::moe_done(layer.number);
        Ok(Waiting { out, injections })
    }

    /// The projections by which `hyper` reads the streams of `tokens` tokens in f16, where it does.
    fn projections_of_many<'m>(&self, hyper: &'m Hyper, tokens: usize) -> Option<Projections<'m>> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        (hyper.matrices_on(self.gpu)).filter(|&by| self.kernels.reads_many(by, dim, copies, tokens))
    }

    /// The rows of `streams` with the write that waits for the next read added.
    fn settled(&self, mut streams: Streams) -> Result<Buffer<f32>, GpuError> {
        self.settle(&mut streams)?;
        Ok(streams.rows)
    }

    /// Adds the write that waits for the next read to the `streams`.
    fn settle(&self, streams: &mut Streams) -> Result<(), GpuError> {
        match streams.write.take() {
            Some(waiting) => self.write(&mut streams.rows, &waiting),
            None => Ok(()),
        }
    }

    /// Adds the write `waiting` to the streams `rows`.
    fn write(&self, rows: &mut Slice<f32>, waiting: &Waiting) -> Result<(), GpuError> {
        let (k, copies) = (&self.kernels, self.config.hyper.copies);
        let write = waiting.write();
        match write.out {
            BlockOutput::Summed(out) => {
                k.hyper_write(rows, out, write.projected, write.rank, copies)
            }
            BlockOutput::Parts(parts) => {
                k.hyper_write_parts(rows, &parts, write.projected, write.rank, copies)
            }
        }
    }

    /// Begins the read of `tokens` tokens' streams by `hyper` in the way it goes, after `write` where one waits, up to
    /// where `router` has routed them.
    fn begin_read(
        &self,
        hyper: &Hyper,
        tokens: usize,
        write: Option<gpu::Written>,
        router: Option<&Router>,
    ) -> Result<Option<Begun>, GpuError> {
        let Some(by) = hyper.matrices_on(self.gpu) else {
            return Ok(None);
        };
        let sizes = (self.config.dim, self.config.hyper.copies);
        let router = router.and_then(|router| Some((router.matrix_on(self.gpu)?, router.used())));
        (self.kernels).begin_read(by, sizes, tokens, ReadWith { write, router })
    }

    /// The tokens' read of the streams, in `forms` in a long pass, else in f32 and plain int8 rows, and what weighs
    /// the write after it; a few tokens' read routes them by `router` where one launch can, and a read that is timed
    /// ends once `router` has routed the tokens.
    fn read_on(
        &self,
        streams: &mut Streams,
        hyper: &Hyper,
        forms: Forms,
        router: Option<&Router>,
    ) -> Result<Read<Formed>, GpuError> {
        let (dim, copies) = (self.config.dim, self.config.hyper.copies);
        let tokens = streams.rows.len() / (copies * dim);
        if let Some(by) = self.projections_of_many(hyper, tokens) {
            return self.read_many(streams, &hyper.norm, by, forms);
        }
        if (streams.write.as_ref()).is_some_and(Waiting::makes_gates) {
            self.settle(streams)?;
        }
        let (begun, writes) = if let Some(begun) = streams.begun.take() {
            (Some(begun), true)
        } else {
            let written = |waiting: &Waiting| waiting.written(tokens * dim);
            let write = streams.write.as_ref().map(written);
            (
                self.begin_read(hyper, tokens, write, router)?,
                write.is_some(),
            )
        };
        let (forms, way) = (forms.plain(), begun.as_ref().map(|begun| begun.way));
        let Read {
            x,
            injections,
            route,
            ..
        } = match (way, hyper.matrices_on(self.gpu)) {
            (Some(way), Some(by)) if is_at_once(way) => {
                let write = streams.write.take();
                let source = match &write {
                    Some(waiting) => Source::Writing(&mut streams.rows, waiting.write()),
                    None => Source::Settled(&streams.rows),
                };
                self.read_at_once(source, &hyper.norm, by, forms, way)?
            }
            (way, by) => {
                self.settle(streams)?;
                let at_once = by.zip(router).filter(|_| way == Some(Way::Routed));
                if let Some((by, router)) = at_once {
                    self.read_routed(&streams.rows, &hyper.norm, by, forms, router)?
                } else if writes {
                    self.read_few(&streams.rows, hyper, forms)?
                } else {
                    self.read_in_steps(&streams.rows, hyper, forms)?
                }
            }
        };
        let mut begun = begun;
        if router.is_none()
            && let Some(begun) = begun.take()
        {
            self.gpu.end(begun)?;
        }
        Ok(Read {
            x: x.into(),
            injections,
            route,
            begun,
        })
    }

    /// [`Model::read_on`] of a long pass, in f16.
    fn read_many(
        &self,
        streams: &mut Streams,
        norm: &Slice<f32>,
        by: Projections,
        forms: Forms,
    ) -> Result<Read<Formed>, GpuError> {
        let (config, hyper) = (&self.config, &self.config.hyper);
        let waiting = (streams.write).take_if(|waiting| matches!(waiting.out, Output::Summed(_)));
        self.settle(streams)?;
        let read = (self.kernels).hyper_read_many(
            &mut streams.rows,
            waiting.as_ref().and_then(Waiting::summed),
            norm,
            by,
            config.dim,
            hyper.copies,
            config.norm_eps,
            forms,
        )?;
        Ok(Read {
            x: read.mixed,
            injections: Injections::after(hyper.rank, read.projected),
            route: None,
            begun: None,
        })
    }

    /// Reads the streams of `tokens` tokens after a block's output as a layer's two reads in a long pass do, all of
    /// zeros, where one does and a pass as long has room: what times those launches by themselves.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(crate) fn read_zeros(&self, tokens: usize) -> Result<Zeros, GpuError> {
        let (gpu, dim, hyper) = (self.gpu, self.config.dim, &self.config.hyper);
        // A shared expert reads f32 and routed ones int8, a mixer f16.
        let every = Forms::FLOATS | Forms::HALVES | Forms::int8(Rounding::Plain);
        let read = self.layers.iter().find_map(|layer| {
            let reads = [&layer.before_mix, &layer.before_moe];
            let by = reads.map(|read| self.projections_of_many(read, tokens));
            by[0]
                .zip(by[1])
                .map(|(mix, moe)| [(reads[0], mix, Forms::HALVES), (reads[1], moe, every)])
        });
        let Some(reads) = read.filter(|_| tokens <= self.pass) else {
            return Ok(Zeros::NoReads);
        };
        let all = Position(0)..Position::after(tokens);
        if self.lacks(&mut self.sequence(), &all)?.0 > 0 {
            return Ok(Zeros::NoRoom);
        }
        let mut rows = Some(gpu.zeros(tokens * hyper.copies * dim)?);
        for (read, by, forms) in reads {
            let injections = gpu.zeros(tokens * (hyper.rank + hyper.copies))?;
            let mut streams = Streams {
                rows: rows.take().expect("streams for each read"),
                write: Some(Waiting {
                    out: Output::Summed(gpu.zeros(tokens * dim)?),
                    injections: Injections::after(hyper.rank, injections),
                }),
                begun: None,
                tapped: None,
            };
            self.read_many(&mut streams, &read.norm, by, forms)?;
            rows = Some(streams.rows);
        }
        Ok(Zeros::Ran)
    }

    /// [`Model::read_on`] of a few tokens in one launch with their route by `router`.
    fn read_routed(
        &self,
        streams: &Slice<f32>,
        norm: &Slice<f32>,
        by: Projections,
        int8: bool,
        router: &Router,
    ) -> Result<Read<TokenFloats>, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let tokens = streams.len() / norm.len();
        // SAFETY: the kernel given them writes every group of every row.
        let mut rounded = unsafe { products::int8_room(gpu, tokens, config.dim, int8) }?;
        let RoutedRead { read, route } = (self.kernels).hyper_read_routed(
            streams,
            norm,
            by,
            router.matrix_on(gpu).expect("a router on the GPU"),
            router.bias_on(gpu)?,
            router.used(),
            config.norm_eps,
            rounded.as_deref_mut(),
        )?;
        Ok(Read {
            x: TokenFloats::new(read.mixed, rounded),
            injections: Injections::after(config.hyper.rank, read.projected),
            route: Some(route),
            begun: None,
        })
    }

    /// [`Model::read_on`] of a few tokens in one launch in `way`, which adds the write that waits for it.
    fn read_at_once(
        &self,
        streams: Source,
        norm: &Slice<f32>,
        by: Projections,
        int8: bool,
        way: Way,
    ) -> Result<Read<TokenFloats>, GpuError> {
        let (gpu, dim, hyper) = (self.gpu, self.config.dim, &self.config.hyper);
        let tokens = streams.len() / (hyper.copies * dim);
        // SAFETY: the kernel given them writes every group of every row.
        let mut rounded = unsafe { products::int8_room(gpu, tokens, dim, int8) }?;
        let read = (self.kernels).hyper_read_persistent(
            streams,
            norm,
            by,
            dim,
            hyper.copies,
            self.config.norm_eps,
            rounded.as_deref_mut(),
            way,
        )?;
        Ok(Read {
            x: TokenFloats::new(read.mixed, rounded),
            injections: match read.injected {
                Some(rows) => Injections::after(0, rows),
                None => Injections::after(hyper.rank, read.projected),
            },
            route: None,
            begun: None,
        })
    }

    /// [`Model::read_on`] of streams that no write waits for, in one launch or a kernel a step.
    fn read_few(
        &self,
        streams: &Slice<f32>,
        hyper: &Hyper,
        int8: bool,
    ) -> Result<Read<TokenFloats>, GpuError> {
        let gpu = self.gpu;
        let tokens = streams.len() / (self.config.dim * self.config.hyper.copies);
        let begun = self.begin_read(hyper, tokens, None, None)?;
        let way = begun.as_ref().map(|begun| begun.way);
        let read = match (way, hyper.matrices_on(gpu)) {
            (Some(way), Some(by)) if is_at_once(way) => {
                self.read_at_once(Source::Settled(streams), &hyper.norm, by, int8, way)?
            }
            _ => self.read_in_steps(streams, hyper, int8)?,
        };
        begun.map(|begun| gpu.end(begun)).transpose()?;
        Ok(read)
    }

    /// [`Model::read_few`] by a kernel a step.
    fn read_in_steps(
        &self,
        streams: &Slice<f32>,
        hyper: &Hyper,
        int8: bool,
    ) -> Result<Read<TokenFloats>, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let (dim, copies, rank) = (config.dim, config.hyper.copies, config.hyper.rank);
        let tokens = streams.len() / (copies * dim);
        // SAFETY: the kernel given them writes every group of every row.
        let rows_of = |wanted, cols| unsafe { products::int8_room(gpu, tokens, cols, wanted) };
        let k = &self.kernels;
        let norm = Norm {
            weight: &hyper.norm,
            width: dim,
            eps: config.norm_eps,
            squares: Squares::Floats,
        };
        let normed = k
            .rows
            .normed_rows(streams, &norm, hyper.down.takes_int8(gpu, tokens))?;
        let projected = (hyper.down).apply_on_gpu(gpu, normed.tokens())?;
        let own = hyper.inject.as_ref();
        let own = own.map(|inject| inject.apply_on_gpu(gpu, normed.tokens()));
        let own = own.transpose()?.map(|rows| Injections::after(0, rows));
        let normed = normed.into_floats();
        let up_int8 = hyper.up.takes_int8(gpu, tokens);
        let single = tokens == 1 && up_int8;
        let one_launch =
            (hyper.up.matrix_on(gpu)).filter(|up| single && k.reads_up(up, dim, copies));
        let mut rounded = rows_of(int8, dim)?;
        if let Some(up) = one_launch {
            let rows = rounded.as_deref_mut();
            let floats = k.hyper_read_up(&projected, up, &normed, dim, copies, rows)?;
            return Ok(Read {
                x: TokenFloats::new(floats, rounded),
                injections: own.unwrap_or_else(|| Injections::after(rank, projected)),
                route: None,
                begun: None,
            });
        }
        let mut low_rows = rows_of(up_int8, rank)?;
        let rows = low_rows.as_deref_mut();
        let low = TokenFloats {
            floats: k.hyper_low(&projected, hyper.down.rows(), rank, copies, rows)?,
            rounded: low_rows,
        };
        let gates = hyper.up.apply_on_gpu(gpu, low.tokens())?;
        let floats = k.hyper_mix(&normed, &gates, dim, copies, rounded.as_deref_mut())?;
        Ok(Read {
            x: TokenFloats::new(floats, rounded),
            injections: own.unwrap_or_else(|| Injections::after(rank, projected)),
            route: None,
            begun: None,
        })
    }

    /// The mixer's outputs for the tokens of `x`, and the out projection that takes them; a
    /// delta net's means to go back inside them go to `steps` where given.
    fn mix<'m>(
        &self,
        mix: &'m Mix<'a>,
        x: Tokens,
        (state, steps): (&mut LayerState, Option<&mut DeltaSteps>),
        span: &Stands<Standing>,
    ) -> Result<(Written, &'m Weights<'a>), GpuError> {
        let tokens = x.len() / self.config.dim;
        match (mix, state) {
            (
                Mix::Delta {
                    projection,
                    gates,
                    out,
                    weights,
                },
                LayerState::Delta(state),
            ) => {
                let (gpu, delta, held) = (self.gpu, &self.delta, (state, steps));
                let reads = out.reads(gpu, tokens);
                let y = match projection {
                    Projection::Together(both) => {
                        let [rows, gated] = products::of_each(gpu, [both, gates], x)?;
                        let rows = Projected::Together(&rows);
                        delta.forward(weights, rows, &gated, tokens, held, reads)
                    }
                    Projection::Apart([channels, gate]) => {
                        let matrices = [channels, gate, gates];
                        let [channels, gate, gated] = products::of_each(gpu, matrices, x)?;
                        let rows = Projected::Apart([&channels, &gate]);
                        delta.forward(weights, rows, &gated, tokens, held, reads)
                    }
                }?;
                Ok((y, out))
            }
            (Mix::Attention(weights), LayerState::Attention(rows)) => {
                Ok((self.attention(weights, rows, x, span)?, &weights.out))
            }
            _ => unreachable!("a layer's state is of its mixer"),
        }
    }

    /// Attention of the tokens of `x`, those of `span`, over the rows so far and theirs: the
    /// heads' gated outputs, in the form the out projection reads them in.
    fn attention(
        &self,
        weights: &Attention,
        rows: &mut Rows,
        x: Tokens,
        span: &Stands<Standing>,
    ) -> Result<Written, GpuError> {
        let (gpu, start) = (self.gpu, (span.start.0 as usize));
        let tokens = x.len() / self.config.dim;
        let Attention {
            q,
            k,
            v,
            out,
            q_norm,
            indexer,
            ..
        } = weights;
        let Rows {
            kept,
            index_keys,
            blocks,
        } = rows;
        let blocks = blocks.on_gpu_mut();
        let a = &self.config.attention;
        let hd = a.head_dim;
        // A few tokens attend each as a single token, which gives their rows its bits.
        let alone = (2..=FEW).contains(&tokens);
        // More attend by lists too where no mask tells their picked blocks apart.
        let lists = alone || !AttentionKernels::masks(self.config.indexer.ratio);
        // The index reads the tokens alone, so it runs beside the heads.
        let index = gpu.fork(|| self.index(indexer, x, index_keys, blocks, span, lists))?;
        let [full, new_keys, new_values] = products::of_each(gpu, [q, k, v], x)?;
        let prepare = |norm, rope_dim| Prepare {
            norm,
            rope_dim,
            rope_base: a.rope_base,
            pairs: Pairs::Halves,
            at: span.tokens.at(),
            eps: self.config.norm_eps,
        };
        let paired = HeadsIn {
            stride: 2 * hd,
            offset: 0,
            heads: a.heads,
        };
        // SAFETY: preparing writes every head of every token.
        let mut queries = unsafe { gpu.unwritten::<f16>(tokens * a.heads * hd) }?;
        let k = &self.kernels;
        let turned = gpu.fork(|| {
            k.attention.prepare_heads(
                &full,
                paired,
                prepare(Some(q_norm), a.rope_dim),
                &mut queries,
                HeadsOut::packed(hd),
                0,
                tokens,
            )
        })?;
        self.keep_heads(weights, [&new_keys, &new_values], kept, span, tokens)?;
        turned.join()?;
        let index = index.join()?;
        let stored = kept.stored();
        let layout = HeadsIn {
            offset: hd,
            ..paired
        };
        let picks = (index.as_ref()).map(|index| index.picks(self.config.indexer.ratio));
        let (heads, rows) = (a.grouped(), full.slice(..));
        let gates = Some(attention::Gates {
            rows: &rows,
            layout,
        });
        let (queries, picks, reads) = (queries.slice(..), picks.as_ref(), out.reads(gpu, tokens));
        let k = &k.attention;
        if alone {
            k.attend_each(&queries, stored, heads, start, gates, picks, reads)
        } else {
            k.attend(&queries, stored, heads, start, gates, picks, reads)
        }
    }

    /// Adds the index keys of the tokens of `x`, those of `span`, to the unfinished block's
    /// `index_keys` and pools the `blocks` they complete; where the last token sees more blocks
    /// than the indexer's budget, the blocks each token attends over beside its unfinished one,
    /// those its queries score highest: each token's list for a single token or where `lists`, else a mask of every token's.
    fn index(
        &self,
        indexer: &Indexer,
        x: Tokens,
        index_keys: &mut Part<f16>,
        blocks: &mut Buffer<f32>,
        span: &Stands<Standing>,
        lists: bool,
    ) -> Result<Option<Index>, GpuError> {
        let (gpu, k, i) = (self.gpu, &self.kernels, &self.config.indexer);
        let (start, tokens) = ((span.start.0 as usize), x.len() / self.config.dim);
        let seen = (start + tokens) / i.ratio;
        let budget = i.top_k / i.ratio;
        // TODO: multiply by `q` and `k` in one launch in a long read: 146 us a layer for 236 at 512 tokens (RTX 2080 Ti).
        // The queries read the tokens alone, so they are made beside the keys.
        let queries = || gpu.fork(|| self.index_queries(indexer, x, span));
        let queries = (seen > budget).then(queries).transpose()?;
        let new = indexer.k.apply_on_gpu(gpu, x)?;
        self.keep_index(indexer, &new, index_keys, blocks, span)?;
        let Some(queries) = queries else {
            return Ok(None);
        };
        let queries = queries.join()?;
        // SAFETY: the picks write each token's count and as many picks, all the mask reads.
        let (mut picks, mut counts) = unsafe {
            (
                gpu.unwritten::<u32>(tokens * budget)?,
                gpu.unwritten::<i32>(tokens)?,
            )
        };
        let shape = IndexHeads {
            count: i.heads,
            dim: i.head_dim,
            scale: 1.0,
            exact: Exact::InF32,
        };
        let seen = Seen {
            start: Position::after(start),
            tokens,
            ratio: i.ratio,
            keys: seen,
        };
        let (index, ones) = (&k.index, k.rows.ones(tokens * i.heads)?);
        let best = Best {
            k: budget,
            picks: &mut picks,
            counts: &mut counts,
        };
        index.best(&queries, &ones, blocks, shape, seen, best)?;
        // A token that sees more blocks than the budget picks as many as its list holds.
        if tokens == 1 || lists {
            return Ok(Some(Index::Lists(picks)));
        }
        let rows = start + tokens;
        let mask = k
            .attention
            .pick_mask(&picks, &counts, budget, tokens, rows, start, i.ratio)?;
        Ok(Some(Index::Mask(mask)))
    }

    /// Adds the index keys of the tokens of `span`, made of their products `new`, to the
    /// unfinished block's `index_keys` and pools the `blocks` they complete.
    fn keep_index(
        &self,
        indexer: &Indexer,
        new: &Slice<f32>,
        index_keys: &mut Part<f16>,
        blocks: &mut Buffer<f32>,
        span: &Stands<Standing>,
    ) -> Result<(), GpuError> {
        let (gpu, k) = (self.gpu, &self.kernels.attention);
        let (a, i) = (&self.config.attention, &self.config.indexer);
        let (dim, tokens, start) = (i.head_dim, new.len() / i.head_dim, (span.start.0 as usize));
        let (done, seen) = (start / i.ratio, (start + tokens) / i.ratio);
        let prepare = |norm, rope_dim| Prepare {
            norm,
            rope_dim,
            rope_base: a.rope_base,
            pairs: Pairs::Halves,
            at: span.tokens.at(),
            eps: self.config.norm_eps,
        };
        let (one, unturned) = (HeadsIn::packed(1, dim), prepare(None, 0));
        let mut joined = index_keys.joined(gpu, Position::after(start), tokens)?;
        let (to, at) = joined.pass();
        let out = HeadsOut::packed(dim);
        k.prepare_heads(new, one, unturned, to, out, at / dim, tokens)?;
        let pooled = Prepare {
            at: span.groups.at(),
            ..prepare(Some(&indexer.k_norm), a.rope_dim)
        };
        let raw = joined.rows(joined.whole());
        k.pool_blocks(&raw, pooled, blocks, dim, i.ratio, done, seen - done)?;
        joined.keep(gpu)
    }

    /// The heads by which the tokens of `x`, those of `span`, score the index keys.
    fn index_queries(
        &self,
        indexer: &Indexer,
        x: Tokens,
        span: &Stands<Standing>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, i) = (self.gpu, &self.config.indexer);
        let tokens = x.len() / self.config.dim;
        let projected = indexer.q.apply_on_gpu(gpu, x)?;
        let turned = Prepare {
            norm: Some(&indexer.q_norm),
            rope_dim: self.config.attention.rope_dim,
            rope_base: self.config.attention.rope_base,
            pairs: Pairs::Halves,
            at: span.tokens.at(),
            eps: self.config.norm_eps,
        };
        let heads = HeadsIn::packed(i.heads, i.head_dim);
        // SAFETY: preparing writes every head of every token.
        let mut queries = unsafe { gpu.unwritten::<f32>(tokens * i.heads * i.head_dim) }?;
        self.kernels.attention.prepare_heads_f32(
            &projected,
            heads,
            turned,
            &mut queries,
            HeadsOut::packed(i.head_dim),
            0,
            tokens,
        )?;
        Ok(queries)
    }

    /// Adds the per-layer embedding of the tokens' n-grams, whose rows are `looked_up`, to their
    /// streams, in a pass that can be taken `back` inside.
    fn add_ple(
        &self,
        looked_up: &Slice<f32>,
        streams: &mut Slice<f32>,
        held: &mut Remembered,
        back: bool,
    ) -> Result<(), GpuError> {
        let p = &self.config.ple;
        let width = self.config.hyper.copies * self.config.dim;
        probes::ngrams_start(p.layer, streams.len() / width);
        let both = [&self.ple.key, &self.ple.value];
        let [keys, values] = products::of_each(self.gpu, both, Tokens::Floats(looked_up))?;
        let [key, stream, conv] = self.ple.norms.each_ref().map(|n| &**n);
        let (copies, eps) = (self.config.hyper.copies, self.config.norm_eps);
        let ngrams = Ngrams {
            keys: keys.slice(..),
            key_stride: self.ple.key.rows(),
            values: values.slice(..),
            value_stride: self.ple.value.rows(),
        };
        let history = held.history.on_gpu_mut();
        let by = Match::Normed { key, stream };
        let [gated, normed] =
            (self.kernels.rows).gated_ngrams(&ngrams, by, streams, conv, copies, eps)?;
        self.kernels.ple_conv(
            streams,
            &gated,
            &normed,
            history,
            &self.ple.conv,
            p.taps,
            p.ngram,
        )?;
        self.kernels
            .ple_history(history, &normed.slice(..), copies * self.config.dim)?;
        held.normed = back.then_some(normed);
        probes::ngrams_done(p.layer);
        Ok(())
    }
}

/// The blocks an attention layer's tokens pick where the last sees more than the indexer's budget:
/// each token's list of the budget's blocks, or a mask of every token's.
enum Index {
    Lists(Buffer<u32>),
    Mask(Mask),
}

impl Index {
    /// The picks of a single token's list of blocks of `ratio` rows, or of the mask.
    fn picks(&self, ratio: usize) -> Picks<'_> {
        match self {
            Self::Lists(lists) => Picks::Blocks {
                list: lists.slice(..),
                counts: None,
                ratio,
            },
            Self::Mask(mask) => Picks::Mask(mask),
        }
    }
}

/// A layer queued up to its routes.
struct Started<'g> {
    /// The experts' input, and what weighs their write.
    x: Formed,
    injections: Injections,
    experts: moe::Started<'g>,
}

/// A pass through the layers of `model`.
struct Pass<'p, 'a> {
    model: &'p Model<'a>,
    /// By layer, how many of its tokens run through it.
    reaches: Vec<Reach>,
    span: Stands<Standing>,
    /// Whether it can be taken back inside.
    back: bool,
    /// Whether a layer's work may be captured ahead of the rest of the one before it.
    captures: bool,
    parts: &'p mut Remembered,
    streams: Streams,
}

/// The hyper streams of a pass's tokens, and the write into them that the next read adds as it goes over them.
struct Streams {
    rows: Buffer<f32>,
    write: Option<Waiting>,
    /// That read, begun before the products of the write.
    begun: Option<Begun>,
    /// What the layers leave of them for a network that drafts beside the model.
    tapped: Option<Tapped>,
}

impl Streams {
    /// What `layer` leaves a row of each token in, as which of its layers.
    fn tapped_at(&mut self, layer: usize) -> Option<(Tapped, usize)> {
        let nth = self
            .tapped
            .as_ref()?
            .layers
            .iter()
            .position(|&at| at == layer)?;
        Some((self.tapped.take()?, nth))
    }
}

/// Reads the rows of the tokens from a position on.
pub(crate) type Reader<'t> = dyn FnMut(Buffer<f32>, Position) -> Result<(), GpuError> + 't;

/// The rows that a network beside the model reads of its passes.
pub(crate) struct Taps<'t> {
    /// The layers whose inputs they are of, each token's one after another.
    pub layers: &'t [usize],
    /// Whether they are what the first part of a layer reads, else the means of a token's streams.
    pub mixed: bool,
    /// The most tokens of a forward it reads the rows of, the last ones.
    pub tokens: usize,
    pub reader: &'t mut Reader<'t>,
}

impl Taps<'_> {
    /// Hands `tapped`, of a pass whose first token stands `at`, to the reader of `taps`.
    fn hand_out(
        taps: Option<&mut Self>,
        tapped: Option<Tapped>,
        at: Position,
    ) -> Result<(), GpuError> {
        let Some((taps, tapped)) = taps.zip(tapped) else {
            return Ok(());
        };
        (taps.reader)(tapped.rows, Position::after(at.0 as usize + tapped.first))
    }
}

/// The rows of a pass for a network that drafts beside the model.
struct Tapped {
    layers: Vec<usize>,
    mixed: bool,
    /// The first token of the pass that has rows.
    first: usize,
    /// Those of each token, a layer's after the other's.
    rows: Buffer<f32>,
}

/// How a pass runs.
struct Asks {
    /// By layer, how many of its tokens run through it.
    reaches: Vec<Reach>,
    /// Whether it can be taken back inside.
    back: bool,
    /// Whether it is of a few tokens, each layer's work up to its routes captured into its graph.
    few: bool,
    tapped: Option<Tapped>,
}

/// A block's output, and what weighs its write.
struct Waiting {
    out: Output,
    injections: Injections,
}

impl Waiting {
    fn write(&self) -> Write<'_, BlockOutput<'_>> {
        let out = match &self.out {
            Output::Summed(out) => BlockOutput::Summed(out),
            Output::Parts {
                shared,
                gates,
                picked,
            } => BlockOutput::Parts(MoeParts {
                shared,
                gates: gates.of(),
                picked,
            }),
        };
        self.of(out)
    }

    /// The output of `len` values a pick as a read takes it.
    fn written(&self, len: usize) -> gpu::Written {
        match &self.out {
            Output::Summed(_) => gpu::Written::Summed,
            Output::Parts { picked, .. } => gpu::Written::Parts(picked.len() / len),
        }
    }

    /// Whether the write makes the gates of an output in parts itself, which no read does.
    const fn makes_gates(&self) -> bool {
        matches!(
            self.out,
            Output::Parts {
                gates: Gates::Of { .. },
                ..
            }
        )
    }

    /// The write of a summed output.
    fn summed(&self) -> Option<Write<'_>> {
        match &self.out {
            Output::Summed(out) => Some(self.of(out)),
            Output::Parts { .. } => None,
        }
    }

    fn of<O>(&self, out: O) -> Write<'_, O> {
        Write {
            out,
            projected: &self.injections.rows,
            rank: self.injections.from,
        }
    }
}

impl From<Buffer<f32>> for Streams {
    fn from(rows: Buffer<f32>) -> Self {
        Self {
            rows,
            write: None,
            begun: None,
            tapped: None,
        }
    }
}

impl Family for Model<'_> {
    /// The next-token layer, after the others, runs again for each draft, and on no token as a prompt is read.
    fn runs(&self, layer: usize) -> Runs {
        if layer == self.layers.len() {
            return Runs {
                steps: LayerType::Looped,
                reads: TokenCount(0),
            };
        }
        let rows = reach::Rows::read_after(false, self.drafts());
        Runs::of(&self.keeps(), rows, layer)
    }
}

impl<'a> Layers<'a> for Pass<'_, 'a> {
    /// What is left of a layer, nothing where it waits for no routes.
    type Started = Option<Started<'a>>;

    fn count(&self) -> usize {
        self.model.layers.len()
    }

    fn moe(&self, layer: usize) -> &experts::Moe<'a> {
        &self.model.layers[layer].moe.routed
    }

    fn reach(&self, layer: usize) -> Reach {
        self.reaches[layer]
    }

    fn within_a_fork(&self) -> bool {
        false
    }

    /// Adds the per-layer embedding ahead of its layer.
    fn ready(&mut self, layer: usize, looked_up: &mut LookedUp) -> Result<(), GpuError> {
        match looked_up.take(layer) {
            Some(rows) => {
                // Where the layer is captured, the write that waits is its own, which follows the embedding.
                if !self.captures {
                    self.model.settle(&mut self.streams)?;
                }
                (self.model).add_ple(&rows, &mut self.streams.rows, self.parts, self.back)
            }
            None => Ok(()),
        }
    }

    /// Each layer adds to the streams in place, so it reads them where the one before it does.
    fn start(
        &mut self,
        layer: usize,
        _: Option<&Self::Started>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Self::Started, GpuError> {
        let (state, block) = (
            self.parts.state(layer, self.back),
            &self.model.layers[layer],
        );
        let streams = &mut self.streams;
        let started = (self.model).start_block(block, state, streams, &self.span, held)?;
        // The next layer's read may be captured ahead of the per-layer embedding, which adds to the streams first.
        if layer + 1 == self.model.config.ple.layer {
            self.model.settle(streams)?;
        }
        Ok(started)
    }

    fn foresee(
        &mut self,
        layer: usize,
        lifted: Option<&Lifted>,
    ) -> Result<Option<Foretold>, GpuError> {
        let (
            model,
            Layer {
                moe, before_moe, ..
            },
        ) = (self.model, &self.model.layers[layer]);
        let router = moe.routed.router();
        model.settle(&mut self.streams)?;
        let tokens = self.streams.rows.len() / before_moe.norm.len();
        let forms = router.reads(model.gpu, tokens) | Forms::FLOATS;
        let Read {
            x, route, begun, ..
        } = model.read_on(
            &mut self.streams,
            before_moe,
            forms,
            lifted.is_none().then_some(router),
        )?;
        begun.map_or(Ok(()), |begun| model.gpu.end(begun))?;
        match route {
            Some(Route { ids, weights }) => Ok(Some((ids, weights))),
            None => router
                .pick_on_gpu(&model.kernels.rows, x.tokens(), lifted)
                .map(Some),
        }
    }

    fn finish(
        &mut self,
        layer: usize,
        started: Self::Started,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let Some(started) = started else {
            return Ok(());
        };
        let write = Model::finish_block(&self.model.layers[layer], started, held)?;
        if self.captures {
            // The next layer may be captured already, without this write and with its own waiting.
            return self.model.write(&mut self.streams.rows, &write);
        }
        self.streams.write = Some(write);
        Ok(())
    }

    fn keep(&mut self, layer: usize) -> Result<(), GpuError> {
        let (state, block) = (
            self.parts.state(layer, self.back),
            &self.model.layers[layer],
        );
        (self.model).keep_block(block, state, &mut self.streams, &self.span)
    }
}

/// What weighs the write of a block into each stream: a token's values of `rows` from `from` on.
struct Injections {
    rows: Buffer<f32>,
    from: usize,
}

impl Injections {
    fn after(from: usize, rows: Buffer<f32>) -> Self {
        Self { rows, from }
    }
}

/// A read of the hyper streams: the tokens' input to a block, as `X` holds it, and what weighs the
/// write after the block.
struct Read<X> {
    x: X,
    injections: Injections,
    /// The token's picks, where its read routed it.
    route: Option<Route>,
    /// The read, up to where its tokens are routed.
    begun: Option<Begun>,
}
