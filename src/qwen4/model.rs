//! A Qwen4 model: its weights on a GPU, its experts among the places, a sequence's state, and the
//! pass that turns tokens into the next token's logits.

#[cfg(test)]
mod tests;

use crate::attention::{AttentionKernels, HeadsIn, Mask, Picks, Prepare, Stored};
use crate::delta::{Delta, DeltaState, DeltaSteps, DeltaWeights, Projected};
use crate::drafting::behind::Behind;
use crate::drafting::head_ids::HeadIds;
use crate::experts::limits::LENT_AHEAD;
use crate::experts::placement::{Cut, place_routers, plan_weights};
use crate::experts::places::{Blocks, Held, Lending, Places, Settings};
use crate::experts::profile::Profile;
use crate::experts::{self, Expert, Picking, Router};
use crate::gguf::Gguf;
use crate::gpu::{self, Buffer, Bytes, Gpu, GpuError, GpuMatrix, Slice, TokenFloats, Tokens, View};
use crate::host;
use crate::index::{Exact, IndexHeads, Seen};
use crate::lookup::{self, LookedUp, Lookup};
use crate::lora::Loras;
use crate::matrix::{Matrix, Table};
use crate::ngram::{Before, HashTables, Hashes, Lookback, NgramHash, NgramRules};
use crate::pass::family::{Family, Runs};
use crate::pass::length::Lengths;
use crate::pass::reach::{self, Keeps, Reach};
use crate::pass::{self, Graphs, Layers};
use crate::payoff;
use crate::probes;
use crate::products::{self, Written};
use crate::qwen4::config::{Config, ConfigError, Mixer};
use crate::qwen4::kernels::{Kernels, MoeParts, Projections, Route, RoutedRead, Write};
use crate::qwen4::memory::{self, KEPT};
use crate::qwen4::moe::{self, FEW, Moe, Output};
use crate::rows::{Likeliest, Match, Ngrams, Norm, Score, Squares};
use crate::sequence::{self, Part, Parts, Walk};
use crate::stats::ExpertCount;
use crate::tensors::{TensorError, Tensors};
use crate::threads::crew;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use half::f16;
use std::ops::Range;
use std::slice;
use std::sync::Arc;
use std::time::{Duration, Instant};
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
    /// The matrices that read its input.
    fn reading(&self) -> Vec<&Weights<'a>> {
        match self {
            Self::Delta {
                projection, gates, ..
            } => projection.matrices().iter().chain([gates]).collect(),
            Self::Attention(a) => vec![&a.q, &a.k, &a.v],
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
    /// The trunk's rows of streams that the layer has yet to read, from the first in room for
    /// [`KEPT`].
    kept: Part<f32>,
    /// The ids a draft's head reads past the first, and the output's rows of them, gathered when a
    /// draft asks after a change.
    head: Option<(HeadIds, GpuMatrix)>,
}

/// The ids a draft's head reads besides those its sequence has read: the vocabulary's first.
const FIRST_IDS: usize = 32_768;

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
    table: Table<'a>,
    /// Whether the table stays on disk, so that passes read their rows of it ahead.
    table_on_disk: bool,
    ngrams: NgramHash,
    ple: Ple<'a>,
    layers: Vec<Layer<'a>>,
    next: Option<Next<'a>>,
    /// Where its routed experts lie, and those of the networks beside it.
    places: Arc<Places<'a>>,
    head: Hyper<'a>,
    output: Weights<'a>,
    /// Each layer's work up to its routes, captured.
    graphs: Graphs,
}

/// A layer's part of a sequence's state.
enum LayerState {
    Delta(DeltaState),
    Attention(Rows),
}

/// An attention layer's rows: the keys and values of each position, rows of the key heads; the pooled
/// index key of each whole block of positions, and the index keys of the unfinished one.
struct Rows {
    keys: Part<f16>,
    values: Part<f16>,
    index_keys: Part<f16>,
    blocks: Part<f32>,
}

impl LayerState {
    /// The state of a layer of `mixer` in a model of `config`, before the first token.
    fn new(config: &Config, delta: &Delta, mixer: Mixer) -> Self {
        let (a, i) = (&config.attention, &config.indexer);
        let heads = || Part::rows(a.kv_heads * a.head_dim, 1);
        match mixer {
            Mixer::Delta => Self::Delta(delta.state()),
            Mixer::Attention => Self::Attention(Rows {
                keys: heads(),
                values: heads(),
                index_keys: Part::group(i.head_dim, i.ratio),
                blocks: Part::rows(i.head_dim, i.ratio),
            }),
        }
    }

    /// Shows its parts to `walk`, after the layer read `at` tokens.
    fn walk(&mut self, at: usize, walk: &mut Walk) -> Result<(), GpuError> {
        match self {
            Self::Delta(state) => state.walk(at, walk),
            Self::Attention(rows) => {
                walk.part(&mut rows.keys, at)?;
                walk.part(&mut rows.values, at)?;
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
        (&mut self.layers[layer], steps.filter(|_| back))
    }
}

/// What a conversation remembers in host memory alone.
#[derive(Clone, Debug)]
pub struct Notes {
    lookback: Lookback,
    /// What the next-token layer has yet to read.
    behind: Behind,
    /// The ids that a draft's head reads.
    ids: HeadIds,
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
        for layer in &mut self.layers {
            layer.walk(next, walk)?;
        }
        walk.part(&mut self.history, next)?;
        if let Some(state) = &mut self.next {
            state.layer.walk(self.notes.behind.read(), walk)?;
            walk.part(&mut state.kept, next)?;
        }
        Ok(())
    }

    fn beside(&self) -> Bytes {
        let steps = self.steps.iter().flatten().map(|steps| steps.bytes().0);
        let head = self.next.as_ref().and_then(|next| next.head.as_ref());
        let head = head.map_or(0, |(_, rows)| rows.bytes().len());
        Bytes(steps.sum::<usize>() + head)
    }
}

/// What a conversation carries from pass to pass.
pub type Sequence = sequence::Sequence<Remembered>;

/// A conversation in host memory.
pub type Saved = sequence::Saved<Notes>;

const TABLE: &str = "per_layer_token_embd.weight";

impl<'a> Model<'a> {
    /// The model in `gguf` alone on `gpus`, its experts placed by `profile`, as
    /// [`Model::load_among`].
    ///
    /// # Errors
    ///
    /// As [`Model::load_among`].
    pub fn load(
        gguf: &'a Gguf,
        gpus: &'a [Gpu],
        drafts: bool,
        profile: Option<&Profile>,
    ) -> Result<Self, LoadError> {
        let settings = Settings {
            profile,
            ..Settings::default()
        };
        let config = Config::from_metadata(gguf.metadata())?;
        Self::load_among(gguf, None, config, drafts, Places::new(gpus, settings)?)
    }

    /// The model `config` describes in `gguf`, changed by `loras`: its weights read onto the first GPU
    /// of `places`, those of its next-token layer too where `drafts` and the model has one, and its
    /// experts among `places`, which it places with those of every network that joined them before.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the model's settings or tensors are not what this engine runs, it cannot take
    /// on the LoRAs, or no GPU can hold it.
    pub fn load_among(
        gguf: &'a Gguf,
        loras: Option<&'a Loras>,
        config: Config,
        drafts: bool,
        places: Arc<Places<'a>>,
    ) -> Result<Self, LoadError> {
        let gpu = places.first().ok_or(LoadError::NoGpu)?;
        let kernels = Kernels::for_model(gpu, &config)?;
        let delta = Delta::new(gpu, config.delta, config.norm_eps)?;
        let tensors = Tensors::new(gguf).with_loras(loras);
        let few = Arc::new(gpu.upload(&[1.0_f32; FEW])?);
        let layers = (config.layers.iter().enumerate())
            .map(|(l, &mixer)| Self::layer(&tensors, &config, l, mixer, gpu, &few))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let ngrams = Self::ngrams(&config);
        let embedding = tensors.embedding("token_embd.weight", config.dim)?;
        let table = tensors.table(TABLE, config.ple.head_dim, ngrams.reach(0))?;
        let vocab = embedding.rows();
        let next = match config.next.filter(|_| drafts) {
            Some(mixer) => Some(Self::next(&tensors, &config, mixer, gpu, &few)?),
            None => None,
        };
        let mut model = Self {
            ngrams,
            ple: Self::ple(&tensors, &config, gpu)?,
            head: Self::hyper(&tensors, &config, "output_hc", false, gpu)?,
            output: tensors.weights("output.weight", config.dim, vocab)?,
            kernels,
            delta,
            embedding,
            table,
            table_on_disk: false,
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
        model.place(gguf)?;
        model.room = gpu.available()?;
        gpu::tell_general(model.general());
        if model.config.unused > 0 {
            let layers = model.config.unused;
            tracing::info!("drafts come from the first next-token layer; {layers} more do nothing");
        }
        // Every token looks up rows all over the table, each a read from disk until it is in memory.
        if host::available().is_none_or(|free| gguf.read_ahead(TABLE, free).is_none()) {
            tracing::info!("{TABLE} stays on disk, as memory is short: new text decodes slower");
            lookup::start_readers();
            model.table_on_disk = true;
        }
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
            matrix.split_columns();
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
        let experts: Vec<Expert> = (0..m.experts)
            .map(|e| {
                let [gate, up, down] = [gates[e], ups[e], downs[e]].map(Weights::Mapped);
                Expert::new(gate, up, down, 0.0)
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
                shared: Expert::new(gate?, up_shared?, down?, 0.0),
                shared_gate: up(tensors.floats(&name("ffn_gate_inp_shexp.weight"), &[dim])?)?,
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
                norm: up(tensors.floats(&name("ssm_norm.weight"), &[sizes.head_dim])?)?,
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
        };
        NgramHash::new(tables, &rules)
    }

    /// Reads every matrix to its place in one pass over the files: the experts' where the places put
    /// them beside room for a context, the others onto the GPU.
    fn place(&mut self, gguf: &'a Gguf) -> Result<(), LoadError> {
        let (gpu, places) = (self.gpu, Arc::clone(&self.places));
        let runs: Vec<Runs> = (0..=self.layers.len()).map(|row| self.runs(row)).collect();
        let next = self.next.as_mut().map(|next| &mut next.layer);
        for (row, layer) in self.layers.iter_mut().chain(next).enumerate() {
            places.join(gguf, row, &mut layer.moe.routed, runs[row]);
        }
        let (config, drafts) = (self.config.clone(), self.next.is_some());
        let looked_up = self.ple.key.cols();
        let mut plan = Plan::new(gguf);
        // The weights every token needs take their memory before the experts measure theirs.
        let next = self.next.iter_mut().map(|next| &mut next.layer);
        let routers =
            (self.layers.iter_mut().chain(next)).map(|layer| layer.moe.routed.router_mut());
        place_routers(gguf, gpu, routers, Cut::Columns)?;
        let dense = plan_weights(&mut plan, Some(gpu), self.weights_mut(), Cut::Columns)?;
        let room = |pass| memory::lengths(&config, drafts, pass).room();
        let pass = places.longest_pass(gpu, memory::passes(&config), room, plan.in_memory())?;
        let lengths = memory::lengths(&config, drafts, pass);
        let blocks = Blocks {
            gpu,
            pass: lengths.longest(0, config.context),
            dim: config.dim,
            looked_up,
            room: lengths.room(),
            unused: lengths.unused(1, LENT_AHEAD),
        };
        let placing = places.place(gguf, &mut plan, Some(blocks))?;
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
        memory::lengths(&self.config, self.next.is_some(), self.pass).within(self.room)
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
                    kept: Part::state(KEPT * width),
                    head: None,
                })
            }),
            notes: Notes {
                lookback: Lookback::default(),
                behind: Behind::default(),
                ids: HeadIds::new(FIRST_IDS),
            },
        };
        Sequence::new(held, self.context())
    }

    /// The GPU that runs it.
    pub(crate) const fn gpu(&self) -> &Gpu {
        self.gpu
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
        let mut rows = self.forward_rows(tokens, sequence, false)?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// Runs `tokens` through the model after the sequence's earlier tokens, as
    /// [`Model::forward`] does; the logits after each of them, a row of the vocabulary each.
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
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let mut logits = Vec::with_capacity(tokens.len());
        let mut rest = tokens;
        while !rest.is_empty() {
            let (pass, after) = self.next_pass(rest, sequence);
            logits.extend(self.forward_rows(pass, sequence, true)?);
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
    ) -> (&'t [TokenId], &'t [TokenId]) {
        let held = sequence.next().0 as usize;
        let next = self.lengths().even(held, tokens.len());
        assert!(
            next > 0 || tokens.is_empty(),
            "the sequence fits the context"
        );
        tokens.split_at(next)
    }

    /// Rows of the vocabulary the logits hold.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.output.rows()
    }

    /// Runs `tokens` in as few passes as fit; the logits after the last token, or after each token of
    /// the last pass where `each`, a vector a row.
    fn forward_rows(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        each: bool,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        if !self.table_on_disk {
            return self.run_passes(tokens, sequence, each);
        }
        let hashes = (self.ngrams).hash(tokens, &mut sequence.parts().notes.lookback.clone());
        lookup::reading_ahead(&[self.lookup(&hashes)], || {
            self.run_passes(tokens, sequence, each)
        })
    }

    /// The rows of the table that the n-grams of `hashes` name.
    fn lookup<'m>(&'m self, hashes: &'m Hashes) -> Lookup<'m> {
        Lookup {
            index: 0,
            table: &self.table,
            rows: hashes.layer(0),
        }
    }

    /// [`Model::forward_rows`], each row of the table read as a layer asks for it.
    fn run_passes(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        each: bool,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        probes::forward_start(tokens.len(), sequence.next());
        let few = tokens.len() <= FEW;
        if !few {
            self.gpu.free_spare();
        }
        let (mut last, mut rest) = self.next_pass(tokens, sequence);
        while !rest.is_empty() {
            let mut held = self.hold(self.rows(), last.len(), sequence)?;
            let reaches = self.reaches(each, last.len(), rest.len());
            let streams = self.pass(last, sequence, &mut held, reaches, false, false)?;
            self.keep_for_next(last, &streams, sequence, &mut held, false)?;
            held.end()?;
            (last, rest) = self.next_pass(rest, sequence);
        }
        let mut held = self.hold(self.rows(), last.len(), sequence)?;
        // SAFETY: a pass of a few tokens reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = few.then(|| unsafe { self.gpu.untracked() });
        // A pass whose every row the caller reads can be taken back after its first token.
        let back = each && few && last.len() > 1;
        let reaches = self.reaches(each, last.len(), 0);
        let streams = self.pass(last, sequence, &mut held, reaches, back, few)?;
        self.keep_for_next(last, &streams, sequence, &mut held, back)?;
        probes::head_start();
        let width = self.config.hyper.copies * self.config.dim;
        let rows = if each { last.len() } else { 1 };
        let last = self.gpu.suffix(&streams, (last.len() - rows) * width)?;
        let int8 = self.output.takes_int8(self.gpu, rows);
        let Read { x, .. } = self.read_on(&mut last.into(), &self.head, int8, None)?;
        let logits = (self.output).apply_on_gpu(self.gpu, x.tokens())?;
        // The logits go over while the host readies the experts for the next pass.
        let logits = self.gpu.queue_download(&*logits)?;
        held.end()?;
        let logits = logits.read()?;
        let each = logits.len() / rows;
        let logits = crew().map(logits.chunks_exact(each).collect(), <[f32]>::to_vec);
        // The pass that reads a step's drafts checks the reads that made them too.
        self.kernels.check_reads()?;
        probes::head_done();
        probes::forward_done(tokens.len());
        Ok(logits)
    }

    /// By layer, how many of a pass of `tokens` tokens, `ahead` more of the forward after them, run
    /// through it to give the logits after the last token, or after `each` one.
    fn reaches(&self, each: bool, tokens: usize, ahead: usize) -> Vec<Reach> {
        reach::reaches(&self.keeps(), self.read_after(each), tokens, ahead)
    }

    /// What each layer leaves for later tokens, which read every token's state or rows.
    fn keeps(&self) -> Vec<Keeps> {
        vec![Keeps::All; self.layers.len()]
    }

    /// The tokens whose streams are read after the last layer, `each` one's logits asked for or not: the next-token
    /// layer reads every one's.
    fn read_after(&self, each: bool) -> reach::Rows {
        if each || self.next.is_some() {
            reach::Rows::Each
        } else {
            reach::Rows::Last
        }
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
        let mut drafts = Vec::with_capacity(most);
        let Some(next) = self.next.as_ref().filter(|_| most > 0) else {
            return Ok((drafts, Duration::ZERO));
        };
        let trunk = self.layers.len();
        let behind = sequence.parts().notes.behind.tokens().len();
        if behind >= FEW {
            let mut held = self.hold(trunk..trunk + 1, behind, sequence)?;
            self.catch_up(sequence, &mut held)?;
            held.end()?;
        }
        sequence.settle();
        let at = sequence.next().0 as usize;
        sequence.make_room(Some(self.gpu), Position::after(at + most))?;
        let behind = sequence.parts().notes.behind.tokens().len();
        let mut held = self.hold(trunk..trunk + 1, behind + 1, sequence)?;
        let Remembered {
            next: state, notes, ..
        } = sequence.parts_mut();
        let Some(state) = state.as_deref_mut() else {
            return Ok((drafts, Duration::ZERO));
        };
        let NextState { layer, kept, head } = state;
        let ids = &notes.ids;
        let read = notes.behind.read_with(token);
        let count = read.tokens.len();
        let width = self.config.hyper.copies * self.config.dim;
        // SAFETY: a few tokens' layer reads copies of experts once their markers are reached, and
        // copies only into slots.
        let _untracked = (count <= FEW).then(|| unsafe { self.gpu.untracked() });
        let kept = kept.on_gpu().slice(..count * width);
        let embedded = self.embedded(&read.tokens)?;
        let streams = self.next_block(next, layer, read.start, &embedded, &kept, &mut held)?;
        let mut latest = self.gpu.suffix(&streams, (count - 1) * width)?;
        let mut chance = 1.0;
        let mut first = None;
        loop {
            let int8 = self.output.takes_int8(self.gpu, 1);
            let Read { x, .. } = self.read_few(&latest, &next.head, int8, None)?;
            let Some(drafted) = self.drafted(x.tokens(), ids, head)? else {
                break;
            };
            chance *= drafted.chance;
            drafts.push(drafted);
            first.get_or_insert_with(Instant::now);
            if drafts.len() == most || !plan.goes_on(drafts.len(), chance) {
                break;
            }
            // A later draft's rows of the layer stand until the layer reads their position again.
            let embedded = self.embedded(&[drafted.token])?;
            let start = at + drafts.len();
            latest =
                self.next_block(next, layer, start, &embedded, &latest.slice(..), &mut held)?;
        }
        held.end()?;
        let further = first.map_or(Duration::ZERO, |first| first.elapsed());
        Ok((drafts, further))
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
        for (state, steps) in held.layers.iter_mut().zip(&held.steps) {
            if let (LayerState::Delta(state), Some(steps)) = (state, steps) {
                self.delta.take_back(steps, kept.len(), state)?;
            }
        }
        let width = self.config.hyper.copies * self.config.dim;
        if let Some(normed) = &held.normed {
            let normed = normed.slice(..kept.len() * width);
            (self.kernels).ple_history(held.history.on_gpu_mut(), &normed, width)?;
        }
        self.ngrams.follow(&kept, &mut held.notes.lookback);
        held.notes.behind.passed(&kept);
        held.notes.ids.read(&kept);
        Ok(true)
    }

    /// The likeliest id after the head's mixed row `x`, and its chance, over the rows of `ids`
    /// where the output is on the GPU, else over every id.
    fn drafted(
        &self,
        x: Tokens<'_>,
        ids: &HeadIds,
        head: &mut Option<(HeadIds, GpuMatrix)>,
    ) -> Result<Option<Likeliest>, GpuError> {
        let (gpu, rows) = (self.gpu, &self.kernels.rows);
        let output = (self.output.matrix_on(gpu)).filter(|output| output.rows() > FIRST_IDS);
        let Some(output) = output else {
            let mut logits = self.output.apply_on_gpu(gpu, x)?;
            let likeliest = rows.likeliest_with_chances(&mut logits.slice_mut(..), 1, None)?;
            return Ok(likeliest.first().copied());
        };
        if !head.as_ref().is_some_and(|(held, _)| held.shares(ids)) {
            let later: Vec<u32> = ids.later().iter().map(|token| token.0).collect();
            let rows = || gpu.gathered_rows(output, &later);
            let rows = (!later.is_empty()).then(rows).transpose()?;
            *head = rows.map(|rows| (ids.clone(), rows));
        }
        let first = output.first_rows(FIRST_IDS);
        // SAFETY: the products and copies write every logit.
        let mut logits = unsafe { gpu.unwritten::<f32>(ids.rows()) }?;
        let mut at = 0;
        let later = head.as_ref().map(|(_, rows)| rows);
        for part in [Some(&first), later].into_iter().flatten() {
            // SAFETY: `apply` writes every product.
            let mut products = unsafe { gpu.unwritten::<f32>(part.rows()) }?;
            part.apply(gpu, x, &mut products)?;
            let mut to = logits.slice_mut(at..at + part.rows());
            gpu.copy_into(&products.slice(..), &mut to)?;
            at += part.rows();
        }
        let likeliest = rows.likeliest_with_chances(&mut logits.slice_mut(..), 1, None)?;
        Ok(likeliest.first().map(|drafted| Likeliest {
            token: ids.id(drafted.token.0 as usize),
            ..*drafted
        }))
    }

    /// Has the next-token layer read what it has yet to of the trunk's rows that `sequence` keeps,
    /// where that is a few tokens or more; the last pass then stays read.
    fn catch_up(&self, sequence: &mut Sequence, held: &mut Held<'_, 'a>) -> Result<(), GpuError> {
        sequence.settle();
        let Remembered { next, notes, .. } = sequence.parts_mut();
        let (Some(next), Some(state)) = (&self.next, next.as_mut()) else {
            return Ok(());
        };
        let behind = &mut notes.behind;
        if behind.tokens().len() < FEW {
            return Ok(());
        }
        let width = self.config.hyper.copies * self.config.dim;
        let read = behind.catch_up();
        let count = read.tokens.len();
        let embedded = self.embedded(&read.tokens)?;
        let kept = state.kept.on_gpu_mut();
        let rows = kept.slice(..count * width);
        self.next_block(next, &mut state.layer, read.start, &embedded, &rows, held)?;
        let (mut first, last) = kept.split_at_mut(count * width);
        (self.gpu).copy_into(&last.slice(..width), &mut first.slice_mut(..width))
    }

    /// Keeps a trunk pass's `streams` of `tokens` for the next-token layer, which catches up on
    /// what it has yet to read once that is a few tokens or more, but for a pass that can be taken
    /// `back` with the next.
    fn keep_for_next(
        &self,
        tokens: &[TokenId],
        streams: &Slice<f32>,
        sequence: &mut Sequence,
        held: &mut Held<'_, 'a>,
        back: bool,
    ) -> Result<(), GpuError> {
        let Remembered { next, notes, .. } = sequence.parts_mut();
        let (Some(next), Some(state)) = (&self.next, next.as_mut()) else {
            return Ok(());
        };
        let (gpu, behind) = (self.gpu, &mut notes.behind);
        notes.ids.read(tokens);
        let width = self.config.hyper.copies * self.config.dim;
        let before = behind.rows();
        behind.passed(tokens);
        let rows = behind.rows();
        let kept = state.kept.on_gpu_mut();
        if back || behind.tokens().len() < FEW {
            let mut to = kept.slice_mut(before * width..rows * width);
            return gpu.copy_into(&streams.slice(..), &mut to);
        }
        // SAFETY: the copies write every row.
        let mut all = unsafe { gpu.unwritten::<f32>(rows * width) }?;
        gpu.copy_into(
            &kept.slice(..before * width),
            &mut all.slice_mut(..before * width),
        )?;
        gpu.copy_into(&streams.slice(..), &mut all.slice_mut(before * width..))?;
        let read = behind.catch_up();
        let count = read.tokens.len();
        let embedded = self.embedded(&read.tokens)?;
        let rows = all.slice(..count * width);
        self.next_block(next, &mut state.layer, read.start, &embedded, &rows, held)?;
        gpu.copy_into(&all.slice(count * width..), &mut kept.slice_mut(..width))
    }

    /// The embeddings of `tokens`, a row each, on the GPU.
    fn embedded(&self, tokens: &[TokenId]) -> Result<Buffer<f32>, GpuError> {
        lookup::embeddings_on_gpu(self.gpu, &self.embedding, tokens)
    }

    /// Runs the next-token layer over the tokens of `embedded` from position `start` on, each
    /// beside its row of the trunk's streams in `kept`; the layer's streams after them.
    fn next_block(
        &self,
        next: &Next<'a>,
        state: &mut LayerState,
        start: usize,
        embedded: &Slice<f32>,
        kept: &View<f32>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let (dim, copies) = (config.dim, config.hyper.copies);
        let count = embedded.len() / dim;
        let pairs = count * copies;
        let int8 = next.pair.takes_int8(gpu, pairs);
        // SAFETY: the pairs' kernel writes every int8 row.
        let mut rounded = unsafe { products::int8_room(gpu, pairs, 2 * dim, int8) }?;
        let norms = [&*next.enorm, &*next.hnorm];
        let (k, eps) = (&self.kernels, config.norm_eps);
        let floats = k.next_rows(embedded, kept, norms, eps, rounded.as_deref_mut())?;
        let paired = TokenFloats::new(floats, rounded);
        let mut streams = next.pair.apply_on_gpu(gpu, paired.tokens())?.into();
        // The widest rows of a pass, let go before the layer takes its own.
        drop(paired);
        self.run_block(&next.layer, state, &mut streams, start, held)?;
        self.settled(streams)
    }

    /// Runs one pass of `tokens`, at least one, as `reaches` says, which can be taken `back` inside, its
    /// experts where `held` has them, each layer's work up to its routes captured into its graph in a
    /// forward of a `few` tokens; the streams of all of them.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        held: &mut Held<'_, 'a>,
        reaches: Vec<Reach>,
        back: bool,
        few: bool,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, config, count) = (self.gpu, &self.config, tokens.len());
        self.catch_up(sequence, held)?;
        sequence.begin(Some(gpu), tokens, back)?;
        let start = sequence.next().0 as usize;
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
        let streams = lookup::streams_on_gpu(rows, &self.embedding, tokens, config.hyper.copies)?;
        // Uploaded before a graph captures the work that reads them.
        rows.ones(count * config.indexer.heads)?;
        let captures = few && gpu.captures();
        let mut graphs = captures.then(|| self.graphs.of(count));
        let mut pass = Pass {
            model: self,
            reaches,
            start,
            back,
            parts,
            streams: streams.into(),
        };
        let graphs = graphs.as_deref_mut();
        pass::run(gpu, &mut pass, &mut looked_up, held, graphs)?;
        let streams = self.settled(pass.streams)?;
        sequence.read_to(Position::after(start + count));
        Ok(streams)
    }

    /// Runs `layer` with its part `state` of a sequence on the streams of tokens from position
    /// `start` on.
    fn run_block(
        &self,
        layer: &Layer<'a>,
        state: &mut LayerState,
        streams: &mut Streams,
        start: usize,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        match self.start_block(layer, (state, None), streams, start, held)? {
            Some(started) => self.finish_block(layer, streams, started, held),
            None => Ok(()),
        }
    }

    /// Runs `layer` with its `state` on the streams of tokens from position `start` on as far as it
    /// goes before its routes; gives what is left of it, nothing where no routes are waited for.
    fn start_block(
        &self,
        layer: &Layer<'a>,
        state: (&mut LayerState, Option<&mut DeltaSteps>),
        streams: &mut Streams,
        start: usize,
        held: &mut Held<'_, 'a>,
    ) -> Result<Option<Started<'a>>, GpuError> {
        self.mix_block(layer, state, streams, start)?;
        let count = streams.rows.len() / (self.config.hyper.copies * self.config.dim);
        probes::moe_start(layer.number, count);
        let int8 = layer.moe.takes_rows(held, self.gpu, count);
        let routes = held
            .picks_here(&layer.moe.routed, count)
            .then(|| layer.moe.routed.router());
        let Read {
            x,
            injections,
            route,
        } = self.read_on(streams, &layer.before_moe, int8, routes)?;
        let experts = layer.moe.start(&self.kernels, held, &x, route)?;
        let started = Started {
            x,
            injections,
            experts,
        };
        if started.experts.waits() {
            return Ok(Some(started));
        }
        self.finish_block(layer, streams, started, held)?;
        Ok(None)
    }

    /// Runs the delta net or the attention of `layer` with its `state` on the streams of tokens from
    /// position `start` on.
    fn mix_block(
        &self,
        layer: &Layer<'a>,
        state: (&mut LayerState, Option<&mut DeltaSteps>),
        streams: &mut Streams,
        start: usize,
    ) -> Result<(), GpuError> {
        let count = streams.rows.len() / (self.config.hyper.copies * self.config.dim);
        let mixer = match layer.mix {
            Mix::Delta { .. } => c"delta net",
            Mix::Attention(_) => c"attention",
        };
        probes::mixer_start(mixer, layer.number, count);
        let int8 = products::read_int8(self.gpu, &layer.mix.reading(), count);
        let Read { x, injections, .. } = self.read_on(streams, &layer.before_mix, int8, None)?;
        let (y, out) = self.mix(&layer.mix, x.tokens(), state, start)?;
        if self.merges(&layer.before_moe, count) {
            let out = out.apply_on_gpu(self.gpu, y.tokens())?;
            streams.write = Some(Waiting { out, injections });
        } else {
            self.write_out(&mut streams.rows, out, y.tokens(), &injections)?;
        }
        probes::mixer_done(layer.number);
        Ok(())
    }

    /// Runs the rest of `layer` after the work `started`: its experts' write into the streams.
    fn finish_block(
        &self,
        layer: &Layer<'a>,
        streams: &mut Streams,
        started: Started<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let copies = self.config.hyper.copies;
        let count = streams.rows.len() / (copies * self.config.dim);
        let Started {
            x,
            injections,
            experts,
        } = started;
        let Injections { rows, from } = &injections;
        match layer.moe.finish(held, &x, experts)? {
            Output::Summed(out) if self.merges(&layer.before_moe, count) => {
                streams.write = Some(Waiting { out, injections });
            }
            Output::Summed(out) => {
                (self.kernels).hyper_write(&mut streams.rows, &out, rows, *from, copies)?;
            }
            Output::Parts { shared, picked } => {
                let parts = MoeParts {
                    shared: &shared,
                    x: x.floats(),
                    gate: &layer.moe.shared_gate,
                    picked: &picked,
                };
                let to = &mut streams.rows;
                (self.kernels).hyper_write_parts(to, &parts, rows, *from, copies)?;
            }
        }
        probes::moe_done(layer.number);
        Ok(())
    }

    /// Whether `tokens` tokens' read by `hyper` adds the write before it as it goes over the streams.
    fn merges(&self, hyper: &Hyper, tokens: usize) -> bool {
        self.projections_of_many(hyper, tokens).is_some()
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
        let Some(waiting) = streams.write.take() else {
            return Ok(());
        };
        let (write, copies) = (waiting.write(), self.config.hyper.copies);
        (self.kernels).hyper_write(
            &mut streams.rows,
            write.out,
            write.projected,
            write.rank,
            copies,
        )
    }

    /// The tokens' read of the streams, with its int8 rows where `int8`, and the projections that
    /// weigh the write after it; a single token's read routes it by `router` where one launch can.
    fn read_on(
        &self,
        streams: &mut Streams,
        hyper: &Hyper,
        int8: bool,
        router: Option<&Router>,
    ) -> Result<Read, GpuError> {
        let tokens = streams.rows.len() / (self.config.hyper.copies * self.config.dim);
        if let Some(by) = self.projections_of_many(hyper, tokens) {
            return self.read_many(streams, &hyper.norm, by, int8);
        }
        self.settle(streams)?;
        self.read_few(&streams.rows, hyper, int8, router)
    }

    /// [`Model::read_on`] of a long pass, in f16.
    fn read_many(
        &self,
        streams: &mut Streams,
        norm: &Slice<f32>,
        by: Projections,
        int8: bool,
    ) -> Result<Read, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let (dim, hyper) = (config.dim, &config.hyper);
        let waiting = streams.write.take();
        let read = (self.kernels).hyper_read_many(
            &mut streams.rows,
            waiting.as_ref().map(Waiting::write),
            norm,
            by,
            dim,
            hyper.copies,
            config.norm_eps,
        )?;
        let rounded = int8.then(|| gpu.rounded_to_int8(&read.mixed, dim));
        Ok(Read {
            x: TokenFloats {
                floats: read.mixed,
                halves: Some(read.halves),
                rounded: rounded.transpose()?,
            },
            injections: Injections::after(hyper.rank, read.projected),
            route: None,
        })
    }

    /// [`Model::read_on`] in one launch where a few tokens' shape has a kernel, else a kernel a step.
    fn read_few(
        &self,
        streams: &Slice<f32>,
        hyper: &Hyper,
        int8: bool,
        router: Option<&Router>,
    ) -> Result<Read, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let (dim, copies, rank) = (config.dim, config.hyper.copies, config.hyper.rank);
        let tokens = streams.len() / (copies * dim);
        // SAFETY: the kernel given them writes every group of every row.
        let rows_of = |wanted, cols| unsafe { products::int8_room(gpu, tokens, cols, wanted) };
        let k = &self.kernels;
        if let Some(by) = hyper.matrices_on(gpu)
            && k.reads_persistent(by, dim, copies, tokens)
        {
            let mut rounded = rows_of(int8, dim)?;
            let (norm, eps) = (&hyper.norm, config.norm_eps);
            let at_once = (router.filter(|_| tokens == 1))
                .and_then(|router| Some((router, router.matrix_on(gpu)?)))
                .filter(|(r, matrix)| k.routes_in_read(by, matrix, dim, copies, r.used()));
            if let Some((router, matrix)) = at_once {
                let RoutedRead { read, route } = k.hyper_read_routed(
                    streams,
                    norm,
                    by,
                    matrix,
                    router.bias_on(gpu)?,
                    router.used(),
                    eps,
                    rounded.as_deref_mut(),
                )?;
                let floats = read.mixed;
                return Ok(Read {
                    x: TokenFloats::new(floats, rounded),
                    injections: Injections::after(rank, read.projected),
                    route: Some(route),
                });
            }
            let read = k.hyper_read_persistent(
                streams,
                norm,
                by,
                dim,
                copies,
                eps,
                rounded.as_deref_mut(),
            )?;
            let floats = read.mixed;
            return Ok(Read {
                x: TokenFloats::new(floats, rounded),
                injections: match read.injected {
                    Some(rows) => Injections::after(0, rows),
                    None => Injections::after(rank, read.projected),
                },
                route: None,
            });
        }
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
            });
        }
        let mut low_rows = rows_of(up_int8, rank)?;
        let rows = low_rows.as_deref_mut();
        let low = TokenFloats {
            floats: k.hyper_low(&projected, hyper.down.rows(), rank, copies, rows)?,
            halves: None,
            rounded: low_rows,
        };
        let gates = hyper.up.apply_on_gpu(gpu, low.tokens())?;
        let floats = k.hyper_mix(&normed, &gates, dim, copies, rounded.as_deref_mut())?;
        Ok(Read {
            x: TokenFloats::new(floats, rounded),
            injections: own.unwrap_or_else(|| Injections::after(rank, projected)),
            route: None,
        })
    }

    /// The mixer's outputs for the tokens of `x`, and the out projection that takes them; a
    /// delta net's means to go back inside them go to `steps` where given.
    fn mix<'m>(
        &self,
        mix: &'m Mix<'a>,
        x: Tokens,
        (state, steps): (&mut LayerState, Option<&mut DeltaSteps>),
        start: usize,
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
                let (gpu, delta) = (self.gpu, &self.delta);
                let y = match projection {
                    Projection::Together(both) => {
                        let [rows, gated] = products::of_each(gpu, [both, gates], x)?;
                        let rows = Projected::Together(&rows);
                        delta.forward(weights, rows, &gated, tokens, state, steps)
                    }
                    Projection::Apart([channels, gate]) => {
                        let matrices = [channels, gate, gates];
                        let [channels, gate, gated] = products::of_each(gpu, matrices, x)?;
                        let rows = Projected::Apart([&channels, &gate]);
                        delta.forward(weights, rows, &gated, tokens, state, steps)
                    }
                }?;
                Ok((Written::Floats(y), out))
            }
            (Mix::Attention(weights), LayerState::Attention(rows)) => {
                Ok((self.attention(weights, rows, x, start)?, &weights.out))
            }
            _ => unreachable!("a layer's state is of its mixer"),
        }
    }

    /// Attention of the tokens of `x`, from row `start` on, over the rows so far and theirs: the
    /// heads' gated outputs, in the form the out projection reads them in.
    fn attention(
        &self,
        weights: &Attention,
        rows: &mut Rows,
        x: Tokens,
        start: usize,
    ) -> Result<Written, GpuError> {
        let gpu = self.gpu;
        let tokens = x.len() / self.config.dim;
        let Attention {
            q,
            k,
            v,
            out,
            q_norm,
            k_norm,
            indexer,
        } = weights;
        let Rows {
            keys,
            values,
            index_keys,
            blocks,
        } = rows;
        let (keys, values) = (keys.on_gpu_mut(), values.on_gpu_mut());
        let blocks = blocks.on_gpu_mut();
        let a = &self.config.attention;
        let hd = a.head_dim;
        // A few tokens attend one by one, each as a single token, which gives their rows its bits.
        let alone = (2..=FEW).contains(&tokens);
        // So do more whose picked blocks no mask tells apart.
        let lists = alone || !AttentionKernels::masks(self.config.indexer.ratio);
        let floats = x.floats().expect("the tokens in f32");
        let index = self.index(indexer, floats, index_keys, blocks, start, lists)?;
        let [full, new_keys, new_values] = products::of_each(gpu, [q, k, v], x)?;
        let prepare = |norm, rope_dim| Prepare {
            norm,
            rope_dim,
            rope_base: a.rope_base,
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
        k.attention.prepare_heads(
            &full,
            paired,
            prepare(Some(q_norm), a.rope_dim),
            &mut queries,
            hd,
            0,
            start,
            tokens,
        )?;
        let packed = HeadsIn::packed(a.kv_heads, hd);
        k.attention.prepare_heads(
            &new_keys,
            packed,
            prepare(Some(k_norm), a.rope_dim),
            keys,
            hd,
            start,
            start,
            tokens,
        )?;
        k.attention.prepare_heads(
            &new_values,
            packed,
            prepare(None, 0),
            values,
            hd,
            start,
            start,
            tokens,
        )?;
        if alone || (tokens > 1 && matches!(index, Some(Index::Lists(_)))) {
            let each = self.attend_alone(&queries, &full, [keys, values], start, index.as_ref())?;
            return Ok(Written::Floats(each));
        }
        let gate_layout = HeadsIn {
            offset: hd,
            ..paired
        };
        let picks = (index.as_ref()).map(|index| index.picks(self.config.indexer.ratio));
        let (queries, gates) = (queries.slice(..), full.slice(..));
        let kv = a.kv_heads;
        k.attention.attend(
            &queries,
            Stored::Halves([keys, values]),
            &gates,
            gate_layout,
            kv,
            hd,
            start,
            picks.as_ref(),
            out.takes_halves(gpu, tokens),
        )
    }

    /// Each of a few tokens' attention from row `start` on, as its single-token step gives it.
    fn attend_alone(
        &self,
        queries: &Slice<f16>,
        full: &Slice<f32>,
        [keys, values]: [&Slice<f16>; 2],
        start: usize,
        index: Option<&Index>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (a, i) = (&self.config.attention, &self.config.indexer);
        let (hd, budget) = (a.head_dim, i.top_k / i.ratio);
        let width = a.heads * hd;
        let tokens = queries.len() / width;
        let gate_layout = HeadsIn {
            stride: 2 * hd,
            offset: hd,
            heads: a.heads,
        };
        // SAFETY: each token's attention is copied into its rows.
        let mut attended = unsafe { self.gpu.unwritten::<f32>(tokens * width) }?;
        for t in 0..tokens {
            let at = start + t;
            let picks = match index {
                Some(Index::Lists(lists)) if (at + 1) / i.ratio > budget => {
                    let list = lists.slice(t * budget..(t + 1) * budget);
                    Some(Picks::Blocks {
                        list,
                        ratio: i.ratio,
                    })
                }
                _ => None,
            };
            let mine = queries.slice(t * width..(t + 1) * width);
            let gates = full.slice(2 * t * width..2 * (t + 1) * width);
            let one = self.kernels.attention.attend(
                &mine,
                Stored::Halves([keys, values]),
                &gates,
                gate_layout,
                a.kv_heads,
                hd,
                at,
                picks.as_ref(),
                false,
            )?;
            let mut rows = attended.slice_mut(t * width..(t + 1) * width);
            self.gpu
                .copy_into(&one.into_floats().slice(..), &mut rows)?;
        }
        Ok(attended)
    }

    /// Adds the products of `out` with the tokens of `y` to the streams, weighted by the write's
    /// `injections`: one launch for a single token that `out` multiplies in int8.
    fn write_out(
        &self,
        streams: &mut Slice<f32>,
        out: &Weights,
        y: Tokens,
        Injections { rows, from }: &Injections,
    ) -> Result<(), GpuError> {
        let (gpu, k, copies) = (self.gpu, &self.kernels, self.config.hyper.copies);
        let single = y.len() == out.cols();
        if let Some(matrix) = (out.matrix_on(gpu)).filter(|m| single && k.writes_out(m, copies)) {
            let y = y.int8_rows(gpu, out.cols())?;
            return k.hyper_write_out(streams, matrix, &y, rows, *from, copies);
        }
        let products = out.apply_on_gpu(gpu, y)?;
        k.hyper_write(streams, &products, rows, *from, copies)
    }

    /// Adds the index keys of the tokens of `x`, from position `start` on, to the unfinished
    /// block's `index_keys` and pools the `blocks` they complete; where the last token sees more
    /// blocks than the indexer's budget, the blocks each
    /// token attends over beside its unfinished one, those its queries score highest: each
    /// token's list for a single token or where `lists`, else a mask of every token's.
    fn index(
        &self,
        indexer: &Indexer,
        x: &Slice<f32>,
        index_keys: &mut Part<f16>,
        blocks: &mut Buffer<f32>,
        start: usize,
        lists: bool,
    ) -> Result<Option<Index>, GpuError> {
        let (gpu, k) = (self.gpu, &self.kernels);
        let (a, i) = (&self.config.attention, &self.config.indexer);
        let tokens = x.len() / self.config.dim;
        let prepare = |norm, rope_dim| Prepare {
            norm,
            rope_dim,
            rope_base: a.rope_base,
            eps: self.config.norm_eps,
        };
        let raw = indexer.k.apply_on_gpu(gpu, x)?;
        let one = HeadsIn::packed(1, i.head_dim);
        let unturned = prepare(None, 0);
        let dim = i.head_dim;
        let mut joined = index_keys.joined(gpu, Position::after(start), tokens)?;
        let (to, at) = joined.pass();
        k.attention
            .prepare_heads(&raw, one, unturned, to, dim, at / dim, start, tokens)?;
        let (done, seen) = (start / i.ratio, (start + tokens) / i.ratio);
        let pooled = prepare(Some(&indexer.k_norm), a.rope_dim);
        let raw = joined.rows(joined.whole());
        k.attention
            .pool_blocks(&raw, pooled, blocks, dim, i.ratio, done, seen - done)?;
        joined.keep(gpu)?;
        let budget = i.top_k / i.ratio;
        if seen <= budget {
            return Ok(None);
        }
        let width = i.heads * i.head_dim;
        let projected = indexer.q.apply_on_gpu(gpu, x)?;
        // SAFETY: preparing writes every head of every token.
        let mut queries = unsafe { gpu.unwritten::<f32>(tokens * width) }?;
        let heads = HeadsIn::packed(i.heads, i.head_dim);
        let turned = prepare(Some(&indexer.q_norm), a.rope_dim);
        k.attention.prepare_heads_f32(
            &projected,
            heads,
            turned,
            &mut queries,
            dim,
            0,
            start,
            tokens,
        )?;
        // SAFETY: the picks write each token's count and as many picks, all the mask reads.
        let (mut picks, mut counts) = unsafe {
            (
                gpu.unwritten::<u32>(tokens * budget)?,
                gpu.unwritten::<i32>(tokens)?,
            )
        };
        let shape = IndexHeads {
            count: i.heads,
            dim,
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
        index.scores_in_runs(&queries, &ones, blocks, shape, seen, |scores, seen, run| {
            let mut picks = picks.slice_mut(run.start * budget..run.end * budget);
            let mut counts = counts.slice_mut(run);
            index.pick(scores, seen, budget, &mut picks, &mut counts)
        })?;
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
                ratio,
            },
            Self::Mask(mask) => Picks::Mask(mask),
        }
    }
}

/// A layer queued up to its routes.
struct Started<'g> {
    /// The experts' input, and what weighs their write.
    x: TokenFloats,
    injections: Injections,
    experts: moe::Started<'g>,
}

/// A pass through the layers of `model`.
struct Pass<'p, 'a> {
    model: &'p Model<'a>,
    /// By layer, how many of its tokens run through it.
    reaches: Vec<Reach>,
    /// Where it starts.
    start: usize,
    /// Whether it can be taken back inside.
    back: bool,
    parts: &'p mut Remembered,
    streams: Streams,
}

/// The hyper streams of a pass's tokens, and the write into them that the next read adds as it goes over them.
struct Streams {
    rows: Buffer<f32>,
    write: Option<Waiting>,
}

/// A block's output, and what weighs its write.
struct Waiting {
    out: Buffer<f32>,
    injections: Injections,
}

impl Waiting {
    fn write(&self) -> Write<'_> {
        Write {
            out: &self.out,
            projected: &self.injections.rows,
            rank: self.injections.from,
        }
    }
}

impl From<Buffer<f32>> for Streams {
    fn from(rows: Buffer<f32>) -> Self {
        Self { rows, write: None }
    }
}

impl Family for Model<'_> {
    /// The next-token layer, after the others, runs again for each draft and catches up on every token of a prompt.
    fn runs(&self, layer: usize) -> Runs {
        if layer == self.layers.len() {
            return Runs {
                steps: LayerType::Looped,
                ..Runs::ALL
            };
        }
        Runs::of(&self.keeps(), self.read_after(false), layer)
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

    /// Adds the per-layer embedding ahead of its layer.
    fn ready(&mut self, layer: usize, looked_up: &mut LookedUp) -> Result<(), GpuError> {
        match looked_up.take(layer) {
            Some(rows) => {
                self.model.settle(&mut self.streams)?;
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
        (self.model).start_block(block, state, &mut self.streams, self.start, held)
    }

    fn finish(
        &mut self,
        layer: usize,
        started: Self::Started,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        let block = &self.model.layers[layer];
        match started {
            Some(started) => (self.model).finish_block(block, &mut self.streams, started, held),
            None => Ok(()),
        }
    }

    fn keep(&mut self, layer: usize) -> Result<(), GpuError> {
        let (state, block) = (
            self.parts.state(layer, self.back),
            &self.model.layers[layer],
        );
        (self.model).mix_block(block, state, &mut self.streams, self.start)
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

/// A read of the hyper streams: the tokens' input to a block, with its int8 rows where asked, and
/// what weighs the write after the block.
struct Read {
    x: TokenFloats,
    injections: Injections,
    /// The token's picks, where its read routed it.
    route: Option<Route>,
}
