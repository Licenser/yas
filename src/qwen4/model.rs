//! A Qwen4 model on one GPU, the experts that it has no room for in memory: its weights, a
//! sequence's state, and the pass that turns tokens into the next token's logits.

use crate::delta::{Delta, DeltaState, DeltaSteps, DeltaWeights, SavedDelta};
use crate::experts::placement::{Cut, placement, plan_dense, plan_experts};
use crate::experts::profile::Profile;
use crate::experts::{self, ExpertId, PlaceId};
use crate::gguf::Gguf;
use crate::gpu::{
    self, Arena, Buffer, Bytes, Gpu, GpuError, GpuMatrix, Graph, Lane, Tokens, int8_row_bytes,
};
use crate::index::{Exact, IndexHeads, MOST_SCORES, Seen};
use crate::lookup::{self, Lookup};
use crate::matrix::Matrix;
use crate::ngram::{Before, HashTables, Hashes, Lookback, NgramHash, NgramRules};
use crate::qwen4::behind::Behind;
use crate::qwen4::config::{Config, ConfigError, Mixer};
use crate::qwen4::head_ids::HeadIds;
use crate::qwen4::kernels::{
    HeadsIn, Kernels, Mask, MoeParts, PERSIST_TOKENS, Picks, Prepare, Route, RoutedRead,
};
use crate::qwen4::moe::{FEW, Held, Moe, Output, Picked, Routed};
use crate::rows::{Likeliest, Match, Ngrams, Norm, Squares};
use crate::settings;
use crate::stats;
use crate::tensors::{TensorError, Tensors};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, Planned, ReadError, Readers};
use cudarc::driver::{CudaSlice, CudaView, DeviceRepr, ValidAsZeroBits};
use half::f16;
use std::mem;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Why a Qwen4 model cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("the GPU cannot take the weights: {0}")]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Read(#[from] ReadError),
}

/// The weights of a hyper-connection's read: each stream's norm, the projection to the bottleneck
/// (and to each stream's injection, where the read has a write), and back up to each stream's gates.
struct Hyper<'a> {
    norm: Buffer<f32>,
    down: Weights<'a>,
    up: Weights<'a>,
}

impl Hyper<'_> {
    /// The down and up projections in `gpu`'s memory, if they lie there.
    fn matrices_on(&self, gpu: &Gpu) -> Option<[&GpuMatrix; 2]> {
        Some([self.down.matrix_on(gpu)?, self.up.matrix_on(gpu)?])
    }
}

/// A layer's token mixer.
enum Mix<'a> {
    Delta {
        projection: Weights<'a>,
        gates: Weights<'a>,
        out: Weights<'a>,
        weights: DeltaWeights,
    },
    Attention(Attention<'a>),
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

/// A sequence's part of the next-token layer: its attention rows, what it has yet to read, and the
/// trunk's rows of streams that keeps, from the first in room for [`KEPT`].
struct NextState {
    layer: LayerState,
    behind: Behind,
    kept: Buffer<f32>,
    /// The ids a draft's head reads.
    ids: HeadIds,
    /// The output's rows of the ids read past the first, gathered when a draft asks after a
    /// change.
    head: Option<GpuMatrix>,
}

/// The ids a draft's head reads besides those its sequence has read: the vocabulary's first.
const FIRST_IDS: usize = 32_768;

/// The trunk's rows of streams a sequence keeps for the next-token layer at most: what a pass of a
/// few tokens leaves before the layer catches up.
const KEPT: usize = 2 * FEW;

/// The per-layer embedding: the projections of the looked-up rows to keys and values, the norms of
/// the keys, the streams and the gated values, and the convolution's taps.
struct Ple<'a> {
    key: Weights<'a>,
    value: Weights<'a>,
    norms: [Buffer<f32>; 3],
    conv: Buffer<f16>,
}

/// GPU memory kept beside the weights and the attention rows: a pass's buffers, the delta nets'
/// states and their marks.
const RESERVE: Bytes = Bytes(2 << 30);

/// The context a GPU without room for every expert keeps room for.
const LEAST_CONTEXT: TokenCount = TokenCount(32_768);

/// The most tokens a pass through the layers takes; a longer input runs in passes of these.
pub const PASS: usize = 2048;

/// A Qwen4 model, its weights on one GPU, but for the experts that it has no room for.
pub struct Model<'a> {
    config: Config,
    /// The most tokens a sequence holds: as many as the GPU has room for the rows of.
    context: TokenCount,
    /// GPU memory the sequences' attention rows take at the most.
    rows: Bytes,
    gpu: &'a Gpu,
    kernels: Kernels<'a>,
    delta: Delta<'a>,
    embedding: Matrix<'a>,
    table: Matrix<'a>,
    /// Whether the table stays on disk, so that passes read their rows of it ahead.
    table_on_disk: bool,
    ngrams: NgramHash,
    ple: Ple<'a>,
    layers: Vec<Layer<'a>>,
    next: Option<Next<'a>>,
    head: Hyper<'a>,
    output: Weights<'a>,
    /// A one for each indexer head of each token of a pass: the heads' weights.
    ones: Buffer<f32>,
    /// For each count of tokens up to [`FEW`], each layer's graph, which a pass of that many
    /// tokens captures and launches.
    graphs: Mutex<Vec<Vec<Graph>>>,
}

/// A layer's part of a sequence's state.
enum LayerState {
    Delta(DeltaState),
    Attention(Rows),
}

/// An attention layer's rows: the keys and values of every position so far, rows of the key heads;
/// each position's index key, and the pooled key of each whole block of them.
struct Rows {
    keys: Buffer<f16>,
    values: Buffer<f16>,
    index_keys: Buffer<f16>,
    blocks: Buffer<f32>,
}

/// What a sequence carries from token to token.
pub struct Sequence {
    position: usize,
    /// Rows the attention layers' keys and values have room for.
    room: usize,
    /// Each layer's state, from the sequence's first pass on.
    layers: Vec<LayerState>,
    /// The per-layer embedding's last normed rows, oldest first, from the first pass on.
    history: Option<Buffer<f32>>,
    lookback: Lookback,
    /// Where it can go back to, earliest first.
    marks: Vec<Mark>,
    /// The next-token layer's part, from the first pass on where the model has the layer.
    next: Option<Box<NextState>>,
    /// What the last pass keeps to be taken back, where it was a few tokens whose every row was
    /// read.
    undo: Option<Box<Undo>>,
    /// Each layer's room for the steps of such a pass, for its delta net.
    steps: Vec<Option<DeltaSteps>>,
}

impl Sequence {
    /// The position of the token it reads next.
    #[must_use]
    pub fn next(&self) -> Position {
        position(self.position)
    }

    /// The positions the next-token layer may hold rows of: it reads a token ahead of the trunk
    /// where it has room.
    fn ahead(&self) -> usize {
        (self.position + 1).min(self.room)
    }
}

/// What a pass of a few tokens keeps so that it can be taken back after its first token.
struct Undo {
    start: usize,
    tokens: Vec<TokenId>,
    lookback: Lookback,
    history: Buffer<f32>,
    normed: Option<Buffer<f32>>,
}

/// How many marks a sequence keeps: its latest, those of a few prompts with a mark in front of a
/// user turn each.
pub const MARKS: usize = 6;

/// What a sequence held between two passes, `at` the position of its next token. The attention
/// layers' rows up to there stay as they are, so a mark holds the rest of its state.
struct Mark {
    at: Position,
    deltas: Vec<DeltaState>,
    history: Buffer<f32>,
    lookback: Lookback,
    next: Option<(Behind, Buffer<f32>)>,
}

/// A sequence in host memory, with its marks: the attention layers' rows up to its position, the
/// next-token layer's part, and the state it and each mark keep.
pub struct Saved {
    position: usize,
    layers: Vec<SavedLayer>,
    history: Vec<f32>,
    lookback: Lookback,
    marks: Vec<SavedMark>,
    next: Option<Box<SavedNext>>,
}

/// A layer's part of a saved sequence.
enum SavedLayer {
    Delta(SavedDelta),
    Attention {
        keys: Vec<f16>,
        values: Vec<f16>,
        index_keys: Vec<f16>,
        blocks: Vec<f32>,
    },
}

impl SavedLayer {
    /// Host memory it takes.
    fn bytes(&self) -> usize {
        match self {
            Self::Delta(state) => state.bytes().0,
            Self::Attention {
                keys,
                values,
                index_keys,
                blocks,
            } => {
                let halves = keys.len() + values.len() + index_keys.len();
                halves * size_of::<f16>() + blocks.len() * size_of::<f32>()
            }
        }
    }
}

/// A mark of a saved sequence.
struct SavedMark {
    at: Position,
    deltas: Vec<SavedDelta>,
    history: Vec<f32>,
    lookback: Lookback,
    next: Option<(Behind, Vec<f32>)>,
}

impl SavedMark {
    /// Host memory it takes.
    fn bytes(&self) -> usize {
        let deltas = self.deltas.iter().map(|delta| delta.bytes().0);
        let kept = self.next.as_ref().map_or(0, |(_, kept)| kept.len());
        deltas.sum::<usize>() + (self.history.len() + kept) * size_of::<f32>()
    }
}

/// The next-token layer's part of a saved sequence.
struct SavedNext {
    layer: SavedLayer,
    /// The positions its layer holds rows of, the one it read ahead of the trunk among them.
    rows: usize,
    behind: Behind,
    kept: Vec<f32>,
    ids: HeadIds,
}

impl Saved {
    /// Where the sequence can go back to, earliest first.
    #[must_use]
    pub fn marks(&self) -> Vec<Position> {
        self.marks.iter().map(|mark| mark.at).collect()
    }

    /// Host memory it takes.
    #[must_use]
    pub fn bytes(&self) -> Bytes {
        let layers = self.layers.iter().map(SavedLayer::bytes);
        let marks = self.marks.iter().map(SavedMark::bytes);
        let history = self.history.len() * size_of::<f32>();
        let next = (self.next.as_ref()).map_or(0, |next| {
            next.layer.bytes() + next.kept.len() * size_of::<f32>()
        });
        Bytes(layers.sum::<usize>() + history + marks.sum::<usize>() + next)
    }
}

/// The table the tokens' n-grams look up rows in.
const TABLE: &str = "per_layer_token_embd.weight";

/// The matrix of `weights`, still in the files.
fn mapped<'a>(weights: &Weights<'a>) -> Matrix<'a> {
    weights.mapped().expect("weights still in the files")
}

/// GPU memory `experts` take back to back.
fn span<'e, 'a: 'e>(experts: impl Iterator<Item = &'e [Matrix<'a>; 3]>) -> Bytes {
    let each = experts.map(|e| Arena::span(e.map(|m| Bytes(m.bytes().len()))).0);
    Bytes(each.sum())
}

/// Places every expert of `layers` on `gpu`, back to back.
fn plan_held<'a>(
    plan: &mut Plan<'a>,
    gpu: &'a Gpu,
    layers: &[Vec<[Matrix<'a>; 3]>],
) -> Result<Vec<[Planned; 3]>, GpuError> {
    if layers.is_empty() {
        return Ok(Vec::new());
    }
    let mut arena = gpu.arena(span(layers.iter().flatten()))?;
    let experts = layers.iter().flatten().map(|expert| {
        let copies = arena.place(expert)?;
        let [g, u, d] = copies.expect("an arena that holds every expert");
        let [gate, up, down] = *expert;
        Ok([(gate, g), (up, u), (down, d)].map(|(matrix, copy)| plan.gpu_in(gpu, matrix, copy)))
    });
    experts.collect()
}

/// Places the experts of `layers` on `gpu`, the hottest by `profile` first or else from the last
/// on, while they leave `kept` bytes of it free; the others in memory.
fn plan_parted<'a>(
    plan: &mut Plan<'a>,
    gpu: &'a Gpu,
    layers: &[Vec<[Matrix<'a>; 3]>],
    kept: Bytes,
    profile: Option<&Profile>,
) -> Result<Vec<[Planned; 3]>, GpuError> {
    let owners: Vec<(usize, ExpertId)> = (layers.iter().enumerate())
        .flat_map(|(layer, experts)| (0..experts.len()).map(move |e| (layer, ExpertId(e))))
        .collect();
    let order = placement(profile, &owners);
    let room = Bytes(gpu.free()?.0.saturating_sub(kept.0));
    let rooms = &mut [(gpu, room)];
    let spots = plan_experts(plan, &layers.concat(), &order, rooms, Bytes(0), Bytes(0))?;
    Ok(spots.places.into_iter().map(|p| p.matrices).collect())
}

impl<'a> Model<'a> {
    /// The model in `gguf`, its weights read onto `gpu`; its next-token layer too where `drafts`
    /// and the model has one. Where the GPU has no room for every expert, the hottest by `profile`
    /// go there, or else the last layers', and the rest into memory.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the model's settings or tensors are not what this engine runs, or the
    /// GPU cannot hold them.
    pub fn load(
        gguf: &'a Gguf,
        gpu: &'a Gpu,
        drafts: bool,
        profile: Option<&Profile>,
    ) -> Result<Self, LoadError> {
        let config = Config::from_metadata(gguf.metadata())?;
        let kernels = Kernels::for_model(gpu, &config)?;
        let delta = Delta::new(gpu, config.delta, config.norm_eps)?;
        let tensors = Tensors::new(gguf);
        let mut layers = Vec::with_capacity(config.layers.len());
        let mut experts = Vec::with_capacity(config.layers.len());
        for (l, &mixer) in config.layers.iter().enumerate() {
            let (layer, its_experts) = Self::layer(&tensors, &config, l, mixer, gpu)?;
            layers.push(layer);
            experts.push(its_experts);
        }
        let ngrams = Self::ngrams(&config);
        let embedding = tensors.table("token_embd.weight", config.dim, 1)?;
        let table = tensors.table(TABLE, config.ple.head_dim, ngrams.reach(0))?;
        let vocab = embedding.rows();
        let next = match config.next.filter(|_| drafts) {
            Some(mixer) => {
                let (next, its_experts) = Self::next(&tensors, &config, mixer, gpu)?;
                experts.push(its_experts);
                Some(next)
            }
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
            context: TokenCount(0),
            rows: Bytes(0),
            ones: gpu.upload(&vec![1.0_f32; PASS * config.indexer.heads])?,
            graphs: Mutex::new(
                (0..FEW)
                    .map(|_| config.layers.iter().map(|_| Graph::default()).collect())
                    .collect(),
            ),
            config,
        };
        model.place(gguf, &experts, profile)?;
        model.rows = Bytes(gpu.free()?.0.saturating_sub(RESERVE.0));
        model.context = (model.config).context_within(model.rows, model.next.is_some());
        gpu::tell_general(model.general());
        settings::tell_unread(gguf.metadata());
        if model.config.unused > 0 {
            let layers = model.config.unused;
            tracing::info!("drafts come from the first next-token layer; {layers} more do nothing");
        }
        // Every token looks up rows all over the table, each a read from disk until it is in memory.
        if stats::available().is_none_or(|free| gguf.read_ahead(TABLE, free).is_none()) {
            tracing::info!("{TABLE} stays on disk, as memory is short: new text decodes slower");
            lookup::start_readers();
            model.table_on_disk = true;
        }
        Ok(model)
    }

    /// The next-token layer's weights but its experts, its tokens mixed by `mixer`, and its
    /// experts' matrices, still in the files.
    fn next(
        tensors: &Tensors<'a>,
        config: &Config,
        mixer: Mixer,
        gpu: &Gpu,
    ) -> Result<(Next<'a>, Vec<[Matrix<'a>; 3]>), LoadError> {
        let l = config.layers.len();
        let name = |part: &str| format!("blk.{l}.nextn.{part}");
        let (dim, width) = (config.dim, config.hyper.copies * config.dim);
        let (layer, experts) = Self::layer(tensors, config, l, mixer, gpu)?;
        let norm = |part: &str, n: usize| -> Result<Buffer<f32>, LoadError> {
            Ok(gpu.upload(&tensors.floats(&name(part), &[n])?)?)
        };
        let next = Next {
            enorm: norm("enorm.weight", dim)?,
            hnorm: norm("hnorm.weight", width)?,
            pair: tensors.weights(&name("eh_proj.weight"), 2 * dim, dim)?,
            layer,
            head: Self::hyper(tensors, config, &name("hc_head"), false, gpu)?,
        };
        Ok((next, experts))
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

    /// The weights of a hyper-connection's read, `part` naming them; with an injection where the
    /// read has a write.
    fn hyper(
        tensors: &Tensors<'a>,
        config: &Config,
        part: &str,
        inject: bool,
        gpu: &Gpu,
    ) -> Result<Hyper<'a>, LoadError> {
        let (rank, width) = (config.hyper.rank, config.hyper.copies * config.dim);
        let (down, rows) = if inject {
            (format!("{part}_down_inject"), rank + config.hyper.copies)
        } else {
            (format!("{part}_down"), rank)
        };
        Ok(Hyper {
            norm: gpu.upload(&tensors.floats(&format!("{part}_norm.weight"), &[width])?)?,
            down: tensors.weights(&format!("{down}.weight"), width, rows)?,
            up: tensors.weights(&format!("{part}_up.weight"), rank, width)?,
        })
    }

    /// Layer `l`'s weights but its experts, its tokens mixed by `mixer`, and its experts'
    /// matrices, still in the files.
    fn layer(
        tensors: &Tensors<'a>,
        config: &Config,
        l: usize,
        mixer: Mixer,
        gpu: &Gpu,
    ) -> Result<(Layer<'a>, Vec<[Matrix<'a>; 3]>), LoadError> {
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
        let experts = (0..m.experts)
            .map(|e| [gates[e], ups[e], downs[e]])
            .collect();
        let [gate, up_shared, down] = shapes(m.shared_hidden).map(|(part, cols, rows)| {
            tensors.weights(&name(&format!("ffn_{part}_shexp.weight")), cols, rows)
        });
        let layer = Layer {
            before_mix: Self::hyper(tensors, config, &name("hc_attn"), true, gpu)?,
            mix,
            before_moe: Self::hyper(tensors, config, &name("hc_ffn"), true, gpu)?,
            moe: Moe {
                routed: Routed::Held(Held {
                    router: tensors.weights(&name("ffn_gate_inp.weight"), dim, m.experts)?,
                    experts: Vec::new(),
                    used: m.used,
                    bias: gpu.zeros(m.experts)?,
                    picked: None,
                }),
                shared: [gate?, up_shared?, down?],
                shared_gate: up(tensors.floats(&name("ffn_gate_inp_shexp.weight"), &[dim])?)?,
            },
        };
        Ok((layer, experts))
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
        gpu: &Gpu,
    ) -> Result<Mix<'a>, LoadError> {
        let name = |part: &str| format!("blk.{l}.{part}");
        let sizes = config.delta;
        let up = |values: Vec<f32>| gpu.upload(&values);
        let heads = sizes.value_heads;
        Ok(Mix::Delta {
            projection: tensors.weights(
                &name("attn_qkv_gate.weight"),
                config.dim,
                sizes.projected(),
            )?,
            gates: tensors.weights(&name("ssm_beta_alpha.weight"), config.dim, sizes.gates())?,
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

    /// Reads every matrix to its place in one pass over the files: all onto the GPU where it has
    /// room, else the trunk's experts some there by `profile` and the rest into memory.
    fn place(
        &mut self,
        gguf: &'a Gguf,
        experts: &[Vec<[Matrix<'a>; 3]>],
        profile: Option<&Profile>,
    ) -> Result<(), LoadError> {
        let gpu = self.gpu;
        let row = self.config.row_bytes(self.next.is_some()).0;
        let context = LEAST_CONTEXT.min(self.config.context_tokens());
        let kept = RESERVE.0 + context.0 as usize * row;
        let others: usize = (self.weights_mut())
            .map(|weights| mapped(weights).bytes().len())
            .sum();
        let whole = others + span(experts.iter().flatten()).0 + kept <= gpu.free()?.0;
        let (trunk, next) = experts.split_at(self.layers.len());
        if !whole {
            let layers = mem::take(&mut self.layers).into_iter().zip(trunk);
            let parted = layers.map(|(layer, experts)| Layer {
                moe: layer.moe.parted(experts),
                ..layer
            });
            self.layers = parted.collect();
        }
        let mut plan = Plan::new(gguf);
        let held = plan_held(&mut plan, gpu, if whole { experts } else { next })?;
        let others = (self.weights_mut())
            .map(|weights| plan_dense(&mut plan, Some(gpu), mapped(weights), Cut::Columns))
            .collect::<Result<Vec<Planned>, _>>()?;
        // The weights every token needs take their memory before the experts measure theirs.
        let parted = if whole {
            Vec::new()
        } else {
            plan_parted(&mut plan, gpu, trunk, Bytes(kept), profile)?
        };
        let mut placed = plan.read(Readers::default())?;
        let next = self.next.iter_mut().map(|next| &mut next.layer);
        let (mut held, mut parted) = (held.into_iter(), parted.into_iter());
        for layer in self.layers.iter_mut().chain(next) {
            match &mut layer.moe.routed {
                Routed::Held(layer) => {
                    layer.experts = (held.by_ref().take(self.config.moe.experts))
                        .map(|expert| expert.map(|planned| placed.take(planned)))
                        .collect();
                    layer.picked = Picked::of(layer, gpu)?;
                }
                Routed::Parted(layer) => {
                    for (weights, planned) in layer.weights_mut().1.zip(parted.by_ref()) {
                        for (weights, planned) in weights.into_iter().zip(planned) {
                            *weights = placed.take(planned);
                        }
                    }
                }
            }
        }
        for (weights, planned) in self.weights_mut().zip(others) {
            *weights = placed.take(planned);
        }
        if !whole {
            let on: usize = self.parted().map(|layer| layer.on(gpu).count()).sum();
            let all = trunk.iter().map(Vec::len).sum::<usize>();
            tracing::info!("{on} of {all} experts on the GPU, the rest in memory");
        }
        Ok(())
    }

    /// Names a single token's reads, routes and writes that no tuned kernel fits.
    fn general(&self) -> Vec<String> {
        let (gpu, k, config) = (self.gpu, &self.kernels, &self.config);
        let (dim, copies) = (config.dim, config.hyper.copies);
        let read = |hyper: &Hyper| k.general_read(hyper.matrices_on(gpu)?, dim, copies);
        let mut parts = vec![read(&self.head)];
        parts.extend(self.next.iter().map(|next| read(&next.head)));
        let next = self.next.iter().map(|next| &next.layer);
        for layer in self.layers.iter().chain(next) {
            let (Mix::Delta { out, .. } | Mix::Attention(Attention { out, .. })) = &layer.mix;
            let write = (out.matrix_on(gpu)).and_then(|out| k.general_write(out, copies));
            let route = match &layer.moe.routed {
                Routed::Held(held) => (layer.before_moe.matrices_on(gpu))
                    .zip(held.router.matrix_on(gpu))
                    .and_then(|(read, router)| k.general_route(read, router, copies, held.used)),
                Routed::Parted(_) => None,
            };
            parts.extend([
                read(&layer.before_mix),
                read(&layer.before_moe),
                write,
                route,
            ]);
        }
        parts.into_iter().flatten().collect()
    }

    /// The experts of each trunk layer that has some in memory.
    fn parted(&self) -> impl Iterator<Item = &experts::Moe<'a>> {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.moe.routed {
                Routed::Held(_) => None,
                Routed::Parted(experts) => Some(experts),
            })
    }

    /// How often each layer picked each of its experts since the last call, where the host runs
    /// some of them; none in a model with every expert on the GPU.
    #[must_use]
    pub fn take_picks(&self) -> Vec<Vec<experts::Picks>> {
        self.parted().map(experts::Moe::take_picks).collect()
    }

    /// Each layer's experts' shares of its picks since the model was loaded, as
    /// [`Model::take_picks`] counts them.
    #[must_use]
    pub fn picked(&self) -> Vec<Vec<f64>> {
        self.parted().map(experts::Moe::picked).collect()
    }

    /// Where each expert of each layer lies, as [`Model::take_picks`] counts them: on the GPU, the
    /// first place, or on the `host`.
    #[must_use]
    pub fn places(&self, host: PlaceId) -> Vec<Vec<PlaceId>> {
        let place = |on| if on { PlaceId(0) } else { host };
        self.parted()
            .map(|experts| {
                let ids = (0..self.config.moe.experts).map(ExpertId);
                ids.map(|id| place(experts.is_on(self.gpu, id))).collect()
            })
            .collect()
    }

    /// Every matrix but the experts'.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        fn hyper<'h, 'a>(h: &'h mut Hyper<'a>) -> [&'h mut Weights<'a>; 2] {
            [&mut h.down, &mut h.up]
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
                } => all.extend([projection, gates, out]),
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

    /// The most tokens a sequence holds, prompt and answer together.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        self.context
    }

    /// A sequence that holds no tokens yet.
    #[must_use]
    pub fn sequence(&self) -> Sequence {
        Sequence {
            position: 0,
            room: 0,
            layers: Vec::new(),
            history: None,
            lookback: Lookback::default(),
            marks: Vec::new(),
            next: None,
            undo: None,
            steps: Vec::new(),
        }
    }

    /// Whether it has the next-token layer, which drafts the token after the next.
    #[must_use]
    pub fn drafts(&self) -> bool {
        self.next.is_some()
    }

    /// Gives a sequence the GPU state of its first pass.
    fn ready(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        if sequence.history.is_some() {
            return Ok(());
        }
        let state = |mixer: &Mixer| match mixer {
            Mixer::Delta => Ok(LayerState::Delta(self.delta.state()?)),
            Mixer::Attention => Ok(LayerState::Attention(Rows {
                keys: self.gpu.lasting_zeros(0)?,
                values: self.gpu.lasting_zeros(0)?,
                index_keys: self.gpu.lasting_zeros(0)?,
                blocks: self.gpu.lasting_zeros(0)?,
            })),
        };
        let layers = (self.config.layers.iter())
            .map(state)
            .collect::<Result<_, GpuError>>()?;
        sequence.layers = layers;
        sequence.history = Some(self.gpu.lasting_zeros(self.history_len())?);
        if self.next.is_some() {
            let mixer = self
                .config
                .next
                .expect("a model with the layer states its mixer");
            let width = self.config.hyper.copies * self.config.dim;
            sequence.next = Some(Box::new(NextState {
                layer: state(&mixer)?,
                behind: Behind::default(),
                kept: self.gpu.lasting_zeros(KEPT * width)?,
                ids: HeadIds::new(FIRST_IDS),
                head: None,
            }));
        }
        Ok(())
    }

    /// Floats of the per-layer embedding's history.
    fn history_len(&self) -> usize {
        let p = &self.config.ple;
        (p.taps - 1) * p.ngram * self.config.hyper.copies * self.config.dim
    }

    /// The delta layers' states of a readied sequence, in layer order.
    fn deltas(layers: &mut [LayerState]) -> impl Iterator<Item = &mut DeltaState> {
        layers.iter_mut().filter_map(|state| match state {
            LayerState::Delta(state) => Some(state),
            LayerState::Attention(_) => None,
        })
    }

    /// Where `sequence` can go back to, earliest first.
    #[must_use]
    pub fn marks(&self, sequence: &Sequence) -> Vec<Position> {
        sequence.marks.iter().map(|mark| mark.at).collect()
    }

    /// GPU memory `sequence` holds at the most: its attention rows, the state it, each of its marks
    /// and each step of its last pass of a few tokens keep, and the rows its drafts' head gathered.
    #[must_use]
    pub fn holds(&self, sequence: &Sequence) -> Bytes {
        if sequence.history.is_none() {
            return Bytes(0);
        }
        let rows = sequence.room * self.config.row_bytes(self.next.is_some()).0;
        let steps = (sequence.steps.iter().flatten())
            .map(|steps| steps.room().saturating_sub(1))
            .max();
        let states = 1 + sequence.marks.len() + steps.unwrap_or(0);
        let head = (sequence.next.as_ref())
            .and_then(|next| next.head.as_ref())
            .map_or(0, |head| head.bytes().len());
        Bytes(rows + states * self.state_bytes().0 + head)
    }

    /// GPU memory other sequences may hold while `sequence` reads up to `tokens` tokens and the
    /// drafts after them: the room for rows less the rows it takes, those it grows from beside
    /// those it grows to.
    #[must_use]
    pub fn room(&self, sequence: &Sequence, tokens: TokenCount) -> Bytes {
        let drafts = self.next.as_ref().map_or(0, |_| FEW - 1);
        let rows = (tokens.0 as usize + drafts).min(self.context.0 as usize);
        let taken = if rows <= sequence.room {
            sequence.room
        } else {
            sequence.room + self.grown(rows)
        };
        let row = self.config.row_bytes(self.next.is_some()).0;
        Bytes((self.rows.0).saturating_sub(taken * row))
    }

    /// The start of a copy of `sequence` in host memory, with its marks, whose parts
    /// [`Model::save_part`] copies.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub(crate) fn saving(&self, sequence: &Sequence) -> Result<Saved, GpuError> {
        let history = (sequence.history.as_ref()).map(|history| self.gpu.download(history));
        Ok(Saved {
            position: sequence.position,
            layers: Vec::new(),
            history: history.transpose()?.unwrap_or_default(),
            lookback: sequence.lookback.clone(),
            marks: Vec::new(),
            next: None,
        })
    }

    /// Copies the first part of `sequence` that `saved` lacks, a layer's state or a mark, and gives
    /// whether it lacked one.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy it.
    pub(crate) fn save_part(
        &self,
        sequence: &Sequence,
        saved: &mut Saved,
    ) -> Result<bool, GpuError> {
        if let Some(layer) = sequence.layers.get(saved.layers.len()) {
            saved
                .layers
                .push(self.save_layer(layer, sequence.position)?);
        } else if let Some(mark) = sequence.marks.get(saved.marks.len()) {
            saved.marks.push(self.save_mark(mark)?);
        } else if let (Some(next), None) = (&sequence.next, &saved.next) {
            saved.next = Some(Box::new(self.save_next(next, sequence.ahead())?));
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// The sequence `saved` holds, on the GPU, its rows with room to grow as a read would leave
    /// them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn restore(&self, saved: &Saved) -> Result<Sequence, GpuError> {
        let mut sequence = self.sequence();
        sequence.lookback.clone_from(&saved.lookback);
        if saved.layers.is_empty() {
            return Ok(sequence);
        }
        let floats = |values: &[f32]| self.gpu.lasting_upload(values, values.len());
        let room = self.grown((saved.next.as_ref()).map_or(saved.position, |next| next.rows));
        sequence.layers = (saved.layers.iter())
            .map(|layer| self.restore_layer(layer, room))
            .collect::<Result<_, _>>()?;
        sequence.history = Some(floats(&saved.history)?);
        let mark = |mark: &SavedMark| {
            let kept = |(behind, kept): &(Behind, Vec<f32>)| {
                Ok::<_, GpuError>((behind.clone(), floats(kept)?))
            };
            Ok(Mark {
                at: mark.at,
                deltas: (mark.deltas.iter().map(|state| self.delta.restore(state)))
                    .collect::<Result<_, _>>()?,
                history: floats(&mark.history)?,
                lookback: mark.lookback.clone(),
                next: mark.next.as_ref().map(kept).transpose()?,
            })
        };
        sequence.marks = (saved.marks.iter().map(mark)).collect::<Result<_, GpuError>>()?;
        let next = |next: &SavedNext| {
            Ok::<_, GpuError>(Box::new(NextState {
                layer: self.restore_layer(&next.layer, room)?,
                behind: next.behind.clone(),
                kept: floats(&next.kept)?,
                ids: next.ids.clone(),
                head: None,
            }))
        };
        sequence.next = saved.next.as_deref().map(next).transpose()?;
        (sequence.position, sequence.room) = (saved.position, room);
        Ok(sequence)
    }

    /// A copy in host memory of a layer's `state` after `rows` positions.
    fn save_layer(&self, state: &LayerState, rows: usize) -> Result<SavedLayer, GpuError> {
        let (gpu, a, i) = (self.gpu, &self.config.attention, &self.config.indexer);
        let width = a.kv_heads * a.head_dim;
        Ok(match state {
            LayerState::Delta(state) => SavedLayer::Delta(self.delta.save(state)?),
            LayerState::Attention(held) => SavedLayer::Attention {
                keys: gpu.download_first(&held.keys, rows * width)?,
                values: gpu.download_first(&held.values, rows * width)?,
                index_keys: gpu.download_first(&held.index_keys, rows * i.head_dim)?,
                blocks: gpu.download_first(&held.blocks, rows / i.ratio * i.head_dim)?,
            },
        })
    }

    /// A copy of `mark` in host memory.
    fn save_mark(&self, mark: &Mark) -> Result<SavedMark, GpuError> {
        let kept = |(behind, kept): &(Behind, Buffer<f32>)| {
            Ok::<_, GpuError>((behind.clone(), self.gpu.download(kept)?))
        };
        Ok(SavedMark {
            at: mark.at,
            deltas: (mark.deltas.iter().map(|state| self.delta.save(state)))
                .collect::<Result<_, _>>()?,
            history: self.gpu.download(&mark.history)?,
            lookback: mark.lookback.clone(),
            next: mark.next.as_ref().map(kept).transpose()?,
        })
    }

    /// A copy in host memory of the next-token layer's part after `rows` positions.
    fn save_next(&self, next: &NextState, rows: usize) -> Result<SavedNext, GpuError> {
        Ok(SavedNext {
            layer: self.save_layer(&next.layer, rows)?,
            rows,
            behind: next.behind.clone(),
            kept: self.gpu.download(&next.kept)?,
            ids: next.ids.clone(),
        })
    }

    /// The state `saved` holds of a layer, on the GPU, with room for the rows of `room` positions.
    fn restore_layer(&self, saved: &SavedLayer, room: usize) -> Result<LayerState, GpuError> {
        let (gpu, a, i) = (self.gpu, &self.config.attention, &self.config.indexer);
        let width = a.kv_heads * a.head_dim;
        Ok(match saved {
            SavedLayer::Delta(state) => LayerState::Delta(self.delta.restore(state)?),
            SavedLayer::Attention {
                keys,
                values,
                index_keys,
                blocks,
            } => LayerState::Attention(Rows {
                keys: gpu.lasting_upload(keys, room * width)?,
                values: gpu.lasting_upload(values, room * width)?,
                index_keys: gpu.lasting_upload(index_keys, room * i.head_dim)?,
                blocks: gpu.lasting_upload(blocks, room.div_ceil(i.ratio) * i.head_dim)?,
            }),
        })
    }

    /// GPU memory the state of a sequence or of a mark takes beside its rows: the delta nets'
    /// states, the per-layer embedding's history and the trunk's rows kept for the next-token layer.
    fn state_bytes(&self) -> Bytes {
        let deltas = (self.config.layers.iter())
            .filter(|&&mixer| mixer == Mixer::Delta)
            .count();
        let delta = self.config.delta.state_bytes().0;
        let width = self.config.hyper.copies * self.config.dim;
        let kept = self.next.as_ref().map_or(0, |_| KEPT * width);
        Bytes(deltas * delta + (self.history_len() + kept) * size_of::<f32>())
    }

    /// Marks where `sequence` stands between two passes, to go back to. A sequence keeps its
    /// `MARKS` latest marks, each at a position of its own; one that has read nothing has none.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the mark; the sequence goes on without it.
    pub fn mark(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        let at = position(sequence.position);
        let Some(history) = &sequence.history else {
            return Ok(());
        };
        if sequence.marks.last().is_some_and(|mark| mark.at == at) {
            return Ok(());
        }
        // The earliest leaves first, and its memory holds the new mark.
        let mut mark = if sequence.marks.len() == MARKS {
            sequence.marks.remove(0)
        } else {
            let deltas = Self::deltas(&mut sequence.layers).count();
            Mark {
                at,
                deltas: (0..deltas)
                    .map(|_| self.delta.state())
                    .collect::<Result<_, _>>()?,
                history: self.gpu.lasting_zeros(self.history_len())?,
                lookback: Lookback::default(),
                next: None,
            }
        };
        self.gpu
            .copy_into(&history.slice(..), &mut mark.history.slice_mut(..))?;
        for (to, from) in mark
            .deltas
            .iter_mut()
            .zip(Self::deltas(&mut sequence.layers))
        {
            self.delta.copy_state(from, to)?;
        }
        mark.lookback.clone_from(&sequence.lookback);
        if let Some(next) = &sequence.next {
            let mut kept = match mark.next.take() {
                Some((_, kept)) => kept,
                None => self.gpu.lasting_zeros(next.kept.len())?,
            };
            self.gpu
                .copy_into(&next.kept.slice(..), &mut kept.slice_mut(..))?;
            mark.next = Some((next.behind.clone(), kept));
        }
        mark.at = at;
        sequence.marks.push(mark);
        Ok(())
    }

    /// Takes `sequence` back to its last mark at or before `to`, without what it read since and
    /// its later marks, and gives the mark's position; `None`, the sequence left as it is, when
    /// it has no such mark.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the mark back; the sequence is then of no use.
    pub fn rewind(
        &self,
        sequence: &mut Sequence,
        to: Position,
    ) -> Result<Option<Position>, GpuError> {
        let found = sequence.marks.iter().rposition(|mark| mark.at <= to);
        let (Some(last), Some(history)) = (found, sequence.history.as_mut()) else {
            return Ok(None);
        };
        sequence.marks.truncate(last + 1);
        sequence.undo = None;
        let mark = &sequence.marks[last];
        self.gpu
            .copy_into(&mark.history.slice(..), &mut history.slice_mut(..))?;
        for (from, to) in mark.deltas.iter().zip(Self::deltas(&mut sequence.layers)) {
            self.delta.copy_state(from, to)?;
        }
        sequence.lookback.clone_from(&mark.lookback);
        if let (Some(next), Some((behind, kept))) = (sequence.next.as_mut(), &mark.next) {
            self.gpu
                .copy_into(&kept.slice(..), &mut next.kept.slice_mut(..))?;
            next.behind.clone_from(behind);
        }
        sequence.position = mark.at.0 as usize;
        Ok(Some(mark.at))
    }

    /// Runs `tokens` through the model after the sequence's earlier tokens, in passes of at most
    /// [`PASS`]; the next token's logits.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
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
    pub fn forward_each(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let mut logits = Vec::with_capacity(tokens.len());
        for pass in tokens.chunks(PASS) {
            logits.extend(self.forward_rows(pass, sequence, true)?);
        }
        Ok(logits)
    }

    /// Rows of the vocabulary the logits hold.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.output.rows()
    }

    /// Runs `tokens` in passes of at most [`PASS`]; the logits after the last token, or after
    /// each token of the last pass where `each`, a vector a row.
    fn forward_rows(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        each: bool,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        if !self.table_on_disk {
            return self.run_passes(tokens, sequence, each);
        }
        let hashes = (self.ngrams).hash(tokens, &mut sequence.lookback.clone());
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
        let mut passes = tokens.chunks(PASS);
        let Some(last) = passes.next_back() else {
            return Ok(Vec::new());
        };
        let few = tokens.len() <= FEW;
        if !few {
            self.gpu.free_spare();
        }
        // SAFETY: a pass of a few tokens queues its work and copies on the work's queue alone.
        let _untracked = few.then(|| unsafe { self.gpu.untracked() });
        sequence.undo = None;
        for pass in passes {
            let streams = self.pass(pass, sequence, false)?;
            self.keep_for_next(pass, &streams, sequence)?;
        }
        // The host runs a part of each layer that has experts in memory.
        let captures = few && self.gpu.captures() && self.parted().next().is_none();
        // A pass whose every row the caller reads can be taken back after its first token.
        let undoes = each && few && last.len() > 1;
        if undoes {
            self.keep_undo(last, sequence)?;
        }
        let streams = self.pass(last, sequence, captures)?;
        self.keep_for_next(last, &streams, sequence)?;
        let width = self.config.hyper.copies * self.config.dim;
        let rows = if each { last.len() } else { 1 };
        let last = self.gpu.suffix(&streams, (last.len() - rows) * width)?;
        let int8 = self.takes_rows(&[&self.output], rows);
        let Read { x: mixed, rows, .. } = self.read(&last, &self.head, int8, None)?;
        let logits = (self.output).apply_on_gpu(self.gpu, with_rows(&mixed, rows.as_deref()))?;
        self.gpu.download_rows(&logits, last.len() / width)
    }

    /// The next-token layer's drafts after `token`, the trunk's next, with their chances among
    /// the ids its head reads: up to `most`, the last of them the first to take the chances'
    /// product below `least`; and the time the drafts after the first took.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn draft(
        &self,
        sequence: &mut Sequence,
        token: TokenId,
        most: usize,
        least: f32,
    ) -> Result<(Vec<Likeliest>, Duration), GpuError> {
        let mut drafts = Vec::with_capacity(most);
        let Some(next) = self.next.as_ref().filter(|_| most > 0) else {
            return Ok((drafts, Duration::ZERO));
        };
        self.ready(sequence)?;
        let at = sequence.position;
        self.make_room(sequence, at + most)?;
        let Some(state) = sequence.next.as_deref_mut() else {
            return Ok((drafts, Duration::ZERO));
        };
        let NextState {
            layer,
            behind,
            kept,
            ids,
            head,
        } = state;
        let read = behind.read_with(token);
        let count = read.tokens.len();
        let width = self.config.hyper.copies * self.config.dim;
        // SAFETY: a few tokens' layer queues its work and copies on the work's queue alone.
        let _untracked = (count <= FEW).then(|| unsafe { self.gpu.untracked() });
        let kept = kept.slice(..count * width);
        let embedded = self.embedded(&read.tokens)?;
        let streams = self.next_block(next, layer, read.start, &embedded, &kept)?;
        let mut latest = self.gpu.suffix(&streams, (count - 1) * width)?;
        let mut chance = 1.0;
        let mut first = None;
        loop {
            let int8 = self.takes_rows(&[&self.output], 1);
            let Read { x, rows, .. } = self.read(&latest, &next.head, int8, None)?;
            let Some(drafted) = self.drafted(with_rows(&x, rows.as_deref()), ids, head)? else {
                break;
            };
            chance *= drafted.chance;
            drafts.push(drafted);
            first.get_or_insert_with(Instant::now);
            if chance < least || drafts.len() == most {
                break;
            }
            // A later draft's rows of the layer stand until the layer reads their position again.
            let embedded = self.embedded(&[drafted.token])?;
            let start = at + drafts.len();
            latest = self.next_block(next, layer, start, &embedded, &latest.slice(..))?;
        }
        let further = first.map_or(Duration::ZERO, |first| first.elapsed());
        Ok((drafts, further))
    }

    /// Readies `sequence` to take back the pass of `tokens` it reads next: the n-grams' lookback
    /// and room for each delta net's steps.
    fn keep_undo(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Result<(), GpuError> {
        self.ready(sequence)?;
        let room =
            |steps: &Option<DeltaSteps>| steps.as_ref().is_some_and(|s| s.room() >= tokens.len());
        if !sequence.steps.iter().any(room) {
            sequence.steps = (self.config.layers.iter())
                .map(|mixer| match mixer {
                    Mixer::Delta => self.delta.steps(tokens.len()).map(Some),
                    Mixer::Attention => Ok(None),
                })
                .collect::<Result<_, _>>()?;
        }
        let history = match sequence.undo.take() {
            Some(undo) => undo.history,
            None => self.gpu.lasting_zeros(self.history_len())?,
        };
        sequence.undo = Some(Box::new(Undo {
            start: sequence.position,
            tokens: tokens.to_vec(),
            lookback: sequence.lookback.clone(),
            history,
            normed: None,
        }));
        Ok(())
    }

    /// Takes `sequence` back to `to` within its last pass, as if it had read only the tokens
    /// before; whether it could, which needs a pass of a few tokens with every row read.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot copy the states back; the sequence is then of no
    /// use.
    pub fn cut(&self, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        let to = to.0 as usize;
        let Some(undo) = sequence.undo.take() else {
            return Ok(to == sequence.position);
        };
        let end = undo.start + undo.tokens.len();
        let within = undo.start < to && to < end;
        let Some(history) = sequence.history.as_mut().filter(|_| within) else {
            sequence.undo = Some(undo);
            return Ok(to == end);
        };
        let kept = to - undo.start;
        for (state, steps) in sequence.layers.iter_mut().zip(&mut sequence.steps) {
            if let (LayerState::Delta(state), Some(steps)) = (state, steps) {
                self.delta.take_step(steps, kept, state)?;
            }
        }
        self.gpu
            .copy_into(&undo.history.slice(..), &mut history.slice_mut(..))?;
        let width = self.config.hyper.copies * self.config.dim;
        if let Some(normed) = &undo.normed {
            let normed = normed.slice(..kept * width);
            self.kernels.ple_history(history, &normed, width)?;
        }
        sequence.lookback = undo.lookback;
        self.ngrams
            .follow(&undo.tokens[..kept], &mut sequence.lookback);
        sequence.position = to;
        if let Some(next) = sequence.next.as_mut() {
            next.behind.cut(to);
        }
        Ok(true)
    }

    /// The likeliest id after the head's mixed row `x`, and its chance, over the rows of `ids`
    /// where the output is on the GPU, else over every id.
    fn drafted(
        &self,
        x: Tokens<'_>,
        ids: &HeadIds,
        head: &mut Option<GpuMatrix>,
    ) -> Result<Option<Likeliest>, GpuError> {
        let (gpu, rows) = (self.gpu, &self.kernels.rows);
        let output = (self.output.matrix_on(gpu)).filter(|output| output.rows() > FIRST_IDS);
        let Some(output) = output else {
            let mut logits = self.output.apply_on_gpu(gpu, x)?;
            let likeliest = rows.likeliest_with_chances(&mut logits.slice_mut(..), 1, None)?;
            return Ok(likeliest.first().copied());
        };
        if head.is_none() && !ids.later().is_empty() {
            let later: Vec<u32> = ids.later().iter().map(|token| token.0).collect();
            *head = Some(gpu.gathered_rows(output, &later)?);
        }
        let first = output.first_rows(FIRST_IDS);
        // SAFETY: the products and copies write every logit.
        let mut logits = unsafe { gpu.unwritten::<f32>(ids.rows()) }?;
        let mut at = 0;
        for part in [Some(&first), head.as_ref()].into_iter().flatten() {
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

    /// Keeps a trunk pass's `streams` of `tokens` for the next-token layer, which catches up on
    /// what it has yet to read once that is a few tokens or more.
    fn keep_for_next(
        &self,
        tokens: &[TokenId],
        streams: &CudaSlice<f32>,
        sequence: &mut Sequence,
    ) -> Result<(), GpuError> {
        let (Some(next), Some(state)) = (&self.next, sequence.next.as_mut()) else {
            return Ok(());
        };
        let gpu = self.gpu;
        if state.ids.read(tokens) {
            state.head = None;
        }
        let width = self.config.hyper.copies * self.config.dim;
        let held = state.behind.rows();
        state.behind.passed(tokens);
        let rows = state.behind.rows();
        if state.behind.tokens().len() < FEW {
            let mut to = state.kept.slice_mut(held * width..rows * width);
            return gpu.copy_into(&streams.slice(..), &mut to);
        }
        // SAFETY: the copies write every row.
        let mut all = unsafe { gpu.unwritten::<f32>(rows * width) }?;
        gpu.copy_into(
            &state.kept.slice(..held * width),
            &mut all.slice_mut(..held * width),
        )?;
        gpu.copy_into(&streams.slice(..), &mut all.slice_mut(held * width..))?;
        let read = state.behind.catch_up();
        let count = read.tokens.len();
        let embedded = self.embedded(&read.tokens)?;
        let kept = all.slice(..count * width);
        self.next_block(next, &mut state.layer, read.start, &embedded, &kept)?;
        gpu.copy_into(
            &all.slice(count * width..),
            &mut state.kept.slice_mut(..width),
        )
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
        embedded: &CudaSlice<f32>,
        kept: &CudaView<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let (dim, copies) = (config.dim, config.hyper.copies);
        let count = embedded.len() / dim;
        let int8 = self.takes_rows(&[&next.pair], count * copies);
        // SAFETY: the pairs' kernel writes every int8 row.
        let rows = || unsafe { gpu.unwritten::<u8>(count * copies * int8_row_bytes(2 * dim)) };
        let mut rows = int8.then(rows).transpose()?;
        let norms = [&*next.enorm, &*next.hnorm];
        let eps = config.norm_eps;
        let paired = (self.kernels).next_rows(embedded, kept, norms, eps, rows.as_deref_mut())?;
        let mut streams = (next.pair).apply_on_gpu(gpu, with_rows(&paired, rows.as_deref()))?;
        self.run_block(&next.layer, state, None, &mut streams, start)?;
        Ok(streams)
    }

    /// Runs one pass of `tokens`, at least one, each layer captured into its graph and launched
    /// where `captures`; the streams of all of them.
    fn pass(
        &self,
        tokens: &[TokenId],
        sequence: &mut Sequence,
        captures: bool,
    ) -> Result<Buffer<f32>, GpuError> {
        let (gpu, count) = (self.gpu, tokens.len());
        self.ready(sequence)?;
        self.make_room(sequence, sequence.position + count)?;
        let copies = self.config.hyper.copies;
        let mut streams =
            lookup::streams_on_gpu(&self.kernels.rows, &self.embedding, tokens, copies)?;
        let mut graphs =
            captures.then(|| self.graphs.lock().unwrap_or_else(PoisonError::into_inner));
        for l in 0..self.layers.len() {
            let mut work = || self.run_layer(l, tokens, &mut streams, sequence);
            match graphs.as_mut() {
                // The host captures a layer while the GPU runs the one before.
                Some(graphs) => {
                    let graph = &mut graphs[count - 1][l];
                    gpu.capture(graph, work)?;
                    gpu.launch(graph)?;
                }
                None => work()?,
            }
        }
        sequence.position += count;
        Ok(streams)
    }

    /// Runs layer `l` on the streams of a pass of `tokens`.
    fn run_layer(
        &self,
        l: usize,
        tokens: &[TokenId],
        streams: &mut CudaSlice<f32>,
        sequence: &mut Sequence,
    ) -> Result<(), GpuError> {
        if l == self.config.ple.layer {
            self.add_ple(tokens, streams, sequence)?;
        }
        let start = sequence.position;
        let steps = (sequence.undo.is_some())
            .then(|| sequence.steps.get_mut(l).and_then(Option::as_mut))
            .flatten();
        self.run_block(
            &self.layers[l],
            &mut sequence.layers[l],
            steps,
            streams,
            start,
        )
    }

    /// Runs `layer` with its part `state` of a sequence on the streams of tokens from position
    /// `start` on, its delta net's state after each token but the last to `steps` where given.
    fn run_block(
        &self,
        layer: &Layer<'a>,
        state: &mut LayerState,
        steps: Option<&mut DeltaSteps>,
        streams: &mut CudaSlice<f32>,
        start: usize,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let (copies, rank) = (config.hyper.copies, config.hyper.rank);
        let count = streams.len() / (copies * config.dim);
        let int8 = self.mixer_takes_rows(&layer.mix, count);
        let Read {
            x, rows, projected, ..
        } = self.read(streams, &layer.before_mix, int8, None)?;
        let (y, out) = self.mix(&layer.mix, &x, rows.as_deref(), (state, steps), start)?;
        self.write_out(streams, out, &y, &projected)?;
        let int8 = layer.moe.takes_rows(self.gpu, count);
        let Read {
            x,
            rows,
            projected,
            route,
        } = self.read(streams, &layer.before_moe, int8, Some(&layer.moe))?;
        match layer.moe.apply(&self.kernels, &x, rows.as_deref(), route)? {
            Output::Summed(out) => {
                (self.kernels).hyper_write(streams, &out, &projected, rank, copies)?;
            }
            Output::Parts { shared, picked } => {
                let parts = MoeParts {
                    shared: &shared,
                    x: &x,
                    gate: &layer.moe.shared_gate,
                    picked: &picked,
                };
                (self.kernels).hyper_write_parts(streams, &parts, &projected, rank, copies)?;
            }
        }
        Ok(())
    }

    /// The tokens' read of the streams, with its int8 rows where `int8`, and the projections that
    /// weigh the write after it; a single token's read routes it over `moe` where one launch can.
    fn read(
        &self,
        streams: &CudaSlice<f32>,
        hyper: &Hyper,
        int8: bool,
        moe: Option<&Moe>,
    ) -> Result<Read, GpuError> {
        let (gpu, config) = (self.gpu, &self.config);
        let (dim, copies, rank) = (config.dim, config.hyper.copies, config.hyper.rank);
        let tokens = streams.len() / (copies * dim);
        let rows_of = |wanted: bool, cols: usize| {
            // SAFETY: the kernel given them writes every group of every row.
            let rows = || unsafe { gpu.unwritten::<u8>(tokens * int8_row_bytes(cols)) };
            wanted.then(rows).transpose()
        };
        let k = &self.kernels;
        let matrices = [&hyper.down, &hyper.up].map(|w| w.matrix_on(gpu));
        if let [Some(down), Some(up)] = matrices
            && tokens <= PERSIST_TOKENS
            && k.reads_persistent(down, up, dim, copies)
        {
            let mut rows = rows_of(int8, dim)?;
            let (norm, eps) = (&hyper.norm, config.norm_eps);
            let held = moe.and_then(|moe| match &moe.routed {
                Routed::Held(held) => Some(held),
                Routed::Parted(_) => None,
            });
            let routed = (held.filter(|_| tokens == 1))
                .and_then(|held| Some((held, held.router.matrix_on(gpu)?)))
                .filter(|(h, router)| k.routes_in_read(down, up, router, dim, copies, h.used));
            if let Some((held, router)) = routed {
                let RoutedRead { read, route } = k.hyper_read_routed(
                    streams,
                    norm,
                    [down, up],
                    router,
                    &held.bias,
                    held.used,
                    eps,
                    rows.as_deref_mut(),
                )?;
                return Ok(Read {
                    x: read.mixed,
                    rows,
                    projected: read.projected,
                    route: Some(route),
                });
            }
            let read = k.hyper_read_persistent(
                streams,
                norm,
                [down, up],
                dim,
                copies,
                eps,
                rows.as_deref_mut(),
            )?;
            return Ok(Read {
                x: read.mixed,
                rows,
                projected: read.projected,
                route: None,
            });
        }
        let norm = Norm {
            weight: &hyper.norm,
            width: dim,
            eps: config.norm_eps,
            squares: Squares::Floats,
        };
        let rounded = self.takes_rows(&[&hyper.down], tokens);
        let normed = (self.kernels.rows).normed_rows(streams, &norm, rounded)?;
        let projected = (hyper.down).apply_on_gpu(gpu, normed.tokens())?;
        let normed = normed.into_floats();
        let single = tokens == 1 && self.takes_rows(&[&hyper.up], tokens);
        let one_launch =
            (hyper.up.matrix_on(gpu)).filter(|up| single && k.reads_up(up, dim, copies));
        if let Some(up) = one_launch {
            let mut rows = rows_of(int8, dim)?;
            let x = k.hyper_read_up(&projected, up, &normed, dim, copies, rows.as_deref_mut())?;
            return Ok(Read {
                x,
                rows,
                projected,
                route: None,
            });
        }
        let mut rows = rows_of(self.takes_rows(&[&hyper.up], tokens), rank)?;
        let low = (self.kernels).hyper_low(
            &projected,
            hyper.down.rows(),
            rank,
            copies,
            rows.as_deref_mut(),
        )?;
        let gates = hyper
            .up
            .apply_on_gpu(gpu, with_rows(&low, rows.as_deref()))?;
        let mut rows = rows_of(int8, dim)?;
        let mixed = (self.kernels).hyper_mix(&normed, &gates, dim, copies, rows.as_deref_mut())?;
        Ok(Read {
            x: mixed,
            rows,
            projected,
            route: None,
        })
    }

    /// Whether every matrix of `mix` that reads its input multiplies `tokens` tokens from int8
    /// rows.
    fn mixer_takes_rows(&self, mix: &Mix, tokens: usize) -> bool {
        match mix {
            Mix::Delta {
                projection, gates, ..
            } => self.takes_rows(&[projection, gates], tokens),
            Mix::Attention(a) => self.takes_rows(&[&a.q, &a.k, &a.v], tokens),
        }
    }

    /// The mixer's outputs for the tokens of `x`, and the out projection that takes them; a
    /// delta net's state after each token but the last goes to `steps` where given.
    fn mix<'m>(
        &self,
        mix: &'m Mix<'a>,
        x: &CudaSlice<f32>,
        x_rows: Option<&CudaSlice<u8>>,
        (state, steps): (&mut LayerState, Option<&mut DeltaSteps>),
        start: usize,
    ) -> Result<(Buffer<f32>, &'m Weights<'a>), GpuError> {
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
                let [projected, gated] = self.products([projection, gates], x, x_rows)?;
                let y = self
                    .delta
                    .forward(weights, &projected, &gated, tokens, state, steps)?;
                Ok((y, out))
            }
            (Mix::Attention(weights), LayerState::Attention(rows)) => Ok((
                self.attention(weights, rows, x, x_rows, start)?,
                &weights.out,
            )),
            _ => unreachable!("a layer's state is of its mixer"),
        }
    }

    /// Attention of the tokens of `x`, from row `start` on, over the rows so far and theirs: the
    /// heads' gated outputs, which the out projection takes.
    fn attention(
        &self,
        weights: &Attention,
        rows: &mut Rows,
        x: &CudaSlice<f32>,
        x_rows: Option<&CudaSlice<u8>>,
        start: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = self.gpu;
        let tokens = x.len() / self.config.dim;
        let Attention {
            q,
            k,
            v,
            out: _,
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
        let a = &self.config.attention;
        let hd = a.head_dim;
        // A few tokens attend one by one, each as a single token, which gives their rows its bits.
        let alone = (2..=FEW).contains(&tokens);
        // So do more whose picked blocks no mask tells apart.
        let lists = alone || !Kernels::masks(self.config.indexer.ratio);
        let index = self.index(indexer, x, index_keys, blocks, start, lists)?;
        let [full, new_keys, new_values] = self.products([q, k, v], x, x_rows)?;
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
        k.prepare_heads(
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
        k.prepare_heads(
            &new_keys,
            packed,
            prepare(Some(k_norm), a.rope_dim),
            keys,
            hd,
            start,
            start,
            tokens,
        )?;
        k.prepare_heads(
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
            return self.attend_alone(&queries, &full, [keys, values], start, index.as_ref());
        }
        let gate_layout = HeadsIn {
            offset: hd,
            ..paired
        };
        let picks = (index.as_ref()).map(|index| index.picks(self.config.indexer.ratio));
        let (queries, gates) = (queries.slice(..), full.slice(..));
        let kv = a.kv_heads;
        k.attend(
            &queries,
            keys,
            values,
            &gates,
            gate_layout,
            kv,
            hd,
            start,
            picks.as_ref(),
        )
    }

    /// Each of a few tokens' attention from row `start` on, as its single-token step gives it.
    fn attend_alone(
        &self,
        queries: &CudaSlice<f16>,
        full: &CudaSlice<f32>,
        [keys, values]: [&CudaSlice<f16>; 2],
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
            let one = self.kernels.attend(
                &mine,
                keys,
                values,
                &gates,
                gate_layout,
                a.kv_heads,
                hd,
                at,
                picks.as_ref(),
            )?;
            let mut rows = attended.slice_mut(t * width..(t + 1) * width);
            self.gpu.copy_into(&one.slice(..), &mut rows)?;
        }
        Ok(attended)
    }

    /// Adds the products of `out` with the tokens of `y` to the streams, weighted by the write's
    /// injections in `projected`: one launch for a single token that `out` multiplies in int8.
    fn write_out(
        &self,
        streams: &mut CudaSlice<f32>,
        out: &Weights,
        y: &CudaSlice<f32>,
        projected: &CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, k) = (self.gpu, &self.kernels);
        let (copies, rank) = (self.config.hyper.copies, self.config.hyper.rank);
        let single = y.len() == out.cols();
        if let Some(matrix) = (out.matrix_on(gpu)).filter(|m| single && k.writes_out(m, copies)) {
            let rows = gpu.rounded_to_int8(y, out.cols())?;
            return k.hyper_write_out(streams, matrix, &rows, projected, rank, copies);
        }
        let products = out.apply_on_gpu(gpu, y)?;
        k.hyper_write(streams, &products, projected, rank, copies)
    }

    /// The products of the tokens of `x` with each of `matrices`, which all read them: one launch
    /// for a few tokens that all multiply from their int8 rows, else a launch each.
    fn products<const N: usize>(
        &self,
        matrices: [&Weights; N],
        x: &CudaSlice<f32>,
        x_rows: Option<&CudaSlice<u8>>,
    ) -> Result<[Buffer<f32>; N], GpuError> {
        let gpu = self.gpu;
        let on: Option<Vec<&GpuMatrix>> = matrices.iter().map(|w| w.matrix_on(gpu)).collect();
        let tokens = matrices.first().map_or(0, |w| x.len() / w.cols());
        let together = (x_rows.zip(on)).filter(|(_, on)| gpu.multiplies_one_row(on, tokens));
        let mut outs = Vec::with_capacity(N);
        if let Some((rows, on)) = together {
            for matrix in &on {
                // SAFETY: the launch below writes every product.
                outs.push(unsafe { gpu.unwritten::<f32>(tokens * matrix.rows()) }?);
            }
            let mut each: Vec<&mut CudaSlice<f32>> =
                outs.iter_mut().map(|out| &mut **out).collect();
            gpu.one_row_int8_products(&on, rows, tokens, &mut each)?;
        } else {
            for matrix in matrices {
                outs.push(matrix.apply_on_gpu(gpu, with_rows(x, x_rows))?);
            }
        }
        Ok(outs
            .try_into()
            .unwrap_or_else(|_| unreachable!("an output for each matrix")))
    }

    /// The int8 rows of `x` where each of `matrices`, which all read it, multiplies its tokens
    /// from them: rounded once for all of them.
    fn rows_for(
        &self,
        x: &CudaSlice<f32>,
        matrices: &[&Weights],
    ) -> Result<Option<Buffer<u8>>, GpuError> {
        let Some(cols) = matrices.first().map(|w| w.cols()) else {
            return Ok(None);
        };
        let shared = matrices.len() > 1 && self.takes_rows(matrices, x.len() / cols);
        shared
            .then(|| self.gpu.rounded_to_int8(x, cols))
            .transpose()
    }

    /// Whether each of `matrices` multiplies `tokens` tokens from their int8 rows.
    fn takes_rows(&self, matrices: &[&Weights], tokens: usize) -> bool {
        let gpu = self.gpu;
        let int8 = |w: &&Weights| w.matrix_on(gpu).is_some_and(|m| gpu.takes_int8(m, tokens));
        matrices.iter().all(int8)
    }

    /// Writes the index keys of the tokens of `x`, from row `start` on, and pools the blocks they
    /// complete; where the last token sees more blocks than the indexer's budget, the blocks each
    /// token attends over beside its unfinished one, those its queries score highest: each
    /// token's list for a single token or where `lists`, else a mask of every token's.
    fn index(
        &self,
        indexer: &Indexer,
        x: &CudaSlice<f32>,
        index_keys: &mut Buffer<f16>,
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
        k.prepare_heads(
            &raw, one, unturned, index_keys, i.head_dim, start, start, tokens,
        )?;
        let (done, seen) = (start / i.ratio, (start + tokens) / i.ratio);
        let pooled = prepare(Some(&indexer.k_norm), a.rope_dim);
        let (raw, dim) = (&*index_keys, i.head_dim);
        k.pool_blocks(raw, pooled, blocks, dim, i.ratio, done, seen - done)?;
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
        k.prepare_heads_f32(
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
        let each = (MOST_SCORES / seen).clamp(1, tokens);
        for from in (0..tokens).step_by(each) {
            let to = (from + each).min(tokens);
            let run = Seen {
                start: position(start + from),
                tokens: to - from,
                ratio: i.ratio,
                keys: seen,
            };
            let ones = self.ones.slice(..(to - from) * i.heads);
            let mine = queries.slice(from * width..to * width);
            let scores = (k.index).scores(&mine, &ones, blocks, shape, run)?;
            let mut my_picks = picks.slice_mut(from * budget..to * budget);
            let mut my_counts = counts.slice_mut(from..to);
            (k.index).pick(&scores, run, budget, &mut my_picks, &mut my_counts)?;
        }
        // A token that sees more blocks than the budget picks as many as its list holds.
        if tokens == 1 || lists {
            return Ok(Some(Index::Lists(picks)));
        }
        let rows = start + tokens;
        let mask = k.pick_mask(&picks, &counts, budget, tokens, rows, start, i.ratio)?;
        Ok(Some(Index::Mask(mask)))
    }

    /// Adds the per-layer embedding of the tokens' n-grams to their streams.
    fn add_ple(
        &self,
        tokens: &[TokenId],
        streams: &mut CudaSlice<f32>,
        sequence: &mut Sequence,
    ) -> Result<(), GpuError> {
        let gpu = self.gpu;
        let p = &self.config.ple;
        let hashes = self.ngrams.hash(tokens, &mut sequence.lookback);
        if let (Some(undo), Some(history)) = (sequence.undo.as_mut(), sequence.history.as_ref()) {
            let before = history.slice(..);
            self.gpu
                .copy_into(&before, &mut undo.history.slice_mut(..))?;
        }
        let looked_up = self.lookup(&hashes).on_gpu(gpu, Lane::Work)?;
        let rows = self.rows_for(&looked_up, &[&self.ple.key, &self.ple.value])?;
        let keys = (self.ple.key).apply_on_gpu(gpu, with_rows(&looked_up, rows.as_deref()))?;
        let values = (self.ple.value).apply_on_gpu(gpu, with_rows(&looked_up, rows.as_deref()))?;
        let [key, stream, conv] = self.ple.norms.each_ref().map(|n| &**n);
        let (copies, eps) = (self.config.hyper.copies, self.config.norm_eps);
        let ngrams = Ngrams {
            keys: keys.slice(..),
            key_stride: self.ple.key.rows(),
            values: values.slice(..),
            value_stride: self.ple.value.rows(),
        };
        let history = sequence
            .history
            .as_mut()
            .expect("a sequence readied by its pass");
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
        if let Some(undo) = sequence.undo.as_mut() {
            undo.normed = Some(normed);
        }
        Ok(())
    }

    /// Grows the attention layers' keys and values to hold `rows` positions.
    fn make_room(&self, sequence: &mut Sequence, rows: usize) -> Result<(), GpuError> {
        if rows <= sequence.room {
            return Ok(());
        }
        let room = self.grown(rows);
        let (a, i) = (&self.config.attention, &self.config.indexer);
        let width = a.kv_heads * a.head_dim;
        let (position, gpu) = (sequence.position, self.gpu);
        let ahead = sequence.ahead();
        let next = sequence.next.as_mut().map(|next| (&mut next.layer, ahead));
        let trunk = sequence.layers.iter_mut().map(|state| (state, position));
        for (state, position) in trunk.chain(next) {
            if let LayerState::Attention(Rows {
                keys,
                values,
                index_keys,
                blocks,
            }) = state
            {
                for buffer in [keys, values] {
                    grow(gpu, buffer, room * width, position * width)?;
                }
                grow(gpu, index_keys, room * i.head_dim, position * i.head_dim)?;
                let whole = position / i.ratio * i.head_dim;
                grow(gpu, blocks, room.div_ceil(i.ratio) * i.head_dim, whole)?;
            }
        }
        sequence.room = room;
        Ok(())
    }

    /// The rows a sequence's attention layers grow to when they must hold `rows` positions.
    fn grown(&self, rows: usize) -> usize {
        let most = self.context.0 as usize;
        rows.next_power_of_two().max(1024).min(most).max(rows)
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

/// A read of the hyper streams: the tokens' input to a block, its int8 rows where asked, and the
/// projections that weigh the write after the block.
struct Read {
    x: Buffer<f32>,
    rows: Option<Buffer<u8>>,
    projected: Buffer<f32>,
    /// The token's picks, where its read routed it.
    route: Option<Route>,
}

/// The tokens of `x`, with their int8 rows where given.
pub(crate) fn with_rows<'x>(x: &'x CudaSlice<f32>, rows: Option<&'x CudaSlice<u8>>) -> Tokens<'x> {
    rows.map_or(Tokens::Floats(x), |rows| Tokens::Rounded(x, rows))
}

/// Replaces `buffer` with one of `len` zeros that starts with its first `held` values.
fn grow<T: DeviceRepr + ValidAsZeroBits>(
    gpu: &Gpu,
    buffer: &mut Buffer<T>,
    len: usize,
    held: usize,
) -> Result<(), GpuError> {
    let mut grown = gpu.lasting_zeros(len)?;
    if held > 0 {
        let from: CudaView<T> = buffer.slice(..held);
        gpu.copy_into(&from, &mut grown.slice_mut(..held))?;
    }
    *buffer = grown;
    Ok(())
}

/// The position of the token after `tokens` tokens.
fn position(tokens: usize) -> Position {
    Position(u32::try_from(tokens).expect("positions fit in u32"))
}
