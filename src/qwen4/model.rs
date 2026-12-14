//! A Qwen4 model on one GPU: its weights, a sequence's state, and the pass that turns tokens into
//! the next token's logits.

use crate::delta::{self, Delta, DeltaState, DeltaWeights};
use crate::gguf::{Gguf, TensorRef};
use crate::gpu::{Arena, Buffer, Bytes, Gpu, GpuError};
use crate::matrix::{Matrix, MatrixError};
use crate::ngram::{Before, HashTables, Lookback, NgramHash, NgramRules};
use crate::qwen4::config::{Config, ConfigError, Mixer};
use crate::qwen4::kernels::{HeadsIn, Kernels, Prepare};
use crate::qwen4::moe::{Moe, Picked};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, Planned, ReadError, Readers};
use cudarc::driver::{CudaSlice, CudaView};
use half::f16;

/// Why a Qwen4 model cannot be loaded.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error("the model has no tensor {0}")]
    Missing(String),
    #[error("tensor {name} is {found:?}, where the model's settings make it {expected:?}")]
    Shape {
        name: String,
        found: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error("tensor {name}: {source}")]
    Matrix {
        name: String,
        #[source]
        source: MatrixError,
    },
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

/// A layer's token mixer.
enum Mix<'a> {
    Delta {
        projection: Weights<'a>,
        gates: Weights<'a>,
        out: Weights<'a>,
        weights: DeltaWeights,
    },
    Attention {
        q: Weights<'a>,
        k: Weights<'a>,
        v: Weights<'a>,
        out: Weights<'a>,
        q_norm: Buffer<f32>,
        k_norm: Buffer<f32>,
    },
}

struct Layer<'a> {
    before_mix: Hyper<'a>,
    mix: Mix<'a>,
    before_moe: Hyper<'a>,
    moe: Moe<'a>,
}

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

/// The most tokens a pass through the layers takes; a longer input runs in passes of these.
pub const PASS: usize = 2048;

/// A Qwen4 model, its weights on one GPU.
pub struct Model<'a> {
    config: Config,
    /// The most tokens a sequence holds: as many as the GPU has room for the rows of.
    context: TokenCount,
    gpu: &'a Gpu,
    kernels: Kernels<'a>,
    delta: Delta<'a>,
    embedding: Matrix<'a>,
    table: Matrix<'a>,
    ngrams: NgramHash,
    ple: Ple<'a>,
    layers: Vec<Layer<'a>>,
    head: Hyper<'a>,
    output: Weights<'a>,
}

/// A layer's part of a sequence's state.
enum LayerState {
    Delta(DeltaState),
    /// The keys and values of every position so far, rows of the key heads.
    Attention {
        keys: Buffer<f16>,
        values: Buffer<f16>,
    },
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
}

/// How many marks a sequence keeps: its latest.
const MARKS: usize = 3;

/// What a sequence held between two passes, `at` the position of its next token. The attention
/// layers' rows up to there stay as they are, so a mark holds the rest of its state.
struct Mark {
    at: Position,
    deltas: Vec<DeltaState>,
    history: Buffer<f32>,
    lookback: Lookback,
}

/// Finds tensors in a model's files.
struct Tensors<'a>(&'a Gguf);

impl<'a> Tensors<'a> {
    fn get(&self, name: &str) -> Result<TensorRef<'a>, LoadError> {
        self.0
            .tensor(name)
            .ok_or_else(|| LoadError::Missing(name.to_owned()))
    }

    /// Tensor `name`, whose dimensions, innermost first, must be `expected`.
    fn shaped(&self, name: &str, expected: &[usize]) -> Result<TensorRef<'a>, LoadError> {
        let tensor = self.get(name)?;
        let expected: Vec<u64> = expected.iter().map(|&n| n as u64).collect();
        if tensor.shape.dims() != expected {
            return Err(LoadError::Shape {
                name: name.to_owned(),
                found: tensor.shape.dims().to_vec(),
                expected,
            });
        }
        Ok(tensor)
    }

    fn matrix(&self, name: &str, cols: usize, rows: usize) -> Result<Matrix<'a>, LoadError> {
        let tensor = self.shaped(name, &[cols, rows])?;
        Matrix::new(tensor.kind, tensor.shape.dims(), tensor.bytes).map_err(undecodable(name))
    }

    fn weights(&self, name: &str, cols: usize, rows: usize) -> Result<Weights<'a>, LoadError> {
        Ok(Weights::Mapped(self.matrix(name, cols, rows)?))
    }

    fn stack(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Vec<Matrix<'a>>, LoadError> {
        let tensor = self.shaped(name, &[cols, rows, count])?;
        Matrix::stack(tensor.kind, tensor.shape.dims(), tensor.bytes).map_err(undecodable(name))
    }

    /// Tensor `name`'s values decoded to f32, innermost dimension first.
    fn floats(&self, name: &str, expected: &[usize]) -> Result<Vec<f32>, LoadError> {
        let tensor = self.shaped(name, expected)?;
        let cols = expected[0];
        let rows: usize = expected[1..].iter().product();
        let matrix = Matrix::new(tensor.kind, &[cols as u64, rows as u64], tensor.bytes)
            .map_err(undecodable(name))?;
        let mut values = vec![0.0; cols * rows];
        for (row, out) in values.chunks_exact_mut(cols).enumerate() {
            matrix.row(row, out);
        }
        Ok(values)
    }
}

/// Names tensor `name` in the reason it cannot be decoded.
fn undecodable(name: &str) -> impl FnOnce(MatrixError) -> LoadError + '_ {
    move |source| LoadError::Matrix {
        name: name.to_owned(),
        source,
    }
}

impl<'a> Model<'a> {
    /// The model in `gguf`, its weights read onto `gpu`.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the model's settings or tensors are not what this engine runs, or the
    /// GPU cannot hold them.
    pub fn load(gguf: &'a Gguf, gpu: &'a Gpu) -> Result<Self, LoadError> {
        let config = Config::from_metadata(gguf.metadata())?;
        let tensors = Tensors(gguf);
        let mut layers = Vec::with_capacity(config.layers.len());
        let mut experts = Vec::with_capacity(config.layers.len());
        for l in 0..config.layers.len() {
            let (layer, its_experts) = Self::layer(&tensors, &config, l, gpu)?;
            layers.push(layer);
            experts.push(its_experts);
        }
        let embedding = tensors.get("token_embd.weight")?;
        let embedding = Matrix::new(embedding.kind, embedding.shape.dims(), embedding.bytes)
            .map_err(undecodable("token_embd.weight"))?;
        let table = tensors.get("per_layer_token_embd.weight")?;
        let table = Matrix::new(table.kind, table.shape.dims(), table.bytes)
            .map_err(undecodable("per_layer_token_embd.weight"))?;
        let vocab = embedding.rows();
        let mut model = Self {
            ngrams: Self::ngrams(&config),
            ple: Self::ple(&tensors, &config, gpu)?,
            head: Self::hyper(&tensors, &config, "output_hc", false, gpu)?,
            output: tensors.weights("output.weight", config.dim, vocab)?,
            kernels: Kernels::new(gpu)?,
            delta: Delta::new(gpu, delta_sizes(&config), config.norm_eps)?,
            embedding,
            table,
            layers,
            gpu,
            context: TokenCount(0),
            config,
        };
        model.place(gguf, &experts)?;
        let room = Bytes(gpu.free()?.0.saturating_sub(RESERVE.0));
        model.context = model.config.context_within(room);
        Ok(model)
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

    /// Layer `l`'s weights but its experts, and its experts' matrices, still in the files.
    fn layer(
        tensors: &Tensors<'a>,
        config: &Config,
        l: usize,
        gpu: &Gpu,
    ) -> Result<(Layer<'a>, Vec<[Matrix<'a>; 3]>), LoadError> {
        let name = |part: &str| format!("blk.{l}.{part}");
        let dim = config.dim;
        let up = |values: Vec<f32>| gpu.upload(&values);
        let mix = match config.layers[l] {
            Mixer::Delta => Self::delta_mix(tensors, config, l, gpu)?,
            Mixer::Attention => {
                let a = &config.attention;
                let (q, kv) = (a.heads * a.head_dim, a.kv_heads * a.head_dim);
                Mix::Attention {
                    q: tensors.weights(&name("attn_q.weight"), dim, 2 * q)?,
                    k: tensors.weights(&name("attn_k.weight"), dim, kv)?,
                    v: tensors.weights(&name("attn_v.weight"), dim, kv)?,
                    out: tensors.weights(&name("attn_output.weight"), q, dim)?,
                    q_norm: up(tensors.floats(&name("attn_q_norm.weight"), &[a.head_dim])?)?,
                    k_norm: up(tensors.floats(&name("attn_k_norm.weight"), &[a.head_dim])?)?,
                }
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
                router: tensors.weights(&name("ffn_gate_inp.weight"), dim, m.experts)?,
                experts: Vec::new(),
                shared: [gate?, up_shared?, down?],
                shared_gate: up(tensors.floats(&name("ffn_gate_inp_shexp.weight"), &[dim])?)?,
                used: m.used,
                bias: gpu.zeros(m.experts)?,
                picked: None,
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
        let sizes = delta_sizes(config);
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

    /// Reads every matrix onto the GPU in one pass over the files: the experts into one arena.
    fn place(&mut self, gguf: &'a Gguf, experts: &[Vec<[Matrix<'a>; 3]>]) -> Result<(), LoadError> {
        let gpu = self.gpu;
        let mut plan = Plan::new(gguf);
        let span = |e: &[Matrix; 3]| Arena::span(e.each_ref().map(|m| Bytes(m.bytes().len())));
        let total: usize = experts.iter().flatten().map(|e| span(e).0).sum();
        let mut arena = gpu.arena(Bytes(total))?;
        let mut expert_places: Vec<Vec<[Planned; 3]>> = Vec::new();
        for layer in experts {
            let mut places = Vec::with_capacity(layer.len());
            for expert in layer {
                let copies = arena
                    .place(gpu, expert)?
                    .expect("an arena that holds every expert");
                let [g, u, d] = copies;
                let [mg, mu, md] = *expert;
                places.push([
                    plan.gpu_in(gpu, mg, g),
                    plan.gpu_in(gpu, mu, u),
                    plan.gpu_in(gpu, md, d),
                ]);
            }
            expert_places.push(places);
        }
        let mut others = Vec::new();
        for weights in self.weights_mut() {
            let matrix = weights.mapped().expect("weights still in the files");
            others.push(plan.gpu(gpu, matrix)?);
        }
        let mut placed = plan.read(Readers::default())?;
        for (layer, places) in self.layers.iter_mut().zip(expert_places) {
            layer.moe.experts = places
                .into_iter()
                .map(|p| p.map(|p| placed.take(p)))
                .collect();
            layer.moe.picked = Picked::of(&layer.moe, gpu)?;
        }
        for (weights, planned) in self.weights_mut().zip(others) {
            *weights = placed.take(planned);
            if let Weights::Gpu(_, matrix) = weights {
                matrix.split_columns();
            }
        }
        Ok(())
    }

    /// Every matrix but the experts'.
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        fn hyper<'h, 'a>(h: &'h mut Hyper<'a>) -> [&'h mut Weights<'a>; 2] {
            [&mut h.down, &mut h.up]
        }
        let mut all: Vec<&mut Weights<'a>> = Vec::new();
        for layer in &mut self.layers {
            all.extend(hyper(&mut layer.before_mix));
            match &mut layer.mix {
                Mix::Delta {
                    projection,
                    gates,
                    out,
                    ..
                } => all.extend([projection, gates, out]),
                Mix::Attention { q, k, v, out, .. } => all.extend([q, k, v, out]),
            }
            all.extend(hyper(&mut layer.before_moe));
            all.push(&mut layer.moe.router);
            all.extend(layer.moe.shared.iter_mut());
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
        }
    }

    /// Gives a sequence the GPU state of its first pass.
    fn ready(&self, sequence: &mut Sequence) -> Result<(), GpuError> {
        if sequence.history.is_some() {
            return Ok(());
        }
        let layers = (self.config.layers.iter())
            .map(|mixer| match mixer {
                Mixer::Delta => Ok(LayerState::Delta(self.delta.state()?)),
                Mixer::Attention => Ok(LayerState::Attention {
                    keys: self.gpu.lasting_zeros(0)?,
                    values: self.gpu.lasting_zeros(0)?,
                }),
            })
            .collect::<Result<_, GpuError>>()?;
        sequence.layers = layers;
        sequence.history = Some(self.gpu.lasting_zeros(self.history_len())?);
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
            LayerState::Attention { .. } => None,
        })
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
        let mark = &sequence.marks[last];
        self.gpu
            .copy_into(&mark.history.slice(..), &mut history.slice_mut(..))?;
        for (from, to) in mark.deltas.iter().zip(Self::deltas(&mut sequence.layers)) {
            self.delta.copy_state(from, to)?;
        }
        sequence.lookback.clone_from(&mark.lookback);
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
        let mut passes = tokens.chunks(PASS);
        let Some(last) = passes.next_back() else {
            return Ok(Vec::new());
        };
        for pass in passes {
            self.pass(pass, sequence)?;
        }
        let last = self.pass(last, sequence)?;
        let (mixed, _) = self.read(&last, &self.head)?;
        let logits = self.output.apply_on_gpu(self.gpu, &*mixed)?;
        self.gpu.download(&logits)
    }

    /// Runs one pass of `tokens`, at least one; the streams of the last of them.
    fn pass(&self, tokens: &[TokenId], sequence: &mut Sequence) -> Result<Buffer<f32>, GpuError> {
        let gpu = self.gpu;
        let config = &self.config;
        let (dim, copies) = (config.dim, config.hyper.copies);
        let count = tokens.len();
        self.ready(sequence)?;
        self.make_room(sequence, sequence.position + count)?;
        let mut row = vec![0.0; dim];
        let mut streams = Vec::with_capacity(count * copies * dim);
        for token in tokens {
            self.embedding.row(token.0 as usize, &mut row);
            for _ in 0..copies {
                streams.extend_from_slice(&row);
            }
        }
        let mut streams = gpu.upload(&streams)?;
        for (l, layer) in self.layers.iter().enumerate() {
            if l == config.ple.layer {
                self.add_ple(tokens, &mut streams, sequence)?;
            }
            let (x, projected) = self.read(&streams, &layer.before_mix)?;
            let out = self.mix(&layer.mix, &x, &mut sequence.layers[l], sequence.position)?;
            self.kernels
                .hyper_write(&mut streams, &out, &projected, config.hyper.rank, copies)?;
            let (x, projected) = self.read(&streams, &layer.before_moe)?;
            let out = layer.moe.apply(&self.kernels, &x)?;
            self.kernels
                .hyper_write(&mut streams, &out, &projected, config.hyper.rank, copies)?;
        }
        sequence.position += count;
        gpu.suffix(&streams, (count - 1) * copies * dim)
    }

    /// A hyper-connection's read of the streams: the mixed row each token gives its block, and its
    /// projection, whose values past the bottleneck are the streams' injections.
    fn read(
        &self,
        streams: &CudaSlice<f32>,
        hyper: &Hyper,
    ) -> Result<(Buffer<f32>, Buffer<f32>), GpuError> {
        let config = &self.config;
        let (dim, copies, rank) = (config.dim, config.hyper.copies, config.hyper.rank);
        let normed = self
            .kernels
            .group_norm(streams, &hyper.norm, dim, config.norm_eps)?;
        let projected = hyper.down.apply_on_gpu(self.gpu, &*normed)?;
        let low = self
            .kernels
            .hyper_low(&projected, hyper.down.rows(), rank, copies)?;
        let gates = hyper.up.apply_on_gpu(self.gpu, &*low)?;
        let mixed = self.kernels.hyper_mix(&normed, &gates, dim, copies)?;
        Ok((mixed, projected))
    }

    fn mix(
        &self,
        mix: &Mix,
        x: &CudaSlice<f32>,
        state: &mut LayerState,
        start: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = self.gpu;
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
                let projected = projection.apply_on_gpu(gpu, x)?;
                let gates = gates.apply_on_gpu(gpu, x)?;
                let y = self
                    .delta
                    .forward(weights, &projected, &gates, tokens, state)?;
                out.apply_on_gpu(gpu, &*y)
            }
            (
                Mix::Attention {
                    q,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                },
                LayerState::Attention { keys, values },
            ) => {
                let a = &self.config.attention;
                let hd = a.head_dim;
                let full = q.apply_on_gpu(gpu, x)?;
                let new_keys = k.apply_on_gpu(gpu, x)?;
                let new_values = v.apply_on_gpu(gpu, x)?;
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
                let gate_layout = HeadsIn {
                    offset: hd,
                    ..paired
                };
                let attended = k.attend(
                    &queries,
                    keys,
                    values,
                    &full,
                    gate_layout,
                    a.kv_heads,
                    hd,
                    start,
                )?;
                out.apply_on_gpu(gpu, &*attended)
            }
            _ => unreachable!("a layer's state is of its mixer"),
        }
    }

    /// Adds the per-layer embedding of the tokens' n-grams to their streams.
    fn add_ple(
        &self,
        tokens: &[TokenId],
        streams: &mut Buffer<f32>,
        sequence: &mut Sequence,
    ) -> Result<(), GpuError> {
        let gpu = self.gpu;
        let p = &self.config.ple;
        let hashes = self.ngrams.hash(tokens, &mut sequence.lookback);
        let rows = hashes.layer(0);
        let mut looked_up = vec![0.0; rows.len() * p.head_dim];
        for (row, out) in rows.iter().zip(looked_up.chunks_exact_mut(p.head_dim)) {
            self.table.row(*row, out);
        }
        let looked_up = gpu.upload(&looked_up)?;
        let keys = self.ple.key.apply_on_gpu(gpu, &*looked_up)?;
        let values = self.ple.value.apply_on_gpu(gpu, &*looked_up)?;
        let norms = self.ple.norms.each_ref().map(|n| &**n);
        let copies = self.config.hyper.copies;
        let history = sequence
            .history
            .as_mut()
            .expect("a sequence readied by its pass");
        let [gated, normed] =
            self.kernels
                .ple_gate(&keys, streams, &values, norms, copies, self.config.norm_eps)?;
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
            .ple_history(history, &normed, copies * self.config.dim)
    }

    /// Grows the attention layers' keys and values to hold `rows` positions.
    fn make_room(&self, sequence: &mut Sequence, rows: usize) -> Result<(), GpuError> {
        if rows <= sequence.room {
            return Ok(());
        }
        let most = self.context.0 as usize;
        let room = rows.next_power_of_two().max(1024).min(most).max(rows);
        let a = &self.config.attention;
        let width = a.kv_heads * a.head_dim;
        let held = sequence.position * width;
        for state in &mut sequence.layers {
            if let LayerState::Attention { keys, values } = state {
                for buffer in [keys, values] {
                    let mut grown = self.gpu.lasting_zeros(room * width)?;
                    if held > 0 {
                        let from: CudaView<f16> = buffer.slice(..held);
                        self.gpu.copy_into(&from, &mut grown.slice_mut(..held))?;
                    }
                    *buffer = grown;
                }
            }
        }
        sequence.room = room;
        Ok(())
    }
}

/// The position of the token after `tokens` tokens.
fn position(tokens: usize) -> Position {
    Position(u32::try_from(tokens).expect("positions fit in u32"))
}

/// The delta net's sizes in a model of `config`.
fn delta_sizes(config: &Config) -> delta::DeltaSizes {
    let d = &config.delta;
    delta::DeltaSizes {
        head_dim: d.head_dim,
        key_heads: d.key_heads,
        value_heads: d.value_heads,
        taps: d.taps,
    }
}
