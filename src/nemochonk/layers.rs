//! The layers of a Mistral 5 model: their weights, as its files name them, and how the tokens of a
//! pass run through what of them waits for no experts.

use super::attention::{Attention, Indexer, Kernels, Rows, Shift};
use super::config::{Config, Feed, Layer, Mixer};
use super::moe::Moe;
use super::streams::{Read, TokenStreams, Write};
use crate::delta::{Delta, DeltaState, DeltaSteps, DeltaWeights, Projected};
use crate::experts::activation::Activation;
use crate::experts::matrices::Matrices;
use crate::experts::{self, Expert, Picking, Router};
use crate::gpu::{Buffer, DeviceRepr, Formed, Forms, Gpu, GpuError};
use crate::probes;
use crate::products::{self, Written};
use crate::rows::Score;
use crate::sequence::Walk;
use crate::tensors::{TensorError, Tensors};
use crate::weights::Weights;

/// What a shared, routed or dense network makes of its activations, which the architecture fixes.
const ACTIVATION: Activation = Activation::SquaredRelu { limit: 16.0 };

/// Why a layer's weights cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum LayerError {
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// A layer's mixer between its read of the streams and its write.
pub(super) struct Mixed<'a> {
    /// Where the layer stands among the model's.
    pub number: usize,
    pub read: Read,
    mix: Mix<'a>,
    write: Write,
}

/// How a layer mixes tokens.
enum Mix<'a> {
    Delta(Box<Net<'a>>),
    Attention(Box<Attention<'a>>),
}

/// The weights of a layer's delta net.
struct Net<'a> {
    /// To the query, key and value channels and the output's gate.
    projections: [Weights<'a>; 4],
    /// Whether the rows of the key channels, and those of the value channels, go head by head.
    by_head: [bool; 2],
    /// To each head's betas, an update's after another's, and then its decay.
    gates: Weights<'a>,
    out: Weights<'a>,
    weights: DeltaWeights,
}

/// A layer's part of a sequence's state.
pub(super) enum LayerState {
    Delta(DeltaState),
    Attention(Rows),
}

/// A layer without experts.
pub(super) struct Plain<'a> {
    pub mixed: Mixed<'a>,
    dense: Option<Dense<'a>>,
}

/// A dense network between its read of the streams and its write.
struct Dense<'a> {
    read: Read,
    network: Expert<'a>,
    write: Write,
}

/// A layer with experts, after those before it that have none.
pub(super) struct Block<'a> {
    pub before: Vec<Plain<'a>>,
    pub mixed: Mixed<'a>,
    pub moe: Moe<'a>,
    pub write: Write,
}

/// The next-token layer: the norms of a token's embedding and of the trunk's row before it, the
/// projection of the pair to a row, its block, which runs that row alone, and its read of the block's
/// rows for the head.
pub(super) struct Next<'a> {
    pub enorm: Buffer<f32>,
    pub hnorm: Buffer<f32>,
    pub pair: Weights<'a>,
    pub layer: Block<'a>,
    pub head: Read,
}

/// The layers of a model in order: blocks, and the layers without experts after the last of them.
pub(super) struct Trunk<'a> {
    pub blocks: Vec<Block<'a>>,
    pub last: Vec<Plain<'a>>,
    /// Whether a delta net's keys or values go head by head.
    pub by_head: bool,
}

impl LayerState {
    /// The state of a layer of `mixer` in a model of `config`, before the first token.
    pub fn new(config: &Config, delta: &Delta, mixer: Mixer) -> Self {
        match mixer {
            Mixer::Delta => Self::Delta(delta.state()),
            Mixer::Attention => Self::Attention(Rows::new(config)),
        }
    }

    /// Shows its parts to `walk`, after the layer read `at` tokens.
    ///
    /// # Errors
    ///
    /// Those of [`Walk::part`].
    pub fn walk(&mut self, at: usize, walk: &mut Walk) -> Result<(), GpuError> {
        match self {
            Self::Delta(state) => state.walk(at, walk),
            Self::Attention(rows) => rows.walk(at, walk),
        }
    }
}

impl<'a> Mixed<'a> {
    /// Whether it is a delta net whose keys or values go head by head.
    fn is_by_head(&self) -> bool {
        matches!(&self.mix, Mix::Delta(net) if net.by_head.contains(&true))
    }

    /// Its matrices.
    fn weights_mut(&mut self) -> Vec<&mut Weights<'a>> {
        match &mut self.mix {
            Mix::Delta(net) => (net.projections.iter_mut())
                .chain([&mut net.gates, &mut net.out])
                .collect(),
            Mix::Attention(attention) => attention.weights_mut().collect(),
        }
    }

    /// The forms in which it reads the `tokens` tokens from position `start` on, on `gpu`.
    pub fn reads(&self, gpu: &Gpu, config: &Config, start: usize, tokens: usize) -> Forms {
        match &self.mix {
            Mix::Delta(net) => net.reads(gpu, tokens),
            Mix::Attention(attention) => attention.reads(gpu, config, start, tokens),
        }
    }

    /// Runs it with its `state` on the streams of tokens from position `start` on, or on `x` where they
    /// are read already, a delta net's steps kept where it is given room for them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn run<'w>(
        &'w self,
        kernels: &Kernels,
        delta: &Delta,
        config: &Config,
        (state, steps): (&mut LayerState, Option<&mut DeltaSteps>),
        (streams, x): (&mut TokenStreams<'w>, Option<Formed>),
        start: usize,
    ) -> Result<(), GpuError> {
        let (rows, gpu) = (&kernels.rows, kernels.rows.gpu);
        let tokens = streams.tokens();
        let read = || match x {
            Some(x) => Ok(x),
            None => streams.read(rows, &self.read, self.reads(gpu, config, start, tokens)),
        };
        let (y, out) = match (&self.mix, state) {
            (Mix::Delta(net), LayerState::Delta(state)) => {
                probes::mixer_start(c"delta net", self.number, tokens);
                let x = read()?;
                (net.forward(kernels, delta, &x, (state, steps))?, &net.out)
            }
            (Mix::Attention(attention), LayerState::Attention(held)) => {
                probes::mixer_start(c"attention", self.number, tokens);
                let x = read()?;
                let y = attention.forward(kernels, config, held, x.tokens(), start)?;
                (y, &attention.out)
            }
            _ => unreachable!("a layer's state is of its mixer"),
        };
        let update = out.apply_on_gpu(gpu, y.tokens())?;
        streams.write(rows, update, None, &self.write)?;
        probes::mixer_done(self.number);
        Ok(())
    }

    /// [`Mixed::run`] as far as later tokens read it, where nothing reads what it writes to the streams.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn keep<'w>(
        &'w self,
        kernels: &Kernels,
        delta: &Delta,
        config: &Config,
        (state, steps): (&mut LayerState, Option<&mut DeltaSteps>),
        streams: &mut TokenStreams<'w>,
        start: usize,
    ) -> Result<(), GpuError> {
        let (rows, gpu, tokens) = (&kernels.rows, kernels.rows.gpu, streams.tokens());
        match (&self.mix, state) {
            (Mix::Delta(net), LayerState::Delta(state)) => {
                probes::mixer_start(c"delta net", self.number, tokens);
                let x = streams.read(rows, &self.read, net.reads(gpu, tokens))?;
                // TODO: a scan without the outputs, which nothing reads here.
                net.forward(kernels, delta, &x, (state, steps))?;
            }
            (Mix::Attention(attention), LayerState::Attention(held)) => {
                probes::mixer_start(c"attention", self.number, tokens);
                let x = streams.read(rows, &self.read, attention.keep_reads(gpu, tokens))?;
                attention.keep(kernels, config, held, x.tokens(), start)?;
            }
            _ => unreachable!("a layer's state is of its mixer"),
        }
        probes::mixer_done(self.number);
        Ok(())
    }
}

impl<'a> Net<'a> {
    /// The matrices that read its input.
    fn reading(&self) -> [&Weights<'a>; 5] {
        let [q, k, v, gate] = &self.projections;
        [q, k, v, gate, &self.gates]
    }

    /// The forms in which it reads `tokens` tokens on `gpu`.
    fn reads(&self, gpu: &Gpu, tokens: usize) -> Forms {
        products::forms(gpu, &self.reading(), tokens)
    }

    /// Its outputs for the tokens of `x`, whose `state` it carries on.
    fn forward(
        &self,
        kernels: &Kernels,
        delta: &Delta,
        x: &Formed,
        held: (&mut DeltaState, Option<&mut DeltaSteps>),
    ) -> Result<Written, GpuError> {
        let (rows, gpu) = (&kernels.rows, kernels.rows.gpu);
        let tokens = x.tokens().len() / self.gates.cols();
        let [q, mut k, mut v, gate, gates] = products::of_each(gpu, self.reading(), x.tokens())?;
        let [_, keys, values, _] = &self.projections;
        for (by_head, products, of) in [
            (self.by_head[0], &mut k, keys),
            (self.by_head[1], &mut v, values),
        ] {
            if by_head {
                *products = kernels.by_head.by_update(rows, products, of.rows())?;
            }
        }
        let each = Projected::Each([&q, &k, &v, &gate]);
        let reads = self.out.reads(gpu, tokens);
        delta.forward(&self.weights, each, &gates, tokens, held, reads)
    }
}

impl<'a> Plain<'a> {
    fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let dense = self.dense.iter_mut();
        let dense = dense.flat_map(|dense| dense.network.weights_mut());
        self.mixed.weights_mut().into_iter().chain(dense)
    }

    /// Runs its dense network, if it has one, on the tokens of `streams`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn run_dense<'w>(
        &'w self,
        kernels: &Kernels,
        streams: &mut TokenStreams<'w>,
    ) -> Result<(), GpuError> {
        let Some(Dense {
            read,
            network,
            write,
        }) = &self.dense
        else {
            return Ok(());
        };
        let rows = &kernels.rows;
        let forms = network.reads(rows.gpu, streams.tokens());
        let x = streams.read(rows, read, forms)?;
        let update = network.alone_on_gpu(rows, x.tokens())?;
        streams.write(rows, update, None, write)
    }
}

impl<'a> Block<'a> {
    /// Every matrix but the routed experts'.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let before = self.before.iter_mut().flat_map(Plain::weights_mut);
        before
            .chain(self.mixed.weights_mut())
            .chain(self.moe.weights_mut())
    }
}

impl<'a> Trunk<'a> {
    /// Every matrix but the routed experts'.
    pub fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let blocks = self.blocks.iter_mut().flat_map(Block::weights_mut);
        blocks.chain(self.last.iter_mut().flat_map(Plain::weights_mut))
    }
}

/// Reads a model's layers out of its files.
pub(super) struct Reader<'t, 'a> {
    pub tensors: &'t Tensors<'a>,
    pub config: &'t Config,
    pub gpu: &'a Gpu,
    pub streams: Streams,
}

/// What the layers read and write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Streams {
    /// The trunk's residual streams, by the weights in the files.
    Residual,
    /// A single row, which each part adds to.
    Single,
}

impl<'a> Reader<'_, 'a> {
    /// The values of tensor `name` on the GPU.
    fn floats(&self, name: &str, shape: &[usize]) -> Result<Buffer<f32>, LayerError> {
        Ok(self.up(&self.tensors.floats(name, shape)?)?)
    }

    fn up<T: DeviceRepr>(&self, values: &[T]) -> Result<Buffer<T>, GpuError> {
        self.gpu.upload(values)
    }

    /// A read of the streams by the weights `by`, normed by `norm`.
    pub fn read(&self, by: &str, norm: &str) -> Result<Read, LayerError> {
        Ok(Read {
            weights: match self.streams {
                Streams::Residual => self.floats(by, &[self.config.streams])?,
                Streams::Single => self.up(&[1.0])?,
            },
            norm: self.floats(norm, &[self.config.dim])?,
            eps: self.config.norm_eps,
        })
    }

    /// The write of layer `l` after its part `part`.
    fn write(&self, l: usize, part: &str) -> Result<Write, LayerError> {
        if self.streams == Streams::Single {
            return Ok(Write(self.up(&[1.0, 1.0])?));
        }
        let count = self.config.streams;
        let name = |what: &str| format!("blk.{l}.hc_{part}_{what}.weight");
        let mix = self.tensors.floats(&name("mix"), &[count, count])?;
        let update = self.tensors.floats(&name("write"), &[count])?;
        let rows = mix.chunks_exact(count).zip(update);
        let rows: Vec<f32> = rows
            .flat_map(|(streams, update)| streams.iter().copied().chain([update]))
            .collect();
        Ok(Write(self.up(&rows)?))
    }

    /// The network of two matrices `names`, from `dim` floats to `hidden` activations and back.
    fn network(&self, names: [&str; 2], hidden: usize) -> Result<Expert<'a>, LayerError> {
        let (dim, [up, down]) = (self.config.dim, names);
        let up = self.tensors.weights(up, dim, hidden)?;
        let down = self.tensors.weights(down, hidden, dim)?;
        Ok(Expert::new(Matrices::plain(up, down), ACTIVATION))
    }

    /// Every layer of the trunk, the matrices still in the files.
    ///
    /// # Errors
    ///
    /// [`LayerError`] when a tensor is missing or not of the shape the settings give it, or the GPU
    /// cannot hold the weights that go there at once.
    pub fn trunk(&self) -> Result<Trunk<'a>, LayerError> {
        let mut trunk = Trunk {
            blocks: Vec::new(),
            last: Vec::new(),
            by_head: false,
        };
        for (l, &Layer { mixer, feed }) in self.config.layers.iter().enumerate() {
            let dense = match feed {
                Some(Feed::Experts) => {
                    let before = std::mem::take(&mut trunk.last);
                    trunk.blocks.push(self.block(l, mixer, before)?);
                    continue;
                }
                Some(Feed::Dense { hidden }) => Some(self.dense(l, hidden)?),
                None => None,
            };
            let mixed = self.mixed(l, mixer)?;
            trunk.last.push(Plain { mixed, dense });
        }
        let before = trunk.blocks.iter().flat_map(|block| &block.before);
        let plain = before.chain(&trunk.last).map(|layer| &layer.mixed);
        let mut mixed = plain.chain(trunk.blocks.iter().map(|block| &block.mixed));
        trunk.by_head = mixed.any(Mixed::is_by_head);
        Ok(trunk)
    }

    /// The next-token layer, its matrices still in the files.
    ///
    /// # Errors
    ///
    /// As [`Reader::trunk`].
    pub fn next(&self) -> Result<Next<'a>, LayerError> {
        let (l, dim) = (self.config.layers.len(), self.config.dim);
        let name = |part: &str| format!("blk.{l}.nextn.{part}.weight");
        Ok(Next {
            enorm: self.floats(&name("enorm"), &[dim])?,
            hnorm: self.floats(&name("hnorm"), &[dim])?,
            pair: self.tensors.weights(&name("eh_proj"), 2 * dim, dim)?,
            layer: self.block(l, Mixer::Attention, Vec::new())?,
            head: self.read("", &name("shared_head_norm"))?,
        })
    }

    /// Layer `l` with its experts, after the layers `before` it that have none.
    fn block(
        &self,
        l: usize,
        mixer: Mixer,
        before: Vec<Plain<'a>>,
    ) -> Result<Block<'a>, LayerError> {
        Ok(Block {
            before,
            mixed: self.mixed(l, mixer)?,
            moe: self.moe(l)?,
            write: self.write(l, "ffn")?,
        })
    }

    fn dense(&self, l: usize, hidden: usize) -> Result<Dense<'a>, LayerError> {
        let name = |part: &str| format!("blk.{l}.{part}.weight");
        Ok(Dense {
            read: self.read(&name("hc_ffn_read"), &name("ffn_norm"))?,
            network: self.network([&name("ffn_up"), &name("ffn_down")], hidden)?,
            write: self.write(l, "ffn")?,
        })
    }

    /// The mixer of layer `l`.
    fn mixed(&self, l: usize, mixer: Mixer) -> Result<Mixed<'a>, LayerError> {
        let name = |part: &str| format!("blk.{l}.{part}.weight");
        Ok(Mixed {
            number: l,
            read: self.read(&name("hc_attn_read"), &name("attn_norm"))?,
            mix: match mixer {
                Mixer::Delta => Mix::Delta(Box::new(self.net(l)?)),
                Mixer::Attention => Mix::Attention(Box::new(self.attention(l)?)),
            },
            write: self.write(l, "attn")?,
        })
    }

    fn net(&self, l: usize) -> Result<Net<'a>, LayerError> {
        let name = |part: &str| format!("blk.{l}.{part}");
        let (dim, sizes) = (self.config.dim, self.config.delta);
        let (heads, [q, k, v]) = (sizes.value_heads, sizes.kinds());
        let matrix = |part: &str, rows| self.tensors.weights(&name(part), dim, rows);
        // TODO: take the change of a LoRA for such keys and values, its rows put head by head; it is refused now.
        let by_head = |part: &str, rows| {
            let ordered = format!("{part}_by_head.weight");
            let by_head = self.tensors.has(&name(&ordered));
            let own = if by_head {
                ordered
            } else {
                format!("{part}.weight")
            };
            Ok::<_, TensorError>((matrix(&own, rows)?, by_head))
        };
        let [(k, keys), (v, values)] = [by_head("attn_k", k)?, by_head("attn_v", v)?];
        let betas = sizes.updates * heads;
        let parts = [
            (name("ssm_beta.weight"), betas),
            (name("ssm_alpha.weight"), heads),
        ];
        let mut gates = (self.tensors).joined(dim, &parts, |matrix| self.gpu.matrix(matrix))??;
        gates.split_columns(self.gpu);
        let [(beta, _), (alpha, _)] = &parts;
        let held = [(&**beta, 0..betas), (&**alpha, betas..betas + heads)];
        let gates = (self.tensors).changed(Weights::Gpu(self.gpu, gates), &held)?;
        Ok(Net {
            projections: [
                matrix("attn_q.weight", q)?,
                k,
                v,
                matrix("attn_gate.weight", sizes.output())?,
            ],
            by_head: [keys, values],
            gates,
            out: (self.tensors).weights(&name("attn_output.weight"), sizes.output(), dim)?,
            weights: DeltaWeights {
                conv: self.floats(&name("ssm_conv1d.weight"), &[sizes.taps, sizes.channels()])?,
                dt: self.floats(&name("ssm_dt.bias"), &[heads])?,
                a: self.floats(&name("ssm_a.weight"), &[heads])?,
                norm: self.floats(&name("ssm_norm.weight"), &[sizes.output()])?,
            },
        })
    }

    fn attention(&self, l: usize) -> Result<Attention<'a>, LayerError> {
        let name = |part: &str| format!("blk.{l}.{part}");
        let (dim, a, i) = (self.config.dim, self.config.attention, &self.config.indexer);
        let matrix = |part: &str, cols, rows| {
            let name = name(&format!("{part}.weight"));
            self.tensors.weights(&name, cols, rows)
        };
        let shift = |part: &str, width: usize| -> Result<Shift, LayerError> {
            Ok(Shift {
                weight: self.floats(&name(&format!("{part}.weight")), &[width])?,
                bias: self.floats(&name(&format!("{part}.bias")), &[width])?,
                eps: i.eps,
            })
        };
        let (queries, own) = (a.queries * a.dim, a.keys * a.dim);
        Ok(Attention {
            q: matrix("attn_q", dim, queries)?,
            k: matrix("attn_k", dim, own)?,
            v: matrix("attn_v", dim, own)?,
            out: matrix("attn_output", queries, dim)?,
            indexer: Indexer {
                q_norm: shift("indexer.q_norm", dim)?,
                q: matrix("indexer.attn_q_b", dim, i.heads * i.head_dim)?,
                k: matrix("indexer.attn_k", dim, i.head_dim)?,
                k_norm: shift("indexer.k_norm", i.head_dim)?,
                weigh: matrix("indexer.proj", dim, i.heads)?,
            },
        })
    }

    fn moe(&self, l: usize) -> Result<Moe<'a>, LayerError> {
        let name = |part: &str| format!("blk.{l}.{part}.weight");
        let (dim, m) = (self.config.dim, &self.config.moe);
        let (experts, latent) = (m.experts, m.latent);
        let stack = |part: &str, cols, rows| self.tensors.stack(&name(part), cols, rows, experts);
        let ups = stack("ffn_up_exps", latent, m.hidden)?;
        let downs = stack("ffn_down_exps", m.hidden, latent)?;
        let each: Vec<Expert> = (ups.into_iter().zip(downs))
            .map(|(up, down)| {
                let matrices = Matrices::plain(up, down).map(Weights::Mapped);
                Expert::new(matrices, ACTIVATION)
            })
            .collect();
        let picking = Picking {
            score: Score::Sigmoid(m.biased),
            used: m.used,
            scale: m.scale,
            normalize: true,
        };
        let project = self.tensors.weights(&name("ffn_gate_inp"), dim, experts)?;
        let bias = format!("blk.{l}.exp_probs_b.bias");
        let router = Router::new(project, self.tensors.floats(&bias, &[experts])?, picking);
        let shared = [&*name("ffn_up_shexp"), &name("ffn_down_shexp")];
        let own = name("ffn_pre_exp_norm");
        let reads_own = self.streams == Streams::Residual || self.tensors.has(&own);
        let read = reads_own.then(|| self.read(&name("hc_moe_read"), &own));
        Ok(Moe {
            read: read.transpose()?,
            down: (self.tensors).weights(&name("ffn_latent_down"), dim, latent)?,
            routed: experts::Moe::new(router, &each, None),
            norm: self.floats(&name("ffn_routed_norm"), &[latent])?,
            up: (self.tensors).weights(&name("ffn_latent_up"), latent, dim)?,
            read_shared: self.read(&name("hc_ffn_read"), &name("ffn_norm"))?,
            shared: self.network(shared, m.hidden)?,
        })
    }
}
