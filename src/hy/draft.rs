//! Hy4.1 Flash's draft stages (`DFly2.1`), which come in a file of their own: from the token that the model picked and the
//! row that its head read before it, they guess the tokens after it in one block. Each stage attends over the keys that a
//! layer of the model keeps, those that the layer read for its last token, and over the block's own.
//!
//! How the parts join follows `SGLang`'s `hunyuan_v4_dfly.py`, Apache-2.0.

mod gpu;
#[cfg(test)]
mod tests;

use self::gpu::OnGpu;
use super::attention::{Attention, AttentionWeights, Picked};
use super::config::{AttentionSizes, Config, Feed, Layer, Over};
use super::memory::{Remembered, Sequence};
use super::model::{Handed, Handout, Model, norm};
use crate::attention::at::Stands;
use crate::drafting::{Drafts, Made};
use crate::experts::Expert;
use crate::experts::activation::Activation;
use crate::experts::matrices::Matrices;
use crate::experts::placement::{Cut, plan_weights};
use crate::gpu::{Gpu, GpuError};
use crate::logits::{Logits, Needs};
use crate::model_files::{Metadata, ModelFiles};
use crate::ops::{dot, sigmoid};
use crate::pass::reach::Rows;
use crate::payoff::Plan as Payoff;
use crate::sampler::greedy;
use crate::sequence::{self, Parts, Walk};
use crate::settings::{ConfigError, Settings};
use crate::tensors::{TensorError, Tensors};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};
use yas_plan::drafting::StepCosts;

/// The `general.architecture` of a drafter's GGUFs, which prefixes its settings.
pub(crate) const ARCHITECTURE: &str = "hy_v4_next_dfly";

/// The first tokens of a block, whose rows take in what the model's last row tells.
const FUSED: usize = 3;

/// Why a drafter cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum DraftError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// A drafter's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftSettings {
    /// The drafts of a block, each made of the row of the token before it.
    pub drafts: usize,
    /// By stage, the layer of the model whose keys and picks it attends over.
    pub targets: Vec<usize>,
    /// The token that holds each place of a block after the first.
    pub noise: TokenId,
    /// The drafts that a correction of the logits has a scale for, at least those of a block.
    pub slots: usize,
    /// Width of what a correction is made of, and of its activations.
    pub rank: usize,
    pub hidden: usize,
    /// Whether a head tells how likely each draft hits.
    pub confidence: bool,
    /// The stages as layers of a model.
    pub stages: Config,
}

impl DraftSettings {
    /// Reads the settings of a drafter for `model`.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata, model: &Config) -> Result<Self, ConfigError> {
        let general = Settings::new(metadata, "general", &[]);
        general.check(
            "architecture",
            general.string("architecture")? == ARCHITECTURE,
            "must be hy_v4_next_dfly",
        )?;
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        read.check(
            "embedding_length",
            read.size("embedding_length")? == model.dim,
            "must be the model's width",
        )?;
        read.check(
            "mtp_fusion",
            read.string("mtp_fusion")? == "fuse012",
            "must be fuse012",
        )?;
        for (flag, wanted, reason) in [
            ("attention.causal", true, "must be set"),
            ("sample_from_anchor", true, "must be set"),
            ("has_logit_correction", true, "must be set"),
            ("has_hidden_correction", false, "must be unset"),
        ] {
            read.check(flag, read.bool(flag)? == wanted, reason)?;
        }
        let (stages, targets) = (read.size("block_count")?, read.sizes("target_kv_layers")?);
        let picks =
            |layer: &usize| (model.layers.get(*layer)).is_some_and(|l| l.over == Over::Picks);
        read.check(
            "target_kv_layers",
            targets.len() == stages
                && targets.iter().all(picks)
                && targets.is_sorted_by(|a, b| a < b),
            "must name a layer of the model that picks its rows for each stage, in order",
        )?;
        read.check(
            "target_index_layers",
            read.sizes("target_index_layers")? == targets,
            "must be the layers whose keys the stages read",
        )?;
        read.check(
            "target_index_top_k",
            read.size("target_index_top_k")? == model.indexer.top_k,
            "must be the model's",
        )?;
        let attention = super::config::attention(read)?;
        read.check(
            "attention.key_length",
            (attention.latent, attention.turned)
                == (model.attention.latent, model.attention.turned),
            "must be the model's, whose keys the stages read",
        )?;
        let drafts = read.size("max_draft_tokens")?;
        read.check("max_draft_tokens", drafts > 0, "must be positive")?;
        let slots = read.size("logit_correction_num_slots")?;
        read.check(
            "logit_correction_num_slots",
            slots >= drafts,
            "must cover every draft",
        )?;
        let confidence = read
            .optional("has_confidence_head", Settings::bool)?
            .unwrap_or(false);
        if confidence {
            let flag = "confidence_head_with_lc";
            read.check(flag, read.bool(flag)?, "must be set")?;
        }
        // A stage turns its queries as the layer whose keys it reads.
        let turning = model.layers[targets[0]].rope_base;
        let layer = Layer {
            heads: read.size("attention.head_count")?,
            rope_base: read
                .optional("rope.freq_base", Settings::float)?
                .unwrap_or(turning),
            over: Over::Picks,
            feed: Feed::Dense {
                hidden: read.size("feed_forward_length")?,
            },
            engram: false,
        };
        let tokenizer = Settings::new(metadata, "tokenizer.ggml", &[]);
        Ok(Self {
            drafts,
            targets,
            noise: TokenId(tokenizer.integer("mask_token_id")?),
            slots,
            rank: read.size("logit_correction_rank")?,
            hidden: read.size("logit_correction_length")?,
            confidence,
            stages: Config {
                norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
                attention: AttentionSizes {
                    in_turn: model.attention.in_turn,
                    ..attention
                },
                layers: vec![layer; stages],
                next: false,
                ..model.clone()
            },
        })
    }
}

/// A stage: attention and a network, each around the token's row.
#[derive(Debug)]
struct Stage<'a> {
    /// The norms of what the attention reads and gives, and of what the network reads.
    before: Vec<f32>,
    attention: Attention<'a>,
    after: Vec<f32>,
    feed_norm: Vec<f32>,
    feed: Expert<'a>,
}

/// Fuses the embedding of a block's first token with the model's last row into the rows of its first tokens.
#[derive(Debug)]
struct Fusion<'a> {
    embed_norm: Vec<f32>,
    hidden_norm: Vec<f32>,
    /// From the normed embedding and the normed row, one after the other, to the model's width.
    project: Weights<'a>,
    /// By token, how much of each value its row takes in.
    gates: [Vec<f32>; FUSED],
}

/// Corrects the logits of each draft by the token before it, which the stages did not know.
#[derive(Debug)]
struct Correction<'a> {
    hidden_norm: Vec<f32>,
    embed_norm: Vec<f32>,
    /// From the normed row and the normed embedding, one after the other, to a few values.
    network: Expert<'a>,
    /// By draft, what those are scaled by.
    scales: Vec<f32>,
    /// From them to each logit's correction.
    out: Weights<'a>,
}

/// Tells how likely the model picks a draft where it picked those before it.
///
/// How it reads the rows follows vLLM's `hy_v4` models, Apache-2.0.
#[derive(Debug)]
struct Confidence {
    /// By value of the row that the model's head reads, then of what the draft's correction is made of.
    weight: Vec<f32>,
    bias: f32,
}

/// A drafter's weights.
#[derive(Debug)]
struct DraftWeights<'a> {
    stages: Vec<Stage<'a>>,
    fusion: Fusion<'a>,
    /// The norm before the model's head.
    norm: Vec<f32>,
    correction: Correction<'a>,
    confidence: Option<Confidence>,
}

/// What the gate and up of its networks give together.
const ACTIVATION: Activation = Activation::SwiGlu { limit: 0.0 };

impl<'a> DraftWeights<'a> {
    /// The weights in `tensors` of the drafter that `settings` describe, for a vocabulary of `vocab` tokens, its matrices
    /// still in the file.
    fn read(
        tensors: &Tensors<'a>,
        settings: &DraftSettings,
        vocab: usize,
    ) -> Result<Self, TensorError> {
        let dim = settings.stages.dim;
        let name = |part: &str| format!("{part}.weight");
        let norm = |part: &str| tensors.floats(&name(part), &[dim]);
        let matrix = |part: &str, cols, rows| tensors.weights(&name(part), cols, rows);
        let correction = |part: &str| format!("dfly_logit_correction_{part}");
        let stages = 0..settings.stages.layers.len();
        let confidence = || {
            let width = dim + settings.rank;
            Ok::<_, TensorError>(Confidence {
                weight: tensors.floats("dfly_confidence.weight", &[width])?,
                bias: tensors.floats("dfly_confidence.bias", &[1])?[0],
            })
        };
        Ok(Self {
            stages: stages
                .map(|stage| Stage::read(tensors, settings, stage))
                .collect::<Result<_, _>>()?,
            fusion: Fusion {
                embed_norm: norm("dfly_fusion_enorm")?,
                hidden_norm: norm("dfly_fusion_hnorm")?,
                project: matrix("dfly_fusion_eh", 2 * dim, dim)?,
                gates: [
                    norm("dfly_fusion_gate")?,
                    norm("dfly_fusion_gate1")?,
                    norm("dfly_fusion_gate2")?,
                ],
            },
            norm: norm("output_norm")?,
            correction: Correction {
                hidden_norm: norm(&correction("hnorm"))?,
                embed_norm: norm(&correction("enorm"))?,
                network: Expert::between(
                    Matrices::gated(
                        matrix(&correction("gate"), 2 * dim, settings.hidden)?,
                        matrix(&correction("up"), 2 * dim, settings.hidden)?,
                        matrix(&correction("down"), settings.hidden, settings.rank)?,
                    ),
                    ACTIVATION,
                ),
                scales: tensors.floats(&name(&correction("slot_scale")), &[settings.slots])?,
                out: matrix(&correction("out"), settings.rank, vocab)?,
            },
            confidence: settings.confidence.then(confidence).transpose()?,
        })
    }

    /// The matrices every draft multiplies with.
    fn matrices_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let c = &mut self.correction;
        let around = [&mut self.fusion.project, &mut c.out].into_iter();
        let stages = self
            .stages
            .iter_mut()
            .flat_map(|stage| (stage.attention.weights_mut()).chain(stage.feed.weights_mut()));
        around.chain(c.network.weights_mut()).chain(stages)
    }
}

impl<'a> Stage<'a> {
    /// The stage `s` of the drafter that `settings` describe.
    fn read(
        tensors: &Tensors<'a>,
        settings: &DraftSettings,
        s: usize,
    ) -> Result<Self, TensorError> {
        let (config, layer) = (&settings.stages, &settings.stages.layers[s]);
        let (dim, sizes) = (config.dim, config.attention);
        let Feed::Dense { hidden } = layer.feed else {
            unreachable!("a stage has no experts");
        };
        let name = |part: &str| format!("blk.{s}.{part}.weight");
        let matrix = |part: &str, cols, rows| tensors.weights(&name(part), cols, rows);
        let floats = |part: &str, width| tensors.floats(&name(part), &[width]);
        let attention =
            AttentionWeights::read(tensors, &format!("blk.{s}"), (dim, sizes), layer.heads)?;
        let network = Matrices::gated(
            matrix("ffn_gate", dim, hidden)?,
            matrix("ffn_up", dim, hidden)?,
            matrix("ffn_down", hidden, dim)?,
        );
        Ok(Self {
            before: floats("attn_norm", dim)?,
            attention: Attention::new(attention, config, s),
            after: floats("post_attention_norm", dim)?,
            feed_norm: floats("ffn_norm", dim)?,
            feed: Expert::new(network, ACTIVATION),
        })
    }
}

/// The draft stages of a Hy4.1 Flash model.
#[derive(Debug)]
pub struct Drafter<'a> {
    settings: DraftSettings,
    weights: DraftWeights<'a>,
    /// What its stages run with on the GPU that holds them.
    on_gpu: Option<OnGpu<'a>>,
}

/// What a drafter keeps of a conversation between its passes: what the model handed out at the last token.
#[derive(Debug, Default)]
pub struct Kept {
    handed: Option<Handed>,
}

impl Parts for Kept {
    type Notes = Option<Handed>;

    // The tokens it is handed are those that stay.
    const BACK: usize = 1;

    fn notes(&self) -> &Option<Handed> {
        &self.handed
    }

    fn notes_mut(&mut self) -> &mut Option<Handed> {
        &mut self.handed
    }

    fn walk(&mut self, _: usize, _: &mut Walk) -> Result<(), GpuError> {
        Ok(())
    }
}

/// A conversation as its drafter keeps it.
pub type DraftMemory = sequence::Sequence<Kept>;

/// The drafts of a block as far as they were made, the chance of each to hit, and what those after the first took.
struct Draft {
    tokens: Vec<TokenId>,
    chances: Vec<f32>,
    further: Duration,
}

impl<'a> Drafter<'a> {
    /// The drafter in `files` for a model of `config`, whose vocabulary holds `vocab` tokens, on `gpu`, which runs the
    /// model's layers, or in memory without one.
    ///
    /// # Errors
    ///
    /// [`DraftError`] when the settings or a tensor do not fit, or the weights cannot be read or placed.
    pub fn load(
        files: &'a ModelFiles,
        config: &Config,
        vocab: usize,
        gpu: Option<&'a Gpu>,
    ) -> Result<Self, DraftError> {
        let settings = DraftSettings::from_metadata(files.metadata(), config)?;
        let mut weights = DraftWeights::read(&Tensors::new(files), &settings, vocab)?;
        let on_gpu = gpu.map(|gpu| OnGpu::new(gpu, &settings, &weights));
        let on_gpu = on_gpu.transpose()?;
        let mut plan = Plan::new(files);
        let placed = plan_weights(&mut plan, gpu, weights.matrices_mut(), Cut::Rows)?;
        placed.settle(&mut plan.read()?);
        if let Some(gpu) = gpu {
            for stage in &mut weights.stages {
                stage.attention.ready_on(gpu)?;
            }
        }
        Ok(Self {
            settings,
            weights,
            on_gpu,
        })
    }

    #[must_use]
    pub fn settings(&self) -> &DraftSettings {
        &self.settings
    }

    /// The tokens of a block after `anchor`, the token that the model picked.
    fn block(&self, anchor: TokenId) -> Vec<TokenId> {
        let mut block = vec![self.settings.noise; self.settings.drafts];
        block[0] = anchor;
        block
    }

    /// The drafts after `anchor`, the token that `model` picked after those of `sequence`, from what it `handed` out at the
    /// last of them, as far as a step of `plan` goes.
    fn draft_from(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        anchor: TokenId,
        handed: &Handed,
        plan: &Payoff,
    ) -> Result<Draft, GpuError> {
        // The stages' keys lie behind the conversation's, where the model's next pass puts its own.
        let end = Position::after(sequence.next().0 as usize + self.settings.drafts);
        sequence.make_room(model.gpu(), end)?;
        match &self.on_gpu {
            Some(on_gpu) => self.draft_on_gpu(on_gpu, model, sequence, anchor, handed, plan),
            None => Ok(self.draft_in_memory(model, sequence, anchor, handed, plan)),
        }
    }

    /// Where the tokens of a block after those of `sequence` stand.
    fn stands(&self, sequence: &Sequence) -> Stands {
        let ratio = self.settings.stages.indexer.ratio;
        Stands::of(
            sequence.given(),
            sequence.next(),
            self.settings.drafts,
            ratio,
        )
    }

    /// [`Drafter::draft_from`] in memory.
    fn draft_in_memory(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        anchor: TokenId,
        handed: &Handed,
        plan: &Payoff,
    ) -> Draft {
        let (w, config) = (&self.weights, &self.settings.stages);
        let (dim, eps, stands) = (config.dim, config.norm_eps, self.stands(sequence));
        let mut x = model.embedded(&self.block(anchor));
        let (Handout::Host { rows, picks }, row) = (&*handed.out, handed.row) else {
            unreachable!("a model in memory hands out rows there");
        };
        w.fusion.fuse(&mut x, &rows[row * dim..][..dim], eps);
        let layers = &mut sequence.parts_mut().layers;
        for (s, stage) in w.stages.iter().enumerate() {
            let picked = Picked {
                rows: &mut layers[self.settings.targets[s]],
                picks: &picks[s][row],
            };
            stage.run(&mut x, &stands, picked, eps);
        }
        let read = normed(&x, &w.norm, eps);
        let logits = model.head_logits(&read);
        let mut each = logits.into_iter().zip(read.chunks_exact(dim));
        drafted(plan, self.settings.drafts, |s, before| {
            let (mut logits, row) = each.next().expect("a row a draft");
            let before = model.embedded(&[before.unwrap_or(anchor)]);
            let low = w.correction.correct(&mut logits, row, &before, s, eps);
            let token = greedy(&logits);
            let chance = match &w.confidence {
                Some(confidence) => confidence.chance(row, &low),
                None => share(&logits, token),
            };
            Ok((token, chance))
        })
        .expect("nothing in memory fails")
    }
}

/// The drafts that `make` gives one after another with their chances, each from its number and the one before it: up to
/// `most`, as far as `plan` goes.
fn drafted(
    plan: &Payoff,
    most: usize,
    mut make: impl FnMut(usize, Option<TokenId>) -> Result<(TokenId, f32), GpuError>,
) -> Result<Draft, GpuError> {
    let (mut tokens, mut chances) = (Vec::new(), Vec::new());
    let (mut all, mut first) = (1.0, None);
    while tokens.len() < most {
        let (token, chance) = make(tokens.len(), tokens.last().copied())?;
        all *= chance;
        tokens.push(token);
        chances.push(all);
        first.get_or_insert_with(Instant::now);
        if !plan.goes_on(tokens.len(), all) {
            break;
        }
    }
    Ok(Draft {
        tokens,
        chances,
        further: first.map_or(Duration::ZERO, |first| first.elapsed()),
    })
}

/// The softmax share of `token`, the likeliest, over `logits`.
fn share(logits: &[f32], token: TokenId) -> f32 {
    let most = logits[token.0 as usize];
    let sum: f64 = logits.iter().map(|l| f64::from(l - most).exp()).sum();
    #[expect(clippy::cast_possible_truncation, reason = "chances are read in f32")]
    let share = sum.recip() as f32;
    share
}

impl Fusion<'_> {
    /// Adds to the first rows of `x`, a block's embeddings, what the first of them and the model's last row `hidden` tell.
    fn fuse(&self, x: &mut [f32], hidden: &[f32], eps: f32) {
        let dim = hidden.len();
        let mut joined = normed(&x[..dim], &self.embed_norm, eps);
        joined.extend(normed(hidden, &self.hidden_norm, eps));
        let mut fused = vec![0.0; dim];
        self.project.apply(&joined, &mut fused);
        self.add(x, &fused);
    }

    /// Adds `fused` to the first rows of `x`, each by its gate.
    fn add(&self, x: &mut [f32], fused: &[f32]) {
        for (row, gate) in x.chunks_exact_mut(fused.len()).zip(&self.gates) {
            for ((x, fused), gate) in row.iter_mut().zip(fused).zip(gate) {
                *x += gate * fused;
            }
        }
    }
}

impl Confidence {
    /// The chance of the draft made from the normed `row` of a block and from `low`, what its correction is made of.
    fn chance(&self, row: &[f32], low: &[f32]) -> f32 {
        let (rows, lows) = self.weight.split_at(row.len());
        sigmoid(dot(rows, row) + dot(lows, low) + self.bias)
    }
}

impl Correction<'_> {
    /// Adds to `logits` what the block's normed `row` and the embedding `before` of the token before tell of draft `slot`,
    /// and gives the few values it is made of.
    fn correct(
        &self,
        logits: &mut [f32],
        row: &[f32],
        before: &[f32],
        slot: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut joined = normed(row, &self.hidden_norm, eps);
        joined.extend(normed(before, &self.embed_norm, eps));
        let mut low = vec![0.0; self.out.cols()];
        self.network
            .apply(&joined, &self.scales[slot..=slot], &mut low);
        let mut change = vec![0.0; logits.len()];
        self.out.apply(&low, &mut change);
        for (logit, change) in logits.iter_mut().zip(&change) {
            *logit += change;
        }
        low
    }
}

impl Stage<'_> {
    /// Runs the rows `x` of a block, which stand as `stands` says, through the stage, over what the model `picked`.
    fn run(&self, x: &mut [f32], stands: &Stands, picked: Picked, eps: f32) {
        let mut out = vec![0.0; x.len()];
        let read = normed(x, &self.before, eps);
        self.attention.forward_over(&read, stands, picked, &mut out);
        add(x, &normed(&out, &self.after, eps));
        let read = normed(x, &self.feed_norm, eps);
        let ones = vec![1.0; x.len() / self.before.len()];
        self.feed.apply(&read, &ones, &mut out);
        add(x, &out);
    }
}

/// Each row of `rows`, as wide as `weight`, normed by it.
fn normed(rows: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut rows = rows.to_vec();
    norm(&mut rows, weight, eps);
    rows
}

fn add(to: &mut [f32], from: &[f32]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += from;
    }
}

/// A step's pass: where it starts, the logits after each token, and what the model handed out.
#[derive(Debug)]
pub struct Pass {
    at: Position,
    logits: Vec<Logits>,
    out: Arc<Handout>,
}

impl Drafts for &Drafter<'_> {
    type Model<'m> = Model<'m>;
    type Held = Remembered;
    type Kept = Kept;
    type Pass = Pass;

    fn memory(&self) -> DraftMemory {
        DraftMemory::new(
            Kept::default(),
            TokenCount::of(self.settings.stages.context),
        )
    }

    fn gpu(&self) -> Option<&Gpu> {
        self.on_gpu.as_ref().map(OnGpu::gpu)
    }

    fn foreseen(&self, model: &Model) -> Option<StepCosts> {
        model.places().foreseen()
    }

    fn read(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
        memory: &mut DraftMemory,
    ) -> Result<Vec<f32>, GpuError> {
        let targets = &self.settings.targets;
        let (mut logits, out) =
            model.forward_handing(tokens, sequence, Rows::Last, Needs::All, targets)?;
        memory.parts_mut().handed = Some(Handed { out, row: 0 });
        memory.read_to(sequence.next());
        let logits = logits.pop().expect("those after the last token");
        Ok(logits.into_all())
    }

    fn draft(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        token: TokenId,
        _: usize,
        plan: &Payoff,
        memory: &mut DraftMemory,
    ) -> Result<Option<Made>, GpuError> {
        let handed = memory.parts().handed.clone();
        let Some(handed) = handed.filter(|_| memory.next() == sequence.next()) else {
            return Ok(None);
        };
        let draft = self.draft_from(model, sequence, token, &handed, plan)?;
        Ok(Some(Made {
            chances: draft.chances,
            tokens: draft.tokens,
            further: draft.further,
        }))
    }

    fn pass(
        &self,
        model: &Model,
        sequence: &mut Sequence,
        tokens: &[TokenId],
        needs: Needs,
    ) -> Result<Pass, GpuError> {
        let (at, targets) = (sequence.next(), &self.settings.targets);
        let (logits, out) = model.forward_handing(tokens, sequence, Rows::Each, needs, targets)?;
        Ok(Pass { at, logits, out })
    }

    fn take(&self, pass: &mut Pass, row: usize, memory: &mut DraftMemory) -> Logits {
        let out = Arc::clone(&pass.out);
        memory.parts_mut().handed = Some(Handed { out, row });
        memory.read_to(Position::after(pass.at.0 as usize + row + 1));
        mem::take(&mut pass.logits[row])
    }

    fn cut(&self, model: &Model, sequence: &mut Sequence, to: Position) -> Result<bool, GpuError> {
        model.cut(sequence, to)
    }
}
