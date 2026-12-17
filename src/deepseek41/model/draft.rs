//! The draft stages (`DSpark`, `DFly2`): from what the backbone hands out at a token, and the
//! token the backbone picked after it, they guess a block of the tokens that follow, which the
//! backbone then checks in one pass.

mod breaker;
mod decode;
mod fly;
#[cfg(test)]
mod tests;
mod trial;

pub use breaker::{Breaker, Due, Limits, LimitsError};
pub use decode::{DraftCounts, Drafting, History, Verify, VerifyError};
pub use fly::{Correction, FlyWeights, Fusion};
pub use trial::Trial;

use super::{Block, Model, OnGpu, Pending, Sequence, Taps, first_alone};
use crate::deepseek41::attention::{DraftBlock, DraftRings, Memory};
use crate::deepseek41::config::{self, AttentionSizes, Config, Hyper, Layer};
use crate::deepseek41::hyper::{collapse, expand_and_collapse};
use crate::deepseek41::kernels::{COEFFICIENTS, COPIES, Kernels};
use crate::deepseek41::load::{LoadError, Loader};
use crate::deepseek41::rope::GpuTables;
use crate::experts::ExpertId;
use crate::experts::profile::Profile;
use crate::gguf::{Gguf, Metadata, MetadataError};
use crate::gpu::{Arena, Buffer, Bytes, Gpu, GpuError, Tokens};
use crate::matrix::Matrix;
use crate::ops::{dot, rms_norm};
use crate::payoff;
use crate::threads::crew;
use crate::tokens::{Position, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, Planned, ReadError, Readers};

/// How llama.cpp's GGUFs name the square root of the softplus as the experts' scoring.
const SQRT_SOFTPLUS: u64 = 4;

/// Why a drafter cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum DraftError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("metadata `{key}` {reason}")]
    Invalid { key: String, reason: &'static str },
    #[error(transparent)]
    Load(#[from] LoadError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// A GPU that holds a drafter's dense weights and the `hot` experts of each stage.
#[derive(Debug)]
pub struct Card<'a> {
    pub gpu: &'a Gpu,
    pub hot: Vec<Vec<ExpertId>>,
}

impl<'a> Card<'a> {
    /// Places `matrices` in `plan`: those marked on the card's GPU, back to back in an arena of
    /// their size, which it gives, the others in memory.
    fn place(
        &self,
        plan: &mut Plan<'a>,
        matrices: impl Iterator<Item = (Matrix<'a>, bool)> + Clone,
    ) -> Result<(Vec<Planned>, Arena), GpuError> {
        let span = |matrix: &Matrix| Arena::span([Bytes(matrix.bytes().len())]).0;
        let marked = matrices.clone().filter(|(_, on)| *on);
        let bytes = marked.map(|(matrix, _)| span(&matrix)).sum();
        let mut arena = self.gpu.arena(Bytes(bytes))?;
        let planned = matrices
            .map(|(matrix, on)| {
                if !on {
                    return Ok(plan.memory(matrix));
                }
                let placed = arena.place(&[matrix])?;
                let [copy] = placed.expect("an arena of the size of its matrices");
                Ok(plan.gpu_in(self.gpu, matrix, copy))
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        Ok((planned, arena))
    }
}

/// Which drafter a file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Stages over windows of their own, fed the inputs of the backbone's target layers, and a
    /// confidence head.
    DSpark,
    /// Stages each over the keys a target layer of the backbone reads, and a correction that picks
    /// each draft in turn.
    DFly2,
}

/// A drafter's settings.
#[derive(Clone, Debug)]
pub struct DraftSettings {
    pub kind: Kind,
    /// Tokens a draft block holds: the token the backbone picked, then those the stages fill in.
    pub block: usize,
    /// The backbone's layers the stages read, in the order they read them: their inputs for
    /// [`Kind::DSpark`], the keys and picks they attend over for [`Kind::DFly2`].
    pub targets: Vec<usize>,
    /// The token that holds each place of a block after the first.
    pub noise: TokenId,
    /// The stages as a model of window layers.
    pub stages: Config,
}

/// What the stages share around their blocks.
#[derive(Debug)]
pub struct DraftWeights<'a> {
    /// Projects the inputs of the target layers, one after another, to the stages' main input.
    pub main: Weights<'a>,
    pub main_norm: Vec<f32>,
    /// The norm before the backbone's head.
    pub norm: Vec<f32>,
    /// A row a token: what the token before tells of the next.
    pub markov_embed: Weights<'a>,
    /// Projects a Markov row to a bias on each logit.
    pub markov_head: Weights<'a>,
    /// Weighs the stages' output and the Markov row into a token's confidence.
    pub confidence: Vec<f32>,
}

/// The draft stages of a backbone, their weights in memory.
#[derive(Debug)]
pub struct Drafter<'a> {
    settings: DraftSettings,
    stages: Vec<Block<'a>>,
    around: Around<'a>,
    /// The GPU memory its matrices on a card lie in, back to back.
    arena: Option<Arena>,
    /// What its stages run with on the card that holds their weights, for `DSpark`.
    on_card: Option<OnCard<'a>>,
}

/// What a drafter's stages run with on a card.
#[derive(Debug)]
struct OnCard<'a> {
    stages: OnGpu<'a>,
    /// The norm after the projection to the stages' main input.
    main_norm: Buffer<f32>,
}

impl<'a> OnCard<'a> {
    /// What `stages`, which `config` describes, and `around` run with on `gpu`, when all the
    /// weights that takes are there.
    fn new(
        gpu: &'a Gpu,
        stages: &[Block],
        around: &Around,
        config: &Config,
    ) -> Result<Option<Self>, GpuError> {
        let Around::DSpark(weights) = around else {
            return Ok(None);
        };
        let runs = |stage: &Block| stage.attention.drafts_on(gpu) && stage.moe.routes_on(gpu);
        if !(stages.iter().all(runs) && weights.main.is_on(gpu)) {
            return Ok(None);
        }
        let kernels = Kernels::for_model(gpu, config)?;
        Ok(Some(Self {
            stages: OnGpu::new(kernels, stages, &weights.norm, config.norm_eps, [0, 0])?,
            main_norm: gpu.upload(&weights.main_norm)?,
        }))
    }
}

/// What a drafter adds around its stages, by its kind.
#[derive(Debug)]
enum Around<'a> {
    DSpark(Box<DraftWeights<'a>>),
    DFly2(Box<FlyWeights<'a>>),
}

/// What a drafter keeps of a sequence.
#[derive(Clone, Debug)]
pub struct DraftMemory(Kept);

#[derive(Clone, Debug)]
enum Kept {
    /// Each `DSpark` stage's window of main keys.
    Windows(Memory),
    /// The same for stages that attend on a card.
    Rings(DraftRings),
    /// What the backbone last handed out, for `DFly2`.
    Handed(Option<Handed>),
}

/// What the backbone handed out at a position, as `DFly2` reads it.
#[derive(Clone, Debug)]
struct Handed {
    at: Position,
    /// The row the head read.
    normed: Vec<f32>,
    /// Each target layer's picks.
    picks: Vec<Vec<usize>>,
}

impl DraftMemory {
    /// The same memory, windows on a card shared until either is written.
    #[must_use]
    pub fn shared(&self) -> Self {
        match &self.0 {
            Kept::Rings(rings) => Self(Kept::Rings(rings.shared())),
            Kept::Windows(_) | Kept::Handed(_) => self.clone(),
        }
    }

    /// Whether its windows are on a card.
    #[cfg(test)]
    fn on_gpu(&self) -> bool {
        matches!(&self.0, Kept::Rings(rings) if rings.on_gpu())
    }

    /// Host memory a clone takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match &self.0 {
            Kept::Windows(windows) => windows.host_bytes(),
            Kept::Rings(rings) => rings.bytes(),
            Kept::Handed(handed) => {
                let row = handed.as_ref().map_or(0, |handed| handed.normed.len());
                row * size_of::<f32>()
            }
        }
    }
}

/// What a pass hands the drafter for its last tokens.
#[derive(Clone, Copy, Debug)]
pub struct Handout<'h> {
    /// The position of the last token.
    pub last: Position,
    /// Each token's inputs to the target layers, as [`crate::deepseek41::model::Tapped`] holds
    /// them.
    pub hidden: &'h [f32],
    /// The last token's row as the head read it.
    pub normed: &'h [f32],
    /// The last token's picks at the target layers.
    pub picks: &'h [Vec<usize>],
}

/// A draft block: the tokens the stages guess after the token the backbone picked, as far as they
/// are read, the block's logits, and a score for each whose sigmoid is the chance the drafter gives
/// it; a block that ends early ends with the score of the first token not read.
#[derive(Debug)]
pub struct Draft {
    pub tokens: Vec<TokenId>,
    logits: Logits,
    pub confidence: Vec<f32>,
}

/// A row of logits a token, where the drafter left them.
#[derive(Debug)]
enum Logits {
    Host(Vec<f32>),
    Gpu(Buffer<f32>),
}

impl Draft {
    /// A row of logits a token of the block.
    ///
    /// # Panics
    ///
    /// When the GPU that holds them cannot give them.
    #[must_use]
    pub fn logits(&self) -> Vec<f32> {
        match &self.logits {
            Logits::Host(logits) => logits.clone(),
            Logits::Gpu(logits) => {
                (logits.stream().clone_dtoh(&**logits)).expect("the GPU gives the draft's logits")
            }
        }
    }
}

impl DraftSettings {
    /// Reads the settings of a `dflash` drafter for `backbone`.
    ///
    /// # Errors
    ///
    /// [`DraftError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata, backbone: &Config) -> Result<Self, DraftError> {
        let read = Reader(metadata);
        Reader::check(
            "general.architecture",
            metadata.str("general.architecture")? == "dflash",
            "must be dflash",
        )?;
        let stages = read.size("block_count")?;
        let limits = |name| -> Result<Vec<f32>, DraftError> {
            let limits = metadata.f32s(&Reader::key(name))?;
            Reader::check(
                name,
                limits.len() == stages,
                "must give every stage a limit",
            )?;
            Ok(limits)
        };
        let (limits, shared) = (limits("swiglu_clamp_exp")?, limits("swiglu_clamp_shexp")?);
        let windows = read.sizes("attention.compress_ratios")?;
        Reader::check(
            "attention.compress_ratios",
            windows.len() == stages && windows.iter().all(|ratio| *ratio == 0),
            "must make every stage a window layer",
        )?;
        let (kind, targets) = read.targets(backbone, stages)?;
        Reader::check(
            "embedding_length",
            read.size("embedding_length")? == backbone.dim,
            "must be the backbone's width",
        )?;
        let noise = metadata.u64("tokenizer.ggml.mask_token_id")?;
        let attention = match kind {
            Kind::DSpark => config::Attention::Window,
            Kind::DFly2 => config::Attention::Handed,
        };
        let layers = limits.iter().zip(&shared).map(|(&limit, &shared)| Layer {
            attention,
            engram: false,
            swiglu_limit: limit,
            shared_swiglu_limit: shared,
        });
        let stages = Config {
            norm_eps: read.float("attention.layer_norm_rms_epsilon")?,
            attention: read.attention()?,
            rope: read.rope(kind, backbone)?,
            moe: read.moe()?,
            hyper: Hyper {
                copies: read.size("hyper_connection.count")?,
                iterations: read.size("hyper_connection.sinkhorn_iterations")?,
                eps: read.float("hyper_connection.epsilon")?,
            },
            engram: None,
            layers: layers.collect(),
            ..backbone.clone()
        };
        Ok(Self {
            kind,
            block: read.size("block_size")?,
            targets,
            noise: TokenId(
                u32::try_from(noise).map_err(|_| Reader::invalid("noise", "is too large"))?,
            ),
            stages,
        })
    }
}

/// Reads keys of the `dflash` architecture.
struct Reader<'a>(&'a Metadata);

impl Reader<'_> {
    fn key(name: &str) -> String {
        format!("dflash.{name}")
    }

    fn invalid(name: &str, reason: &'static str) -> DraftError {
        DraftError::Invalid {
            key: Self::key(name),
            reason,
        }
    }

    fn check(name: &str, holds: bool, reason: &'static str) -> Result<(), DraftError> {
        if holds {
            Ok(())
        } else {
            Err(Self::invalid(name, reason))
        }
    }

    fn size(&self, name: &str) -> Result<usize, DraftError> {
        let n = self.0.u64(&Self::key(name))?;
        usize::try_from(n).map_err(|_| Self::invalid(name, "is too large"))
    }

    fn sizes(&self, name: &str) -> Result<Vec<usize>, DraftError> {
        (self.0.u64s(&Self::key(name))?.into_iter())
            .map(|n| usize::try_from(n).map_err(|_| Self::invalid(name, "is too large")))
            .collect()
    }

    fn float(&self, name: &str) -> Result<f32, DraftError> {
        Ok(self.0.f32(&Self::key(name))?)
    }

    /// The drafter's kind and the layers of `backbone` its `stages` stages read.
    fn targets(&self, backbone: &Config, stages: usize) -> Result<(Kind, Vec<usize>), DraftError> {
        let kind = match self.0.get(&Self::key("kind")) {
            None => Kind::DSpark,
            Some(_) if self.0.str(&Self::key("kind"))? == "dfly2" => Kind::DFly2,
            Some(_) => return Err(Self::invalid("kind", "is unsupported")),
        };
        let spark = kind == Kind::DSpark;
        for flag in ["sample_from_anchor", "has_confidence_head"] {
            let reason = if spark {
                "must be set"
            } else {
                "must be unset"
            };
            Self::check(flag, self.0.bool(&Self::key(flag))? == spark, reason)?;
        }
        if spark {
            let targets = self.sizes("target_layers")?;
            Self::check(
                "target_layers",
                !targets.is_empty() && targets.iter().all(|t| *t < backbone.layers.len()),
                "must name layers of the backbone",
            )?;
            return Ok((kind, targets));
        }
        let targets = self.sizes("target_kv_layers")?;
        Self::check(
            "target_index_layers",
            self.sizes("target_index_layers")? == targets,
            "must be the layers whose keys the stages read",
        )?;
        let compressed = |t: &usize| {
            (backbone.layers.get(*t))
                .is_some_and(|l| matches!(l.attention, config::Attention::Compressed { .. }))
        };
        Self::check(
            "target_kv_layers",
            targets.len() == stages && targets.iter().all(compressed),
            "must name a compressed layer of the backbone for each stage",
        )?;
        Ok((kind, targets))
    }

    /// How the stages rotate: [`Kind::DFly2`]'s as the compressed layers whose keys they read.
    fn rope(&self, kind: Kind, backbone: &Config) -> Result<config::Rope, DraftError> {
        let theta = self.float("rope.freq_base")?;
        if kind == Kind::DSpark {
            return Ok(config::Rope {
                window_theta: theta,
                ..backbone.rope.clone()
            });
        }
        Self::check(
            "rope.scaling.type",
            self.0.str(&Self::key("rope.scaling.type"))? == "yarn",
            "is unsupported",
        )?;
        Ok(config::Rope {
            window_theta: theta,
            compressed_theta: theta,
            yarn: config::Yarn {
                factor: self.float("rope.scaling.factor")?,
                original_context: self.size("rope.scaling.original_context_length")?,
                beta_fast: self.float("rope.scaling.yarn_beta_fast")?,
                beta_slow: self.float("rope.scaling.yarn_beta_slow")?,
            },
        })
    }

    fn attention(&self) -> Result<AttentionSizes, DraftError> {
        let head_dim = self.size("attention.key_length")?;
        Self::check(
            "attention.value_length",
            self.size("attention.value_length")? == head_dim,
            "must equal the key length",
        )?;
        Self::check(
            "attention.head_count_kv",
            self.size("attention.head_count_kv")? == 1,
            "must be 1",
        )?;
        Ok(AttentionSizes {
            heads: self.size("attention.head_count")?,
            head_dim,
            rope_dim: self.size("rope.dimension_count")?,
            q_rank: self.size("attention.q_lora_rank")?,
            out_groups: self.size("attention.output_group_count")?,
            out_rank: self.size("attention.output_lora_rank")?,
            window: self.size("attention.sliding_window")?,
        })
    }

    fn moe(&self) -> Result<config::Moe, DraftError> {
        Self::check(
            "expert_gating_func",
            self.0.u64(&Self::key("expert_gating_func"))? == SQRT_SOFTPLUS,
            "is unsupported",
        )?;
        Self::check(
            "expert_shared_count",
            self.size("expert_shared_count")? == 1,
            "must be 1",
        )?;
        let (experts, used) = (self.size("expert_count")?, self.size("expert_used_count")?);
        Self::check(
            "expert_used_count",
            0 < used && used <= experts,
            "must be between 1 and the experts",
        )?;
        Ok(config::Moe {
            experts,
            used,
            hidden: self.size("expert_feed_forward_length")?,
            scale: self.float("expert_weights_scale")?,
            normalize: self.0.bool(&Self::key("expert_weights_norm"))?,
        })
    }
}

/// The share of each stage's picks its experts on a drafter's card take.
pub const HOT_SHARE: f64 = 0.98;

/// The vocabulary of the backbone in `gguf`: its head's rows.
///
/// # Panics
///
/// When the rows do not fit in `usize`.
#[must_use]
pub fn vocabulary(gguf: &Gguf) -> usize {
    let rows = gguf
        .tensor("output.weight")
        .map_or(0, |head| head.shape.dims()[1]);
    usize::try_from(rows).expect("vocabularies fit in usize")
}

/// Each of `stages` stages' hottest experts of `experts`, by `profile`'s rows after the backbone's
/// `layers`: hottest first, as many as take `share` of the stage's picks.
#[must_use]
pub fn hottest(
    profile: &Profile,
    layers: usize,
    stages: usize,
    experts: usize,
    share: f64,
) -> Vec<Vec<ExpertId>> {
    (0..stages)
        .map(|stage| {
            let of = |id: &ExpertId| profile.share(layers + stage, *id);
            let mut ids: Vec<ExpertId> = (0..experts)
                .map(ExpertId)
                .filter(|id| of(id) > 0.0)
                .collect();
            ids.sort_by(|a, b| of(b).total_cmp(&of(a)));
            let mut taken = 0.0;
            let kept = (ids.iter())
                .take_while(|id| {
                    let short = taken < share;
                    taken += of(id);
                    short
                })
                .count();
            ids.truncate(kept);
            ids
        })
        .collect()
}

impl<'a> Drafter<'a> {
    /// The drafter in `gguf` for the backbone `config`, whose vocabulary holds `vocab` tokens:
    /// on `card`, in one arena, its dense weights and hot experts, the rest read into memory by
    /// `readers`.
    ///
    /// # Errors
    ///
    /// [`DraftError`] when the settings or a tensor do not fit, or the weights cannot be read or
    /// placed.
    pub fn load(
        gguf: &'a Gguf,
        backbone: &Config,
        vocab: usize,
        readers: Readers,
        card: Option<&Card<'a>>,
    ) -> Result<Self, DraftError> {
        let settings = DraftSettings::from_metadata(gguf.metadata(), backbone)?;
        let loader = Loader::new(gguf, settings.stages.clone());
        let mut stages = (0..settings.stages.layers.len())
            .map(|stage| Block::load(&loader, stage, None))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let mut around = match settings.kind {
            Kind::DSpark => Around::DSpark(Box::new(loader.draft(settings.targets.len(), vocab)?)),
            Kind::DFly2 => Around::DFly2(Box::new(loader.fly()?)),
        };
        // Each matrix with whether it goes on the card; the Markov rows are read a row at a time.
        let mut matrices: Vec<(&mut Weights<'a>, bool)> = match &mut around {
            Around::DSpark(weights) => vec![
                (&mut weights.main, true),
                (&mut weights.markov_embed, false),
                (&mut weights.markov_head, true),
            ],
            Around::DFly2(weights) => {
                let c = &mut weights.correction;
                let dense = [
                    &mut weights.fusion.project,
                    &mut c.gate,
                    &mut c.up,
                    &mut c.down,
                ];
                let attention = [&mut c.q_a, &mut c.q_b, &mut c.kv, &mut c.block_gate];
                (dense.into_iter().chain(attention).chain(&mut c.out_a))
                    .chain([&mut c.out_b])
                    .map(|weights| (weights, true))
                    .collect()
            }
        };
        for (stage, block) in stages.iter_mut().enumerate() {
            let (always, experts) = block.weights_mut();
            matrices.extend(always.map(|weights| (weights, true)));
            for (id, expert) in experts.enumerate() {
                let hot = card.and_then(|card| card.hot.get(stage));
                let hot = hot.is_some_and(|hot| hot.contains(&ExpertId(id)));
                matrices.extend(expert.map(|weights| (weights, hot)));
            }
        }
        let mapped: Vec<(&mut Weights<'a>, Matrix<'a>, bool)> = (matrices.into_iter())
            .filter_map(|(weights, on)| weights.mapped().map(|matrix| (weights, matrix, on)))
            .collect();
        let mut plan = Plan::new(gguf);
        let matrices = mapped.iter().map(|(_, matrix, on)| (*matrix, *on));
        let (planned, arena) = if let Some(card) = card {
            let (planned, arena) = card.place(&mut plan, matrices)?;
            (planned, Some(arena))
        } else {
            let planned = matrices.map(|(matrix, _)| plan.memory(matrix));
            (planned.collect(), None)
        };
        let mut placed = plan.read(readers)?;
        for ((weights, ..), planned) in mapped.into_iter().zip(planned) {
            *weights = placed.take(planned);
        }
        let on_card = card.map(|card| OnCard::new(card.gpu, &stages, &around, &settings.stages));
        Ok(Self {
            on_card: on_card.transpose()?.flatten(),
            settings,
            stages,
            around,
            arena,
        })
    }

    /// The drafter in `gguf` for the backbone `config` with `vocab` tokens: its dense weights
    /// and each stage's hottest experts by `profile`, those that take [`HOT_SHARE`] of its picks,
    /// on `gpu`, the rest in memory.
    ///
    /// # Errors
    ///
    /// As [`Drafter::load`].
    pub fn load_on(
        gguf: &'a Gguf,
        backbone: &Config,
        vocab: usize,
        profile: Option<&Profile>,
        gpu: &'a Gpu,
    ) -> Result<Self, DraftError> {
        let settings = DraftSettings::from_metadata(gguf.metadata(), backbone)?;
        let (stages, experts) = (settings.stages.layers.len(), settings.stages.moe.experts);
        let layers = backbone.layers.len();
        let hot = profile.map_or_else(
            || vec![Vec::new(); stages],
            |profile| hottest(profile, layers, stages, experts, HOT_SHARE),
        );
        let card = Card { gpu, hot };
        Self::load(gguf, backbone, vocab, Readers::default(), Some(&card))
    }

    /// The GPU memory its matrices on a card lie in, when it loaded with a card.
    #[must_use]
    pub fn arena(&self) -> Option<&Arena> {
        self.arena.as_ref()
    }

    #[must_use]
    pub fn settings(&self) -> &DraftSettings {
        &self.settings
    }

    /// What the drafter keeps of a new sequence.
    #[must_use]
    pub fn memory(&self) -> DraftMemory {
        let stages = &self.settings.stages;
        DraftMemory(match self.settings.kind {
            Kind::DSpark if self.on_card.is_some() => {
                Kept::Rings(DraftRings::new(stages.layers.len(), &stages.attention))
            }
            Kind::DSpark => Kept::Windows(Memory::new(stages)),
            Kind::DFly2 => Kept::Handed(None),
        })
    }

    /// What a pass hands out to the drafter for its last `tokens` tokens.
    #[must_use]
    pub fn taps(&self, tokens: usize) -> Taps<'_> {
        let targets = &self.settings.targets;
        match self.settings.kind {
            Kind::DSpark => Taps {
                layers: targets,
                tokens,
                ..Taps::default()
            },
            Kind::DFly2 => Taps {
                picks: targets,
                tokens,
                ..Taps::default()
            },
        }
    }

    /// How many of a chunk's `tokens` tokens the drafter reads what the backbone hands out of: the
    /// last as many as a stage's window holds for `DSpark`, the last for `DFly2`.
    #[must_use]
    pub fn reads(&self, tokens: usize) -> usize {
        match self.settings.kind {
            Kind::DSpark => self.settings.stages.attention.window.min(tokens),
            Kind::DFly2 => tokens.min(1),
        }
    }

    /// Keeps in `memory` what the backbone handed out for its last tokens.
    ///
    /// # Panics
    ///
    /// As [`Drafter::remember`].
    pub fn keep(&self, handout: Handout, memory: &mut DraftMemory) {
        match &mut memory.0 {
            Kept::Windows(_) | Kept::Rings(_) => {
                let width = self.settings.targets.len() * self.settings.stages.dim;
                let tokens =
                    u32::try_from(handout.hidden.len() / width).expect("chunks fit in u32");
                let start = Position(handout.last.0 + 1 - tokens);
                self.remember(handout.hidden, start, memory);
            }
            Kept::Handed(handed) => {
                *handed = Some(Handed {
                    at: handout.last,
                    normed: handout.normed.to_vec(),
                    picks: handout.picks.to_vec(),
                });
            }
        }
    }

    /// The block the drafter drafts from `anchor`, the token the backbone picked after the last
    /// position `sequence` holds, from what `memory` keeps, at least as far as a step of `plan`
    /// reads it; none when it keeps nothing of that position.
    ///
    /// # Panics
    ///
    /// As [`Drafter::draft`] and [`Drafter::fly`].
    #[must_use]
    pub fn draft_next(
        &self,
        model: &Model,
        sequence: &Sequence,
        anchor: TokenId,
        memory: &DraftMemory,
        plan: payoff::Plan,
    ) -> Option<Draft> {
        let last = Position(sequence.next().0.checked_sub(1)?);
        match &memory.0 {
            Kept::Windows(_) | Kept::Rings(_) => {
                Some(self.draft(model, anchor, last, memory, plan))
            }
            Kept::Handed(Some(handed)) if handed.at == last => {
                Some(self.fly(model, sequence, anchor, &handed.normed, &handed.picks))
            }
            Kept::Handed(_) => None,
        }
    }

    /// Writes into each stage's window the main keys of the tokens whose inputs to the target
    /// layers `hidden` holds, as the backbone hands them out, at positions from `start` on.
    ///
    /// # Panics
    ///
    /// When `hidden` is not whole tokens, `memory` is not this drafter's, or the card fails.
    pub fn remember(&self, hidden: &[f32], start: Position, memory: &mut DraftMemory) {
        if hidden.is_empty() {
            return;
        }
        let (weights, windows) = match (&self.around, &mut memory.0) {
            (Around::DSpark(weights), Kept::Windows(windows)) => (weights, windows),
            (Around::DSpark(weights), Kept::Rings(rings)) => {
                let kept = self.remember_on_card(weights, hidden, start, rings);
                return kept.expect("the card keeps the windows");
            }
            _ => panic!("a DSpark drafter and its memory"),
        };
        let main = &weights.main;
        let mut projected = vec![0.0; hidden.len() / main.cols() * main.rows()];
        main.apply(hidden, &mut projected);
        let mut normed = vec![0.0; projected.len()];
        let eps = self.settings.stages.norm_eps;
        let rows = projected.chunks_exact(main.rows());
        for (row, out) in rows.zip(normed.chunks_exact_mut(main.rows())) {
            rms_norm(row, &weights.main_norm, eps, out);
        }
        for stage in &self.stages {
            stage.attention.remember(&normed, start, windows);
        }
    }

    /// [`Drafter::remember`] for windows in `rings` on the card, queued there.
    fn remember_on_card(
        &self,
        weights: &DraftWeights,
        hidden: &[f32],
        start: Position,
        rings: &mut DraftRings,
    ) -> Result<(), GpuError> {
        let card = self.on_card.as_ref().expect("rings for a card");
        let OnGpu {
            kernels,
            attention,
            eps,
            ..
        } = &card.stages;
        let gpu = kernels.gpu;
        let hidden = gpu.upload_filled(hidden.len(), |to| to.copy_from_slice(hidden))?;
        let mut x = weights.main.apply_on_gpu(gpu, &hidden)?;
        (kernels.rows).norm_rows(&mut x, &card.main_norm, *eps)?;
        let (mut rotations, rings) = (GpuTables::default(), rings.write(gpu)?);
        for (stage, vectors) in self.stages.iter().zip(attention) {
            let attention = &stage.attention;
            attention.remember_on_gpu(kernels, vectors, &x, start, &mut rotations, rings)?;
        }
        Ok(())
    }

    /// The block the stages draft after `last`, the last position the windows of `memory` hold,
    /// from `anchor`, the token the backbone picked after it, as far as a step of `plan` reads it:
    /// each token picked as the likeliest.
    ///
    /// # Panics
    ///
    /// When `model` is not the backbone, `memory` is not this drafter's, the drafter is not
    /// [`Kind::DSpark`], or a GPU fails.
    #[must_use]
    pub fn draft(
        &self,
        model: &Model,
        anchor: TokenId,
        last: Position,
        memory: &DraftMemory,
        plan: payoff::Plan,
    ) -> Draft {
        let Around::DSpark(weights) = &self.around else {
            panic!("a DSpark drafter");
        };
        let windows = match &memory.0 {
            Kept::Windows(windows) => windows,
            Kept::Rings(rings) => {
                let drafted = self.draft_on_card(model, weights, anchor, last, rings, plan);
                return drafted.expect("the card drafts");
            }
            Kept::Handed(_) => panic!("a DSpark drafter's memory"),
        };
        let mut stream = self.anchored(model, anchor);
        let attend = |stage: &Block, x: &[f32], out: &mut [f32]| {
            stage.attention.draft(x, last, windows, out);
        };
        let (x, normed) = self.staged(model, &mut stream, &weights.norm, attend);
        let mut logits = vec![0.0; self.settings.block * model.vocab()];
        model.head.apply(&normed, &mut logits);
        markov(weights, anchor, &x, logits, plan)
    }

    /// [`Drafter::draft`] over the windows in `rings` on the card: the stages run there in one
    /// queue, which the host waits on for each stage's routes alone, and where the backbone's head
    /// is there too, the picks.
    fn draft_on_card(
        &self,
        model: &Model,
        weights: &DraftWeights,
        anchor: TokenId,
        last: Position,
        rings: &DraftRings,
        plan: payoff::Plan,
    ) -> Result<Draft, GpuError> {
        let on_gpu = &self.on_card.as_ref().expect("rings for a card").stages;
        let (kernels, gpu) = (&on_gpu.kernels, on_gpu.kernels.gpu);
        // The stages ask the crew for their host experts in quick succession.
        let _awake = crew().awake();
        // SAFETY: a draft copies no experts, and reads those placed when it was loaded.
        let _untracked = unsafe { gpu.untracked() };
        let (mut streams, last) = self.staged_on_card(model, on_gpu, anchor, last, rings)?;
        let (output, c) = (last.output.as_deref(), &last.coefficients);
        let (norm, eps) = (&on_gpu.norm, on_gpu.eps);
        let normed = expand_and_collapse(kernels, output, &mut streams, c, norm, eps)?;
        // The head runs while the streams come back.
        let (streams, coefficients) = (gpu.queue_download(&streams)?, gpu.queue_download(c)?);
        let logits = (model.head.is_on(gpu)).then(|| model.head.apply_on_gpu(gpu, &normed));
        let (streams, coefficients) = (streams.values()?, coefficients.values()?);
        let dim = self.settings.stages.dim;
        let mut x = vec![0.0; self.settings.block * dim];
        let (coefficients, _) = coefficients.as_chunks::<COEFFICIENTS>();
        let tokens = streams.chunks_exact(COPIES * dim).zip(coefficients);
        for ((token, coefficients), x) in tokens.zip(x.chunks_exact_mut(dim)) {
            collapse(token, &coefficients[..COPIES], x);
        }
        if let Some(logits) = logits {
            return markov_on_gpu(weights, kernels, anchor, &x, logits?, plan);
        }
        let mut logits = vec![0.0; self.settings.block * model.vocab()];
        model.head.apply(&gpu.download(&normed)?, &mut logits);
        Ok(markov(weights, anchor, &x, logits, plan))
    }

    /// Runs the block of `anchor` through the stages on the GPU of `on_gpu`, each attending over
    /// its ring of `rings` up to `last`; gives the streams there and what is still to be added to
    /// them.
    fn staged_on_card(
        &self,
        model: &Model,
        on_gpu: &OnGpu,
        anchor: TokenId,
        last: Position,
        rings: &DraftRings,
    ) -> Result<(Buffer<f32>, Pending), GpuError> {
        let (kernels, gpu) = (&on_gpu.kernels, on_gpu.kernels.gpu);
        let (tokens, window) = (self.settings.block, self.settings.stages.attention.window);
        let mut block = DraftBlock::new(gpu, last, tokens, window)?;
        let rings = rings.read(gpu)?;
        let mut streams = model.streams_on_gpu(kernels, &self.block(anchor))?;
        let mut last = Pending {
            output: None,
            coefficients: gpu.upload(&first_alone(tokens, COEFFICIENTS))?,
        };
        for stage in &self.stages {
            let vectors = &on_gpu.attention[stage.layer];
            let attend =
                |x: Tokens| (stage.attention).draft_on_gpu(kernels, vectors, x, &mut block, &rings);
            let (output, c) = (last.output.as_deref(), &last.coefficients);
            let started = stage.start_around(on_gpu, &mut streams, output, c, attend)?;
            (last, _) = stage.finish_on_gpu(on_gpu, started, None)?;
        }
        Ok((streams, last))
    }

    /// The block `DFly2` drafts from `anchor`, the token the backbone picked after the last
    /// position `sequence` holds, from what the backbone handed out there: its last row `hidden`,
    /// as its head read it, and each target layer's `picks`.
    ///
    /// # Panics
    ///
    /// When `model` is not the backbone, `sequence` holds nothing, or the drafter is not
    /// [`Kind::DFly2`].
    #[must_use]
    pub fn fly(
        &self,
        model: &Model,
        sequence: &Sequence,
        anchor: TokenId,
        hidden: &[f32],
        picks: &[Vec<usize>],
    ) -> Draft {
        let Around::DFly2(weights) = &self.around else {
            panic!("a DFly2 drafter");
        };
        let config = &self.settings.stages;
        let (dim, head_dim) = (config.dim, config.attention.head_dim);
        let last = Position(sequence.next().0.checked_sub(1).expect("a token held"));
        let mut stream = self.anchored(model, anchor);
        let fused = (weights.fusion).fused(&stream[..dim], hidden, config.norm_eps);
        for copy in stream[..config.hyper.copies * dim].chunks_exact_mut(dim) {
            for (x, fused) in copy.iter_mut().zip(&fused) {
                *x += fused;
            }
        }
        let contexts: Vec<Vec<f32>> = (self.settings.targets.iter().zip(picks))
            .map(|(layer, picks)| model.context(sequence, *layer, picks))
            .collect();
        let keys: Vec<Vec<&[f32]>> = (contexts.iter())
            .map(|context| context.chunks_exact(head_dim).collect())
            .collect();
        let mut stage_keys = keys.iter();
        let kernels = model.on_gpu.as_ref().map(|on_gpu| &on_gpu.kernels);
        let attend = |stage: &Block, x: &[f32], out: &mut [f32]| {
            let keys = stage_keys.next().expect("keys for each stage");
            stage.attention.draft_over(x, last, keys, out, kernels);
        };
        let (_, normed) = self.staged(model, &mut stream, &weights.norm, attend);
        let context = keys.last().expect("stages");
        let start = Position(last.0 + 1);
        (weights.correction).pick(model, config, &normed, context, anchor, start)
    }

    /// The tokens of a block: `anchor`, then the mask in each other place.
    fn block(&self, anchor: TokenId) -> Vec<TokenId> {
        let mut ids = vec![self.settings.noise; self.settings.block];
        ids[0] = anchor;
        ids
    }

    /// The stream of a block's tokens.
    fn anchored(&self, model: &Model, anchor: TokenId) -> Vec<f32> {
        model.embedded(&self.block(anchor))
    }

    /// Runs `stream` through the stages, each attending by `attend`, their experts on the GPU that
    /// runs `model`'s blocks where they route there; gives the rows they collapse to, and those
    /// rows normed by `norm`.
    fn staged(
        &self,
        model: &Model,
        stream: &mut [f32],
        norm: &[f32],
        mut attend: impl FnMut(&Block, &[f32], &mut [f32]),
    ) -> (Vec<f32>, Vec<f32>) {
        let kernels = model.on_gpu.as_ref().map(|on_gpu| &on_gpu.kernels);
        let config = &self.settings.stages;
        let (block, copies, dim) = (self.settings.block, config.hyper.copies, config.dim);
        let mut pre = first_alone(block, copies);
        for stage in &self.stages {
            let attend = |x: &[f32], out: &mut [f32]| attend(stage, x, out);
            pre = stage.around(stream, &pre, config, attend, kernels);
        }
        let mut x = vec![0.0; block * dim];
        let tokens = stream
            .chunks_exact(copies * dim)
            .zip(pre.chunks_exact(copies));
        for ((token, pre), x) in tokens.zip(x.chunks_exact_mut(dim)) {
            collapse(token, pre, x);
        }
        let mut normed = vec![0.0; x.len()];
        for (x, out) in x.chunks_exact(dim).zip(normed.chunks_exact_mut(dim)) {
            rms_norm(x, norm, config.norm_eps, out);
        }
        (x, normed)
    }
}

/// Whether a step of `plan` reads the last of the drafts of these scores.
fn reads_last(plan: payoff::Plan, confidence: &[f32]) -> bool {
    plan.reads(&decode::chances(confidence)) == confidence.len()
}

/// Scores each token of a block in turn from the stages' output `x` and the token before, the
/// first's `anchor`, and picks it from its `logits` with that token's Markov bias, up to the first
/// that a step of `plan` does not read.
fn markov(
    weights: &DraftWeights,
    anchor: TokenId,
    x: &[f32],
    mut logits: Vec<f32>,
    plan: payoff::Plan,
) -> Draft {
    let DraftWeights {
        markov_embed,
        markov_head,
        confidence: weights,
        ..
    } = weights;
    let embed = markov_embed.in_memory().expect("the Markov rows in memory");
    let (rank, vocab) = (markov_embed.cols(), markov_head.rows());
    let dim = x.len() / (logits.len() / vocab);
    let (mut tokens, mut confidence) = (Vec::new(), Vec::new());
    let mut previous = anchor;
    let mut joined = vec![0.0; dim + rank];
    let mut bias = vec![0.0; vocab];
    for (x, logits) in x.chunks_exact(dim).zip(logits.chunks_exact_mut(vocab)) {
        joined[..dim].copy_from_slice(x);
        embed.row(previous.0 as usize, &mut joined[dim..]);
        confidence.push(dot(weights, &joined));
        if !reads_last(plan, &confidence) {
            break;
        }
        markov_head.apply(&joined[dim..], &mut bias);
        for (logit, bias) in logits.iter_mut().zip(&bias) {
            *logit += bias;
        }
        previous = TokenId(u32::try_from(likeliest(logits)).expect("vocabularies fit in u32"));
        tokens.push(previous);
    }
    Draft {
        tokens,
        logits: Logits::Host(logits),
        confidence,
    }
}

/// As [`markov`], on the GPU of `kernels`, which holds the `logits` and the Markov head: each
/// token's pick alone comes back.
fn markov_on_gpu(
    weights: &DraftWeights,
    kernels: &Kernels,
    anchor: TokenId,
    x: &[f32],
    mut logits: Buffer<f32>,
    plan: payoff::Plan,
) -> Result<Draft, GpuError> {
    let DraftWeights {
        markov_embed,
        markov_head,
        confidence: weights,
        ..
    } = weights;
    let gpu = kernels.gpu;
    let embed = markov_embed.in_memory().expect("the Markov rows in memory");
    let (rank, vocab) = (markov_embed.cols(), markov_head.rows());
    let dim = x.len() / (logits.len() / vocab);
    let mut best = gpu.upload(&[0_u32])?;
    let (mut tokens, mut confidence) = (Vec::new(), Vec::new());
    let mut previous = anchor;
    let mut joined = vec![0.0; dim + rank];
    for (i, x) in x.chunks_exact(dim).enumerate() {
        joined[..dim].copy_from_slice(x);
        embed.row(previous.0 as usize, &mut joined[dim..]);
        confidence.push(dot(weights, &joined));
        if !reads_last(plan, &confidence) {
            break;
        }
        let bias = markov_head.apply_on_gpu(gpu, &gpu.upload(&joined[dim..])?)?;
        let mut row = logits.slice_mut(i * vocab..(i + 1) * vocab);
        kernels.add_likeliest(&mut row, &bias, &mut best)?;
        previous = TokenId(gpu.download(&best)?[0]);
        tokens.push(previous);
    }
    Ok(Draft {
        tokens,
        logits: Logits::Gpu(logits),
        confidence,
    })
}

/// The index of the largest of `logits`, the first of equals.
fn likeliest(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, logit) in logits.iter().enumerate() {
        if *logit > logits[best] {
            best = i;
        }
    }
    best
}
