//! The draft stages (`DSpark`, `DFly2`): from what the backbone hands out at a token, and the
//! token the backbone picked after it, they guess a block of the tokens that follow, which the
//! backbone then checks in one pass.

mod decode;
mod fly;
#[cfg(test)]
mod tests;

pub use fly::{Correction, FlyWeights, Fusion};

use super::{Block, Hidden, Model, OnGpu, Pending, Sequence, Started, Taps, first_alone};
use crate::deepseek41::attention::{DraftBlock, Memory};
use crate::deepseek41::config::{self, AttentionSizes, Config, ConfigError, Layer};
use crate::deepseek41::hyper::{collapse, expand_and_collapse};
use crate::deepseek41::kernels::{COEFFICIENTS, COPIES, Kernels, Ring};
use crate::deepseek41::load::{LoadError, Loader, mixes_for_sublayers};
use crate::deepseek41::rope::GpuTables;
use crate::drafting;
use crate::drafting::rough_head::{self, Lowered, Named, ROUGH_IDS, RoughHead, Scored};
use crate::experts::Moe;
use crate::experts::limits::STEP_TOKENS;
use crate::experts::placement::{Cut, place_routers, plan_weights};
#[cfg(test)]
use crate::experts::places;
use crate::experts::places::{Held, Places};
use crate::gpu::{Buffer, Gpu, GpuError, GpuMatrix, Slice, Tokens};
use crate::lookup::LookedUp;
use crate::model_files::{Metadata, ModelFiles};
use crate::ops::{dot, rms_norm};
use crate::pass::family::{Family, Runs};
use crate::pass::reach::Reach;
use crate::pass::{self, Layers};
use crate::payoff;
use crate::rows::{Norm, RowKernels, candidates};
use crate::sequence::{self, Parts, Walk};
use crate::settings::Settings;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Plan, ReadError};
use std::ops::Range;
use std::ptr;
use std::sync::Arc;
use std::time::Duration;
use yas_plan::model::LayerType;

/// The `general.architecture` of a drafter's GGUFs, which prefixes its settings.
pub(crate) const ARCHITECTURE: &str = "dflash";

/// Why a drafter cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum DraftError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Load(#[from] LoadError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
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

impl Family for DraftSettings {
    /// A step's drafts run every stage; a prompt leaves the stages its keys alone.
    fn runs(&self, _: usize) -> Runs {
        Runs {
            steps: LayerType::Looped,
            reads: TokenCount(0),
        }
    }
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

/// The draft stages of a backbone.
#[derive(Debug)]
pub struct Drafter<'a> {
    settings: DraftSettings,
    stages: Vec<Block<'a>>,
    around: Around<'a>,
    /// The card that holds its dense weights.
    card: Option<&'a Gpu>,
    /// What its stages run with on that card, for `DSpark`.
    on_card: Option<OnCard<'a>>,
    /// Where its routed experts lie.
    places: Arc<Places<'a>>,
    /// The row of its first stage in a profile, after the backbone's layers.
    row: usize,
}

/// Decoding with a drafter's drafts.
pub type Drafting<'d, 'a> = drafting::Drafting<&'d Drafter<'a>>;

/// What a drafter's stages run with on a card.
#[derive(Debug)]
struct OnCard<'a> {
    stages: OnGpu<'a>,
    /// The norm after the projection to the stages' main input.
    main_norm: Buffer<f32>,
    /// By which it finds the few ids whose logits it computes in full.
    rough: Option<Rough>,
}

/// The matrices whose products sum to a draft's logits, in two bits: the backbone's head and the
/// Markov head, over the whole vocabulary.
#[derive(Debug)]
struct Rough {
    head: RoughHead,
    markov: RoughHead,
}

impl Rough {
    /// Those of `head` and `markov`, neither placed yet, on `gpu`; none where the vocabulary is smaller
    /// than a rough head pays for, or either takes no less memory in two bits.
    fn of(gpu: &Gpu, head: &Weights, markov: &Weights) -> Result<Option<Self>, GpuError> {
        let ids = head.rows().max(ROUGH_IDS);
        let Some(head) = RoughHead::of(gpu, head, ids)? else {
            return Ok(None);
        };
        let markov = RoughHead::of(gpu, markov, ids)?;
        Ok(markov.map(|markov| Self { head, markov }))
    }
}

impl<'a> OnCard<'a> {
    /// What `stages`, which `config` describes, and the `weights` around them run with on `gpu`,
    /// which holds them and `rough`.
    fn new(
        gpu: &'a Gpu,
        stages: &[Block],
        weights: &DraftWeights,
        rough: Option<Rough>,
        config: &Config,
    ) -> Result<Self, GpuError> {
        let kernels = Kernels::for_model(gpu, config)?;
        Ok(Self {
            stages: OnGpu::new(kernels, stages, &weights.norm, config.norm_eps)?,
            main_norm: gpu.upload(&weights.main_norm)?,
            rough,
        })
    }
}

/// What a drafter adds around its stages, by its kind.
#[derive(Debug)]
enum Around<'a> {
    DSpark(Box<DraftWeights<'a>>),
    DFly2(Box<FlyWeights<'a>>),
}

impl<'a> Around<'a> {
    /// The matrices every draft multiplies with, and those it reads a row at a time.
    fn weights_mut(&mut self) -> (Vec<&mut Weights<'a>>, Option<&mut Weights<'a>>) {
        match self {
            Self::DSpark(weights) => {
                let dense = vec![&mut weights.main, &mut weights.markov_head];
                (dense, Some(&mut weights.markov_embed))
            }
            Self::DFly2(weights) => {
                let c = &mut weights.correction;
                let dense = [
                    &mut weights.fusion.project,
                    &mut c.gate,
                    &mut c.up,
                    &mut c.down,
                ];
                let attention = [&mut c.q_a, &mut c.q_b, &mut c.kv, &mut c.block_gate];
                let dense =
                    (dense.into_iter().chain(attention).chain(&mut c.out_a)).chain([&mut c.out_b]);
                (dense.collect(), None)
            }
        }
    }
}

/// What a drafter keeps of a conversation between its passes.
#[derive(Debug)]
pub struct Kept {
    /// Each `DSpark` stage's window of main keys.
    windows: Option<Memory>,
    /// What the backbone last handed out, for `DFly2`.
    handed: Option<Handed>,
}

/// What the backbone handed out at the last token, as `DFly2` reads it.
#[derive(Clone, Debug)]
pub struct Handed {
    /// The row the head read.
    normed: Vec<f32>,
    /// Each target layer's picks.
    picks: Vec<Vec<usize>>,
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

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        match &mut self.windows {
            Some(windows) => windows.walk(next, walk),
            None => Ok(()),
        }
    }
}

/// A conversation as its drafter keeps it.
pub type DraftMemory = sequence::Sequence<Kept>;

/// What a pass hands a `DFly2` drafter at a token.
#[derive(Clone, Copy, Debug)]
pub struct Handout<'h> {
    /// The token's position.
    pub last: Position,
    /// The token's row as the head read it.
    pub normed: &'h [f32],
    /// The token's picks at the target layers.
    pub picks: &'h [Vec<usize>],
}

/// What a `DSpark` drafter reads of the tokens of a pass, for its windows.
#[derive(Debug)]
pub struct Read {
    /// The position of the first token.
    start: Position,
    tokens: TokenCount,
    rows: ReadRows,
}

impl Read {
    /// The positions of its tokens.
    #[must_use]
    pub(crate) fn positions(&self) -> Range<Position> {
        self.start..Position(self.start.0 + self.tokens.0)
    }
}

/// The rows of [`Read`], one a token.
#[derive(Debug)]
enum ReadRows {
    /// The tokens' inputs to the target layers.
    Host(Vec<f32>),
    /// Each stage's main keys, on the stages' card.
    Card(Vec<Buffer<f32>>),
}

/// A draft block: the tokens the stages guess after the token the backbone picked, as far as they
/// are read, the block's logits, and a score for each whose sigmoid is the chance the drafter gives
/// it; a block that ends early ends with the score of the first token not read.
#[derive(Debug)]
pub struct Draft {
    pub tokens: Vec<TokenId>,
    logits: Logits,
    pub confidence: Vec<f32>,
    /// What making the tokens after the first took, where each is scored once made; `DSpark` scores
    /// one before and makes those that are read, so there it is part of what reading them takes.
    further: Duration,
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
            Logits::Gpu(logits) => logits.to_vec().expect("the GPU gives the draft's logits"),
        }
    }
}

impl DraftSettings {
    /// Reads the settings of a `dflash` drafter for `backbone`.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] when a setting is missing, malformed or outside what the engine runs.
    pub fn from_metadata(metadata: &Metadata, backbone: &Config) -> Result<Self, ConfigError> {
        let general = Settings::new(metadata, "general", &[]);
        general.check(
            "architecture",
            general.string("architecture")? == ARCHITECTURE,
            "must be dflash",
        )?;
        let read = &Settings::new(metadata, ARCHITECTURE, &[]);
        let stages = read.size("block_count")?;
        let limits = |name| -> Result<Vec<f32>, ConfigError> {
            let limits = read.floats(name)?;
            read.check(
                name,
                limits.len() == stages,
                "must give every stage a limit",
            )?;
            Ok(limits)
        };
        let (limits, shared) = (limits("swiglu_clamp_exp")?, limits("swiglu_clamp_shexp")?);
        let windows = read.sizes("attention.compress_ratios")?;
        read.check(
            "attention.compress_ratios",
            windows.len() == stages && windows.iter().all(|ratio| *ratio == 0),
            "must make every stage a window layer",
        )?;
        let (kind, targets) = targets(read, backbone, stages)?;
        read.check(
            "embedding_length",
            read.size("embedding_length")? == backbone.dim,
            "must be the backbone's width",
        )?;
        let tokenizer = Settings::new(metadata, "tokenizer.ggml", &[]);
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
            attention: config::attention(read)?,
            rope: rope(read, kind, backbone)?,
            moe: config::moe(read)?,
            hyper: config::hyper(read)?,
            engram: None,
            layers: layers.collect(),
            ..backbone.clone()
        };
        // The stages attend each token of a block over all of the block's keys.
        read.honoured("attention.causal", Settings::bool, |causal| !causal)?;
        if kind == Kind::DFly2 {
            handed_keys(read, &stages.attention, backbone)?;
        }
        Ok(Self {
            kind,
            block: read.size("block_size")?,
            targets,
            noise: TokenId(tokenizer.integer("mask_token_id")?),
            stages,
        })
    }
}

/// Whether `layers` names each of its layers once, as a pass hands out what it taps of a layer once.
fn each_once(layers: &[usize]) -> bool {
    let mut before = layers.iter().enumerate();
    before.all(|(i, layer)| !layers[..i].contains(layer))
}

/// The kind of the drafter `read` describes, and the layers of `backbone` its `stages` stages read.
fn targets(
    read: &Settings,
    backbone: &Config,
    stages: usize,
) -> Result<(Kind, Vec<usize>), ConfigError> {
    let kind = match read.optional("kind", Settings::string)? {
        None => Kind::DSpark,
        Some("dfly2") => Kind::DFly2,
        Some(_) => return Err(read.invalid("kind", "is unsupported")),
    };
    let spark = kind == Kind::DSpark;
    for flag in ["sample_from_anchor", "has_confidence_head"] {
        let reason = if spark {
            "must be set"
        } else {
            "must be unset"
        };
        read.check(flag, read.bool(flag)? == spark, reason)?;
    }
    if spark {
        let targets = read.sizes("target_layers")?;
        read.check(
            "target_layers",
            !targets.is_empty()
                && targets.iter().all(|t| *t < backbone.layers.len())
                && each_once(&targets),
            "must name layers of the backbone, each once",
        )?;
        return Ok((kind, targets));
    }
    let targets = read.sizes("target_kv_layers")?;
    read.check(
        "target_index_layers",
        read.sizes("target_index_layers")? == targets,
        "must be the layers whose keys the stages read",
    )?;
    let compressed = |t: &usize| {
        (backbone.layers.get(*t))
            .is_some_and(|l| matches!(l.attention, config::Attention::Compressed { .. }))
    };
    read.check(
        "target_kv_layers",
        targets.len() == stages && targets.iter().all(compressed) && each_once(&targets),
        "must name a compressed layer of the backbone for each stage, each once",
    )?;
    Ok((kind, targets))
}

/// Checks that stages that attend by `attention` read the keys of `backbone` as its layers write,
/// hold and pick them.
fn handed_keys(
    read: &Settings,
    attention: &AttentionSizes,
    backbone: &Config,
) -> Result<(), ConfigError> {
    let AttentionSizes {
        head_dim, window, ..
    } = backbone.attention;
    let reason = "must be the backbone's, whose keys the stages read";
    read.check(
        "attention.key_length",
        attention.head_dim == head_dim,
        reason,
    )?;
    read.check(
        "attention.sliding_window",
        attention.window == window,
        reason,
    )?;
    let top_k = read.optional("attention.indexer.top_k", Settings::size)?;
    let picked = top_k.is_none_or(|top_k| top_k == backbone.indexer.top_k);
    read.check("attention.indexer.top_k", picked, reason)
}

/// How the stages rotate: [`Kind::DFly2`]'s as the compressed layers whose keys they read.
fn rope(read: &Settings, kind: Kind, backbone: &Config) -> Result<config::Rope, ConfigError> {
    let theta = read.float("rope.freq_base")?;
    Ok(match kind {
        Kind::DSpark => config::Rope {
            window_theta: theta,
            ..backbone.rope.clone()
        },
        Kind::DFly2 => config::Rope {
            window_theta: theta,
            compressed_theta: theta,
            yarn: config::yarn(read)?,
        },
    })
}

/// The vocabulary of the backbone in `files`: its head's rows.
///
/// # Panics
///
/// When the rows do not fit in `usize`.
#[must_use]
pub fn vocabulary(files: &ModelFiles) -> usize {
    let rows = files
        .tensor("output.weight")
        .map_or(0, |head| head.shape.dims()[1]);
    usize::try_from(rows).expect("vocabularies fit in usize")
}

impl<'a> Drafter<'a> {
    /// The drafter in `files` for the backbone `config`, whose vocabulary holds `vocab` tokens, alone
    /// on `card`, or in memory without one.
    ///
    /// # Errors
    ///
    /// As [`Drafter::load_among`].
    #[cfg(test)]
    pub fn load(
        files: &'a ModelFiles,
        backbone: &Config,
        vocab: usize,
        card: Option<&'a Gpu>,
    ) -> Result<Self, DraftError> {
        let places = Places::new(card, places::Settings::default())?;
        let drafter = Self::load_among(files, backbone, vocab, None, card, Arc::clone(&places))?;
        let mut plan = Plan::new(files);
        let placing = places.place(files, &mut plan, None)?;
        places.settle(placing, &mut plan.read()?)?;
        Ok(drafter)
    }

    /// The drafter in `files` for the backbone `config`, whose vocabulary holds `vocab` tokens: its
    /// dense weights on `card`, or else on the first GPU of `places`, or in memory without one. Its
    /// experts join `places`, and the drafter drafts once they are placed. On the first GPU of `places`
    /// it finds each draft by a rough copy of `head`, the backbone's, where given and not placed yet.
    ///
    /// # Errors
    ///
    /// [`DraftError`] when the settings or a tensor do not fit, or the weights cannot be read or
    /// placed.
    pub fn load_among(
        files: &'a ModelFiles,
        backbone: &Config,
        vocab: usize,
        head: Option<&Weights>,
        card: Option<&'a Gpu>,
        places: Arc<Places<'a>>,
    ) -> Result<Self, DraftError> {
        let card = card.or_else(|| places.layers_on());
        let settings = DraftSettings::from_metadata(files.metadata(), backbone)?;
        mixes_for_sublayers(files)?;
        let loader = Loader::new(files, settings.stages.clone());
        let mut stages = (0..settings.stages.layers.len())
            .map(|stage| Block::load(&loader, stage, None))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let row = backbone.layers.len();
        for stage in &mut stages {
            let runs = settings.runs(stage.layer);
            places.join(files, row + stage.layer, &mut stage.moe, runs);
        }
        let mut around = match settings.kind {
            Kind::DSpark => Around::DSpark(Box::new(loader.draft(settings.targets.len(), vocab)?)),
            Kind::DFly2 => Around::DFly2(Box::new(loader.fly()?)),
        };
        if let Some(card) = card {
            let routers = stages.iter_mut().map(|stage| stage.moe.router_mut());
            place_routers(files, card, routers, Cut::Rows)?;
            for stage in &mut stages {
                stage.mixers_on(card)?;
            }
        }
        let beside_head =
            card.filter(|&card| places.layers_on().is_some_and(|gpu| ptr::eq(gpu, card)));
        let rough = match (&around, beside_head, head) {
            (Around::DSpark(weights), Some(card), Some(head)) => {
                Rough::of(card, head, &weights.markov_head)?
            }
            _ => None,
        };
        let mut plan = Plan::new(files);
        let (dense, rows) = around.weights_mut();
        let dense = (dense.into_iter()).chain(stages.iter_mut().flat_map(Block::weights_mut));
        let dense = plan_weights(&mut plan, card, dense, Cut::Rows)?;
        let rows = plan_weights(&mut plan, None, rows, Cut::Rows)?;
        let mut read = plan.read()?;
        dense.settle(&mut read);
        rows.settle(&mut read);
        let on_card = match (&around, card) {
            (Around::DSpark(weights), Some(card)) => Some(OnCard::new(
                card,
                &stages,
                weights,
                rough,
                &settings.stages,
            )?),
            _ => None,
        };
        Ok(Self {
            settings,
            stages,
            around,
            card,
            on_card,
            places,
            row,
        })
    }

    /// The rows of its stages in a profile.
    fn rows(&self) -> Range<usize> {
        self.row..self.row + self.stages.len()
    }

    #[must_use]
    pub fn settings(&self) -> &DraftSettings {
        &self.settings
    }

    /// What the drafter keeps of a new sequence.
    ///
    /// # Panics
    ///
    /// When the backbone's context is longer than positions count.
    #[must_use]
    pub fn memory(&self) -> DraftMemory {
        let stages = &self.settings.stages;
        let kept = Kept {
            windows: (self.settings.kind == Kind::DSpark).then(|| Memory::new(stages)),
            handed: None,
        };
        let most = u32::try_from(stages.context).expect("positions fit in u32");
        DraftMemory::new(kept, TokenCount(most))
    }

    /// The GPU that holds what it keeps of a sequence, when one does.
    pub(crate) fn gpu(&self) -> Option<&Gpu> {
        (self.on_card.as_ref()).map(|card| card.stages.kernels.gpu)
    }

    /// What a pass hands out to the drafter for its last `tokens` tokens.
    #[must_use]
    pub fn taps(&self, tokens: usize) -> Taps<'_> {
        let targets = &self.settings.targets;
        match self.settings.kind {
            Kind::DSpark => Taps {
                layers: targets,
                tokens,
                gpu: self.gpu(),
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

    /// Keeps in `memory` what the backbone handed out at its last token.
    ///
    /// # Panics
    ///
    /// When the drafter is not [`Kind::DFly2`].
    pub fn keep(&self, handout: Handout, memory: &mut DraftMemory) {
        assert_eq!(self.settings.kind, Kind::DFly2, "a DFly2 drafter");
        memory.parts_mut().handed = Some(Handed {
            normed: handout.normed.to_vec(),
            picks: handout.picks.to_vec(),
        });
        memory.read_to(Position(handout.last.0 + 1));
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
        memory: &mut DraftMemory,
        plan: &payoff::Plan,
    ) -> Option<Draft> {
        let last = Position(sequence.next().0.checked_sub(1)?);
        if self.settings.kind == Kind::DSpark {
            (memory.make_room(self.gpu(), sequence.next())).expect("the card holds the windows");
            return Some(self.draft(model, anchor, last, memory, plan));
        }
        let handed = memory.parts().handed.as_ref();
        let handed = handed.filter(|_| memory.next() == sequence.next())?;
        Some(self.fly(model, sequence, anchor, handed, plan))
    }

    /// Reads the tokens from `start` on, whose inputs to the target layers `hidden` holds, for
    /// [`Drafter::remember`]: on a card the work is queued there.
    ///
    /// # Panics
    ///
    /// When `hidden` is not whole tokens, the drafter is not [`Kind::DSpark`], or a GPU fails.
    #[must_use]
    pub fn read_tokens(&self, hidden: Hidden, start: Position) -> Read {
        let Around::DSpark(weights) = &self.around else {
            panic!("a DSpark drafter");
        };
        let rows = if let Some(card) = &self.on_card {
            let keys = self.main_keys_on_card(card, weights, hidden, start);
            ReadRows::Card(keys.expect("the card makes the keys"))
        } else {
            ReadRows::Host(hidden.on_host().expect("the GPU hands its rows over"))
        };
        let tokens = match &rows {
            ReadRows::Host(hidden) => hidden.len() / weights.main.cols(),
            ReadRows::Card(keys) => keys[0].len() / self.settings.stages.attention.head_dim,
        };
        Read {
            start,
            tokens: TokenCount::of(tokens),
            rows,
        }
    }

    /// Writes into each stage's window of `memory` the main keys of the tokens of `read` at
    /// `positions`.
    ///
    /// # Panics
    ///
    /// When `read` lacks one of them, `memory` is not this drafter's, or the card fails.
    pub fn remember(&self, read: &Read, positions: Range<Position>, memory: &mut DraftMemory) {
        let Around::DSpark(weights) = &self.around else {
            panic!("a DSpark drafter");
        };
        let start = positions.start;
        let row = |at: Position| (at.0 - read.start.0) as usize;
        let rows = row(start)..row(positions.end);
        assert!(rows.end <= read.tokens.0 as usize, "tokens that were read");
        (memory.make_room(self.gpu(), positions.end)).expect("the card holds the windows");
        memory.read_to(positions.end);
        let windows = memory.parts_mut().windows.as_mut();
        let windows = windows.expect("a DSpark drafter's memory");
        match &read.rows {
            ReadRows::Host(hidden) => {
                let width = weights.main.cols();
                let hidden = &hidden[rows.start * width..rows.end * width];
                self.remember_in_memory(weights, hidden, start, windows);
            }
            ReadRows::Card(keys) => {
                let card = self.on_card.as_ref().expect("the card of the keys");
                let width = self.settings.stages.attention.head_dim;
                for (stage, keys) in self.stages.iter().zip(keys) {
                    let keys = keys.slice(rows.start * width..rows.end * width);
                    (stage.attention)
                        .store_on_gpu(&card.stages.kernels, &keys, start, windows)
                        .expect("the card keeps the windows");
                }
            }
        }
    }

    /// Writes into each stage's window the main keys of the tokens from `start` on, whose inputs to
    /// the target layers `hidden` holds, multiplied in memory.
    fn remember_in_memory(
        &self,
        weights: &DraftWeights,
        hidden: &[f32],
        start: Position,
        windows: &mut Memory,
    ) {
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

    /// Each stage's main keys of the tokens from `start` on, whose inputs to the target layers
    /// `hidden` holds, queued on the card.
    fn main_keys_on_card(
        &self,
        card: &OnCard,
        weights: &DraftWeights,
        hidden: Hidden,
        start: Position,
    ) -> Result<Vec<Buffer<f32>>, GpuError> {
        let OnGpu {
            kernels,
            attention,
            eps,
            ..
        } = &card.stages;
        let gpu = kernels.gpu;
        let mut x = weights.main.apply_on_gpu(gpu, &hidden.on_gpu(gpu)?)?;
        // TODO: norm up to 16 tokens in parts, with int8 rows for all stages: 4.1 us for 7.0 (A40), 3.8 for 5.8 (2080 Ti).
        (kernels.rows).norm_rows(&mut x, &Norm::as_host(&card.main_norm, *eps))?;
        let mut rotations = GpuTables::default();
        (self.stages.iter().zip(attention))
            .map(|(stage, vectors)| {
                (stage.attention).main_keys_on_gpu(kernels, vectors, &x, start, &mut rotations)
            })
            .collect()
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
        plan: &payoff::Plan,
    ) -> Draft {
        let Around::DSpark(weights) = &self.around else {
            panic!("a DSpark drafter");
        };
        let windows = memory.parts().windows.as_ref();
        let windows = windows.expect("a DSpark drafter's memory");
        if let Some(card) = &self.on_card {
            let drafted = self.draft_on_card(card, model, weights, anchor, last, windows, plan);
            return drafted.expect("the card drafts");
        }
        let mut stream = self.anchored(model, anchor);
        let attend = |stage: &Block, x: &[f32], out: &mut [f32]| {
            stage.attention.draft(x, last, windows, out);
        };
        let (x, normed) = self.staged(&mut stream, &weights.norm, attend);
        let mut logits = vec![0.0; self.settings.block * model.vocab()];
        model.head.apply(&normed, &mut logits);
        markov(weights, anchor, &x, logits, plan)
    }

    /// [`Drafter::draft`] over `windows` on `card`: the stages run there in one queue,
    /// which the host waits on for each stage's routes alone, and where the backbone's head is there
    /// too, the picks.
    #[expect(
        clippy::too_many_arguments,
        reason = "the card and the model, then what is drafted after and how far"
    )]
    fn draft_on_card(
        &self,
        card: &OnCard<'a>,
        model: &Model,
        weights: &DraftWeights,
        anchor: TokenId,
        last: Position,
        windows: &Memory,
        plan: &payoff::Plan,
    ) -> Result<Draft, GpuError> {
        let on_gpu = &card.stages;
        let (kernels, gpu) = (&on_gpu.kernels, on_gpu.kernels.gpu);
        let mut held = (self.places).pass(Some(gpu), self.rows(), self.settings.block, None)?;
        // SAFETY: a draft reads copies of experts once their markers are reached, and copies only
        // into slots.
        let _untracked = unsafe { gpu.untracked() };
        let (mut streams, last) =
            self.staged_on_card(model, on_gpu, anchor, last, windows, &mut held)?;
        let (output, c) = (last.output.as_deref(), &last.coefficients);
        let (norm, eps) = (&on_gpu.norm, on_gpu.eps);
        let normed = expand_and_collapse(kernels, output, &mut streams, c, norm, eps)?;
        // The head runs while the streams come back.
        let (streams, coefficients) = (gpu.queue_download(&streams)?, gpu.queue_download(c)?);
        let scores = Scores::of(
            &kernels.rows,
            card.rough.as_ref(),
            &weights.markov_head,
            &model.head,
            &normed,
        )?;
        held.end()?;
        let (streams, coefficients) = (streams.values()?, coefficients.values()?);
        let dim = self.settings.stages.dim;
        let mut x = vec![0.0; self.settings.block * dim];
        let (coefficients, _) = coefficients.as_chunks::<COEFFICIENTS>();
        let tokens = streams.chunks_exact(COPIES * dim).zip(coefficients);
        for ((token, coefficients), x) in tokens.zip(x.chunks_exact_mut(dim)) {
            collapse(token, &coefficients[..COPIES], x);
        }
        if let Some(scores) = scores {
            return markov_on_gpu(weights, &kernels.rows, anchor, &x, scores, plan);
        }
        let mut logits = vec![0.0; self.settings.block * model.vocab()];
        model.head.apply(&gpu.download(&normed)?, &mut logits);
        Ok(markov(weights, anchor, &x, logits, plan))
    }

    /// Runs the block of `anchor` through the stages on the GPU of `on_gpu`, each attending over
    /// its window of `windows` up to `last`; gives the streams there and what is still to be added to
    /// them.
    fn staged_on_card(
        &self,
        model: &Model,
        on_gpu: &OnGpu<'a>,
        anchor: TokenId,
        last: Position,
        windows: &Memory,
        held: &mut Held<'_, 'a>,
    ) -> Result<(Buffer<f32>, Pending), GpuError> {
        let (kernels, gpu) = (&on_gpu.kernels, on_gpu.kernels.gpu);
        let tokens = self.settings.block;
        let ring = Ring::reaching(TokenCount::of(self.settings.stages.attention.window));
        let block = DraftBlock::new(gpu, last, tokens, ring)?;
        let streams = model.streams_on_gpu(kernels, self.block(anchor)[..].into())?;
        let last = Pending {
            output: None,
            coefficients: gpu.upload(&first_alone(tokens, COEFFICIENTS))?,
        };
        let mut staged = Staged {
            stages: &self.stages,
            on_gpu,
            windows,
            tokens,
            block,
            streams,
            last,
        };
        let captures = tokens <= STEP_TOKENS && gpu.captures();
        let mut graphs = captures.then(|| on_gpu.graphs.of(tokens));
        let mut looked_up = LookedUp::new(gpu, held.lane(), []);
        pass::run(
            gpu,
            &mut staged,
            &mut looked_up,
            held,
            graphs.as_deref_mut(),
        )?;
        Ok((staged.streams, staged.last))
    }

    /// The block `DFly2` drafts from `anchor`, the token the backbone picked after the last
    /// position `sequence` holds, from what the backbone `handed` out there, as far as a step of
    /// `plan` goes.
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
        handed: &Handed,
        plan: &payoff::Plan,
    ) -> Draft {
        let Around::DFly2(weights) = &self.around else {
            panic!("a DFly2 drafter");
        };
        let config = &self.settings.stages;
        let (dim, head_dim) = (config.dim, config.attention.head_dim);
        let last = Position(sequence.next().0.checked_sub(1).expect("a token held"));
        let mut stream = self.anchored(model, anchor);
        let fused = (weights.fusion).fused(&stream[..dim], &handed.normed, config.norm_eps);
        for copy in stream[..config.hyper.copies * dim].chunks_exact_mut(dim) {
            for (x, fused) in copy.iter_mut().zip(&fused) {
                *x += fused;
            }
        }
        let contexts: Vec<Vec<f32>> = (self.settings.targets.iter().zip(&handed.picks))
            .map(|(layer, picks)| model.keys_read(sequence, *layer, picks))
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
        let (_, normed) = self.staged(&mut stream, &weights.norm, attend);
        let context = keys.last().expect("stages");
        let start = Position(last.0 + 1);
        (weights.correction).pick(model, config, &normed, context, (anchor, start), plan)
    }

    /// The tokens of a block: `anchor`, then the mask in each other place.
    fn block(&self, anchor: TokenId) -> Vec<TokenId> {
        let mut ids = vec![self.settings.noise; self.settings.block];
        ids[0] = anchor;
        ids
    }

    /// The stream of a block's tokens.
    fn anchored(&self, model: &Model, anchor: TokenId) -> Vec<f32> {
        model.embedded(self.block(anchor)[..].into())
    }

    /// Runs `stream` through the stages, each attending by `attend`, their experts where they lie;
    /// gives the rows they collapse to, and those rows normed by `norm`.
    fn staged(
        &self,
        stream: &mut [f32],
        norm: &[f32],
        mut attend: impl FnMut(&Block, &[f32], &mut [f32]),
    ) -> (Vec<f32>, Vec<f32>) {
        let config = &self.settings.stages;
        let (block, copies, dim) = (self.settings.block, config.hyper.copies, config.dim);
        let held = self.places.pass(self.card, self.rows(), block, None);
        let mut held = held.expect("the places run the experts");
        let mut pre = first_alone(block, copies);
        for stage in &self.stages {
            let attend = |x: &[f32], out: &mut [f32]| attend(stage, x, out);
            pre = stage.around(stream, &pre, config, attend, &mut held);
        }
        held.end().expect("the places move the experts");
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

/// A block on its way through a drafter's `stages` on the GPU of `on_gpu`.
struct Staged<'p, 'a> {
    stages: &'p [Block<'a>],
    on_gpu: &'p OnGpu<'a>,
    /// The keys of the tokens before it, by stage.
    windows: &'p Memory,
    tokens: usize,
    block: DraftBlock,
    /// Its tokens' streams, and what the stage before has still to add to them.
    streams: Buffer<f32>,
    last: Pending,
}

impl<'a> Layers<'a> for Staged<'_, 'a> {
    type Started = Started<'a>;

    fn count(&self) -> usize {
        self.stages.len()
    }

    fn moe(&self, stage: usize) -> &Moe<'a> {
        &self.stages[stage].moe
    }

    fn reach(&self, _: usize) -> Reach {
        Reach {
            tokens: self.tokens,
            experts: self.tokens,
        }
    }

    /// Each sublayer runs beside the mix of its streams.
    fn within_a_fork(&self) -> bool {
        true
    }

    fn ready(&mut self, _: usize, _: &mut LookedUp) -> Result<(), GpuError> {
        Ok(())
    }

    fn start(
        &mut self,
        stage: usize,
        after: Option<&Started<'a>>,
        held: &mut Held<'_, 'a>,
    ) -> Result<Started<'a>, GpuError> {
        let (stage, on_gpu) = (&self.stages[stage], self.on_gpu);
        let (output, coefficients) = match after {
            Some(after) => {
                let output = after.experts.output();
                let output = output.expect("the shared expert of a few tokens");
                (Some(&**output), &after.mixes)
            }
            None => (self.last.output.as_deref(), &self.last.coefficients),
        };
        let (kernels, vectors) = (&on_gpu.kernels, &on_gpu.attention[stage.layer]);
        let (block, windows) = (&mut self.block, self.windows);
        let attend =
            |x: Tokens| (stage.attention).draft_on_gpu(kernels, vectors, x, block, windows);
        stage.start_around(
            on_gpu,
            &mut self.streams,
            output,
            coefficients,
            attend,
            held,
        )
    }

    fn finish(
        &mut self,
        stage: usize,
        started: Started<'a>,
        held: &mut Held<'_, 'a>,
    ) -> Result<(), GpuError> {
        self.last = self.stages[stage].finish_on_gpu(started, held)?;
        Ok(())
    }

    fn keep(&mut self, _: usize) -> Result<(), GpuError> {
        unreachable!("every stage runs the whole block")
    }
}

/// Whether a step of `plan` reads the last of the drafts of these scores.
fn reads_last(plan: &payoff::Plan, confidence: &[f32]) -> bool {
    plan.reads(&decode::chances(confidence)) == confidence.len()
}

/// The logits of a block on the card that drafts it, a row a token, before their Markov biases.
struct Scores<'m> {
    logits: Buffer<f32>,
    /// What tells the likeliest of a row, where the logits are rough.
    exact: Option<Exact<'m>>,
}

/// The matrices whose products sum to the logits of a block's tokens, for those of a token's
/// candidates.
struct Exact<'m> {
    /// The Markov head in two bits.
    rough_markov: &'m RoughHead,
    markov: Summand<'m>,
    output: Summand<'m>,
    /// What the backbone's head reads, a row a token.
    normed: &'m Buffer<f32>,
    /// A change to the head, with room for its rows of the candidates.
    change: Option<(Lowered, GpuMatrix)>,
}

/// A matrix, with room for its rows of a token's candidates.
struct Summand<'m> {
    all: &'m GpuMatrix,
    rows: GpuMatrix,
}

impl<'m> Scores<'m> {
    /// Those of the backbone's `head` for the rows `normed`: rough where `rough` is given and the GPU
    /// holds the matrices; none where it does not hold the head.
    fn of(
        kernels: &RowKernels,
        rough: Option<&'m Rough>,
        markov: &'m Weights,
        head: &'m Weights,
        normed: &'m Buffer<f32>,
    ) -> Result<Option<Self>, GpuError> {
        let gpu = kernels.gpu;
        let (weights, change) = head.change_on(gpu);
        let on_gpu = rough.zip(weights.matrix_on(gpu)).zip(markov.matrix_on(gpu));
        let Some(((rough, output), markov)) = on_gpu else {
            let logits = (head.is_on(gpu)).then(|| head.apply_on_gpu(gpu, normed));
            return Ok(logits.transpose()?.map(|logits| Self {
                logits,
                exact: None,
            }));
        };
        let Scored { logits, change } = rough.head.score(kernels, change, normed.into())?;
        let named = candidates(rough.head.ids());
        let room = |matrix: &GpuMatrix| gpu.gathered_rows(matrix, &[], named);
        let summand = |all| {
            Ok::<_, GpuError>(Summand {
                all,
                rows: room(all)?,
            })
        };
        let change = change.map(|change| {
            let rows = room(&change.first)?;
            Ok::<_, GpuError>((change, rows))
        });
        Ok(Some(Self {
            logits,
            exact: Some(Exact {
                rough_markov: &rough.markov,
                markov: summand(markov)?,
                output: summand(output)?,
                normed,
                change: change.transpose()?,
            }),
        }))
    }
}

impl Exact<'_> {
    /// The likeliest token of row `at` of the block's rough `logits`, with the bias that `previous`, the
    /// Markov row of the token before, gives it.
    fn likeliest(
        &mut self,
        kernels: &RowKernels,
        logits: &Slice<f32>,
        at: usize,
        previous: &Buffer<f32>,
    ) -> Result<TokenId, GpuError> {
        let gpu = kernels.gpu;
        let row = |rows: &Slice<f32>, width: usize| {
            // SAFETY: the copy writes every value.
            let mut row = unsafe { gpu.unwritten::<f32>(width) }?;
            let from = rows.slice(at * width..(at + 1) * width);
            gpu.copy_into(&from, &mut row.slice_mut(..))?;
            Ok::<_, GpuError>(row)
        };
        let mut summed = row(logits, self.output.all.rows())?;
        let bias = self.rough_markov.apply(gpu, previous.into())?;
        kernels.add(&mut summed, &bias)?;
        let normed = row(self.normed, self.output.all.cols())?;
        let output = Named {
            first: self.output.all,
            rows: &mut self.output.rows,
            x: Tokens::Floats(&normed),
        };
        let markov = Named {
            first: self.markov.all,
            rows: &mut self.markov.rows,
            x: previous.into(),
        };
        let low = (self.change.as_ref()).map(|(change, _)| row(&change.x, change.first.cols()));
        let low = low.transpose()?;
        let change = self.change.as_mut().zip(low.as_ref());
        let change = change.map(|((change, rows), low)| Named {
            first: &change.first,
            rows,
            x: Tokens::Floats(low),
        });
        // TODO: capture a pick while the one before is awaited, its products beside each other: 25 us less for two drafts (A40).
        let parts = [output, markov].into_iter().chain(change);
        Ok(rough_head::likeliest(kernels, &summed, parts)?.token)
    }
}

/// Scores each token of a block in turn from the stages' output `x` and the token before, the
/// first's `anchor`, and picks it from its `logits` with that token's Markov bias, up to the first
/// that a step of `plan` does not read.
// TODO: find each token by a rough head here too, once a drafter runs without a card or beside another.
fn markov(
    weights: &DraftWeights,
    anchor: TokenId,
    x: &[f32],
    mut logits: Vec<f32>,
    plan: &payoff::Plan,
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
        further: Duration::ZERO,
    }
}

/// As [`markov`], on the GPU of `kernels`, which holds the `scores` and the Markov head: each
/// token's pick alone comes back.
fn markov_on_gpu(
    weights: &DraftWeights,
    kernels: &RowKernels,
    anchor: TokenId,
    x: &[f32],
    scores: Scores<'_>,
    plan: &payoff::Plan,
) -> Result<Draft, GpuError> {
    let Scores {
        mut logits,
        mut exact,
    } = scores;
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
        let embedded = gpu.upload(&joined[dim..])?;
        previous = if let Some(exact) = &mut exact {
            exact.likeliest(kernels, &logits, i, &embedded)?
        } else {
            let mut row = logits.slice_mut(i * vocab..(i + 1) * vocab);
            let bias = markov_head.apply_on_gpu(gpu, &embedded)?;
            kernels.likeliest(&mut row, 1, Some(&bias))?[0]
        };
        tokens.push(previous);
    }
    Ok(Draft {
        tokens,
        logits: Logits::Gpu(logits),
        confidence,
        further: Duration::ZERO,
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
