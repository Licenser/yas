//! Command-line options.

#[cfg(test)]
mod tests;
mod tuned;

use crate::api::ApiKey;
use crate::attention::kept::Precision;
use crate::catalog::{Catalogs, Source, SourceError, Sources};
use crate::cli::tuned::Tuned;
use crate::config::{self, Kept};
use crate::download::Hub;
use crate::engine::{Slots, name};
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, Held, Ordinal, OwnKernels};
use crate::installed::{Entry, Family, Installed, InstalledError, LoraEntry, ModelName};
use crate::lora;
use crate::losses::{Nats, Steered};
use crate::model::asked::{
    Asked, DraftSource, Drafts, FreeVram, MaxContext, Named, Roundings, Steers,
};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::env;
use std::ffi::OsString;
use std::io::{self, ErrorKind};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// An LLM inference server with an OpenAI-compatible API.
#[derive(Debug, Parser)]
#[command(version)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

/// Where a command's settings come from beside the command line.
#[derive(Clone, Debug, Args)]
pub struct Settings {
    /// A TOML file of options by their names, such as `port = 4242`, for what neither the command line nor the
    /// environment sets; by default `~/.config/yas/config.toml`, if it is there.
    #[arg(long, env = "YAS_CONFIG", value_name = "FILE")]
    config: Option<PathBuf>,
}

/// Where downloads go.
#[derive(Clone, Debug, Args)]
pub struct Cache {
    /// The folder to download to, which Hugging Face's tools share; by default theirs, `hub` in `HF_HOME` or in
    /// `~/.cache/huggingface`
    #[arg(long, env = "HF_HUB_CACHE", value_name = "FOLDER")]
    hub_cache: Option<PathBuf>,
}

impl Cache {
    /// Hugging Face with the files in this folder, unless there is neither one nor a home folder.
    #[must_use]
    pub fn hub(&self) -> Option<Hub> {
        Hub::of_user(self.hub_cache.clone())
    }
}

/// Which catalogs to go by.
#[derive(Clone, Debug, Args)]
pub struct CatalogOptions {
    /// Another catalog beside yas's own, by a name and its web address or file, such as local=catalog.toml; in the
    /// settings, a line of the section [catalogs]. What it has is called <name>.<family>.<model>. One called yas goes
    /// in place of yas's own.
    #[arg(long = "catalog", env = "YAS_CATALOG", value_name = "NAME=PLACE")]
    catalogs: Vec<Source>,
}

impl CatalogOptions {
    /// Where the catalogs are.
    ///
    /// # Errors
    ///
    /// [`SourceError`] when two have one name.
    pub fn sources(&self) -> Result<Sources, SourceError> {
        Sources::new(self.catalogs.clone())
    }
}

/// The models to time kernels for.
#[derive(Debug, Args)]
pub struct Tuning {
    #[command(flatten)]
    settings: Settings,

    /// The name of an installed model, or a model's file; every installed model when none is given.
    model: Option<PathBuf>,

    #[command(flatten)]
    options: ModelOptions,

    /// The most that --with-scissors may cost where it steers picks to the experts on the GPUs, in nats: how much more
    /// the tokens that the model would write without that surprise it, on average. At 0.1 their chances are about 10%
    /// smaller. Bonuses are tried from 0.1 up while each is at least 2% faster than the one before, and the last within
    /// the limit is kept; with --expert-bonus that one alone is tried.
    #[arg(
        long,
        env = "YAS_LOSS_LIMIT",
        value_name = "NATS",
        default_value = "0.1"
    )]
    loss_limit: Nats,
}

/// The models to measure a machine with, and where to write what comes of it.
#[derive(Debug, Args)]
pub struct Profiling {
    #[command(flatten)]
    settings: Settings,

    /// The name of an installed model, or a model's file. `--thorough` takes several, the most important first, and
    /// none to time the kernels by themselves alone.
    #[arg(value_name = "MODEL", required_unless_present = "thorough")]
    models: Vec<PathBuf>,

    /// Measures for some hours instead of minutes: also each of yas's kernels by itself, the card's basic speeds, and
    /// each model with yas's settings at other values. Writes a report and every single time into a folder, the parts
    /// that tell the most first. The same command goes on where a run was stopped, and tries again what failed. Needs
    /// an NVIDIA or AMD card, and measures one: the roomiest, or the one that `--gpu` names. What the parts print goes
    /// into a file beside the folder, which can hold paths.
    #[arg(
        long,
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL"
    )]
    thorough: bool,

    /// Where to write to: a file that is not there yet, `yas-profile.json` when none is given, or with `--thorough` a
    /// folder, `yas-profile` when none is given.
    #[arg(long, value_name = "PATH")]
    output: Option<PathBuf>,

    /// The program of yas's tests for `--thorough` to run on the card, as `cargo test --release --lib --no-run` builds
    /// it; `yas-tests` in the folder of yas when none is given, if it is there.
    #[arg(long, value_name = "PROGRAM", hide = true)]
    tests: Option<PathBuf>,

    /// The part of `--thorough` to do alone, by the name of its file.
    #[arg(long, value_name = "FILE", hide = true)]
    part: Option<PathBuf>,

    #[command(flatten)]
    options: ModelOptions,
}

/// How the server listens, and the model it runs.
#[derive(Debug, Args)]
pub struct Serving {
    #[command(flatten)]
    settings: Settings,

    /// The name of an installed model, or a model's file in GGUF or a container of Strata, Aether or Basalt, its
    /// first part when it is split; the server answers with a model only when one is given.
    #[arg(env = "YAS_MODEL")]
    model: Option<PathBuf>,

    /// IP address to listen on; 0.0.0.0 lets other machines connect.
    #[arg(long, env = "YAS_HOST", default_value_t = IpAddr::V4(Ipv4Addr::LOCALHOST))]
    host: IpAddr,

    /// Port to listen on.
    #[arg(long, env = "YAS_PORT", default_value_t = 4242)]
    port: u16,

    /// API key clients must send as a Bearer token; when unset, every request is served.
    #[arg(long, env = "YAS_API_KEY", hide_env_values = true)]
    api_key: Option<ApiKey>,

    #[command(flatten)]
    options: ModelOptions,

    #[command(flatten)]
    cache: Cache,

    #[command(flatten)]
    catalogs: CatalogOptions,

    /// A directory to serve the GUI's files from, in place of those built into the binary.
    #[arg(long, env = "YAS_GUI")]
    gui: Option<PathBuf>,

    /// A file to append a line of JSON to for each answered request: its prompt, how many of its
    /// tokens the model held, its answer and its timing.
    #[arg(long, env = "YAS_LOG")]
    log: Option<PathBuf>,
}

/// What to do.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Serves a model.
    Run(Box<Serving>),
    /// Times the ways that a model's work can take on its GPUs, in kernels alone and in passes of the model, and keeps
    /// the soonest in the settings, so that `yas run`, which otherwise times them once between a model's first answers,
    /// starts with them. Takes the options of `yas run` that change which kernels run. With --with-scissors it also looks
    /// for faster ways that change the model's answers, and `yas run` then runs the model in those that it keeps, until
    /// it is tuned with --with-scissors=none. Best with nothing else on the GPUs.
    Tune(Box<Tuning>),
    /// Measures this machine with a model on it and writes what it finds to a file, which helps to make yas faster on
    /// machines like it: hardware, sizes, options, times, the GPUs' clocks, power and temperature, and the answers to
    /// questions of yas's own, but none of your prompts or answers, and no paths or names of users. yas sends the file
    /// nowhere and leaves the settings as they are. Takes the options of `yas run` that change its speed. Best with
    /// nothing else running. With `--thorough` it measures for some hours and takes several models.
    Profile(Box<Profiling>),
    #[command(flatten)]
    Manage(Manage),
}

/// What to do with the installed models and LoRAs.
#[derive(Clone, Debug, Subcommand)]
pub enum Manage {
    /// Installs a model on this machine under a name, by which `yas run` starts it, or with --for a LoRA, by whose
    /// name `yas run --lora` adds it to a model of its family.
    Add {
        name: ModelName,
        /// The model's file, in GGUF or a container of Strata, Aether or Basalt, its first part when it is split.
        #[arg(long, required_unless_present = "lora_family")]
        model: Option<PathBuf>,
        #[command(flatten)]
        parts: Box<Parts>,
        /// What the model is a version of, such as "Qwen4 35B"; the versions share their LoRAs. Without it, what
        /// `yas catalog` has the model under, or else the family there whose architecture and sizes it has.
        #[arg(long)]
        family: Option<Family>,
        /// The family of installed models that the LoRA of --lora is for, which installs it by itself.
        #[arg(
            long = "for",
            value_name = "FAMILY",
            requires = "lora",
            conflicts_with_all = ["model", "tables", "chat_template", "drafter", "mmproj", "family"]
        )]
        lora_family: Option<Family>,
    },
    /// Forgets an installed model or LoRA, whose files stay.
    Remove { name: ModelName },
    /// Lists the installed models and LoRAs.
    Models,
    /// Installs the models found in a folder and those within it, each with the drafter and tables there that go with
    /// it. A model of the catalog goes by its name there, any other by its file's. One that is installed already stays
    /// as it is, but gets a drafter if nothing drafts for it, and a family if it has none and one of the catalog has
    /// its architecture and sizes.
    Discover {
        /// The folder to look in; by default that of --model-folder.
        folder: Option<PathBuf>,
        /// The folder that your models are in, for when none is named; by default that of downloads.
        #[arg(long, env = "YAS_MODEL_FOLDER", value_name = "FOLDER")]
        model_folder: Option<PathBuf>,
        #[command(flatten)]
        cache: Cache,
        #[command(flatten)]
        catalogs: CatalogOptions,
        #[command(flatten)]
        settings: Settings,
    },
    /// Lists the models and LoRAs that were tested with yas, by the names that `yas install` takes.
    Catalog {
        #[command(flatten)]
        catalogs: CatalogOptions,
        #[command(flatten)]
        settings: Settings,
    },
    /// Downloads a model or LoRA of a catalog, with all it runs with, and installs it under its name there.
    Install {
        /// Its name in `yas catalog`, such as mistral-5-nano.compact
        name: ModelName,
        #[command(flatten)]
        cache: Cache,
        #[command(flatten)]
        catalogs: CatalogOptions,
        #[command(flatten)]
        settings: Settings,
    },
}

/// The files a model runs with beside its own, which an installed model has by its name.
#[derive(Clone, Debug, Default, Args)]
pub struct Parts {
    /// GGUF files that add to the model's, such as its Engram tables.
    #[arg(long, env = "YAS_TABLES", value_delimiter = ',')]
    tables: Vec<PathBuf>,

    /// LoRAs whose changes to the model apply to every request, each a GGUF file or an installed one's name, with
    /// :<scale> after it to apply them that many times over in place of the installed scale; several add up.
    #[arg(long, env = "YAS_LORA", value_delimiter = ',')]
    lora: Vec<LoraArg>,

    /// A Jinja file to write prompts with, in place of the model's own chat template.
    #[arg(long, env = "YAS_CHAT_TEMPLATE")]
    chat_template: Option<PathBuf>,

    /// A drafter's file, whose drafts of the tokens to come the model reads ahead; for Qwen4 and
    /// Mistral 5 one with the model's next-token layer, for Qwen4 a `DFlash 2` drafter's too. A model's file
    /// stands for the drafter in it. Without one, a model drafts with that layer or the drafter in its own
    /// file, where it holds one.
    #[arg(long, env = "YAS_DRAFTER")]
    drafter: Option<PathBuf>,

    /// The file of the model's image encoder, by which requests can show it pictures; without it that in the
    /// model's own file, where it holds one. It takes memory only while pictures come.
    #[arg(long, env = "YAS_MMPROJ")]
    mmproj: Option<PathBuf>,
}

/// A LoRA on the command line.
#[derive(Clone, Debug, PartialEq)]
struct LoraArg {
    /// Its file, or the name of an installed one.
    path: PathBuf,
    scale: Option<f32>,
}

impl FromStr for LoraArg {
    type Err = Infallible;

    /// A path, or one with `:` and a scale after it.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let scaled = text.rsplit_once(':').and_then(|(path, scale)| {
            let scale = scale.parse().ok().filter(|scale: &f32| scale.is_finite())?;
            (!path.is_empty()).then_some((path, scale))
        });
        Ok(Self {
            path: scaled.map_or(text, |(path, _)| path).into(),
            scale: scaled.map(|(_, scale)| scale),
        })
    }
}

impl From<lora::Source> for LoraArg {
    fn from(lora::Source { path, scale }: lora::Source) -> Self {
        Self {
            path,
            scale: Some(scale),
        }
    }
}

impl From<LoraArg> for lora::Source {
    fn from(LoraArg { path, scale }: LoraArg) -> Self {
        Self {
            path,
            scale: scale.unwrap_or_else(lora::once),
        }
    }
}

/// The LoRAs of the command line that `loras` stand for.
fn args(loras: Vec<lora::Source>) -> Vec<LoraArg> {
    loras.into_iter().map(LoraArg::from).collect()
}

/// What NVIDIA's cards from Ada on and AMD's of RDNA 4 do by kernels written for them.
#[derive(Clone, Copy, Debug, Args)]
struct NewerCardsOptions {
    /// Turns off the kernels written for NVIDIA's Ada cards alone (the 40 series), which then run those that they
    /// share with the 30 series. They are untested on such a card: should DeepSeek-V4.1, or any model with
    /// --with-scissors=fp8, answer wrongly or fail to load on one, try this option and please report it.
    // TODO: drop the option once the tests and `yas profile` have run on an Ada card.
    #[arg(
        long,
        env = "YAS_NO_ADA",
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL"
    )]
    no_ada: bool,

    /// Turns off the kernels written for NVIDIA's Blackwell cards alone (the 50 series), which then run those that they
    /// share with the 30 series. They are untested on such a card: should a model answer wrongly or fail to load on one,
    /// try this option and please report it.
    // TODO: drop the option once the tests and `yas profile` have run on a Blackwell card.
    #[arg(
        long,
        env = "YAS_NO_BLACKWELL",
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL"
    )]
    no_blackwell: bool,

    /// Turns off the kernels written for AMD's RDNA 4 cards alone (the RX 9000 series), which then run those that they
    /// share with the RX 7000 series. They are untested on such a card: should DeepSeek-V4.1, or any model with
    /// --with-scissors=fp8, answer wrongly or fail to load on one, try this option and please report it.
    // TODO: drop the option once the tests and `yas profile` have run on an RDNA 4 card.
    #[arg(
        long,
        env = "YAS_NO_RDNA4",
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL"
    )]
    no_rdna4: bool,
}

impl NewerCardsOptions {
    /// Which cards run the kernels written for them alone.
    fn own_kernels(self) -> OwnKernels {
        OwnKernels {
            ada: !self.no_ada,
            blackwell: !self.no_blackwell,
            rdna4: !self.no_rdna4,
        }
    }
}

/// A way to answer faster that can change the answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Scissors {
    /// Every way below.
    All,
    /// No way, whatever the settings or the environment allow.
    None,
    /// Multiplies passes of 96 to 1,023 tokens with f16 and BF16 matrices in f16 where that is faster than f32, as longer
    /// passes always do (from 512 tokens on NVIDIA's 20 series). Prompts of that length are read a few percent sooner;
    /// the products change by up to about 0.2% of their mean size. Long prompts through an Aether file's experts add up
    /// in f16 too, on a card that yas times sooner so. The CPU and OpenCL's GPUs keep f32.
    F16,
    /// Rounds matrices and tokens to 8-bit floats (FP8) where yas would multiply them in f16, on an Ada or Blackwell card:
    /// for passes of 1,024 tokens and more, and with `f16` from 96 on. So do the experts of an Aether file for prompts,
    /// where yas times that sooner, and on a Blackwell card those in MXFP8 and MXFP4. The products change by about 4% of
    /// their usual size on an Ada card, 3% where the file holds FP8 (MXFP8), against 0.03% in f16.
    Fp8,
    /// Multiplies the hyper-connections of an Aether or Basalt file in the copies rounded to 8 bits that it holds, with
    /// tokens rounded to 8 bits too. Without it Aether's run in BF16, and Basalt's in those copies with tokens in f32,
    /// as in Basalt.
    Connections,
    /// Steers the picks of an answer's tokens to the experts on the GPUs, as --expert-bonus does, by the bonus that
    /// `yas tune --with-scissors` found for the model, or else by the one that the catalog has for it. The model then
    /// computes with other experts than it would pick, which is faster where memory holds the others.
    Experts,
}

/// Options that each allow one way of `--with-scissors`.
// TODO: drop them in the version after the next.
#[derive(Clone, Copy, Debug, Args)]
struct SingleScissors {
    /// `--with-scissors=f16`.
    #[arg(
        long,
        env = "YAS_F16_PRODUCTS",
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL",
        hide = true
    )]
    f16_products: bool,

    /// `--with-scissors=fp8`.
    #[arg(
        long,
        env = "YAS_FP8_PRODUCTS",
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL",
        hide = true
    )]
    fp8_products: bool,

    /// `--with-scissors=connections`.
    #[arg(
        long,
        env = "YAS_ROUNDED_CONNECTIONS",
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL",
        hide = true
    )]
    rounded_connections: bool,
}

impl SingleScissors {
    /// Whether each of these is given, what the start then says, and the way that it allows.
    fn ways(self) -> [(bool, &'static str, Scissors); 3] {
        let f16 = "--f16-products is now --with-scissors=f16";
        let fp8 = "--fp8-products is now --with-scissors=fp8";
        let connections = "--rounded-connections is now --with-scissors=connections";
        [
            (self.f16_products, f16, Scissors::F16),
            (self.fp8_products, fp8, Scissors::Fp8),
            (self.rounded_connections, connections, Scissors::Connections),
        ]
    }
}

/// What a model is loaded with and how it runs, for every program that loads one.
#[derive(Clone, Debug, Args)]
pub struct ModelOptions {
    #[command(flatten)]
    parts: Parts,

    /// How often each expert was picked, which decides the experts the GPUs keep until yas has learned
    /// that from its own answers.
    #[arg(long, env = "YAS_EXPERT_PROFILE")]
    expert_profile: Option<PathBuf>,

    /// Steers the picks of an answer's tokens to the experts on the GPUs, whose scores gain this share, from 0 to 1,
    /// of the range of a token's scores. Faster where other experts are in memory, but lossy: the model computes with
    /// other experts than it would pick. yas keeps nothing that it learns from such picks for its next run.
    #[arg(long, env = "YAS_EXPERT_BONUS")]
    expert_bonus: Option<ExpertBonus>,

    /// The ordinals of the GPUs that yas may use, in any order: it measures them and puts the weights where answers come
    /// soonest, which may leave some out. `all` stands for every GPU not named beside it, without those that other programs
    /// filled.
    #[arg(
        long = "gpu",
        env = "YAS_GPUS",
        value_delimiter = ',',
        default_value = "all"
    )]
    gpus: Vec<Named>,

    /// Drafts with the experts of the drafter, or of the model's own next-token layer, as its file
    /// holds them. Unless set, they are rounded to 2 bits (`Q2_0`) where the GPUs do not hold all
    /// experts: that leaves room for the model's, but the drafts may be kept less often. The model
    /// picks every token itself either way.
    #[arg(
        long,
        env = "YAS_FULL_DRAFTER_PRECISION",
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_value_t = false,
        default_missing_value = "true",
        value_name = "BOOL"
    )]
    // TODO: have yas find the precision that pays, out of more than these two.
    full_drafter_precision: bool,

    /// The ordinal of the GPU that holds the drafter's dense weights; the one that runs the model's layers when none is
    /// given. One outside `--gpu` holds experts too, the model's among them, and runs no layers of the model.
    #[arg(long, env = "YAS_DRAFT_CARD")]
    draft_card: Option<Ordinal>,

    /// How many conversations the GPU keeps at once, for clients that take turns to go on in their
    /// own; those not answering leave the GPU as an answer needs its memory.
    #[arg(long, env = "YAS_SLOTS", default_value_t = SLOTS)]
    slots: NonZeroUsize,

    /// The most tokens a conversation holds, prompt and answer together, where that is fewer than the model reads and
    /// the GPU has room for. Below 32768 (DeepSeek: 10240) experts also keep the GPU memory for good that a longer
    /// conversation would take back from them, but long prompts take more passes to read.
    #[arg(long, env = "YAS_MAX_CONTEXT", value_name = "TOKENS")]
    max_context: Option<NonZeroU32>,

    /// The most host memory, such as `8GiB`, for conversations that left the GPU, to go on in later; 0 for
    /// none. They take no more than they leave free, and unless this is set, no more than 8 GiB where
    /// the files that the model reads from would not fit in memory beside them.
    #[arg(long, env = "YAS_CACHE_RAM", value_name = "SIZE")]
    cache_ram: Option<Bytes>,

    /// How a conversation's keys and values are kept (Qwen4), f16 unless set: q8 takes about half the
    /// memory, for longer or more conversations, and changes the answers slightly.
    #[arg(long, env = "YAS_CACHE_PRECISION", value_enum)]
    cache_precision: Option<Precision>,

    /// Lets yas answer faster in ways that change the model's numbers, so that answers can differ from those without it.
    /// Alone it allows every way below that the model and the GPU have, and with a list, such as
    /// `--with-scissors=f16,connections`, those that it names. A model that `yas tune` was given this for runs in the
    /// ways it was tuned in where this is not given.
    #[arg(
        long,
        env = "YAS_WITH_SCISSORS",
        value_enum,
        num_args = 0..=1,
        require_equals = true,
        value_delimiter = ',',
        default_missing_value = "all",
        value_name = "WAY"
    )]
    with_scissors: Vec<Scissors>,

    #[command(flatten)]
    single: SingleScissors,

    #[command(flatten)]
    newer_cards: NewerCardsOptions,

    /// Has the GPUs go by settings of yas's code at other values than its own, each named as in a profile, to time what
    /// they are worth on a card. yas keeps no times of such a run.
    #[arg(
        long = "hold-settings",
        env = "YAS_HOLD_SETTINGS",
        value_delimiter = ',',
        value_name = "SETTING=VALUE",
        hide = true
    )]
    held: Vec<Held>,

    /// The most host memory, such as `8GiB`, for experts that are on a GPU as well, the coldest first. With
    /// any, the GPUs' experts follow the text of the answers, trading places with hotter ones in host
    /// memory; 0 keeps them in place. As much as a few passes' trades need, unless set, or less where
    /// that keeps every expert off the disk.
    #[arg(long, env = "YAS_EXPERT_RAM", value_name = "SIZE")]
    expert_ram: Option<Bytes>,

    /// The host memory, such as `10GB` or `10GiB`, that a model's weights leave of all there is, for other programs, the
    /// buffers of a run and saved conversations. The coldest experts that would take it stay on disk, best a fast
    /// one, each read into memory once a token picks it. Unless set, weights leave 5% of what is free at the
    /// load; where other programs hold more than is set, they leave as much as is set, up to those 5%.
    #[arg(long, env = "YAS_FREE_MEMORY", value_name = "SIZE")]
    free_memory: Option<Bytes>,

    /// The memory of the GPUs that yas does not use: with `1GB` it uses up to 10 of a GPU's 11 GB, whatever other programs
    /// use. For some GPUs by their ordinals, such as `1=300MB,0=1GB`, or for every other, such as `500MB`. Experts for
    /// which that leaves no room stay in host memory.
    #[arg(
        long,
        env = "YAS_FREE_VRAM",
        value_delimiter = ',',
        value_name = "[GPU=]SIZE"
    )]
    free_vram: Vec<FreeVram>,

    /// Memory that a running `share-weights` holds, as it prints it, for runs one after another: the
    /// weights stay there, so that only the first run reads them from disk. It takes all of the
    /// model's weights, those on the GPUs too.
    #[cfg(feature = "share-weights")]
    #[arg(long, env = "YAS_SHARED_WEIGHTS")]
    shared_weights: Option<PathBuf>,
}

/// Conversations the GPU keeps at once unless told otherwise.
const SLOTS: NonZeroUsize = NonZeroUsize::new(4).expect("more than none");

/// The folder yas keeps its data in: that of the user's applications in `named`, where it is a whole path, or
/// else in `home`.
fn data_folder(named: Option<OsString>, home: Option<PathBuf>) -> Option<PathBuf> {
    let named = named.map(PathBuf::from).filter(|path| path.is_absolute());
    let home = home.filter(|path| path.is_absolute());
    let all = named.or_else(|| Some(home?.join(".local/share")))?;
    Some(all.join("yas"))
}

impl Parts {
    /// The files and scales of the LoRAs, once none goes by a name.
    fn loras(&self) -> Vec<lora::Source> {
        self.lora.iter().cloned().map(lora::Source::from).collect()
    }

    /// The parts of the model in `file` as an installed one's.
    #[must_use]
    pub fn entry(self, model: PathBuf) -> Entry {
        Entry {
            model,
            lora: self.loras(),
            drafter: self.drafter,
            tables: self.tables,
            chat_template: self.chat_template,
            mmproj: self.mmproj,
            ..Entry::default()
        }
    }

    /// The one LoRA of these as an installed one's, for `family`.
    ///
    /// # Errors
    ///
    /// [`ChosenError::OneLora`] when these have another number of LoRAs.
    pub fn lora_entry(&self, family: Family) -> Result<LoraEntry, ChosenError> {
        let one = <[lora::Source; 1]>::try_from(self.loras());
        let [lora] = one.map_err(|_| ChosenError::OneLora)?;
        Ok(LoraEntry {
            lora: lora.path,
            scale: lora.scale,
            family,
        })
    }

    /// These with the files of the LoRAs that are given by the names of `installed` ones, for the installed `model`.
    ///
    /// # Errors
    ///
    /// Those of [`Installed::lora`].
    pub fn found(
        mut self,
        installed: &Installed,
        model: Option<&ModelName>,
    ) -> Result<Self, InstalledError> {
        let loras = self.lora.iter();
        let found = loras.map(|lora| installed.lora(&lora.path, lora.scale, model));
        self.lora = args(found.collect::<Result<_, _>>()?);
        Ok(self)
    }

    /// What to ask of a model with these to open its files alone, which takes no GPU.
    #[must_use]
    pub fn opening(&self) -> Asked {
        Asked {
            tables: self.tables.clone(),
            loras: self.loras(),
            cards: vec![Named::One(Ordinal(0))],
            expert_profile: None,
            profiles: None,
            expert_ram: None,
            free_memory: None,
            free_vram: Vec::new(),
            expert_bonus: None,
            steers: Steers::Named,
            drafts: Some(self.drafts(false, None)),
            slots: Slots(SLOTS),
            max_context: None,
            cache_ram: None,
            cache_precision: None,
            f16_products: false,
            own_kernels: OwnKernels::default(),
            held: Vec::new(),
            fp8_products: false,
            rounded_connections: false,
            roundings: Roundings::Listed,
            mmproj: self.mmproj.clone(),
            #[cfg(feature = "share-weights")]
            shared_weights: None,
        }
    }

    /// The drafts of the drafter, or without one of the model's own layer, in `full_precision` or not and on `card`.
    fn drafts(&self, full_precision: bool, card: Option<Ordinal>) -> Drafts {
        let drafter = self.drafter.clone();
        Drafts {
            from: drafter.map_or(DraftSource::Own, DraftSource::File),
            full_precision,
            card,
        }
    }

    /// These, and those of `entry` for the options that are not given.
    fn or(self, entry: Entry) -> Self {
        fn given<T>(own: Vec<T>, other: Vec<T>) -> Vec<T> {
            if own.is_empty() { other } else { own }
        }
        Self {
            tables: given(self.tables, entry.tables),
            lora: given(self.lora, args(entry.lora)),
            chat_template: self.chat_template.or(entry.chat_template),
            drafter: self.drafter.or(entry.drafter),
            mmproj: self.mmproj.or(entry.mmproj),
        }
    }
}

impl From<Entry> for Parts {
    fn from(entry: Entry) -> Self {
        Self::default().or(entry)
    }
}

/// Why the model named on the command line cannot be loaded as asked.
#[derive(Debug, thiserror::Error)]
pub enum ChosenError {
    #[error(transparent)]
    Installed(#[from] InstalledError),
    #[error("--for installs one LoRA, and --lora gives several")]
    OneLora,
    #[error("`yas profile` measures one model; with --thorough it takes several")]
    OneModel,
    #[error("--thorough measures one GPU, and --gpu names several")]
    OneGpu,
    #[error("{option} needs {needs}")]
    Alone {
        option: &'static str,
        needs: &'static str,
    },
}

/// A model to load.
#[derive(Clone, Debug)]
pub struct Chosen {
    /// Its name, where it is an installed one.
    pub name: Option<ModelName>,
    pub path: PathBuf,
    pub options: ModelOptions,
}

impl ModelOptions {
    /// The first option given that says something of one model rather than of all.
    fn of_one_model(&self) -> Option<&'static str> {
        let Parts {
            tables,
            lora,
            chat_template,
            drafter,
            mmproj,
        } = &self.parts;
        let given = [
            (!tables.is_empty(), "--tables"),
            (!lora.is_empty(), "--lora"),
            (chat_template.is_some(), "--chat-template"),
            (drafter.is_some(), "--drafter"),
            (mmproj.is_some(), "--mmproj"),
            (self.expert_profile.is_some(), "--expert-profile"),
        ];
        let mut given = given.into_iter().filter(|(given, _)| *given);
        given.next().map(|(_, option)| option)
    }

    /// The installed model `name`, with these options but those of the files of another model, and the GPU of a drafter
    /// where it has none.
    ///
    /// # Errors
    ///
    /// [`ChosenError`] when it is not installed, or cannot be loaded as asked.
    pub fn switched(&self, name: &ModelName, installed: &Installed) -> Result<Chosen, ChosenError> {
        let entry = (installed.find(name)?).ok_or_else(|| InstalledError::Unknown(name.clone()))?;
        let options = Self {
            parts: Parts::default(),
            expert_profile: None,
            draft_card: self.draft_card.filter(|_| entry.drafter.is_some()),
            #[cfg(feature = "share-weights")]
            shared_weights: None,
            ..self.clone()
        };
        options.choose(name.to_string().as_ref(), Some(installed))
    }

    /// The model `model` with these options: one of `installed` where it is the name of one, whose files stand in
    /// for the options not given, or else a file. Its LoRAs may go by the names of installed ones.
    ///
    /// # Errors
    ///
    /// [`ChosenError`] when `model` is neither, or `--draft-card` is given and there is no drafter.
    pub fn choose(
        &self,
        model: &Path,
        installed: Option<&Installed>,
    ) -> Result<Chosen, ChosenError> {
        let named = model.to_str().and_then(|text| text.parse().ok());
        let found = match (&named, installed) {
            (Some(name), Some(installed)) => installed.find(name)?,
            _ => None,
        };
        let mut options = self.clone();
        let (name, path) = match (named, found) {
            (Some(name), Some(entry)) => {
                let path = entry.model.clone();
                options.parts = options.parts.or(entry);
                (Some(name), path)
            }
            (Some(name), None) if !model.exists() => {
                return Err(InstalledError::Unknown(name).into());
            }
            _ => (None, model.to_owned()),
        };
        if let Some(installed) = installed {
            options.parts = options.parts.found(installed, name.as_ref())?;
        }
        if options.draft_card.is_some() && options.parts.drafter.is_none() {
            return Err(ChosenError::Alone {
                option: "--draft-card",
                needs: "--drafter",
            });
        }
        for (_, renamed, _) in options.single.ways().iter().filter(|(given, ..)| *given) {
            tracing::warn!("{renamed}, and a later version drops the old name");
        }
        Ok(Chosen {
            name,
            path,
            options,
        })
    }

    /// Whether yas may round in this `way`.
    fn may(&self, way: Scissors) -> bool {
        let listed = |given: &Scissors| [way, Scissors::All].contains(given);
        let single = |(given, _, allows)| given && allows == way;
        self.with_scissors.iter().any(listed) || self.single.ways().into_iter().any(single)
    }

    /// The ways allowed that change the model's numbers, by whichever option.
    fn scissors(&self) -> Vec<Scissors> {
        let single = self.single.ways().into_iter();
        let single = single.filter_map(|(given, _, way)| given.then_some(way));
        self.with_scissors.iter().copied().chain(single).collect()
    }

    /// These options with what `tuned` holds of those that are not given.
    fn with_tuned(mut self, tuned: &Tuned) -> Self {
        if self.scissors().is_empty() {
            self.with_scissors.clone_from(&tuned.with_scissors);
        }
        if self.may(Scissors::Experts) {
            let found = tuned.experts.map(|experts| experts.bonus);
            self.expert_bonus = self.expert_bonus.or(found);
        }
        self
    }

    /// Everything asked of the model.
    #[must_use]
    pub fn asked(&self) -> Asked {
        Asked {
            tables: self.parts.tables.clone(),
            loras: self.parts.loras(),
            cards: self.gpus.clone(),
            expert_profile: self.expert_profile.clone(),
            profiles: None,
            expert_ram: self.expert_ram,
            free_memory: self.free_memory,
            free_vram: self.free_vram.clone(),
            expert_bonus: self.expert_bonus,
            steers: if self.may(Scissors::Experts) {
                Steers::Known
            } else {
                Steers::Named
            },
            drafts: Some((self.parts).drafts(self.full_drafter_precision, self.draft_card)),
            slots: Slots(self.slots),
            max_context: self.max_context.map(MaxContext),
            cache_ram: self.cache_ram,
            cache_precision: self.cache_precision,
            f16_products: self.may(Scissors::F16),
            own_kernels: self.newer_cards.own_kernels(),
            held: self.held.clone(),
            fp8_products: self.may(Scissors::Fp8),
            rounded_connections: self.may(Scissors::Connections),
            roundings: if self.with_scissors.contains(&Scissors::All) {
                Roundings::Any
            } else {
                Roundings::Listed
            },
            mmproj: self.parts.mmproj.clone(),
            #[cfg(feature = "share-weights")]
            shared_weights: self.shared_weights.clone(),
        }
    }

    /// The file of the chat template that replaces the model's, if one is given.
    #[must_use]
    pub fn chat_template(&self) -> Option<&Path> {
        self.parts.chat_template.as_deref()
    }
}

/// The folder yas keeps its data in, where the user has one.
fn data() -> Option<PathBuf> {
    data_folder(env::var_os("XDG_DATA_HOME"), env::home_dir())
}

/// The installed models and LoRAs, where the user has a folder for them.
#[must_use]
pub fn installed() -> Option<Installed> {
    data().map(Installed)
}

impl Chosen {
    /// This model with `loras` in place of its own, or without any given with those it was installed with.
    ///
    /// # Errors
    ///
    /// [`ChosenError`] when a LoRA is not installed, or not for this model.
    pub fn with_loras(
        &self,
        loras: Option<Vec<lora::Source>>,
        installed: &Installed,
    ) -> Result<Self, ChosenError> {
        let loras = match (loras, &self.name) {
            (Some(loras), _) => loras,
            (None, Some(name)) => (installed.find(name)?).map_or_else(Vec::new, |entry| entry.lora),
            (None, None) => Vec::new(),
        };
        let mut chosen = self.clone();
        chosen.options.parts.lora = args(loras);
        chosen.options.parts = chosen.options.parts.found(installed, self.name.as_ref())?;
        Ok(chosen)
    }

    /// The LoRAs it is loaded with.
    #[must_use]
    pub fn loras(&self) -> Vec<lora::Source> {
        self.options.parts.loras()
    }

    /// Everything asked of the model, which the server learns from its answers.
    #[must_use]
    pub fn asked(&self) -> Asked {
        let data = data();
        if data.is_none() {
            tracing::warn!("there is no home folder to keep what yas learns of the model in");
        }
        let profiles = data.map(|data| data.join("profiles"));
        let path = |folder: &PathBuf| tuned::path(folder, &name(&self.path));
        let tuned = profiles
            .as_ref()
            .and_then(|folder| Tuned::read(&path(folder)));
        Asked {
            profiles,
            ..self.asked_as(tuned.as_ref(), || self.known())
        }
    }

    /// Everything asked of the model while it is tuned, with no bonus yet where one is looked for.
    #[must_use]
    pub fn to_tune(&self) -> Asked {
        let asked = self.options.asked();
        Asked {
            expert_bonus: (asked.expert_bonus).filter(|_| asked.steers == Steers::Named),
            steers: Steers::Named,
            ..asked
        }
    }

    /// Where a bonus for the experts is to be looked for while the model is tuned, the only one to try, if one is given.
    #[must_use]
    pub fn steers(&self) -> Option<Option<ExpertBonus>> {
        (self.options.may(Scissors::Experts)).then_some(self.options.expert_bonus)
    }

    /// Has later runs of the model go by the ways that it was tuned in, with `experts` where a bonus is worth it, or by
    /// none once it was tuned with none; gives the file that then holds them. Tuning without scissors changes nothing.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub fn keep_tuned(&self, experts: Option<Steered>) -> io::Result<Option<PathBuf>> {
        let folder = data().ok_or(ErrorKind::NotFound)?.join("profiles");
        self.keep_tuned_in(&folder, experts)
    }

    /// [`Chosen::keep_tuned`] in a file in `folder`.
    fn keep_tuned_in(
        &self,
        folder: &Path,
        experts: Option<Steered>,
    ) -> io::Result<Option<PathBuf>> {
        let path = tuned::path(folder, &name(&self.path));
        let with_scissors = self.options.scissors();
        if with_scissors == [Scissors::None] {
            return tuned::forget(&path).map(|_| None);
        }
        if with_scissors.is_empty() {
            return Ok(None);
        }
        let tuned = Tuned {
            with_scissors,
            experts,
        };
        tuned.write(&path).map(|()| Some(path))
    }

    /// The bonus that yas's own catalog has for the model, if it has the model.
    fn known(&self) -> Option<Steered> {
        let catalogs = Catalogs::built_in().ok()?;
        catalogs.of(&self.path).find_map(|offer| offer.steered())
    }

    /// Everything asked of the model with what it was `tuned` in, if it was, and with the bonus `known` for it where one
    /// is allowed that tuning did not look for.
    fn asked_as(&self, tuned: Option<&Tuned>, known: impl FnOnce() -> Option<Steered>) -> Asked {
        let given = &self.options;
        let mut options = given.clone();
        if let Some(tuned) = tuned {
            options = options.with_tuned(tuned);
            let steered = options.expert_bonus != given.expert_bonus;
            if steered || options.with_scissors != given.with_scissors {
                let experts = tuned.experts.filter(|_| steered);
                let with = experts.map(|experts| format!(", with {experts}"));
                tracing::info!(
                    "the model was tuned with scissors{}, so its answers can differ from its own; \
                     --with-scissors=none turns that off",
                    with.unwrap_or_default()
                );
            }
        }
        let tried = tuned.is_some_and(Tuned::tried_experts);
        if options.may(Scissors::Experts) && options.expert_bonus.is_none() && !tried {
            let known = known().inspect(|known| {
                tracing::info!(
                    "the catalog has {known} for the model; `yas tune` finds this machine's"
                );
            });
            options.expert_bonus = known.map(|known| known.bonus);
        }
        let asked = options.asked();
        // A model in which no bonus was worth it is not to be tuned again.
        let steers = if tried && asked.expert_bonus.is_none() {
            Steers::Named
        } else {
            asked.steers
        };
        Asked { steers, ..asked }
    }
}

impl Tuning {
    /// What yas keeps of the cards in the settings.
    #[must_use]
    pub fn kept(&self) -> Option<Kept> {
        config::kept(self.settings.config.as_ref())
    }

    /// Whether the cards go by settings that this run holds, whose times are not kept.
    #[must_use]
    pub fn holds_settings(&self) -> bool {
        !self.options.held.is_empty()
    }

    /// The most that steering the picks of the model may cost.
    #[must_use]
    pub fn loss_limit(&self) -> Nats {
        self.loss_limit
    }

    /// Whether one model is named.
    #[must_use]
    pub fn is_for_one(&self) -> bool {
        self.model.is_some()
    }

    /// The model named, or else each that is `installed`.
    ///
    /// # Errors
    ///
    /// [`ChosenError`] when the model is not there or cannot be loaded as asked, or none is named beside an option that
    /// belongs to one.
    pub fn chosen(&self, installed: Option<&Installed>) -> Result<Vec<Chosen>, ChosenError> {
        if let Some(model) = &self.model {
            return Ok(vec![self.options.choose(model, installed)?]);
        }
        if let Some(option) = self.options.of_one_model() {
            return Err(ChosenError::Alone {
                option,
                needs: "a model",
            });
        }
        let Some(installed) = installed else {
            return Ok(Vec::new());
        };
        let names = installed.names()?.into_iter();
        names
            .map(|name| self.options.switched(&name, installed))
            .collect()
    }
}

impl Profiling {
    /// Whether to measure for some hours.
    #[must_use]
    pub fn is_thorough(&self) -> bool {
        self.thorough
    }

    /// The file to write, or the folder of a thorough profile.
    #[must_use]
    pub fn output(&self) -> &Path {
        let usual = if self.thorough {
            "yas-profile"
        } else {
            "yas-profile.json"
        };
        self.output.as_deref().unwrap_or(Path::new(usual))
    }

    /// The program of yas's tests that a thorough profile is to run, if one is named.
    #[must_use]
    pub fn tests(&self) -> Option<&Path> {
        self.tests.as_deref()
    }

    /// The part of a thorough profile to do alone, if one is named.
    #[must_use]
    pub fn part(&self) -> Option<&Path> {
        self.part.as_deref()
    }

    /// The model to profile.
    ///
    /// # Errors
    ///
    /// As [`ModelOptions::choose`], and [`ChosenError`] for several models or options of a thorough profile.
    pub fn chosen(&self, installed: Option<&Installed>) -> Result<Chosen, ChosenError> {
        let of_thorough = [
            (self.tests.is_some(), "--tests"),
            (self.part.is_some(), "--part"),
        ];
        if let Some((_, option)) = of_thorough.into_iter().find(|(given, _)| *given) {
            return Err(ChosenError::Alone {
                option,
                needs: "--thorough",
            });
        }
        match &*self.models {
            [model] => self.options.choose(model, installed),
            _ => Err(ChosenError::OneModel),
        }
    }

    /// The models of a thorough profile, in their order.
    ///
    /// # Errors
    ///
    /// As [`ModelOptions::choose`], and [`ChosenError`] when an option that belongs to one model is given for another
    /// number of them.
    pub fn all_chosen(&self, installed: Option<&Installed>) -> Result<Vec<Chosen>, ChosenError> {
        let option = self.options.of_one_model();
        if let Some(option) = option.filter(|_| self.models.len() != 1) {
            return Err(ChosenError::Alone {
                option,
                needs: "a profile of one model",
            });
        }
        let models = self.models.iter();
        models
            .map(|model| self.options.choose(model, installed))
            .collect()
    }

    /// The GPU that a thorough profile measures, the roomiest if none.
    ///
    /// # Errors
    ///
    /// [`ChosenError::OneGpu`] when several are named.
    pub fn gpu(&self) -> Result<Option<Ordinal>, ChosenError> {
        match *self.options.gpus {
            [Named::All] => Ok(None),
            [Named::One(gpu)] => Ok(Some(gpu)),
            _ => Err(ChosenError::OneGpu),
        }
    }
}

impl Serving {
    /// What yas keeps of the cards in the settings, nothing where a run holds some that the cards go by.
    #[must_use]
    pub fn kept(&self) -> Option<Kept> {
        let kept = config::kept(self.settings.config.as_ref());
        kept.filter(|_| self.options.held.is_empty())
    }

    /// The key requests must carry, if one is set.
    #[must_use]
    pub fn api_key(&self) -> Option<&ApiKey> {
        self.api_key.as_ref()
    }

    /// The address the HTTP server listens on.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        SocketAddr::new(self.host, self.port)
    }

    /// The model to load, if any.
    ///
    /// # Errors
    ///
    /// [`ChosenError`] when it is not there, or cannot be loaded as asked.
    pub fn chosen(&self) -> Result<Option<Chosen>, ChosenError> {
        let installed = installed();
        let choose = |model: &PathBuf| self.options.choose(model, installed.as_ref());
        self.model.as_ref().map(choose).transpose()
    }

    /// The installed model `name`, to be loaded after another.
    ///
    /// # Errors
    ///
    /// As [`ModelOptions::switched`].
    pub fn switched(&self, name: &ModelName, installed: &Installed) -> Result<Chosen, ChosenError> {
        self.options.switched(name, installed)
    }

    /// Where downloads come from and go, unless there is no folder for them.
    #[must_use]
    pub fn hub(&self) -> Option<Hub> {
        self.cache.hub()
    }

    /// Which catalogs to go by.
    #[must_use]
    pub fn catalogs(&self) -> &CatalogOptions {
        &self.catalogs
    }

    /// The directory to serve the GUI's files from, if one is given.
    #[must_use]
    pub fn gui(&self) -> Option<&Path> {
        self.gui.as_deref()
    }

    /// The file to log each answered request in, if one is given.
    #[must_use]
    pub fn log(&self) -> Option<&Path> {
        self.log.as_deref()
    }
}
