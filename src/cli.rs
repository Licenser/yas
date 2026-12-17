//! Command-line options.

#[cfg(test)]
mod tests;

use crate::api::ApiKey;
use crate::deepseek41::model::draft::Limits;
use crate::engine::Slots;
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, Ordinal};
use crate::payoff::Rule;
use clap::Parser;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::{NonZeroUsize, ParseIntError};
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// An LLM inference server with an OpenAI-compatible API.
#[derive(Debug, Parser)]
#[command(version)]
pub struct Cli {
    /// IP address to listen on.
    #[arg(long, env = "YAS_HOST", default_value_t = IpAddr::V4(Ipv4Addr::UNSPECIFIED))]
    host: IpAddr,

    /// Port to listen on.
    #[arg(long, env = "YAS_PORT", default_value_t = 8080)]
    port: u16,

    /// API key clients must send as a Bearer token; when unset, every request is served.
    #[arg(long, env = "YAS_API_KEY", hide_env_values = true)]
    api_key: Option<ApiKey>,

    /// The model's GGUF file, its first part when it is split; the server answers with a model
    /// only when one is given.
    #[arg(long, env = "YAS_MODEL")]
    model: Option<PathBuf>,

    /// GGUF files that add to the model's, such as its Engram tables.
    #[arg(long, env = "YAS_TABLES", value_delimiter = ',')]
    tables: Vec<PathBuf>,

    /// A Jinja file to write prompts with, in place of the model's own chat template.
    #[arg(long, env = "YAS_CHAT_TEMPLATE")]
    chat_template: Option<PathBuf>,

    /// How often each expert was picked, which decides the experts the GPUs keep.
    #[arg(long, env = "YAS_EXPERT_PROFILE")]
    expert_profile: Option<PathBuf>,

    /// A file that counts how often the answers pick each expert; when it exists at the start, it
    /// decides the experts the GPUs keep in place of the expert profile.
    #[arg(long, env = "YAS_LEARNED_PROFILE")]
    learned_profile: Option<PathBuf>,

    /// Steers the experts an answer's tokens pick toward those on the first GPU: their scores
    /// gain this share, from 0 to 1, of the range of a token's scores.
    #[arg(long, env = "YAS_EXPERT_BONUS", conflicts_with = "learned_profile")]
    expert_bonus: Option<ExpertBonus>,

    /// The ordinals of the GPUs to use, the first holding the weights every token needs; the
    /// roomiest GPU alone when none is given.
    #[arg(long = "gpu", env = "YAS_GPUS", value_delimiter = ',')]
    gpus: Vec<Ordinal>,

    /// A directory to serve the GUI's files from, in place of those built into the binary.
    #[arg(long, env = "YAS_GUI")]
    gui: Option<PathBuf>,

    /// A file to append a line of JSON to for each answered request: its prompt, how many of its
    /// tokens the model held, its answer and its timing.
    #[arg(long, env = "YAS_LOG")]
    log: Option<PathBuf>,

    /// A drafter's GGUF file, whose drafts of the tokens to come the model reads ahead; for Qwen4
    /// one with its next-token layer, read in place of the model's own.
    #[arg(long, env = "YAS_DRAFTER")]
    drafter: Option<PathBuf>,

    /// The ordinal of the GPU that holds the drafter's dense weights and hottest experts; the
    /// first of `--gpu` when none is given, shared with the model on a GPU it uses.
    #[arg(long, env = "YAS_DRAFT_CARD", requires = "drafter")]
    draft_card: Option<Ordinal>,

    /// How many of the drafts a step reads, by one of these rules:
    ///   tuned     by what steps cost and drafts save, measured while decoding;
    ///   fixed:<n> the first n;
    ///   sure:<chance> those the drafter gives this chance to hit, with all before them;
    ///   gated:<kept>:<chance> as sure while the last 8 steps kept <kept> a step; else 1 in 16.
    /// Without one the rule is tuned, and beside --drafter-out gated:2:0.3.
    #[arg(long, env = "YAS_DRAFTS", requires = "drafter")]
    #[arg(verbatim_doc_comment)]
    drafts: Option<Rule>,

    /// Rests a drafter whose answers keep failing, by <failed answers>:<first wait>:<longest
    /// wait>: after that many failed answers in a row it stops drafting, and tests between
    /// requests bring it back, the wait before a test doubling from the first to the longest while
    /// they fail; the waits count tokens decoded. Needs a gated rule.
    #[arg(long, env = "YAS_DRAFTER_OUT", requires = "drafter")]
    drafter_out: Option<Limits>,

    /// Drafts with the model's own next-token layer (Qwen4), which takes room on the GPU; the
    /// server tunes the drafts a step reads itself, unless given a rule of the `--drafts` forms.
    #[arg(long, env = "YAS_OWN_DRAFTS", conflicts_with = "drafter")]
    #[arg(num_args = 0..=1, require_equals = true, default_missing_value = Rule::TUNED)]
    own_drafts: Option<Rule>,

    /// How many conversations the GPU keeps at once, for clients that take turns to go on in their
    /// own; those not answering leave the GPU as an answer needs its memory.
    #[arg(long, env = "YAS_SLOTS", default_value_t = SLOTS)]
    slots: NonZeroUsize,

    /// Host memory, in MiB, for conversations that left the GPU, to go on in later; 0 for none.
    #[arg(long, env = "YAS_CACHE_RAM", default_value_t = CACHE_RAM)]
    cache_ram: Mebibytes,

    /// Host memory, in GiB, for `DeepSeek`'s experts that are on the first GPU as well, the coldest
    /// by the expert profile first. With any, the GPU's experts follow the text of the answers,
    /// trading places with hotter ones in host memory; 0 keeps them in place. 1 with an expert
    /// profile, unless set.
    #[arg(long, env = "YAS_EXPERT_RAM")]
    expert_ram: Option<Gibibytes>,
}

/// Conversations the GPU keeps at once unless told otherwise.
const SLOTS: NonZeroUsize = NonZeroUsize::new(4).expect("more than none");

/// Host memory for conversations that left the GPU unless told otherwise.
const CACHE_RAM: Mebibytes = Mebibytes(Bytes::mib(8192));

/// Host memory for experts on the first GPU, with an expert profile, unless told otherwise.
const EXPERT_RAM: Bytes = Bytes::gib(1);

/// An amount of memory given as a whole number of mebibytes.
#[derive(Clone, Copy, Debug)]
struct Mebibytes(Bytes);

/// An amount of memory given as a whole number of gibibytes.
#[derive(Clone, Copy, Debug)]
struct Gibibytes(Bytes);

/// Why a text is no amount of memory.
#[derive(Debug, thiserror::Error)]
enum AmountError {
    #[error(transparent)]
    Number(#[from] ParseIntError),
    #[error("more memory than can be addressed")]
    Large,
}

/// The memory of `count` units of `unit` each.
fn amount(count: &str, unit: Bytes) -> Result<Bytes, AmountError> {
    let bytes = count.parse::<usize>()?.checked_mul(unit.0);
    bytes.map(Bytes).ok_or(AmountError::Large)
}

impl FromStr for Mebibytes {
    type Err = AmountError;

    fn from_str(count: &str) -> Result<Self, AmountError> {
        amount(count, Bytes::mib(1)).map(Self)
    }
}

impl fmt::Display for Mebibytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (self.0.0 / Bytes::mib(1).0).fmt(f)
    }
}

impl FromStr for Gibibytes {
    type Err = AmountError;

    fn from_str(count: &str) -> Result<Self, AmountError> {
        amount(count, Bytes::gib(1)).map(Self)
    }
}

impl Cli {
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
    #[must_use]
    pub fn model(&self) -> Option<&Path> {
        self.model.as_deref()
    }

    /// The files that add to the model's.
    #[must_use]
    pub fn tables(&self) -> &[PathBuf] {
        &self.tables
    }

    /// The file of the chat template that replaces the model's, if one is given.
    #[must_use]
    pub fn chat_template(&self) -> Option<&Path> {
        self.chat_template.as_deref()
    }

    /// The expert profile to place the experts by, if any.
    #[must_use]
    pub fn expert_profile(&self) -> Option<&Path> {
        self.expert_profile.as_deref()
    }

    /// The file to learn an expert profile in, if any.
    #[must_use]
    pub fn learned_profile(&self) -> Option<&Path> {
        self.learned_profile.as_deref()
    }

    /// The bonus that steers an answer's picks toward the experts on the first GPU, if any.
    #[must_use]
    pub fn expert_bonus(&self) -> Option<ExpertBonus> {
        self.expert_bonus
    }

    /// The ordinals of the GPUs to use; empty for the roomiest alone.
    #[must_use]
    pub fn gpus(&self) -> &[Ordinal] {
        &self.gpus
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

    /// The drafter's file, if one is given.
    #[must_use]
    pub fn drafter(&self) -> Option<&Path> {
        self.drafter.as_deref()
    }

    /// The ordinal of the drafter's GPU, if one is given.
    #[must_use]
    pub fn draft_card(&self) -> Option<Ordinal> {
        self.draft_card
    }

    /// The rule the drafter's drafts are read by, if one is given.
    #[must_use]
    pub fn drafts(&self) -> Option<Rule> {
        self.drafts
    }

    /// The limits that rest a failing drafter, if they are given.
    #[must_use]
    pub fn drafter_out(&self) -> Option<Limits> {
        self.drafter_out
    }

    /// The rule the model reads its own next-token layer's drafts by, when it decodes with them.
    #[must_use]
    pub fn own_drafts(&self) -> Option<Rule> {
        self.own_drafts
    }

    /// How many conversations the GPU keeps at once.
    #[must_use]
    pub fn slots(&self) -> Slots {
        Slots(self.slots)
    }

    /// Host memory for conversations that left the GPU.
    #[must_use]
    pub fn cache_ram(&self) -> Bytes {
        self.cache_ram.0
    }

    /// Host memory for experts that are on the first GPU as well.
    #[must_use]
    pub fn expert_ram(&self) -> Bytes {
        let unless_set = || (self.expert_profile.as_ref()).map_or(Bytes(0), |_| EXPERT_RAM);
        self.expert_ram.map_or_else(unless_set, |ram| ram.0)
    }
}
