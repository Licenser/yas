//! Command-line options.

#[cfg(test)]
mod tests;

use crate::api::ApiKey;
use crate::drafting::Limits;
use crate::engine::Slots;
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, Ordinal};
use crate::lora;
use crate::model::asked::{Asked, DraftSource, Drafts};
use crate::payoff::Rule;
use clap::{Args, Parser};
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

    #[command(flatten)]
    options: ModelOptions,

    /// A directory to serve the GUI's files from, in place of those built into the binary.
    #[arg(long, env = "YAS_GUI")]
    gui: Option<PathBuf>,

    /// A file to append a line of JSON to for each answered request: its prompt, how many of its
    /// tokens the model held, its answer and its timing.
    #[arg(long, env = "YAS_LOG")]
    log: Option<PathBuf>,

    /// How many of the drafts a step reads, by one of these rules:
    ///   tuned     by what steps cost and drafts save, measured while decoding;
    ///   fixed:<n> the first n;
    ///   sure:<chance> those the drafter gives this chance to hit, with all before them;
    ///   gated:<kept>:<chance> as sure while the last 8 steps kept <kept> a step; else 1 in 16.
    /// Without one the rule is tuned.
    #[arg(long, env = "YAS_DRAFTS", requires = "drafter")]
    #[arg(verbatim_doc_comment)]
    drafts: Option<Rule>,
}

/// What a model is loaded with and how it runs, for every program that loads one.
#[derive(Debug, Args)]
pub struct ModelOptions {
    /// GGUF files that add to the model's, such as its Engram tables.
    #[arg(long, env = "YAS_TABLES", value_delimiter = ',')]
    tables: Vec<PathBuf>,

    /// LoRA files in GGUF whose changes to the model apply to every request, each <file> or
    /// <file>:<scale>, which applies them that many times over; several add up.
    #[arg(long, env = "YAS_LORA", value_delimiter = ',')]
    lora: Vec<lora::Source>,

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

    /// A drafter's GGUF file, whose drafts of the tokens to come the model reads ahead; for Qwen4
    /// one with its next-token layer, read in place of the model's own.
    #[arg(long, env = "YAS_DRAFTER", group = "drafting")]
    drafter: Option<PathBuf>,

    /// The ordinal of the GPU that holds the drafter's dense weights; the first of `--gpu` when none
    /// is given. One outside `--gpu` is the last of the GPUs for experts, the model's among them.
    #[arg(long, env = "YAS_DRAFT_CARD", requires = "drafter")]
    draft_card: Option<Ordinal>,

    /// Rests a drafter whose answers keep failing, by <failed answers>:<first wait>:<longest
    /// wait>: after that many failed answers in a row it stops drafting, and after the wait an
    /// answer tries it again, the wait doubling from the first to the longest while such answers
    /// fail; the waits count tokens decoded. An answer fails where its drafts cost time, by the tuned
    /// rule, or were kept too seldom, by a gated one; the other rules cannot tell.
    #[arg(long, env = "YAS_DRAFTER_OUT", requires = "drafting")]
    drafter_out: Option<Limits>,

    /// Drafts with the model's own next-token layer (Qwen4), which takes room on the GPU; the
    /// server tunes the drafts a step reads itself, unless given a rule of the `--drafts` forms.
    #[arg(
        long,
        env = "YAS_OWN_DRAFTS",
        conflicts_with = "drafter",
        group = "drafting"
    )]
    #[arg(num_args = 0..=1, require_equals = true, default_missing_value = Rule::TUNED)]
    own_drafts: Option<Rule>,

    /// How many conversations the GPU keeps at once, for clients that take turns to go on in their
    /// own; those not answering leave the GPU as an answer needs its memory.
    #[arg(long, env = "YAS_SLOTS", default_value_t = SLOTS)]
    slots: NonZeroUsize,

    /// The most host memory, in MiB, for conversations that left the GPU, to go on in later; 0 for
    /// none. They take no more than they leave free, and unless this is set, no more than 8 GiB where
    /// the files that the model reads from would not fit in memory beside them.
    #[arg(long, env = "YAS_CACHE_RAM")]
    cache_ram: Option<Mebibytes>,

    /// The most host memory, in GiB, for experts that are on a GPU as well, the coldest first. With
    /// any, the GPUs' experts follow the text of the answers, trading places with hotter ones in host
    /// memory; 0 keeps them in place. As much as a few passes' trades need, unless set.
    #[arg(long, env = "YAS_EXPERT_RAM")]
    expert_ram: Option<Gibibytes>,

    /// The host memory, in GiB, that a model's weights leave free, out of which the buffers of a run
    /// and saved conversations come. The coldest experts that would take it stay on disk, best a fast
    /// one, each read into memory once a token picks it. Unless set, 5% of what is free at the load.
    #[arg(long, env = "YAS_FREE_MEMORY")]
    free_memory: Option<Gibibytes>,
}

/// Conversations the GPU keeps at once unless told otherwise.
const SLOTS: NonZeroUsize = NonZeroUsize::new(4).expect("more than none");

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

impl FromStr for Gibibytes {
    type Err = AmountError;

    fn from_str(count: &str) -> Result<Self, AmountError> {
        amount(count, Bytes::gib(1)).map(Self)
    }
}

impl ModelOptions {
    /// Everything asked of the model, whose steps read drafts by `rule`.
    #[must_use]
    pub fn asked(&self, rule: Option<Rule>) -> Asked {
        let from = match &self.drafter {
            Some(path) => Some(DraftSource::File(path.clone())),
            None => self.own_drafts.map(|_| DraftSource::Own),
        };
        Asked {
            tables: self.tables.clone(),
            loras: self.lora.clone(),
            cards: self.gpus.clone(),
            expert_profile: self.expert_profile.clone(),
            learned_profile: self.learned_profile.clone(),
            expert_ram: self.expert_ram.map(|ram| ram.0),
            free_memory: self.free_memory.map(|ram| ram.0),
            expert_bonus: self.expert_bonus,
            drafts: from.map(|from| Drafts {
                from,
                rule: self.own_drafts.or(rule),
                card: self.draft_card,
                out: self.drafter_out,
            }),
            slots: Slots(self.slots),
            cache_ram: self.cache_ram.map(|ram| ram.0),
        }
    }

    /// The file of the chat template that replaces the model's, if one is given.
    #[must_use]
    pub fn chat_template(&self) -> Option<&Path> {
        self.chat_template.as_deref()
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

    /// Everything asked of the model.
    #[must_use]
    pub fn asked(&self) -> Asked {
        self.options.asked(self.drafts)
    }

    /// The file of the chat template that replaces the model's, if one is given.
    #[must_use]
    pub fn chat_template(&self) -> Option<&Path> {
        self.options.chat_template()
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
