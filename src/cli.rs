//! Command-line options.

#[cfg(test)]
mod tests;

use crate::api::ApiKey;
use crate::deepseek41::moe::ExpertBonus;
use clap::Parser;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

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
    gpus: Vec<usize>,

    /// A directory to serve the GUI's files from, in place of those built into the binary.
    #[arg(long, env = "YAS_GUI")]
    gui: Option<PathBuf>,

    /// A file to append a line of JSON to for each answered request: its prompt, how many of its
    /// tokens the model held, its answer and its timing.
    #[arg(long, env = "YAS_LOG")]
    log: Option<PathBuf>,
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
    pub fn gpus(&self) -> &[usize] {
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
}
