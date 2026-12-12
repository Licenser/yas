//! Command-line options.

use crate::api::ApiKey;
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

    /// A file that counts the picks of the tokens the model writes, added to the profile already
    /// there after each answer: an expert profile for a later start.
    #[arg(long, env = "YAS_RECORD_EXPERT_PROFILE")]
    record_expert_profile: Option<PathBuf>,

    /// The ordinals of the GPUs to use, the first holding the weights every token needs; the
    /// roomiest GPU alone when none is given.
    #[arg(long = "gpu", env = "YAS_GPUS", value_delimiter = ',')]
    gpus: Vec<usize>,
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

    /// The file the model's picks are recorded to, if any.
    #[must_use]
    pub fn record_expert_profile(&self) -> Option<&Path> {
        self.record_expert_profile.as_deref()
    }

    /// The ordinals of the GPUs to use; empty for the roomiest alone.
    #[must_use]
    pub fn gpus(&self) -> &[usize] {
        &self.gpus
    }
}
