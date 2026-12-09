//! Command-line options.

use crate::api::ApiKey;
use clap::Parser;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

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
}
