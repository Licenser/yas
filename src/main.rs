#![deny(clippy::pedantic)]

use clap::Parser;
use std::process::ExitCode;
use tracing_subscriber::EnvFilter;
use yas::api;
use yas::cli::Cli;
use yas::server::{self, ServeError};

fn main() -> ExitCode {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!("{err}");
            ExitCode::FAILURE
        }
    }
}

/// Serves the API until Ctrl-C.
fn run(cli: &Cli) -> Result<(), ServeError> {
    server::runtime()?.block_on(async {
        let listener = server::bind(cli.addr()).await?;
        tracing::info!("listening on {}", cli.addr());
        let routes = api::router(None, cli.api_key().cloned());
        server::serve(listener, routes, ctrl_c()).await
    })
}

/// Completes on Ctrl-C.
async fn ctrl_c() {
    match tokio::signal::ctrl_c().await {
        Ok(()) => tracing::info!("shutting down"),
        Err(err) => {
            // Without a signal handler the server runs until it is killed.
            tracing::error!("cannot listen for Ctrl-C: {err}");
            std::future::pending::<()>().await;
        }
    }
}
