//! The HTTP layer: the API, served from one async thread.

use crate::api;
use crate::engine::Engine;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use tokio::net::TcpListener;
use tokio::runtime::{Builder, Runtime};

/// Why the server could not start, or stopped with an error.
#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("cannot start the async runtime: {0}")]
    Runtime(#[source] io::Error),
    #[error("cannot listen on {addr}: {source}")]
    Bind { addr: SocketAddr, source: io::Error },
    #[error("server stopped: {0}")]
    Serve(#[source] io::Error),
}

/// The runtime for the HTTP layer: one thread, so async work stays off the engine's cores.
///
/// # Errors
///
/// [`ServeError::Runtime`] when the runtime's I/O or timer drivers cannot start.
pub fn runtime() -> Result<Runtime, ServeError> {
    Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(ServeError::Runtime)
}

/// Opens the listening socket on `addr`.
///
/// # Errors
///
/// [`ServeError::Bind`] when the address is taken or not ours to use.
pub async fn bind(addr: SocketAddr) -> Result<TcpListener, ServeError> {
    TcpListener::bind(addr)
        .await
        .map_err(|source| ServeError::Bind { addr, source })
}

/// Serves the API on `listener`, answered by `engine`, until `shutdown` completes, then lets open
/// requests finish.
///
/// # Errors
///
/// [`ServeError::Serve`] when the server fails while running.
pub async fn serve(
    listener: TcpListener,
    engine: Option<Engine>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), ServeError> {
    axum::serve(listener, api::router(engine))
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(ServeError::Serve)
}

#[cfg(test)]
mod tests;
