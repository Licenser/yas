//! The GUI: a page served beside the API, its files built into the binary or read from a
//! directory.

#[cfg(test)]
mod tests;

use axum::Router;
use axum::extract::{Path as Route, State};
use axum::http::StatusCode;
use axum::http::header::{CACHE_CONTROL, CONTENT_SECURITY_POLICY, CONTENT_TYPE, REFERRER_POLICY};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use std::borrow::Cow;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// The page, which the root address gives.
const INDEX: &str = "index.html";

/// What a browser may load and run for the page: the server's own files alone.
const POLICY: &str = "default-src 'self'; frame-ancestors 'none'";

/// The files of the `gui` directory as built in, each with its path there.
const BUILT_IN: &[(&str, &[u8])] = &[
    ("app.css", include_bytes!("../gui/app.css")),
    ("app.js", include_bytes!("../gui/app.js")),
    (
        "chakra-petch-license.txt",
        include_bytes!("../gui/chakra-petch-license.txt"),
    ),
    (
        "chakra-petch.woff2",
        include_bytes!("../gui/chakra-petch.woff2"),
    ),
    ("catalog.js", include_bytes!("../gui/catalog.js")),
    ("charts.js", include_bytes!("../gui/charts.js")),
    ("chat.js", include_bytes!("../gui/chat.js")),
    ("chats.js", include_bytes!("../gui/chats.js")),
    ("copy.js", include_bytes!("../gui/copy.js")),
    ("effort.js", include_bytes!("../gui/effort.js")),
    ("experts.js", include_bytes!("../gui/experts.js")),
    ("families.js", include_bytes!("../gui/families.js")),
    ("glados.js", include_bytes!("../gui/glados.js")),
    ("icon.svg", include_bytes!("../gui/icon.svg")),
    (INDEX, include_bytes!("../gui/index.html")),
    ("live.js", include_bytes!("../gui/live.js")),
    ("loading.js", include_bytes!("../gui/loading.js")),
    ("models.js", include_bytes!("../gui/models.js")),
    ("pictures.js", include_bytes!("../gui/pictures.js")),
    ("server.js", include_bytes!("../gui/server.js")),
    ("stats.js", include_bytes!("../gui/stats.js")),
    ("tray.js", include_bytes!("../gui/tray.js")),
    ("typing.js", include_bytes!("../gui/typing.js")),
];

/// Where the page's files come from.
#[derive(Debug)]
pub enum Files {
    /// The binary, which holds them as they were when it was built.
    BuiltIn,
    /// A directory, read at each request so that a reload of the page shows an edit.
    Dir(PathBuf),
}

/// A directory that holds no page to serve.
#[derive(Debug, thiserror::Error)]
#[error("cannot serve the GUI from {}: it holds no {INDEX}", .0.display())]
pub struct NoPage(PathBuf);

impl Files {
    /// The files in `dir`, or those built in when none is given.
    ///
    /// # Errors
    ///
    /// [`NoPage`] when `dir` holds no page.
    pub fn new(dir: Option<&Path>) -> Result<Self, NoPage> {
        match dir {
            None => Ok(Self::BuiltIn),
            Some(dir) if dir.join(INDEX).is_file() => Ok(Self::Dir(dir.to_owned())),
            Some(dir) => Err(NoPage(dir.to_owned())),
        }
    }

    /// The bytes of the file at `path`, when there is one.
    fn read(&self, path: &str) -> Option<Cow<'static, [u8]>> {
        match self {
            Self::BuiltIn => {
                let (_, bytes) = BUILT_IN.iter().find(|(built_in, _)| *built_in == path)?;
                Some(Cow::Borrowed(*bytes))
            }
            // Read on the HTTP thread: the files are small, and a directory serves work on them.
            Self::Dir(dir) => fs::read(dir.join(within(path)?)).ok().map(Cow::Owned),
        }
    }
}

/// `path` when all its parts are names, so that joined to a directory it lies inside it.
fn within(path: &str) -> Option<&Path> {
    let path = Path::new(path);
    path.components()
        .all(|part| matches!(part, Component::Normal(_)))
        .then_some(path)
}

/// The media type of the file at `path`, by its extension.
fn media_type(path: &str) -> &'static str {
    match path.rsplit_once('.').map(|(_, extension)| extension) {
        Some("html") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("txt") => "text/plain; charset=utf-8",
        Some("woff2") => "font/woff2",
        _ => "application/octet-stream",
    }
}

/// The GUI's routes: the page at the root address, and each of `files` under `/gui/`.
pub fn router(files: Files) -> Router {
    Router::new()
        .route("/", get(page))
        .route("/gui/{*path}", get(file))
        .with_state(Arc::new(files))
}

async fn page(State(files): State<Arc<Files>>) -> Response {
    served(&files, INDEX)
}

async fn file(State(files): State<Arc<Files>>, Route(path): Route<String>) -> Response {
    served(&files, &path)
}

/// The file of `files` at `path` under its media type and the page's policy, for a browser to
/// ask for anew at each use; 404 when there is none.
fn served(files: &Files, path: &str) -> Response {
    match files.read(path) {
        Some(bytes) => {
            let headers = [
                (CONTENT_TYPE, media_type(path)),
                (CACHE_CONTROL, "no-cache"),
                (CONTENT_SECURITY_POLICY, POLICY),
                // A link in an answer leads to another site, which learns nothing of this one.
                (REFERRER_POLICY, "no-referrer"),
            ];
            (headers, bytes).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}
