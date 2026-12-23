use super::{DownloadError, Hub, Sha256, TRIES, cache};
use crate::catalog::{File, Files, Hex};
use crate::gpu::Bytes;
use proptest::prelude::*;
use sha2::Digest;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::ops::ControlFlow::{Break, Continue};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;
use std::time::Duration;
use tempfile::TempDir;

/// How a server answers.
#[derive(Clone, Debug)]
pub(crate) struct Manner {
    content: Vec<u8>,
    status: u16,
    /// Whether it sends a file from where it is asked to.
    ranges: bool,
    /// How many bytes it sends before it hangs up.
    until: usize,
}

impl Manner {
    pub(crate) fn plain(content: &[u8]) -> Self {
        Self {
            content: content.to_vec(),
            status: 200,
            ranges: true,
            until: usize::MAX,
        }
    }

    pub(crate) fn absent() -> Self {
        Self {
            status: 404,
            ..Self::plain(b"")
        }
    }
}

/// A hub whose server answers in `manner`, with an empty cache, and how many requests it had.
pub(crate) struct Fixture {
    pub(crate) hub: Hub,
    pub(crate) dir: TempDir,
    requests: Arc<AtomicU32>,
}

impl Fixture {
    pub(crate) fn new(manner: Manner) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let requests = Arc::<AtomicU32>::default();
        let count = Arc::clone(&requests);
        thread::spawn(move || {
            for stream in listener.incoming() {
                count.fetch_add(1, Ordering::SeqCst);
                let mut stream = BufReader::new(stream.unwrap());
                let mut from = 0;
                let mut line = String::new();
                while stream.read_line(&mut line).unwrap_or(0) > 2 {
                    let lower = line.to_ascii_lowercase();
                    if let Some(range) = lower
                        .strip_prefix("range: bytes=")
                        .filter(|_| manner.ranges)
                    {
                        from = range.trim().trim_end_matches('-').parse().unwrap();
                    }
                    line.clear();
                }
                let status = if from > 0 { 206 } else { manner.status };
                let rest = manner.content.get(from..).unwrap_or_default();
                let sent = &rest[..rest.len().min(manner.until)];
                let head = format!(
                    "HTTP/1.1 {status} -\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    rest.len()
                );
                // The other side may have hung up.
                let _ = stream
                    .get_mut()
                    .write_all(&[head.as_bytes(), sent].concat());
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let hub = Hub::new(&url, dir.path().to_owned(), Duration::ZERO);
        Self { hub, dir, requests }
    }

    pub(crate) fn url(&self) -> &str {
        &self.hub.url
    }

    pub(crate) fn requests(&self) -> u32 {
        self.requests.load(Ordering::SeqCst)
    }

    /// The files in the cache that are no links.
    fn kept(&self) -> usize {
        let blobs = fs::read_dir(self.dir.path().join("models--me--m/blobs"));
        blobs.map_or(0, Iterator::count)
    }
}

/// A repository with one file of `content`.
fn one(content: &[u8]) -> Files {
    let text = |text: &str| text.to_owned();
    Files {
        name: text("m"),
        made_by: text("me"),
        repo: text("me/m").try_into().unwrap(),
        commit: Hex([7; 20]),
        files: vec![File {
            path: text("a/m.gguf").try_into().unwrap(),
            bytes: Bytes(content.len()),
            sha256: Sha256::of(sha2::Sha256::new_with_prefix(content)),
        }],
    }
}

/// A file arrives where Hugging Face's tools look for it, is asked for once, and is known the next time.
#[test]
fn a_file_is_downloaded_once() {
    let content = b"weights";
    let (server, files) = (Fixture::new(Manner::plain(content)), one(content));
    let file = &files.files[0];
    assert_eq!(server.hub.missing(&files), Bytes(content.len()));
    let mut told = Vec::new();
    let place = server
        .hub
        .fetch(&files, file, |bytes| {
            told.push(bytes);
            Continue(())
        })
        .unwrap();
    let snapshot = format!("models--me--m/snapshots/{}/a/m.gguf", files.commit);
    assert_eq!(place, server.dir.path().join(snapshot));
    let blob = PathBuf::from(format!("../../../blobs/{}", file.sha256));
    assert_eq!(fs::read_link(&place).unwrap(), blob);
    assert_eq!(fs::read(&place).unwrap(), content);
    assert_eq!(told.last(), Some(&Bytes(content.len())));
    assert_eq!(server.hub.missing(&files), Bytes(0));

    assert_eq!(
        server.hub.fetch(&files, file, |_| Continue(())).unwrap(),
        place
    );
    assert_eq!((server.requests(), server.kept()), (1, 1));
}

/// A download that is stopped keeps what has arrived, which is not asked for again.
#[test]
fn a_stopped_download_keeps_what_arrived() {
    let content = b"weights";
    let (server, files) = (Fixture::new(Manner::plain(content)), one(content));
    let file = &files.files[0];
    let stopped = server.hub.fetch(&files, file, |_| Break(()));
    assert!(matches!(stopped, Err(DownloadError::Stopped)));
    assert_eq!(server.hub.missing(&files), Bytes(0));
    let place = server.hub.fetch(&files, file, |_| Continue(())).unwrap();
    assert_eq!(fs::read(place).unwrap(), content);
    assert_eq!((server.requests(), server.kept()), (1, 1));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Wherever connections break, and whatever is here of a file from before, it ends up whole.
    #[test]
    fn a_broken_download_goes_on(
        content in prop::collection::vec(any::<u8>(), 1..400),
        here in 0_usize..500,
        until in 40_usize..400,
        ranges: bool,
    ) {
        // Without ranges a file has to arrive in one piece.
        let until = if ranges { until } else { usize::MAX };
        let server = Fixture::new(Manner { ranges, until, ..Manner::plain(&content) });
        let files = one(&content);
        let file = &files.files[0];
        let (blob, part) = server.hub.blob(&files.repo, &file.sha256);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        let mut before = content.clone();
        before.resize(here, 0);
        fs::write(&part, before).unwrap();
        let place = server.hub.fetch(&files, file, |_| Continue(())).unwrap();
        prop_assert_eq!(fs::read(place).unwrap(), content);
        prop_assert_eq!(server.kept(), 1);
    }
}

/// Content that is not the catalog's is never put in place, neither from the server nor from the cache.
#[test]
fn other_content_is_refused() {
    let files = one(b"right");
    let file = &files.files[0];
    let wrong = Fixture::new(Manner::plain(b"wrong"));
    let refused = wrong.hub.fetch(&files, file, |_| Continue(()));
    assert!(matches!(refused, Err(DownloadError::Differs { .. })));
    assert!(!wrong.hub.place(&files, &file.path).exists());
    assert_eq!(wrong.kept(), 0);

    let server = Fixture::new(Manner::plain(b"right"));
    let place = server.hub.fetch(&files, file, |_| Continue(())).unwrap();
    fs::write(&place, b"wrong").unwrap();
    let place = server.hub.fetch(&files, file, |_| Continue(())).unwrap();
    assert_eq!(fs::read(place).unwrap(), b"right");
    assert_eq!(server.requests(), 2);
}

/// A file that is not there is asked for once, one that the server has trouble with several times.
#[test]
fn only_what_may_pass_is_tried_again() {
    for (status, requests) in [(404, 1), (403, 1), (503, TRIES), (429, TRIES)] {
        let server = Fixture::new(Manner {
            status,
            ..Manner::plain(b"m")
        });
        let files = one(b"m");
        let refused = server.hub.fetch(&files, &files.files[0], |_| Continue(()));
        assert!(
            matches!(refused, Err(DownloadError::Request { .. })),
            "{status}"
        );
        assert_eq!(server.requests(), requests, "{status}");
    }
}

#[test]
fn two_downloads_of_a_file_never_mix() {
    let (server, files) = (Fixture::new(Manner::plain(b"m")), one(b"m"));
    let file = &files.files[0];
    let (_, part) = server.hub.blob(&files.repo, &file.sha256);
    fs::create_dir_all(part.parent().unwrap()).unwrap();
    let other = fs::File::create(&part).unwrap();
    other.lock().unwrap();
    let refused = server.hub.fetch(&files, file, |_| Continue(()));
    assert!(matches!(refused, Err(DownloadError::Busy(_))));
    drop(other);
    assert!(server.hub.fetch(&files, file, |_| Continue(())).is_ok());
}

/// The cache is where Hugging Face's documentation says its tools look, the narrower variable first.
#[test]
fn the_cache_is_that_of_hugging_faces_tools() {
    let variables = [
        ("HOME", "/h", "/h/.cache/huggingface/hub"),
        ("XDG_CACHE_HOME", "/x", "/x/huggingface/hub"),
        ("HF_HOME", "/f", "/f/hub"),
    ];
    assert_eq!(cache(|_| None), None);
    for count in 1..=variables.len() {
        let set = |name: &str| {
            let mut set = variables[..count].iter();
            set.find(|(variable, ..)| *variable == name)
                .map(|(_, value, _)| (*value).into())
        };
        assert_eq!(cache(set), Some(PathBuf::from(variables[count - 1].2)));
    }
}
