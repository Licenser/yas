//! Files of Hugging Face, downloaded into the cache that its own tools keep them in, so that these find them too.

#[cfg(test)]
pub(crate) mod tests;

use crate::catalog::{Commit, File, Files, Repo, RepoPath, Sha256};
use crate::gpu::Bytes;
use sha2::Digest;
use std::ffi::{CString, OsString};
use std::fs::{self, OpenOptions, TryLockError};
use std::io::{self, ErrorKind, Read, Write};
use std::ops::ControlFlow;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::time::Duration;
use std::{env, mem, thread};
use ureq::Agent;

/// How often a download is taken up again without a byte arriving in between.
const TRIES: u32 = 6;
/// How long a connection may stay silent.
const SILENCE: Duration = Duration::from_secs(30);

/// Why a file is not downloaded.
#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    #[error("cannot download {path} of {repo}: {source}")]
    Request {
        repo: Repo,
        path: RepoPath,
        source: Box<ureq::Error>,
    },
    #[error(
        "{path} of {repo} arrived with another checksum than the catalog has, and was deleted; try again"
    )]
    Differs { repo: Repo, path: RepoPath },
    #[error("the download was stopped")]
    Stopped,
    #[error("another yas is downloading {0}")]
    Busy(RepoPath),
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
}

/// An error with the file or folder at `path`.
fn at(path: &Path) -> impl FnOnce(io::Error) -> DownloadError {
    let path = path.to_owned();
    |source| DownloadError::Io { path, source }
}

/// What was told how far a download is, as whether it goes on.
fn goes_on(told: ControlFlow<()>) -> Result<(), DownloadError> {
    match told {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => Err(DownloadError::Stopped),
    }
}

/// Why a file stopped arriving.
enum Broken {
    /// The connection.
    Net(ureq::Error),
    /// The place it is written to, or whoever is told of it.
    Here(DownloadError),
}

/// Whether what failed with `error` may work a moment later.
fn passes(error: &ureq::Error) -> bool {
    match error {
        ureq::Error::StatusCode(code) => matches!(code, 408 | 429 | 500..),
        ureq::Error::BadUri(_) | ureq::Error::Tls(_) => false,
        _ => true,
    }
}

/// Reads all of `from` in pieces, which `each` takes.
fn pieces<E>(
    mut from: impl Read,
    failed: impl FnOnce(io::Error) -> E,
    mut each: impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<(), E> {
    let mut piece = vec![0; 1 << 20];
    loop {
        match from.read(&mut piece) {
            Ok(0) => return Ok(()),
            Ok(read) => each(&piece[..read])?,
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(failed(err)),
        }
    }
}

/// The part of a file that has arrived, which stays for the next try when a download ends early.
struct Part {
    path: PathBuf,
    file: fs::File,
    hash: sha2::Sha256,
    bytes: u64,
}

impl Part {
    /// The part at `path`, begun where there is none, of a file of `whole` bytes.
    fn open(
        path: PathBuf,
        whole: u64,
        told: &mut impl FnMut(Bytes) -> ControlFlow<()>,
    ) -> Result<Option<Self>, DownloadError> {
        let mut options = OpenOptions::new();
        let options = options.read(true).append(true).create(true);
        let file = options.open(&path).map_err(at(&path))?;
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(err)) => return Err(at(&path)(err)),
        }
        let mut part = Self {
            path,
            file,
            hash: sha2::Sha256::new(),
            bytes: 0,
        };
        if part.file.metadata().map_err(at(&part.path))?.len() > whole {
            part.restart()?;
        }
        let (hash, bytes) = (&mut part.hash, &mut part.bytes);
        pieces(&part.file, at(&part.path), |piece| {
            hash.update(piece);
            *bytes += piece.len() as u64;
            goes_on(told(as_bytes(*bytes)))
        })?;
        Ok(Some(part))
    }

    fn push(&mut self, piece: &[u8]) -> Result<(), DownloadError> {
        self.file.write_all(piece).map_err(at(&self.path))?;
        self.hash.update(piece);
        self.bytes += piece.len() as u64;
        Ok(())
    }

    /// Drops what has arrived.
    fn restart(&mut self) -> Result<(), DownloadError> {
        self.file.set_len(0).map_err(at(&self.path))?;
        (self.hash, self.bytes) = (sha2::Sha256::new(), 0);
        Ok(())
    }
}

/// `bytes` as an amount of memory, which a file is mapped into.
fn as_bytes(bytes: u64) -> Bytes {
    Bytes(usize::try_from(bytes).unwrap_or(usize::MAX))
}

/// The checksum of the file at `path`, `told` how far it has come.
fn checksum(
    path: &Path,
    told: &mut impl FnMut(Bytes) -> ControlFlow<()>,
) -> Result<Sha256, DownloadError> {
    let file = fs::File::open(path).map_err(at(path))?;
    let (mut hash, mut bytes) = (sha2::Sha256::new(), 0);
    pieces(file, at(path), |piece| {
        hash.update(piece);
        bytes += piece.len();
        goes_on(told(Bytes(bytes)))
    })?;
    Ok(Sha256::of(hash))
}

impl Sha256 {
    fn of(hash: sha2::Sha256) -> Self {
        Self(hash.finalize().into())
    }
}

/// Hugging Face, and the folder that its files are kept in on this machine.
#[derive(Clone, Debug)]
pub struct Hub {
    url: String,
    cache: PathBuf,
    agent: Agent,
    /// The wait before the first new try, which doubles with each.
    pause: Duration,
}

impl Hub {
    /// The hub at `url` with its files in `cache`.
    fn new(url: &str, cache: PathBuf, pause: Duration) -> Self {
        let config = Agent::config_builder()
            .timeout_connect(Some(SILENCE))
            .timeout_recv_response(Some(SILENCE))
            .timeout_per_read(Some(SILENCE));
        Self {
            url: url.trim_end_matches('/').to_owned(),
            cache,
            agent: config.build().into(),
            pause,
        }
    }

    /// The hub with its files in `folder`, or without one where Hugging Face's own tools keep them for this user, if
    /// they have a home folder.
    #[must_use]
    pub fn of_user(folder: Option<PathBuf>) -> Option<Self> {
        let set = |name: &str| env::var_os(name).filter(|value| !value.is_empty());
        let url = env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
        let cache = folder.or_else(|| cache(set))?;
        Some(Self::new(&url, cache, Duration::from_secs(1)))
    }

    /// The folder that the files are kept in.
    #[must_use]
    pub fn cache(&self) -> &Path {
        &self.cache
    }

    /// The folder of the repository `repo`.
    fn folder(&self, repo: &Repo) -> PathBuf {
        let name = repo.to_string().replace('/', "--");
        self.cache.join(format!("models--{name}"))
    }

    /// Where the file `path` of `files` is once it is downloaded.
    #[must_use]
    pub fn place(&self, files: &Files, path: &RepoPath) -> PathBuf {
        let snapshot = self.folder(&files.repo).join("snapshots");
        snapshot
            .join(files.commit.to_string())
            .join(path.to_string())
    }

    /// The bytes of `files` that have not arrived yet.
    #[must_use]
    pub fn missing(&self, files: &Files) -> Bytes {
        let missing = files.files.iter();
        Bytes(missing.map(|file| self.missing_of(files, file).0).sum())
    }

    /// The bytes of `file`, which is of `files`, that have not arrived yet.
    #[must_use]
    pub fn missing_of(&self, files: &Files, file: &File) -> Bytes {
        let size = |path: &Path| fs::metadata(path).map_or(0, |file| file.len());
        let (blob, part) = self.blob(&files.repo, &file.sha256);
        let whole = [self.place(files, &file.path), blob];
        if whole.iter().any(|path| size(path) == file.bytes.0 as u64) {
            return Bytes(0);
        }
        Bytes(file.bytes.0.saturating_sub(as_bytes(size(&part)).0))
    }

    /// The bytes that the cache has room for.
    ///
    /// # Errors
    ///
    /// [`DownloadError::Io`] when the file system does not tell.
    pub fn room(&self) -> Result<Bytes, DownloadError> {
        // The folder is made with the first download.
        let there = self.cache.ancestors().find(|folder| folder.is_dir());
        let there = there.unwrap_or(&self.cache);
        room(there).map_err(at(there))
    }

    /// Where the content with `sum` is kept, and what has arrived of it.
    fn blob(&self, repo: &Repo, sum: &Sha256) -> (PathBuf, PathBuf) {
        let blobs = self.folder(repo).join("blobs");
        (
            blobs.join(sum.to_string()),
            blobs.join(format!("{sum}.part")),
        )
    }

    /// Downloads `file` of `files`, but for what is here of it, and gives where it is; `told` how much of it is here,
    /// and says whether to go on. A file that is here already is read all the same, for its checksum.
    ///
    /// # Errors
    ///
    /// [`DownloadError`] when the file cannot be had, is not the one that the catalog has, or `told` ends it.
    pub fn fetch(
        &self,
        files: &Files,
        file: &File,
        mut told: impl FnMut(Bytes) -> ControlFlow<()>,
    ) -> Result<PathBuf, DownloadError> {
        let place = self.place(files, &file.path);
        let (blob, part) = self.blob(&files.repo, &file.sha256);
        if holds(&place, file, &mut told)? {
            return Ok(place);
        }
        if holds(&blob, file, &mut told)? {
            link(&blob, &place, &file.path)?;
            return Ok(place);
        }
        if let Some(folder) = blob.parent() {
            fs::create_dir_all(folder).map_err(at(folder))?;
        }
        let part = Part::open(part, file.bytes.0 as u64, &mut told)?;
        let mut part = part.ok_or_else(|| DownloadError::Busy(file.path.clone()))?;
        self.fill(&mut part, files, file, &mut told)?;
        if Sha256::of(mem::take(&mut part.hash)) != file.sha256 {
            fs::remove_file(&part.path).map_err(at(&part.path))?;
            let (repo, path) = (files.repo.clone(), file.path.clone());
            return Err(DownloadError::Differs { repo, path });
        }
        fs::rename(&part.path, &blob).map_err(at(&part.path))?;
        link(&blob, &place, &file.path)?;
        Ok(place)
    }

    /// Reads on until `part` is the whole of `file`, taking it up again where the connection breaks.
    fn fill(
        &self,
        part: &mut Part,
        files: &Files,
        file: &File,
        told: &mut impl FnMut(Bytes) -> ControlFlow<()>,
    ) -> Result<(), DownloadError> {
        let Files { repo, commit, .. } = files;
        let url = self.address(repo, commit, &file.path);
        let (whole, mut tries) = (file.bytes.0 as u64, 0);
        while part.bytes < whole {
            let before = part.bytes;
            let broken = match self.read_on(&url, part, whole, told) {
                // A body that ends early is a broken connection too.
                Ok(()) => ureq::Error::from(io::Error::from(ErrorKind::UnexpectedEof)),
                Err(Broken::Net(err)) => err,
                Err(Broken::Here(err)) => return Err(err),
            };
            tries = if part.bytes > before { 0 } else { tries + 1 };
            if part.bytes < whole {
                if tries == TRIES || !passes(&broken) {
                    return Err(DownloadError::Request {
                        repo: repo.clone(),
                        path: file.path.clone(),
                        source: Box::new(broken),
                    });
                }
                tracing::debug!("{} at {} bytes: {broken}", file.path, part.bytes);
                thread::sleep(self.pause * 2_u32.pow(tries));
            }
        }
        Ok(())
    }

    /// The address of `path` in `repo` at `commit`.
    fn address(&self, repo: &Repo, commit: &Commit, path: &RepoPath) -> String {
        format!("{}/{repo}/resolve/{commit}/{path}", self.url)
    }

    /// Adds to `part` what `url` sends of the rest of its `whole` bytes.
    fn read_on(
        &self,
        url: &str,
        part: &mut Part,
        whole: u64,
        told: &mut impl FnMut(Bytes) -> ControlFlow<()>,
    ) -> Result<(), Broken> {
        let mut request = self.agent.get(url);
        if part.bytes > 0 {
            request = request.header("Range", format!("bytes={}-", part.bytes));
        }
        let answer = request.call().map_err(Broken::Net)?;
        // A server that sends no ranges sends the file from its start.
        if part.bytes > 0 && answer.status().as_u16() != 206 {
            part.restart().map_err(Broken::Here)?;
        }
        let body = answer.into_body().into_reader().take(whole - part.bytes);
        pieces(
            body,
            |err| Broken::Net(err.into()),
            |piece| {
                part.push(piece).map_err(Broken::Here)?;
                goes_on(told(as_bytes(part.bytes))).map_err(Broken::Here)
            },
        )
    }
}

/// Whether `path` is there and has the content of `file`, `told` how much of it has been read.
fn holds(
    path: &Path,
    file: &File,
    told: &mut impl FnMut(Bytes) -> ControlFlow<()>,
) -> Result<bool, DownloadError> {
    let size = fs::metadata(path).map(|file| file.len());
    let whole = size.is_ok_and(|size| size == file.bytes.0 as u64);
    Ok(whole && checksum(path, told)? == file.sha256)
}

/// Has `place`, which is `path` in its snapshot, lead to `blob` as Hugging Face's tools do it.
fn link(blob: &Path, place: &Path, path: &RepoPath) -> Result<(), DownloadError> {
    let folders = path.to_string().matches('/').count();
    let name = blob.file_name().unwrap_or_default();
    let up = PathBuf::from("../".repeat(folders + 2));
    if let Some(folder) = place.parent() {
        fs::create_dir_all(folder).map_err(at(folder))?;
    }
    match fs::remove_file(place) {
        Err(err) if err.kind() != ErrorKind::NotFound => return Err(at(place)(err)),
        _ => {}
    }
    symlink(up.join("blobs").join(name), place).map_err(at(place))
}

/// The folder that Hugging Face's tools keep files in, by the variables that are `set`.
fn cache(set: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let folder = |name| set(name).map(PathBuf::from);
    let home = || {
        let caches = folder("XDG_CACHE_HOME").or_else(|| Some(folder("HOME")?.join(".cache")));
        Some(caches?.join("huggingface"))
    };
    Some(folder("HF_HOME").or_else(home)?.join("hub"))
}

/// The bytes that a user may still write to the file system of `folder`.
fn room(folder: &Path) -> io::Result<Bytes> {
    let path = CString::new(folder.as_os_str().as_bytes())?;
    // SAFETY: a `statvfs` is plain numbers, for which zeros are valid.
    let mut found: libc::statvfs = unsafe { mem::zeroed() };
    // SAFETY: `path` ends in a zero, and `found` is a `statvfs` to write to.
    if unsafe { libc::statvfs(path.as_ptr(), &raw mut found) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(as_bytes(found.f_bavail * found.f_frsize))
}
