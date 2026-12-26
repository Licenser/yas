//! The n-grams that text read most, in a file from one start to the next, so that their rows are in memory
//! before text reads them again.

#[cfg(test)]
mod tests;

use super::cache::{Cache, MOST_ROWS};
use super::{LookupTable, READ_AHEAD, READERS};
use crate::aside::Aside;
use crate::engine::learned::file::replace;
use crate::ngram::{NgramHash, NgramKey};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};
use std::{fs, io, vec};

/// The most n-grams the file holds for a table: their rows are read in seconds, and many more of them
/// add little.
const MOST: usize = 1 << 16;

/// How long the answers after a first one share a write of the file.
const EVERY: Duration = Duration::from_mins(1);

/// The version of the file that yas writes.
const VERSION: u64 = 1;

/// The tables a model looks its n-grams' rows up in, by hashed layer, and the hash that says which rows.
pub struct Lookups<'m> {
    pub hash: &'m NgramHash,
    pub tables: Vec<&'m LookupTable<'m>>,
}

/// An n-gram, and how often text read it again.
type Read = (NgramKey, u32);

/// What the file holds: by table, each n-gram's hash, length and reads.
#[derive(Default, Serialize, Deserialize)]
struct Saved {
    version: u64,
    tables: Vec<Vec<(i64, u8, u32)>>,
}

/// Why a file is of no use.
#[derive(Debug, thiserror::Error)]
enum FileError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("it is damaged: {0}")]
    Damaged(#[from] serde_json::Error),
    #[error("it is in a version of the format that this yas does not read")]
    Version,
}

/// The n-grams of a model's file, whose rows come into memory between answers, and the thread that writes
/// the file.
pub struct Remembered {
    /// By table, the n-grams whose rows are yet to come, the most read first.
    left: Vec<vec::IntoIter<Read>>,
    file: Aside<()>,
}

impl Remembered {
    /// Opens the file at `path` for the n-grams of `lookups`; `None` where none of the tables stays on
    /// disk, or the file is of no use.
    #[must_use]
    pub fn open(path: PathBuf, lookups: &Lookups) -> Option<Self> {
        let caches: Vec<_> = (lookups.tables.iter())
            .map(|table| table.cache.clone())
            .collect();
        if caches.iter().all(Option::is_none) {
            return None;
        }
        let told = path.display().to_string();
        let started = read(&path, lookups).and_then(|before| {
            let left = before.clone().into_iter().map(Vec::into_iter).collect();
            let keep = move |answers| keep(&path, &before, &caches, &answers);
            let file = Aside::start("ngrams", keep)?;
            Ok(Self { left, file })
        });
        match started {
            Ok(its) => {
                let ngrams: usize = its.left.iter().map(ExactSizeIterator::len).sum();
                tracing::info!("{ngrams} n-grams that text read most are remembered in {told}");
                Some(its)
            }
            Err(err) => {
                tracing::warn!("yas remembers no n-grams in this run: {told}: {err}");
                None
            }
        }
    }

    /// Has the n-grams that an answer read written to the file soon.
    pub fn answered(&self) {
        self.file.hand(());
    }

    /// Brings the rows of the next few n-grams of the file into memory; whether some were left.
    pub fn recall(&mut self, lookups: &Lookups) -> bool {
        let mut some = false;
        READ_AHEAD.in_place_scope_fifo(|scope| {
            for (index, (&table, left)) in lookups.tables.iter().zip(&mut self.left).enumerate() {
                let Some(cache) = &table.cache else { continue };
                for (key, reads) in left.by_ref().take(READERS) {
                    some = true;
                    if !cache.recall(key, reads) {
                        continue;
                    }
                    scope.spawn_fifo(move |_| {
                        let mut rows = [0; MOST_ROWS];
                        let rows = &mut rows[..table.heads];
                        lookups.hash.rows_of(index, key, rows);
                        for (at, &row) in rows.iter().enumerate() {
                            table.bring(key, at, row);
                        }
                    });
                }
            }
        });
        if some && self.left.iter().all(|left| left.len() == 0) {
            tracing::debug!("the rows of the remembered n-grams are in memory");
        }
        some
    }
}

/// The n-grams in the file at `path` for each table of `lookups`, the most read first. Their reads count
/// half, so that text of long ago makes way.
fn read(path: &Path, lookups: &Lookups) -> Result<Vec<Vec<Read>>, FileError> {
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let mut tables = match fs::read(path) {
        Ok(bytes) => {
            let saved: Saved = serde_json::from_slice(&bytes)?;
            if saved.version != VERSION {
                return Err(FileError::Version);
            }
            saved.tables
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(err) => return Err(err.into()),
    };
    tables.resize_with(lookups.tables.len(), Vec::new);
    let lengths = lookups.hash.max_ngram() - 1;
    let halved = |ngrams: Vec<(i64, u8, u32)>| {
        let hashed = (ngrams.into_iter()).filter(|&(_, length, _)| usize::from(length) < lengths);
        hashed
            .map(|(hash, length, reads)| (NgramKey { hash, length }, reads / 2))
            .collect()
    };
    Ok(tables.into_iter().map(halved).collect())
}

/// Writes the n-grams read most, of those `before` and those in `caches`, to the file at `path` within
/// [`EVERY`] of an answer.
fn keep(path: &Path, before: &[Vec<Read>], caches: &[Option<Arc<Cache>>], answers: &Receiver<()>) {
    while answers.recv().is_ok() {
        let due = Instant::now() + EVERY;
        while (answers.recv_timeout(due.saturating_duration_since(Instant::now()))).is_ok() {}
        let tables = before.iter().zip(caches);
        let tables = tables.map(|(before, cache)| most_read(before, cache.as_deref()));
        let saved = Saved {
            version: VERSION,
            tables: tables.collect(),
        };
        let written = serde_json::to_vec(&saved).map_err(io::Error::from);
        if let Err(err) = written.and_then(|bytes| replace(path, &bytes)) {
            let path = path.display();
            tracing::warn!("cannot write the n-grams that text read most to {path}: {err}");
        }
    }
}

/// The [`MOST`] n-grams read most, of those `before` and those in `cache`, the most read first.
fn most_read(before: &[Read], cache: Option<&Cache>) -> Vec<(i64, u8, u32)> {
    let mut all: HashMap<_, _> = before.iter().copied().collect();
    for (key, reads) in cache.into_iter().flat_map(Cache::read_again) {
        let most = all.entry(key).or_default();
        *most = reads.max(*most);
    }
    let mut all: Vec<_> = (all.into_iter())
        .map(|(key, reads)| (key.hash, key.length, reads))
        .collect();
    let order = |&(hash, length, reads): &(i64, u8, u32)| (Reverse(reads), length, hash);
    if all.len() > MOST {
        all.select_nth_unstable_by_key(MOST, order);
        all.truncate(MOST);
    }
    all.sort_unstable_by_key(order);
    all
}
