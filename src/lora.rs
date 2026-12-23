//! Reads LoRA files: low-rank changes to a model's matrices, which its weights take on as they are
//! read.

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

use crate::matrix::{Matrix, MatrixError};
use crate::model_files::{FileError, MetadataError, ModelFiles, TensorRef};
use crate::weights::LowRank;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::io;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};

/// What the name of a matrix ends with in a LoRA file, for the two halves of the change to it: from
/// the matrix's columns to the rank, and from there to its rows.
const HALVES: [&str; 2] = [".lora_a", ".lora_b"];

/// A LoRA file, and how many times over its changes apply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub struct Source {
    pub path: PathBuf,
    pub scale: f32,
}

impl FromStr for Source {
    type Err = Infallible;

    /// A path, or one with `:` and a scale after it.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let scaled = text.rsplit_once(':').and_then(|(path, scale)| {
            let scale = scale.parse().ok().filter(|scale: &f32| scale.is_finite())?;
            (!path.is_empty()).then_some((path, scale))
        });
        let (path, scale) = scaled.unwrap_or((text, 1.0));
        Ok(Self {
            path: path.into(),
            scale,
        })
    }
}

impl From<String> for Source {
    fn from(text: String) -> Self {
        let Ok(source) = text.parse();
        source
    }
}

impl From<Source> for String {
    /// The text it is read from, its scale always with it, as a path may end like one.
    fn from(Source { path, scale }: Source) -> Self {
        format!("{}:{scale}", path.display())
    }
}

/// Why a model cannot take on a LoRA.
#[derive(Debug, thiserror::Error)]
pub enum LoraError {
    #[error("cannot open the LoRA: {0}")]
    File(#[from] FileError),
    #[error("cannot read the LoRA {}: {source}", path.display())]
    Metadata {
        path: PathBuf,
        source: MetadataError,
    },
    #[error("{} is no LoRA: its {key} is {found}, not {expected}", path.display())]
    Kind {
        path: PathBuf,
        key: &'static str,
        found: String,
        expected: String,
    },
    #[error("the LoRA {} applies only from certain tokens on, which yas cannot do", path.display())]
    Invoked { path: PathBuf },
    #[error("the LoRA {} holds {name}, which is no low-rank change", path.display())]
    Tensor { path: PathBuf, name: String },
    #[error("the LoRA {} holds half a change to {name}", path.display())]
    Half { path: PathBuf, name: String },
    #[error(
        "the LoRA {} changes {name} by {down:?} and {up:?}, which do not fit the model's {matrix:?}",
        path.display()
    )]
    Shape {
        path: PathBuf,
        name: String,
        down: Vec<u64>,
        up: Vec<u64>,
        matrix: [usize; 3],
    },
    #[error("the LoRA {}, tensor {name}: {source}", path.display())]
    Matrix {
        path: PathBuf,
        name: String,
        source: MatrixError,
    },
    #[error("no memory for the changes to {name}: {source}")]
    Memory { name: String, source: io::Error },
    #[error("the LoRA {} changes {name}, which the model does not have", path.display())]
    Missing { path: PathBuf, name: String },
    #[error("the LoRA {} changes {name}, which yas cannot change", path.display())]
    Unchangeable { path: PathBuf, name: String },
}

/// The LoRAs a model takes on together.
#[derive(Debug)]
pub struct Loras {
    files: Vec<Lora>,
    /// What they change, by the name of the model's tensor.
    targets: BTreeMap<String, Target>,
}

/// A LoRA file.
#[derive(Debug)]
struct Lora {
    source: Source,
    files: ModelFiles,
    /// What its changes are scaled by, before they are divided by their rank; 0 where the file sets
    /// none.
    alpha: f32,
}

/// A tensor that LoRAs change.
#[derive(Debug, Default)]
struct Target {
    /// The LoRAs, by their place among the files.
    changed_by: Vec<usize>,
    /// Whether the model read the tensor.
    read: AtomicBool,
    /// Whether the model took the changes on.
    changed: AtomicBool,
}

impl Loras {
    /// Opens the files of `sources`, LoRAs for a model of `architecture`.
    ///
    /// # Errors
    ///
    /// [`LoraError`] when a file cannot be read, or is not such a LoRA whole.
    pub fn open(sources: &[Source], architecture: &str) -> Result<Self, LoraError> {
        let mut targets: BTreeMap<String, Target> = BTreeMap::new();
        let mut files = Vec::with_capacity(sources.len());
        for (index, source) in sources.iter().enumerate() {
            let lora = Lora::open(source, architecture)?;
            for name in lora.targets()? {
                targets.entry(name).or_default().changed_by.push(index);
            }
            files.push(lora);
        }
        Ok(Self { files, targets })
    }

    /// Checks by the headers of the model's `files` that it has every tensor the LoRAs change, of a shape that the
    /// changes fit.
    ///
    /// # Errors
    ///
    /// [`LoraError::Missing`] or [`LoraError::Shape`] for the first change that does not fit.
    pub fn fit(&self, files: &ModelFiles) -> Result<(), LoraError> {
        for (name, target) in &self.targets {
            for &index in &target.changed_by {
                self.files[index].fits(name, files)?;
            }
        }
        Ok(())
    }

    /// Notes that the model reads tensor `name`.
    pub(crate) fn note_read(&self, name: &str) {
        if let Some(target) = self.targets.get(name) {
            target.read.store(true, Ordering::Relaxed);
        }
    }

    /// The changes to the `count` matrices of `rows` rows of `cols` values in tensor `name`, where
    /// any LoRA changes it.
    ///
    /// # Errors
    ///
    /// [`LoraError`] when a change does not fit the matrices or cannot be read.
    pub(crate) fn changes(
        &self,
        name: &str,
        [cols, rows, count]: [usize; 3],
    ) -> Result<Option<Vec<Change>>, LoraError> {
        let Some(target) = self.targets.get(name) else {
            return Ok(None);
        };
        let mut all: Option<Vec<Change>> = None;
        for &index in &target.changed_by {
            let more = self.files[index].changes(name, [cols, rows, count])?;
            all = Some(match all {
                Some(all) => all.into_iter().zip(more).map(|(a, b)| a.and(b)).collect(),
                None => more,
            });
        }
        target.changed.store(true, Ordering::Relaxed);
        Ok(all)
    }

    /// Checks that the model, which `has` the tensors it is asked for, took on every change to what
    /// it read, and says in the log which changes are to tensors it leaves unread.
    ///
    /// # Errors
    ///
    /// [`LoraError::Missing`] or [`LoraError::Unchangeable`] for the first change it did not take on.
    pub(crate) fn check(&self, has: impl Fn(&str) -> bool) -> Result<(), LoraError> {
        let mut unread = Vec::new();
        for (name, target) in &self.targets {
            if target.changed.load(Ordering::Relaxed) {
                continue;
            }
            let path = || self.files[target.changed_by[0]].source.path.clone();
            let name = name.clone();
            if !has(&name) {
                return Err(LoraError::Missing { path: path(), name });
            }
            if target.read.load(Ordering::Relaxed) {
                return Err(LoraError::Unchangeable { path: path(), name });
            }
            unread.push(name);
        }
        if !unread.is_empty() {
            let unread = unread.join(", ");
            tracing::warn!("LoRA changes to tensors the model does not use as it runs: {unread}");
        }
        Ok(())
    }
}

impl Lora {
    /// Opens the file of `source`, a LoRA for a model of `architecture`.
    fn open(source: &Source, architecture: &str) -> Result<Self, LoraError> {
        let path = || source.path.clone();
        let files = ModelFiles::open(&source.path)?;
        let metadata = files.metadata();
        let wrong = |source| LoraError::Metadata {
            path: path(),
            source,
        };
        for (key, expected) in [
            ("general.type", "adapter"),
            ("adapter.type", "lora"),
            ("general.architecture", architecture),
        ] {
            let found = metadata.str(key).map_err(wrong)?;
            if found != expected {
                return Err(LoraError::Kind {
                    path: path(),
                    key,
                    found: found.to_owned(),
                    expected: expected.to_owned(),
                });
            }
        }
        if metadata.get("adapter.alora.invocation_tokens").is_some() {
            return Err(LoraError::Invoked { path: path() });
        }
        let alpha = match metadata.f32("adapter.lora.alpha") {
            Err(MetadataError::Missing { .. }) => 0.0,
            alpha => alpha.map_err(wrong)?,
        };
        Ok(Self {
            source: source.clone(),
            files,
            alpha,
        })
    }

    /// The names of the tensors it changes.
    fn targets(&self) -> Result<Vec<String>, LoraError> {
        let path = || self.source.path.clone();
        let mut names = Vec::new();
        for (tensor, _) in self.files.tensors() {
            let halves = HALVES.map(|half| tensor.strip_suffix(half));
            let Some(name) = halves.into_iter().flatten().next() else {
                let name = tensor.to_owned();
                return Err(LoraError::Tensor { path: path(), name });
            };
            let name = name.to_owned();
            if self.halves(&name).is_none() {
                return Err(LoraError::Half { path: path(), name });
            }
            if halves[0].is_some() {
                names.push(name);
            }
        }
        Ok(names)
    }

    /// The two halves of its change to tensor `name`, where it has both.
    fn halves(&self, name: &str) -> Option<[TensorRef<'_>; 2]> {
        let [down, up] = HALVES.map(|half| self.files.tensor(&format!("{name}{half}")));
        Some([down?, up?])
    }

    /// Checks that `files` has tensor `name`, which it changes, of a shape that the change fits.
    fn fits(&self, name: &str, files: &ModelFiles) -> Result<(), LoraError> {
        let Some(tensor) = files.tensor(name) else {
            return Err(LoraError::Missing {
                path: self.source.path.clone(),
                name: name.to_owned(),
            });
        };
        let matrices = match *tensor.shape.dims() {
            // A stack may be stored as one matrix of all rows, of which the change alone tells the count.
            [cols, rows] => {
                let [down, _] = self.halves(name).expect("a change of this LoRA");
                let pairs = down.shape.dims().get(2).copied().unwrap_or(1);
                let count = if pairs > 0 && rows % pairs == 0 {
                    pairs
                } else {
                    1
                };
                [cols, rows / count, count]
            }
            [cols, rows, count] => [cols, rows, count],
            // Only the load tells whether the model takes a change to a tensor that is no matrix.
            _ => return Ok(()),
        };
        self.rank_and_pairs(name, matrices.map(length)).map(|_| ())
    }

    /// The rank of its change to the `count` matrices of `rows` rows of `cols` values in tensor `name`, and its
    /// pairs of halves: one for each matrix, or one for all their rows.
    fn rank_and_pairs(
        &self,
        name: &str,
        [cols, rows, count]: [usize; 3],
    ) -> Result<(usize, usize), LoraError> {
        let [down, up] = self.halves(name).expect("a change of this LoRA");
        let shape = |tensor: &TensorRef| match *tensor.shape.dims() {
            [cols] => Some([cols, 1, 1].map(length)),
            [cols, rows] => Some([cols, rows, 1].map(length)),
            [cols, rows, count] => Some([cols, rows, count].map(length)),
            _ => None,
        };
        let pairs = shape(&down).zip(shape(&up)).and_then(|(down, up)| {
            let [_, rank, pairs] = down;
            let fits = down[0] == cols
                && (pairs == 1 || pairs == count)
                && up == [rank, rows * count / pairs, pairs];
            fits.then_some((rank, pairs))
        });
        pairs.ok_or_else(|| LoraError::Shape {
            path: self.source.path.clone(),
            name: name.to_owned(),
            down: down.shape.dims().to_vec(),
            up: up.shape.dims().to_vec(),
            matrix: [cols, rows, count],
        })
    }

    /// Its changes to the `count` matrices of `rows` rows of `cols` values in tensor `name`, which
    /// it changes: a pair of halves for each, or one pair for all their rows.
    fn changes(
        &self,
        name: &str,
        [cols, rows, count]: [usize; 3],
    ) -> Result<Vec<Change>, LoraError> {
        let [down, up] = self.halves(name).expect("a change of this LoRA");
        let (rank, pairs) = self.rank_and_pairs(name, [cols, rows, count])?;
        let (down, mut up) = (self.values(name, &down)?, self.values(name, &up)?);
        let scale = self.scale(rank);
        for value in &mut up {
            *value *= scale;
        }
        let downs = down.chunks_exact(rank * cols).cycle();
        let ups = up.chunks_exact(rows * rank);
        // One pair for all reads every matrix's tokens alike.
        let downs = downs.take(if pairs == 1 { count } else { pairs });
        let changes = downs.zip(ups).map(|(down, up)| Change {
            cols,
            rank,
            down: down.to_vec(),
            up: up.to_vec(),
        });
        Ok(changes.collect())
    }

    /// What the product of two halves of `rank` is multiplied by.
    fn scale(&self, rank: usize) -> f32 {
        #[expect(clippy::cast_precision_loss, reason = "ranks are far below 2^23")]
        let rank = rank as f32;
        let own = if self.alpha == 0.0 {
            1.0
        } else {
            self.alpha / rank
        };
        self.source.scale * own
    }

    /// The values of `tensor`, a half of the change to tensor `name`.
    fn values(&self, name: &str, tensor: &TensorRef) -> Result<Vec<f32>, LoraError> {
        let dims = tensor.shape.dims();
        let dims = [dims[0], dims[1..].iter().product()];
        let bytes = tensor.bytes();
        let matrix = Matrix::new(tensor.kind, &dims, &bytes);
        let matrix = matrix.map_err(|source| LoraError::Matrix {
            path: self.source.path.clone(),
            name: name.to_owned(),
            source,
        })?;
        let mut values = vec![0.0; matrix.rows() * matrix.cols()];
        for (row, out) in values.chunks_exact_mut(matrix.cols()).enumerate() {
            matrix.row(row, out);
        }
        Ok(values)
    }
}

/// A low-rank change to a matrix, scaled: the product of `up` and `down`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Change {
    cols: usize,
    rank: usize,
    /// `rank` rows of `cols` values.
    down: Vec<f32>,
    /// A row of `rank` values for each of the matrix's.
    up: Vec<f32>,
}

impl Change {
    /// This and `other`, a change to the same matrix, as one.
    pub(crate) fn and(mut self, other: Self) -> Self {
        let rows = self.up.chunks_exact(self.rank);
        let rows = rows.zip(other.up.chunks_exact(other.rank));
        self.up = rows.flat_map(|(a, b)| [a, b].concat()).collect();
        self.down.extend(other.down);
        self.rank += other.rank;
        self
    }

    /// The change to a matrix of `rows` rows whose rows from `first` on are the matrix of this one.
    pub(crate) fn among(mut self, first: usize, rows: usize) -> Self {
        let mut up = vec![0.0; rows * self.rank];
        up[first * self.rank..][..self.up.len()].copy_from_slice(&self.up);
        self.up = up;
        self
    }

    /// The change as weights of `name` take it on.
    pub(crate) fn low_rank(&self, name: &str) -> Result<LowRank<'static>, LoraError> {
        let rows = self.up.len() / self.rank;
        LowRank::new(rows, self.cols, &self.down, &self.up).map_err(|source| LoraError::Memory {
            name: name.to_owned(),
            source,
        })
    }
}

/// A dimension GGUF stores, as the 64-bit targets this runs on hold it.
fn length(n: u64) -> usize {
    usize::try_from(n).expect("64-bit targets")
}
