//! What a model's files lack for it to run, which their settings and the names of their tensors tell.

#[cfg(test)]
mod tests;

use super::{Architecture, LoadError};
use crate::deepseek41;
use crate::deepseek41::model::draft;
use crate::engram::load::JOINT_TABLE;
use crate::model_files::{Absent, ModelFiles};
use crate::qwen4;
use crate::vision;
use std::path::Path;

/// What a model's files lack for it to run.
#[derive(Debug, thiserror::Error)]
pub enum Lack {
    #[error(
        "the file holds a next-token layer alone, which drafts for a model: `--drafter` takes it"
    )]
    Model,
    #[error("{0}")]
    Shards(Absent),
    #[error("no file holds {}, which `--tables` adds from another file", .0.join(" or "))]
    Tables(Vec<String>),
}

/// Whether `files` hold the next-token layer of a model without the layers before it.
fn drafts_only(files: &ModelFiles) -> bool {
    let mut next = files.names().filter(|name| name.contains(".nextn."));
    next.next().is_some() && !files.names().any(|name| name.starts_with("blk.0."))
}

/// What a file is to yas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Model,
    Drafter,
    Encoder,
    Lora,
}

impl Kind {
    /// What the file at `path` is, the first of its split where it is of one.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when it cannot be read, or is nothing that yas runs.
    pub fn of(path: &Path) -> Result<Self, LoadError> {
        let files = ModelFiles::open(path)?;
        let is = |key: &str, text: &str| files.metadata().str(key).is_ok_and(|its| its == text);
        if is("general.type", "adapter") {
            return Ok(Self::Lora);
        }
        if is("general.architecture", vision::config::ARCHITECTURE) {
            return Ok(Self::Encoder);
        }
        if is("general.architecture", draft::ARCHITECTURE) || drafts_only(&files) {
            return Ok(Self::Drafter);
        }
        Architecture::of(files.metadata()).map(|_| Self::Model)
    }
}

/// What `files` lack, as far as it shows before their settings are read.
pub(super) fn before_settings(files: &ModelFiles) -> Option<Lack> {
    drafts_only(files).then_some(Lack::Model)
}

impl Architecture {
    /// The names of the tables that tokens look rows up in, which `files` may leave to others, and the length of the
    /// rows.
    fn tables(&self, files: &ModelFiles) -> (Vec<String>, usize) {
        match self {
            Self::DeepSeek(config) => {
                let row = config.engram.as_ref().map_or(0, |sizes| sizes.head_dim);
                let tables = if files.row(JOINT_TABLE).is_some() {
                    vec![JOINT_TABLE.to_owned()]
                } else {
                    deepseek41::load::tables(config).collect()
                };
                (tables, row)
            }
            Self::Qwen4(config) => (vec![qwen4::model::TABLE.to_owned()], config.ple.head_dim),
            Self::Hy(config) => (vec![JOINT_TABLE.to_owned()], config.engram.head_dim),
            Self::NemoChonk(_) | Self::Glm(_) => (Vec::new(), 0),
        }
    }

    /// What `files`, with all that was added to them, lack of the model.
    pub(super) fn lack(&self, files: &ModelFiles) -> Option<Lack> {
        let (mut tables, row) = self.tables(files);
        // Shards of no more tensors than the tables hold nothing else.
        let of_tables = |absent: &Absent| {
            let count = absent
                .tensors()
                .and_then(|count| usize::try_from(count).ok());
            count.is_some_and(|count| count <= tables.len())
        };
        if let Some(absent) = files.absent().filter(|absent| !of_tables(absent)) {
            return Some(Lack::Shards(absent.clone()));
        }
        tables.retain(|name| files.row(name) != Some(row as u64));
        (!tables.is_empty()).then_some(Lack::Tables(tables))
    }
}
