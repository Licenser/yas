//! What a model's files lack for it to run, which their settings and the names of their tensors tell.

#[cfg(test)]
mod tests;

use super::Architecture;
use crate::deepseek41;
use crate::model_files::{Absent, ModelFiles};
use crate::qwen4;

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

/// What `files` lack, as far as it shows before their settings are read.
pub(super) fn before_settings(files: &ModelFiles) -> Option<Lack> {
    drafts_only(files).then_some(Lack::Model)
}

impl Architecture {
    /// The names of the tables that tokens look rows up in, which files may leave to others.
    fn tables(&self) -> Vec<String> {
        match self {
            Self::DeepSeek(config) => deepseek41::load::tables(config).collect(),
            Self::Qwen4(_) => vec![qwen4::model::TABLE.to_owned()],
            Self::NemoChonk(_) => Vec::new(),
        }
    }

    /// What `files`, with all that was added to them, lack of the model.
    pub(super) fn lack(&self, files: &ModelFiles) -> Option<Lack> {
        let mut tables = self.tables();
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
        tables.retain(|name| !files.has(name));
        (!tables.is_empty()).then_some(Lack::Tables(tables))
    }
}
