//! The schemes by which makers of files name tensors and settings, each translated to the names yas reads.

mod aether;
mod deepseek;
mod dfly;
mod hy;
mod maya;
mod mistral;
pub(super) mod pictures;
mod strata;
pub(super) mod tekken;

use super::{Listing, MakeError, Metadata, MetadataError};

/// The settings and tensors of a model.
type Named = (Metadata, Listing);

/// A scheme of names.
struct Scheme {
    /// Whether a file's settings and tensors are named by it.
    names: fn(&Metadata, &Listing) -> bool,
    /// Gives the settings and the tensors under the names yas reads.
    translate: fn(&Metadata, &Listing) -> Result<Named, NamesError>,
}

/// The schemes besides yas's own names, which are those of llama.cpp.
/// The first that fits is taken, so one that adds to another's names goes before it.
const SCHEMES: [Scheme; 8] = [
    Scheme {
        names: deepseek::names,
        translate: deepseek::translate,
    },
    Scheme {
        names: hy::names,
        translate: hy::translate,
    },
    Scheme {
        names: dfly::names,
        translate: dfly::translate,
    },
    Scheme {
        names: maya::names,
        translate: maya::translate,
    },
    Scheme {
        names: pictures::names,
        translate: pictures::translate,
    },
    Scheme {
        names: aether::names,
        translate: aether::translate,
    },
    Scheme {
        names: strata::names,
        translate: strata::translate,
    },
    Scheme {
        names: mistral::names,
        translate: mistral::translate,
    },
];

/// Why names cannot be translated.
#[derive(Debug, thiserror::Error)]
pub enum NamesError {
    #[error("the parameters of the model: {0}")]
    Parameters(#[from] serde_json::Error),
    #[error("yas does not run a model whose {name} is {found}, only {runs}")]
    Unsupported {
        name: &'static str,
        found: String,
        runs: &'static str,
    },
    #[error("the pattern of layers holds `{0}`, which yas does not know there")]
    Pattern(char),
    #[error(transparent)]
    Setting(#[from] MetadataError),
    #[error(transparent)]
    Make(#[from] MakeError),
}

/// Lists in `to` the matrices `own`, each named with its rows, that follow one another in the matrix that `of` holds
/// as `parts`, one below another; does nothing where `of` has none of them.
///
/// # Errors
///
/// [`MakeError::Rows`] when the parts have fewer rows than the matrices, or rows that no format joins.
fn split(
    to: &mut Listing,
    of: &Listing,
    parts: &[&str],
    own: impl IntoIterator<Item = (String, usize)>,
) -> Result<(), MakeError> {
    let Some(last) = parts.iter().rfind(|part| of.has(part)) else {
        return Ok(());
    };
    let mut end = 0;
    for (name, rows) in own {
        let wanted = end..end + rows;
        let (mut first, mut runs) = (0, Vec::new());
        for part in parts {
            let start = first;
            first += of.height(part);
            let held = wanted.start.max(start)..wanted.end.min(first);
            if !held.is_empty() {
                runs.push((*part, held.start - start..held.end - start));
            }
        }
        if first < wanted.end {
            return Err(MakeError::Rows((*last).to_owned()));
        }
        end = wanted.end;
        to.rows(name, of, &runs)?;
    }
    Ok(())
}

/// The settings and tensors of a model under the names yas reads, where they come under others.
pub(super) fn translated(
    metadata: &Metadata,
    tensors: &Listing,
) -> Result<Option<Named>, NamesError> {
    (SCHEMES.iter())
        .find(|scheme| (scheme.names)(metadata, tensors))
        .map(|scheme| (scheme.translate)(metadata, tensors))
        .transpose()
}

#[cfg(test)]
mod tests;
