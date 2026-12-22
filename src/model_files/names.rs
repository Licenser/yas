//! The schemes by which makers of files name tensors and settings, each translated to the names yas reads.

mod mistral;
mod strata;
pub(super) mod tekken;

use super::{Listing, MakeError, Metadata};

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
const SCHEMES: [Scheme; 2] = [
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
    Make(#[from] MakeError),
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
