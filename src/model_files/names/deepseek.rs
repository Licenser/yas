//! DeepSeek V4.1's image encoder in llama.cpp's files: the names are those yas reads, but its product that joins the
//! patches of a token takes their values in another order.

#[cfg(test)]
mod tests;

use super::{Named, NamesError};
use crate::model_files::{Listing, Metadata};
use crate::vision::config::{ARCHITECTURE, DEEPSEEK, MERGE};

/// The product that joins the patches of a token.
const JOINS: &str = "mm.1.weight";

/// Whether `metadata` is that of such an encoder.
pub(super) fn names(metadata: &Metadata, _: &Listing) -> bool {
    let kind = metadata.str(&format!("{ARCHITECTURE}.projector_type"));
    kind.is_ok_and(|kind| kind == DEEPSEEK)
}

/// The settings and tensors as yas reads them: the joining product takes a token's patches one after another, which
/// the file has it take value by value, the first of each patch before the second.
pub(super) fn translate(metadata: &Metadata, tensors: &Listing) -> Result<Named, NamesError> {
    let mut own = Listing::default();
    for name in tensors.names() {
        own.take(name.to_owned(), tensors, name);
    }
    let side = metadata.u64(&format!("{ARCHITECTURE}.{MERGE}"));
    let side = side.ok().and_then(|side| usize::try_from(side).ok());
    if let Some(side) = side.filter(|&side| side > 0) {
        own.regrouped(JOINS.to_owned(), tensors, JOINS, side.saturating_pow(2))?;
    }
    Ok((metadata.pairs().collect(), own))
}
