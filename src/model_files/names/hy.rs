//! Hy4.1 Flash's image encoder in files with llama.cpp's names: its queries, keys and values are products of their
//! own, and those that join the patches of a token are convolutions.

#[cfg(test)]
mod tests;

use super::{Named, NamesError};
use crate::model_files::{Listing, Metadata};
use crate::vision::config::{ARCHITECTURE, HY};
use std::sync::Arc;

/// Whether `metadata` is that of such an encoder.
pub(super) fn names(metadata: &Metadata, _: &Listing) -> bool {
    let kind = metadata.str(&format!("{ARCHITECTURE}.projector_type"));
    kind.is_ok_and(|kind| kind == HY)
}

/// The settings and tensors as yas reads them: one product for a block's queries, keys and values, and products that
/// take a token's patches one after another.
pub(super) fn translate(metadata: &Metadata, tensors: &Listing) -> Result<Named, NamesError> {
    let mut own = Listing::default();
    for name in tensors.names() {
        if let Some(block) = name.strip_suffix(".attn_q.weight") {
            let apart = |of: &str| ["q", "k", "v"].map(|part| format!("{block}.attn_{part}.{of}"));
            let weights = apart("weight");
            let runs = weights
                .each_ref()
                .map(|part| (&**part, 0..tensors.height(part)));
            own.rows(format!("{block}.attn_qkv.weight"), tensors, &runs)?;
            let biases = apart("bias");
            let biases = biases.each_ref().map(|part| &**part);
            let added = vec![tensors.height(&weights[0]) as u64 * 3];
            let name = format!("{block}.attn_qkv.bias");
            own.values(
                name,
                tensors,
                &biases,
                added,
                Arc::new(<[Vec<f32>]>::concat),
            )?;
        } else if let Some(part) = name.strip_prefix("mm.pre_norm.") {
            own.take(format!("v.post_ln.{part}"), tensors, name);
        } else if name.starts_with("mm.") && name.ends_with(".weight") {
            own.convolved(name.to_owned(), tensors, name)?;
        } else {
            own.take(name.to_owned(), tensors, name);
        }
    }
    Ok((metadata.pairs().collect(), own))
}
