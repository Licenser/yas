//! Hy4.1 Flash's draft stages in ISTA's files: the names are those yas reads, but for the correction of the logits, and
//! settings that follow from the weights or from `DFly2.1` itself are left out.

#[cfg(test)]
pub(super) mod tests;

use super::{Named, NamesError};
use crate::hy::draft::ARCHITECTURE;
use crate::model_files::{Listing, Metadata, Value};

/// The start of the names of what corrects the logits, as such files have it and as yas reads it.
const CORRECTION: &str = "dfly_correction_";
const READ_AS: &str = "dfly_logit_correction_";

/// Whether `tensors` are those of such a drafter.
pub(super) fn names(metadata: &Metadata, tensors: &Listing) -> bool {
    let drafts = (metadata.str("general.architecture")).is_ok_and(|name| name == ARCHITECTURE);
    drafts && tensors.names().any(|name| name.starts_with(CORRECTION))
}

/// The settings and tensors under the names yas reads, with the settings that the file leaves out.
pub(super) fn translate(metadata: &Metadata, tensors: &Listing) -> Result<Named, NamesError> {
    let mut own = Listing::default();
    for name in tensors.names() {
        let read_as = match name.strip_prefix(CORRECTION) {
            Some("scale.weight") => format!("{READ_AS}slot_scale.weight"),
            Some(part) => format!("{READ_AS}{part}"),
            None => name.to_owned(),
        };
        own.take(read_as, tensors, name);
    }
    let count = |count: usize| Value::U64(count as u64);
    let block = metadata.u64(&format!("{ARCHITECTURE}.block_size"))?;
    let left_out = [
        ("sample_from_anchor", Value::Bool(true)),
        ("has_logit_correction", Value::Bool(true)),
        ("has_hidden_correction", Value::Bool(false)),
        ("confidence_head_with_lc", Value::Bool(true)),
        // A block starts with the token it drafts from.
        ("max_draft_tokens", Value::U64(block.saturating_sub(1))),
        (
            "logit_correction_num_slots",
            count(own.width(&format!("{READ_AS}slot_scale.weight"))),
        ),
        (
            "logit_correction_length",
            count(own.height(&format!("{READ_AS}gate.weight"))),
        ),
    ];
    let left_out = left_out.map(|(key, value)| (format!("{ARCHITECTURE}.{key}"), value));
    let left_out = left_out
        .into_iter()
        .filter(|(key, _)| metadata.get(key).is_none());
    Ok((metadata.pairs().chain(left_out).collect(), own))
}
