//! The names in Strata's files of Mistral 5: Mistral's own, but for the inputs of a delta net, which lie
//! in one matrix, and a norm of the experts' sum that is part of the projection after it.

use super::mistral::{self, Parameters, UPDATES};
use super::{Named, NamesError};
use crate::model_files::{Listing, Metadata};
use std::ops::Range;
use std::sync::{Arc, Once};

/// The ends of the names of the tensors that hold a delta net's inputs, and the inputs of its convolution.
const INPUTS: &str = ".w_gdp_in.weight";
const CONVOLVED: &str = ".w_conv1d.weight";

/// The start of the names of what a drafter's file adds to the next-token layer, to draft several tokens at
/// once.
const ADDED: &str = "dmtp5.";

/// Whether `tensors` are named as here.
pub(super) fn names(metadata: &Metadata, tensors: &Listing) -> bool {
    mistral::names(metadata, tensors)
        && tensors
            .names()
            .any(|name| name.ends_with(INPUTS) || name.starts_with(ADDED))
}

/// The settings and tensors under the names yas reads.
pub(super) fn translate(metadata: &Metadata, tensors: &Listing) -> Result<Named, NamesError> {
    if tensors.names().any(|name| name.starts_with(ADDED)) {
        // A load opens the file once for its settings and once for its tensors.
        static TOLD: Once = Once::new();
        TOLD.call_once(|| {
        tracing::warn!(
            "the drafter's file adds to the next-token layer what drafts several tokens at once \
             (`{ADDED}*`), which yas leaves out: it drafts with the layer alone"
        );
        });
    }
    let own = own_names(&Parameters::of(metadata)?, tensors)?;
    mistral::translate(metadata, &own)
}

/// `tensors` under Mistral's names.
fn own_names(parameters: &Parameters, tensors: &Listing) -> Result<Listing, NamesError> {
    let gdp = &parameters.gdp;
    let values = gdp.n_v_heads * gdp.v_head_dim;
    let convolved = [
        ("q", gdp.n_qk_heads * gdp.qk_head_dim),
        ("k", gdp.n_v_heads * UPDATES * gdp.qk_head_dim),
        ("v", UPDATES * values),
    ];
    let inputs = [
        ("wo_gate", values),
        ("w_decay", gdp.n_v_heads),
        ("w_beta", gdp.n_v_heads * UPDATES),
    ];
    let mut own = Listing::default();
    for name in tensors.names() {
        if let Some(from) = name.strip_suffix(INPUTS) {
            let first = convolved.map(|(part, rows)| (format!("w{part}"), rows));
            let rest = inputs.map(|(part, rows)| (part.to_owned(), rows));
            for (part, rows) in in_turn(first.into_iter().chain(rest)) {
                own.rows(format!("{from}.{part}.weight"), tensors, &[(name, rows)])?;
            }
        } else if let Some(from) = name.strip_suffix(CONVOLVED) {
            let parts = convolved.map(|(part, rows)| (format!("{part}_conv1d"), rows));
            for (part, rows) in in_turn(parts) {
                own.rows(format!("{from}.{part}.weight"), tensors, &[(name, rows)])?;
            }
        } else {
            own.take(name.to_owned(), tensors, name);
        }
        if let Some(from) = name.strip_suffix(".routed_expert_up_proj.weight") {
            let norm = format!("{from}.routed_expert_norm.weight");
            if !tensors.has(&norm) {
                let width = parameters.moe.expert_latent_dim;
                let ones = move |_: &[Vec<f32>]| vec![1.0; width as usize];
                own.values(norm, tensors, &[], vec![width.into()], Arc::new(ones))?;
            }
        }
    }
    Ok(own)
}

/// The rows of each of `parts`, named with how many it has, that follow one another.
fn in_turn(
    parts: impl IntoIterator<Item = (String, usize)>,
) -> impl Iterator<Item = (String, Range<usize>)> {
    parts.into_iter().scan(0, |end, (part, rows)| {
        let start = *end;
        *end += rows;
        Some((part, start..*end))
    })
}

#[cfg(test)]
mod tests;
