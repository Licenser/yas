//! The names in Aether's files of Mistral 5: tensors go by half-layers as in Mistral's release, those of an expert by
//! its layer among the layers with experts, and matrices of the same inputs lie in one.

use super::mistral::{self, PARAMETERS, Parameters};
use super::{Named, NamesError, split};
use crate::model_files::{Listing, MakeError, Metadata};
use std::sync::Once;

/// The token embedding, which every file of a whole model has.
const TOKENS: &str = "token_embd";

/// What the names of the image encoder's tensors start with.
const PICTURES: &str = "v.";

/// The tensors outside of layers, each with its name in Mistral's release.
const ALONE: [(&str, &str); 8] = [
    (TOKENS, "tok_embeddings.weight"),
    ("output", "output.weight"),
    ("output_norm", "norm.weight"),
    ("readout", "wide_residual_readout.read_logit"),
    ("mtp.eh_proj", "mtp_linear.weight"),
    ("mtp.enorm", "mtp_norm_e.weight"),
    ("mtp.hnorm", "mtp_norm_h.weight"),
    ("mtp.norm", "mtp_norm.weight"),
];

/// The tensors of a half-layer that are one in Mistral's release too, each with its name there.
const OF_LAYERS: [(&str, &str); 29] = [
    ("attn_norm", "attention_norm.weight"),
    ("attn_out", "attention.wo.weight"),
    ("attn_read", "attention_connection.reader.read_logit"),
    ("attn_write", "attention_connection.writer.write_logit"),
    (
        "attn_retain",
        "attention_connection.writer.discount.retention_logit",
    ),
    ("gdp_a_log", "attention.decay.A_log"),
    ("gdp_dt_bias", "attention.decay.dt_bias"),
    ("gdp_norm", "attention.o_norm.weight"),
    ("gdp_out", "attention.wo.weight"),
    ("idx_q", "attention.indexer.wq_b.weight"),
    ("idx_q_norm", "attention.indexer.q_input_norm.weight"),
    ("idx_q_norm_b", "attention.indexer.q_input_norm.bias"),
    ("idx_k_norm", "attention.indexer.k_norm.weight"),
    ("idx_k_norm_b", "attention.indexer.k_norm.bias"),
    ("ffn_norm", "ffn_norm.weight"),
    ("ffn_read", "ffn_connection.reader.read_logit"),
    ("ffn_write", "ffn_connection.writer.write_logit"),
    (
        "ffn_retain",
        "ffn_connection.writer.discount.retention_logit",
    ),
    ("ffn_up", "ffn.ffn.w1.weight"),
    ("ffn_down", "ffn.ffn.w2.weight"),
    ("moe_read", "shortcut_moe_reader.read_logit"),
    ("moe_norm", "shortcut_moe_pre_norm.weight"),
    ("moe_router", "gate.weight"),
    ("moe_router_bias", "router_biases"),
    ("moe_lat_down", "routed_expert_down_proj.weight"),
    ("moe_lat_norm", "routed_expert_norm.weight"),
    ("moe_lat_up", "routed_expert_up_proj.weight"),
    ("shexp_up", "shared_experts.w1.weight"),
    ("shexp_down", "shared_experts.w2.weight"),
];

/// Whether `tensors` are named as here.
pub(super) fn names(metadata: &Metadata, tensors: &Listing) -> bool {
    metadata.get(PARAMETERS).is_some() && tensors.has(TOKENS)
}

/// The settings and tensors under the names yas reads.
pub(super) fn translate(metadata: &Metadata, tensors: &Listing) -> Result<Named, NamesError> {
    if tensors.names().any(|name| name.starts_with(PICTURES)) {
        // A load opens the file once for its settings and once for its tensors.
        static TOLD: Once = Once::new();
        // TODO: read pictures with the image encoder that these files hold.
        TOLD.call_once(|| {
            tracing::info!("the image encoder (`{PICTURES}*`) is not used: yas reads text alone");
        });
    }
    let own = own_names(&Parameters::of(metadata)?, tensors)?;
    mistral::translate(metadata, &own)
}

/// `tensors` under Mistral's names.
fn own_names(parameters: &Parameters, tensors: &Listing) -> Result<Listing, NamesError> {
    let mut own = Listing::default();
    for (name, theirs) in ALONE {
        own.take(theirs.to_owned(), tensors, name);
    }
    let halves = 0..parameters.halves();
    let halves = halves.map(|half| (format!("blk.{half}"), format!("layers.{half}")));
    let next = ("mtp".to_owned(), mistral::NEXT.to_owned());
    for (from, to) in halves.chain([next.clone()]) {
        for (part, theirs) in OF_LAYERS {
            own.take(format!("{to}.{theirs}"), tensors, &format!("{from}.{part}"));
        }
        joined(&mut own, tensors, parameters, [&from, &to])?;
    }
    let routed = parameters.routed()?.into_iter();
    let routed = routed.map(|half| format!("layers.{half}")).chain([next.1]);
    for (layer, to) in routed.enumerate() {
        for expert in 0..parameters.moe.count {
            for (part, theirs) in [("up", "w1"), ("down", "w2")] {
                let to = format!("{to}.experts.{expert}.{theirs}.weight");
                own.take(to, tensors, &format!("experts.{layer}.{expert}.{part}"));
            }
        }
    }
    Ok(own)
}

/// Lists in `own` the matrices of half-layer `to` that lie in one of `tensors` in half-layer `from`.
fn joined(
    own: &mut Listing,
    tensors: &Listing,
    parameters: &Parameters,
    [from, to]: [&str; 2],
) -> Result<(), MakeError> {
    let inputs = parameters.gdp.inputs();
    let (projections, rates) = inputs.split_at(4);
    for (whole, parts) in [
        ("gdp_in", projections),
        ("gdp_ab", rates),
        ("gdp_conv", &parameters.gdp.convolved()),
        ("attn_qkv", &parameters.projections()),
        ("idx_kw", &parameters.indexing()),
    ] {
        let whole = format!("{from}.{whole}");
        // A matrix whose rows are packed under tables of their own is listed by its parts.
        let numbered = (0..).map(|part| format!("{whole}.{part}"));
        let mut held: Vec<String> = numbered.take_while(|part| tensors.has(part)).collect();
        if held.is_empty() {
            held.push(whole);
        }
        let held: Vec<&str> = held.iter().map(String::as_str).collect();
        let parts = parts.iter();
        let parts = parts.map(|(part, rows)| (format!("{to}.attention.{part}.weight"), *rows));
        split(own, tensors, &held, parts)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
