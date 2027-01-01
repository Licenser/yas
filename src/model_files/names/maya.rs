//! Hy4.1 Flash's draft stages in Maya's files (`.dfly2`): tensors go by the names of Tencent's release, and one matrix
//! holds what makes each head's keys and values of a latent.

#[cfg(test)]
mod tests;

use super::{Named, NamesError};
use crate::hy::draft::ARCHITECTURE;
use crate::model_files::{Listing, Metadata, Value};
use std::sync::Arc;

/// The `general.architecture` of such a drafter, which prefixes its settings.
const DRAFTER: &str = "hy_v4_flash_dfly";

/// The start of every tensor's name.
const START: &str = "model.dfly_layers.";

/// The settings that go by another name here, each with the one yas reads.
const SETTINGS: [(&str, &str); 5] = [
    ("num_speculative_tokens", "max_draft_tokens"),
    ("target_index_topk", "target_index_top_k"),
    ("logit_correction", "has_logit_correction"),
    ("hidden_correction", "has_hidden_correction"),
    ("confidence_head", "has_confidence_head"),
];

/// The tensors beside the stages, each with the name yas reads.
const BESIDE: [(&str, &str); 16] = [
    ("final_norm.weight", "output_norm.weight"),
    ("mtp_fusion.enorm.weight", "dfly_fusion_enorm.weight"),
    ("mtp_fusion.hnorm.weight", "dfly_fusion_hnorm.weight"),
    ("mtp_fusion.eh_proj.weight", "dfly_fusion_eh.weight"),
    ("mtp_fusion.gate", "dfly_fusion_gate.weight"),
    ("mtp_fusion.gate1", "dfly_fusion_gate1.weight"),
    ("mtp_fusion.gate2", "dfly_fusion_gate2.weight"),
    (
        "logit_correction.hidden_norm.weight",
        "dfly_logit_correction_hnorm.weight",
    ),
    (
        "logit_correction.embed_norm.weight",
        "dfly_logit_correction_enorm.weight",
    ),
    (
        "logit_correction.gate_proj.weight",
        "dfly_logit_correction_gate.weight",
    ),
    (
        "logit_correction.up_proj.weight",
        "dfly_logit_correction_up.weight",
    ),
    (
        "logit_correction.down_proj.weight",
        "dfly_logit_correction_down.weight",
    ),
    (
        "logit_correction.out_proj.weight",
        "dfly_logit_correction_out.weight",
    ),
    (
        "logit_correction.slot_scale",
        "dfly_logit_correction_slot_scale.weight",
    ),
    ("confidence_head.proj.weight", "dfly_confidence.weight"),
    ("confidence_head.proj.bias", "dfly_confidence.bias"),
];

/// The tensors of a stage, each with the name yas reads.
const OF_STAGE: [(&str, &str); 14] = [
    ("input_layernorm.weight", "attn_norm"),
    ("self_attn.q_a_proj.weight", "attn_q_a"),
    ("self_attn.q_a_layernorm.weight", "attn_q_a_norm"),
    ("self_attn.q_b_proj.weight", "attn_q_b"),
    ("self_attn.kv_a_proj_with_mqa.weight", "attn_kv_a_mqa"),
    ("self_attn.kv_a_layernorm.weight", "attn_kv_a_norm"),
    ("self_attn.learnable_sink_param", "attn_sinks"),
    ("self_attn.linear_gate.weight", "attn_gate"),
    ("self_attn.o_proj.weight", "attn_output"),
    ("self_attn.post_proj_norm.weight", "post_attention_norm"),
    ("post_attention_layernorm.weight", "ffn_norm"),
    ("mlp.gate_proj.weight", "ffn_gate"),
    ("mlp.up_proj.weight", "ffn_up"),
    ("mlp.down_proj.weight", "ffn_down"),
];

/// Whether `metadata` is that of such a drafter.
pub(super) fn names(metadata: &Metadata, _: &Listing) -> bool {
    (metadata.str("general.architecture")).is_ok_and(|name| name == DRAFTER)
}

/// The settings and tensors under the names yas reads, with the settings that the weights alone tell.
pub(super) fn translate(metadata: &Metadata, tensors: &Listing) -> Result<Named, NamesError> {
    let own_head = format!("{DRAFTER}.has_own_lm_head");
    if metadata.get(&own_head).is_some() && metadata.bool(&own_head)? {
        return Err(NamesError::Unsupported {
            name: "has_own_lm_head",
            found: "true".to_owned(),
            runs: "drafters that share the model's head",
        });
    }
    let read = |key: &str| metadata.u64(&format!("{DRAFTER}.{key}"));
    let [stages, heads, latent] = [
        read("block_count")?,
        read("attention.head_count")?.max(1),
        read("attention.kv_lora_rank")?,
    ];
    let height = |name: &str| tensors.height(&format!("{START}{name}")) as u64;
    let key = height("0.self_attn.kv_a_proj_with_mqa.weight");
    let query = height("0.self_attn.q_b_proj.weight") / heads;
    let output = height("0.self_attn.linear_gate.weight") / heads;
    let turned = key.saturating_sub(latent);
    let sizes = Sizes {
        heads,
        latent,
        plain: query.saturating_sub(turned),
        output,
    };

    let mut own = Listing::default();
    for (from, to) in BESIDE {
        own.take(to.to_owned(), tensors, &format!("{START}{from}"));
    }
    for stage in 0..stages {
        for (from, to) in OF_STAGE {
            let from = format!("{START}{stage}.{from}");
            own.take(format!("blk.{stage}.{to}.weight"), tensors, &from);
        }
        let both = format!("{START}{stage}.self_attn.kv_b_proj.weight");
        sizes.keys_and_values(&mut own, tensors, &both, stage)?;
    }

    let told = [
        ("attention.causal", Value::Bool(true)),
        ("attention.key_length", Value::U64(key)),
        ("attention.key_length_mla", Value::U64(query)),
        ("attention.value_length_mla", Value::U64(output)),
        ("rope.dimension_count", Value::U64(turned)),
        (
            "logit_correction_length",
            Value::U64(height("logit_correction.gate_proj.weight")),
        ),
    ];
    let told = told.map(|(key, value)| (format!("{ARCHITECTURE}.{key}"), value));
    let architecture = ("general.architecture".to_owned(), ARCHITECTURE);
    let stated = metadata.pairs().map(|(key, value)| (read_as(key), value));
    let stated = stated.filter(|(key, _)| *key != architecture.0);
    let named = (
        architecture.0.clone(),
        Value::String(architecture.1.to_owned()),
    );
    Ok((stated.chain(told).chain([named]).collect(), own))
}

/// The name by which yas reads the setting `key`.
fn read_as(key: String) -> String {
    let Some(own) = key
        .strip_prefix(DRAFTER)
        .and_then(|key| key.strip_prefix('.'))
    else {
        return key;
    };
    if own == "mask_token_id" {
        return format!("tokenizer.ggml.{own}");
    }
    let renamed = SETTINGS.iter().find(|(name, _)| *name == own);
    let own = renamed.map_or(own, |(_, read_as)| read_as);
    format!("{ARCHITECTURE}.{own}")
}

/// The sizes of what a stage's heads make of a latent.
struct Sizes {
    heads: u64,
    latent: u64,
    /// The values of a head's key beside those that turn with the token's place.
    plain: u64,
    output: u64,
}

impl Sizes {
    /// Lists in `to` the matrices of each head of `stage`: in `both` a head's rows for its key come before those for its
    /// value, and yas reads the former with a row for each value of the latent.
    fn keys_and_values(
        &self,
        to: &mut Listing,
        tensors: &Listing,
        both: &str,
        stage: u64,
    ) -> Result<(), NamesError> {
        let size = |size: u64| usize::try_from(size).unwrap_or(usize::MAX);
        let [plain, output, latent] = [self.plain, self.output, self.latent].map(size);
        for head in 0..size(self.heads) {
            let first = head * (plain + output);
            let middle = first + plain;
            let mut key = Listing::default();
            key.rows("key".to_owned(), tensors, &[(both, first..middle)])?;
            let turned = move |of: &[Vec<f32>]| {
                let rows = &of[0];
                let column = |at: usize| rows[at..].iter().step_by(latent).copied();
                (0..latent).flat_map(column).collect()
            };
            to.values(
                format!("blk.{stage}.attn_k_b.{head}.weight"),
                &key,
                &["key"],
                vec![self.plain, self.latent],
                Arc::new(turned),
            )?;
            to.rows(
                format!("blk.{stage}.attn_v_b.{head}.weight"),
                tensors,
                &[(both, middle..middle + output)],
            )?;
        }
        Ok(())
    }
}
