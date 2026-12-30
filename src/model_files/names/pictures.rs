//! The names of Mistral 5's image encoder: those of Mistral's release, which some makers of files keep, and those of
//! Aether's files, where the matrices of the same inputs lie in one. Its settings are the release's.

use super::{Named, NamesError, split};
use crate::model_files::{Listing, MakeError, Metadata, Value};
use crate::vision::config::{ARCHITECTURE, MISTRAL};
use serde::Deserialize;
use std::iter;
use std::ops::Range;

/// The setting that holds what `params.json` says of the encoder.
pub(in crate::model_files) const PARAMETERS: &str = "nemochonk.vision_encoder_json";

/// The names of a tensor, in Mistral's release and in Aether's files.
type Theirs = [&'static str; 2];

/// The tensors outside of blocks, each with its names there.
const ALONE: [(&str, Theirs); 5] = [
    (
        "v.patch_embd.weight",
        ["vision_encoder.patch_conv.weight", "v.patch_embd"],
    ),
    (
        "v.pre_ln.weight",
        ["vision_encoder.ln_pre.weight", "v.ln_pre"],
    ),
    (
        "mm.input_norm.weight",
        ["pre_mm_projector_norm.weight", "v.pre_proj_norm"],
    ),
    (
        "mm.1.weight",
        ["vision_language_adapter.w_in.weight", "v.adapter_in"],
    ),
    (
        "mm.2.weight",
        ["vision_language_adapter.w_out.weight", "v.adapter_out"],
    ),
];

/// The product that joins the patches of a token.
const MERGER: Theirs = ["patch_merger.merging_layer.weight", "v.merger"];

/// The tensors of a block, each with its names there.
const OF_BLOCKS: [(&str, Theirs); 4] = [
    ("ln1.weight", ["attention_norm.weight", "attn_norm"]),
    ("attn_out.weight", ["attention.wo.weight", "attn_out"]),
    ("ln2.weight", ["ffn_norm.weight", "ffn_norm"]),
    ("ffn_down.weight", ["feed_forward.w2.weight", "ffn_down"]),
];

/// The settings of `vision_encoder` in `params.json` that yas reads.
///
/// Those that yas runs in one way alone are none where the model was made from a checkpoint that does not tell them.
#[derive(Deserialize)]
struct Parameters {
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_channels: u32,
    patch_size: u32,
    max_image_size: u32,
    spatial_merge_size: u32,
    rope_theta: f32,
    mm_projector_id: Option<String>,
    add_pre_mm_projector_layer_norm: Option<bool>,
    adapter_bias: Option<bool>,
    projector_gelu_tanh_approximate: Option<bool>,
}

/// Whether `metadata` is that of such an encoder.
pub(super) fn names(metadata: &Metadata, _: &Listing) -> bool {
    metadata.get(PARAMETERS).is_some()
}

/// The settings and tensors under the names yas reads.
pub(super) fn translate(metadata: &Metadata, tensors: &Listing) -> Result<Named, NamesError> {
    let text = metadata.str(PARAMETERS).unwrap_or_default();
    let parameters: Parameters = serde_json::from_str(text)?;
    parameters.check()?;
    let mut own = Listing::default();
    for (name, theirs) in ALONE {
        for theirs in theirs {
            own.take(name.to_owned(), tensors, theirs);
        }
    }
    let patches = parameters.spatial_merge_size.pow(2) as usize;
    for theirs in MERGER {
        let merge = "mm.patch_merger.weight".to_owned();
        own.regrouped(merge, tensors, theirs, patches)?;
    }
    for number in 0..parameters.num_hidden_layers {
        let block = format!("v.blk.{number}");
        let release = format!("vision_encoder.transformer.layers.{number}");
        for (part, theirs) in OF_BLOCKS {
            for (block_there, theirs) in [&release, &block].into_iter().zip(theirs) {
                let theirs = format!("{block_there}.{theirs}");
                own.take(format!("{block}.{part}"), tensors, &theirs);
            }
        }
        parameters.heads(&mut own, tensors, &block, &release)?;
        let joined = format!("{block}.ffn_gate_up");
        let [w1, w3] = ["w1", "w3"].map(|part| format!("{release}.feed_forward.{part}.weight"));
        let hidden = parameters.intermediate_size as usize;
        let parts = ["gate", "up"].map(|part| (format!("{block}.ffn_{part}.weight"), hidden));
        split(&mut own, tensors, &[&joined, &w1, &w3], parts)?;
    }
    let out = own.height("mm.2.weight");
    let out = u32::try_from(out).unwrap_or(u32::MAX);
    Ok((parameters.settings(out), own))
}

impl Parameters {
    /// Checks what yas takes as given, where the settings tell it.
    fn check(&self) -> Result<(), NamesError> {
        let told = |set: Option<bool>| set.map(|set| set.to_string());
        let given = [
            ("projector", self.mm_projector_id.clone(), "patch_merge"),
            (
                "number of colours",
                Some(self.num_channels.to_string()),
                "3",
            ),
            (
                "norm before the projector",
                told(self.add_pre_mm_projector_layer_norm),
                "true",
            ),
            ("projector's bias", told(self.adapter_bias), "false"),
            (
                "projector's curve by a tangent",
                told(self.projector_gelu_tanh_approximate),
                "true",
            ),
        ];
        for (name, found, runs) in given {
            if let Some(found) = found.filter(|found| found != runs) {
                return Err(NamesError::Unsupported { name, found, runs });
            }
        }
        Ok(())
    }

    /// The settings of the encoder, whose tokens' rows have `out` values.
    fn settings(&self, out: u32) -> Metadata {
        let numbers = [
            ("projection_dim", out),
            ("embedding_length", self.hidden_size),
            ("feed_forward_length", self.intermediate_size),
            ("block_count", self.num_hidden_layers),
            ("attention.head_count", self.num_attention_heads),
            ("patch_size", self.patch_size),
            ("image_size", self.max_image_size),
            ("spatial_merge_size", self.spatial_merge_size),
        ];
        let numbers = numbers.map(|(name, n)| (format!("vision.{name}"), Value::U32(n)));
        let others = [
            ("projector_type", Value::String(MISTRAL.to_owned())),
            ("vision.rope.freq_base", Value::F32(self.rope_theta)),
        ];
        let others = others.map(|(name, value)| (name.to_owned(), value));
        let architecture = Value::String(ARCHITECTURE.to_owned());
        (numbers.into_iter().chain(others))
            .map(|(name, value)| (format!("{ARCHITECTURE}.{name}"), value))
            .chain([("general.architecture".to_owned(), architecture)])
            .collect()
    }

    /// Lists in `own` the matrix of the queries, keys and values of `block`, which Mistral's release has apart as
    /// parts of the block `release`. Neighbouring values of a query or key turn as a pair, for yas a value and the one
    /// half a head on.
    fn heads(
        &self,
        own: &mut Listing,
        tensors: &Listing,
        block: &str,
        release: &str,
    ) -> Result<(), MakeError> {
        let (dim, heads) = (self.hidden_size as usize, self.num_attention_heads as usize);
        let width = dim / heads.max(1);
        let turned = (0..2 * dim).map(|row| {
            let (start, at) = (row / width * width, row % width);
            start + at % (width / 2) * 2 + at / (width / 2)
        });
        let whole = format!("{block}.attn_qkv");
        let apart = ["wq", "wk", "wv"].map(|part| format!("{release}.attention.{part}.weight"));
        let held = |run: Range<usize>| {
            if tensors.has(&whole) {
                return (whole.as_str(), run);
            }
            let (part, start) = (run.start / dim, run.start % dim);
            (apart[part].as_str(), start..start + run.len())
        };
        let values = iter::once(2 * dim..3 * dim);
        let runs = turned.map(|row| row..row + 1).chain(values);
        let runs: Vec<(&str, Range<usize>)> = runs.map(held).collect();
        own.rows(format!("{whole}.weight"), tensors, &runs)
    }
}

#[cfg(test)]
pub(in crate::model_files) mod tests;
