//! The `DFlash 2` drafter of Basalt's files, which lies in a section of its own under the names of its release: it is
//! listed under those of GGUF, as a model beside the file's own.

#[cfg(test)]
mod tests;

use super::{AetherProblem, Listed, Sections};
use crate::model_files::{Header, Value};
use serde::Deserialize;
use serde_json::Value as Json;
use std::collections::BTreeMap;

/// The drafter's settings, and its tensors by the names of the release, their shapes with the outermost dimension first.
#[derive(Deserialize)]
struct Drafter {
    section: String,
    layers: u32,
    block: u32,
    mask_token_id: u32,
    /// The layers whose outputs it reads.
    target_layers: Vec<u32>,
    window: u32,
    causal: bool,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    ff: u32,
    rope_theta: f32,
    eps: f32,
    conv_group: u32,
    rank: u32,
    top_k: u32,
    tensors: BTreeMap<String, Listed>,
}

/// The tensors outside the layers, by the names of the release and those of GGUF.
const NAMES: [(&str, &str); 6] = [
    (
        "candidate_selector.hidden_projection.weight",
        "selector_hidden.weight",
    ),
    (
        "candidate_selector.predecessor_codebook",
        "selector_predecessor.weight",
    ),
    (
        "candidate_selector.successor_codebook",
        "selector_successor.weight",
    ),
    ("fc.weight", "fc.weight"),
    ("hidden_norm.weight", "enc.output_norm.weight"),
    ("norm.weight", "output_norm.weight"),
];

/// Those of a layer.
const OF_LAYER: [(&str, &str); 15] = [
    ("attention_conv.base_kernel", "attn_conv_base"),
    (
        "attention_conv.kernel_projection.weight",
        "attn_conv_proj.weight",
    ),
    ("mlp_conv.base_kernel", "ffn_conv_base"),
    ("mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight"),
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// The name in GGUF of the tensor that the release calls `name`.
fn renamed(name: &str) -> Option<String> {
    let of = |names: &[(&str, &'static str)], name: &str| {
        names
            .iter()
            .find(|(own, _)| *own == name)
            .map(|(_, to)| *to)
    };
    if let Some((layer, own)) = name
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
    {
        let layer: usize = layer.parse().ok()?;
        return of(&OF_LAYER, own).map(|to| format!("blk.{layer}.{to}"));
    }
    of(&NAMES, name).map(str::to_owned)
}

/// The drafter that `listed` tells of as a file of its own holds it, and the section it lies in, if yas can read it.
pub(super) fn beside(listed: Json, sections: &Sections) -> Option<(Header, String)> {
    let wrong = |err: serde_json::Error| AetherProblem::Meta(err.to_string());
    let drafter = serde_json::from_value::<Drafter>(listed).map_err(wrong);
    let header = drafter.and_then(|drafter| {
        let section = drafter.section.clone();
        Ok((drafter.header(sections)?, section))
    });
    let told = |err: &_| tracing::warn!("cannot read the file's DFlash 2 drafter: {err}");
    header.inspect_err(told).ok()
}

impl Drafter {
    /// Its settings and tensors as a file of its own holds them.
    fn header(self, sections: &Sections) -> Result<Header, AetherProblem> {
        let tensors = self.tensors.into_iter().map(|(name, listed)| {
            let to = renamed(&name).ok_or(AetherProblem::Elsewhere(name))?;
            let mut shape = listed.shape;
            shape.reverse();
            let listed = Listed {
                section: self.section.clone(),
                shape,
                ..listed
            };
            listed.parsed(to, sections)
        });
        let tensors = tensors.collect::<Result<Vec<_>, _>>()?;
        let numbers = [
            ("block_count", self.layers),
            ("block_size", self.block),
            ("attention.sliding_window", self.window),
            ("attention.head_count", self.heads),
            ("attention.head_count_kv", self.kv_heads),
            ("attention.key_length", self.head_dim),
            ("feed_forward_length", self.ff),
            ("conv_kernel_size", 2),
            ("conv_group_size", self.conv_group),
            ("selector_rank", self.rank),
            ("selector_top_k", self.top_k),
        ];
        let width = tensors
            .iter()
            .find(|tensor| tensor.name == "output_norm.weight");
        let width = width.and_then(|norm| norm.shape.dims().first().copied());
        let width = width.and_then(|width| u32::try_from(width).ok());
        let width = width.ok_or(AetherProblem::Tensor("norm.weight"))?;
        // GGUF names the layers whose inputs a drafter reads.
        let targets = self.target_layers.iter().map(|layer| Value::U32(layer + 1));
        let floats = [
            ("rope.freq_base", self.rope_theta),
            ("attention.layer_norm_rms_epsilon", self.eps),
        ];
        let own = |name: &str| format!("dflash.{name}");
        let settings = (numbers.into_iter().chain([("embedding_length", width)]))
            .map(|(name, number)| (own(name), Value::U32(number)))
            .chain(floats.map(|(name, number)| (own(name), Value::F32(number))))
            .chain([
                (
                    "general.architecture".to_owned(),
                    Value::String("dflash".to_owned()),
                ),
                (own("attention.causal"), Value::Bool(self.causal)),
                (own("target_layers"), Value::Array(targets.collect())),
                (
                    "tokenizer.ggml.mask_token_id".to_owned(),
                    Value::U32(self.mask_token_id),
                ),
            ]);
        Ok(Header {
            metadata: settings.collect(),
            tensors,
            ..Header::default()
        })
    }
}
