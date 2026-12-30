//! The `DFlash 2` drafter of Basalt's files, which lies in a section of its own under the names of its release: it is
//! listed under those of GGUF, as a model beside the file's own.

#[cfg(test)]
mod tests;

use super::{AetherProblem, Listed, Sections, side_by_side};
use crate::model_files::{Header, Value};
use serde::Deserialize;
use serde_json::Value as Json;
use std::collections::BTreeMap;

/// The drafter's settings, and its tensors, their shapes with the outermost dimension first; an older form of the
/// section has other names for most of them.
#[derive(Deserialize)]
struct Drafter {
    section: String,
    #[serde(alias = "n_layers")]
    layers: u32,
    #[serde(alias = "block_size")]
    block: u32,
    mask_token_id: u32,
    /// The layers whose outputs it reads.
    #[serde(alias = "target_layer_ids")]
    target_layers: Vec<u32>,
    #[serde(alias = "sliding_window")]
    window: u32,
    #[serde(alias = "is_causal")]
    causal: bool,
    #[serde(alias = "n_head")]
    heads: u32,
    #[serde(alias = "n_head_kv")]
    kv_heads: u32,
    head_dim: u32,
    #[serde(alias = "intermediate_size")]
    ff: u32,
    rope_theta: f32,
    #[serde(alias = "rms_norm_eps")]
    eps: f32,
    #[serde(alias = "conv_group_size")]
    conv_group: u32,
    #[serde(alias = "selector_rank")]
    rank: u32,
    #[serde(alias = "selector_top_k")]
    top_k: u32,
    tensors: BTreeMap<String, Listed>,
}

/// The names that the older form gives tensors outside the layers, and those of GGUF.
const OLDER: [(&str, &str); 3] = [
    ("selector.hidden.weight", "selector_hidden.weight"),
    ("selector.pred", "selector_predecessor.weight"),
    ("selector.succ", "selector_successor.weight"),
];

/// Those that it gives tensors of a layer, the others of which have GGUF's there.
const OLDER_OF_LAYER: [(&str, &str); 4] = [
    ("attn_conv.base", "attn_conv_base"),
    ("attn_conv.weight", "attn_conv_proj.weight"),
    ("ffn_conv.base", "ffn_conv_base"),
    ("ffn_conv.weight", "ffn_conv_proj.weight"),
];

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

/// The name in GGUF of the tensor that the release, or the older form, calls `name`.
fn renamed(name: &str) -> Option<String> {
    let of = |names: &[(&str, &'static str)], name: &str| {
        names
            .iter()
            .find(|(own, _)| *own == name)
            .map(|(_, to)| *to)
    };
    let of_layer = |start: &str| {
        let (layer, own) = name.strip_prefix(start)?.split_once('.')?;
        Some((layer.parse::<usize>().ok()?, own))
    };
    let (layer, to) = if let Some((layer, own)) = of_layer("layers.") {
        (layer, of(&OF_LAYER, own)?)
    } else if let Some((layer, own)) = of_layer("blk.") {
        let alike = || OF_LAYER.iter().map(|(_, to)| *to).find(|to| *to == own);
        (layer, of(&OLDER_OF_LAYER, own).or_else(alike)?)
    } else {
        let to = of(&NAMES, name).or_else(|| of(&OLDER, name));
        return to.map(str::to_owned);
    };
    Some(format!("blk.{layer}.{to}"))
}

/// Which of the layers that the drafter reads the matrix `name` is for, where the older form holds one for each.
fn piece(name: &str) -> Option<usize> {
    let number = name.strip_prefix("fc.")?.strip_suffix(".weight")?;
    number.parse().ok()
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
        let mut tensors = Vec::with_capacity(self.tensors.len());
        let mut pieces = BTreeMap::new();
        for (name, listed) in self.tensors {
            let mut shape = listed.shape;
            shape.reverse();
            // A list that names no formats is one of BF16 throughout.
            let unnamed = listed.format.is_none() && listed.type_id.is_none();
            let listed = Listed {
                format: (listed.format).or_else(|| unnamed.then(|| "BF16".to_owned())),
                section: self.section.clone(),
                shape,
                ..listed
            };
            if let Some(number) = piece(&name) {
                pieces.insert(number, listed.parsed(name, sections)?);
            } else {
                let to = renamed(&name).ok_or(AetherProblem::Elsewhere(name))?;
                tensors.push(listed.parsed(to, sections)?);
            }
        }
        if !pieces.is_empty() {
            let pieces = pieces.into_values().collect();
            tensors.push(side_by_side("fc.weight".to_owned(), pieces)?);
        }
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
