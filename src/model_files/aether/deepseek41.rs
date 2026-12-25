//! The settings of DeepSeek-V4.1-Flash as its GGUFs state them, for Aether's files, which leave some to the engine.

#[cfg(test)]
mod tests;

use crate::model_files::{Parsed, Value};

/// The architecture whose settings these are.
pub(super) const ARCHITECTURE: &str = "deepseek41";

/// The tensors that the layers which compress the cache hold, and those which index it.
const COMPRESSES: &str = "attn_compressor_kv.weight";
const INDEXES: &str = "indexer.attn_q_b.weight";

/// How GGUF numbers scores by the square root of the softplus, and how Aether does.
const SQRT_SOFTPLUS: u64 = 4;
const AETHERS: u64 = 3;

/// GGUF's `tokenizer.ggml.token_type` for tokens that steer the model, and for others matched whole in text.
const CONTROL: u64 = 3;
const USER_DEFINED: u64 = 4;

/// Adds to `settings` those that a file with `tensors` leaves out, with the values of the published model, and states
/// those that Aether numbers its own way as GGUF does.
pub(super) fn complete(settings: &mut Vec<(String, Value)>, tensors: &[Parsed]) {
    let key = |name: &str| format!("{ARCHITECTURE}.{name}");
    let [sources, indexers] = [COMPRESSES, INDEXES].map(|tensor| layers(tensors, tensor));
    let list = |layers: &[u64]| Value::Array(layers.iter().copied().map(Value::U64).collect());
    let mut left_out = vec![
        ("rope.scaling.type", Value::String("yarn".to_owned())),
        ("rope.scaling.yarn_beta_fast", Value::F64(32.0)),
        ("rope.scaling.yarn_beta_slow", Value::F64(1.0)),
        ("attention.kv_source_layers", list(&sources)),
        ("attention.indexer.source_layers", list(&indexers)),
    ];
    // The layers after the last that compresses pick among the rows that it found.
    if let Some(last) = sources.last() {
        left_out.extend([
            (
                "attention.indexer.candidate_source_layer",
                Value::U64(*last),
            ),
            ("attention.indexer.candidate_top_k_blocks", Value::U64(2048)),
            ("attention.indexer.candidate_block_size", Value::U64(8)),
        ]);
    }
    for (name, value) in left_out {
        let key = key(name);
        if !settings.iter().any(|(stated, _)| *stated == key) {
            settings.push((key, value));
        }
    }
    let engrams = settings
        .iter()
        .find(|(stated, _)| *stated == key("ple.layers"));
    let engrams = match engrams {
        Some((_, Value::Array(layers))) => layers.len() as u64,
        _ => 0,
    };
    // Aether counts the layers with an engram as layers that hash.
    let restated = [
        ("expert_gating_func", AETHERS, SQRT_SOFTPLUS),
        ("hash_layer_count", engrams, 0),
    ];
    for (name, aethers, ggufs) in restated {
        let key = key(name);
        for (_, value) in settings.iter_mut().filter(|(stated, _)| *stated == key) {
            if *value == Value::U64(aethers) {
                *value = Value::U64(ggufs);
            }
        }
    }
    steer(settings);
}

/// Marks the tokens of a chat that Aether's files list as text, `<｜User｜>` among them, as those that steer the model.
fn steer(settings: &mut [(String, Value)]) {
    let steers = |token: &Value| match token {
        Value::String(token) => [("<｜", "｜>"), ("<|", "|>")]
            .iter()
            .any(|(start, end)| token.starts_with(start) && token.ends_with(end)),
        _ => false,
    };
    let list = |name: &str| settings.iter().position(|(stated, _)| stated == name);
    let Some(at) = list("tokenizer.ggml.tokens").zip(list("tokenizer.ggml.token_type")) else {
        return;
    };
    let Ok([(_, Value::Array(tokens)), (_, Value::Array(types))]) =
        settings.get_disjoint_mut([at.0, at.1])
    else {
        return;
    };
    for (token, kind) in tokens.iter().zip(types) {
        if *kind == Value::U64(USER_DEFINED) && steers(token) {
            *kind = Value::U64(CONTROL);
        }
    }
}

/// The layers that hold `tensor`, in their order.
fn layers(tensors: &[Parsed], tensor: &str) -> Vec<u64> {
    let layer = |held: &Parsed| {
        let (layer, name) = held.name.strip_prefix("blk.")?.split_once('.')?;
        (name == tensor).then(|| layer.parse().ok()).flatten()
    };
    let mut layers: Vec<u64> = tensors.iter().filter_map(layer).collect();
    layers.sort_unstable();
    layers
}
