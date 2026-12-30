use super::{Config, ConfigError, Layer, LayerRun, Loop};
use crate::attention::kept::KeepsRows;
use crate::gpu::Bytes;
use crate::model_files::{Metadata, Value};

type Changes<'a> = &'a [(&'a str, Option<Value>)];

/// GLM-5.4's metadata as its GGUFs carry it, with `changes` applied; `None` removes.
fn glm(changes: Changes) -> Metadata {
    let sizes = [
        ("block_count", 78),
        ("context_length", 1_048_576),
        ("embedding_length", 6144),
        ("feed_forward_length", 12288),
        ("attention.head_count", 64),
        ("attention.head_count_kv", 1),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("expert_group_count", 1),
        ("expert_group_used_count", 1),
        ("expert_gating_func", 2),
        ("leading_dense_block_count", 3),
        ("attention.q_lora_rank", 2048),
        ("attention.kv_lora_rank", 512),
        ("attention.key_length", 576),
        ("attention.value_length", 512),
        ("attention.key_length_mla", 256),
        ("attention.value_length_mla", 256),
        ("expert_feed_forward_length", 2048),
        ("expert_shared_count", 1),
        ("rope.dimension_count", 64),
        ("attention.indexer.head_count", 32),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("loop.start", 26),
        ("loop.end", 54),
        ("loop.count", 2),
        ("attention.sliding_window", 128),
    ];
    let floats = [
        ("rope.freq_base", 8e6),
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("expert_weights_scale", 2.5),
    ];
    let sections = [8, 12, 12, 0].map(Value::U32).to_vec();
    let indexes = (0..78).map(|l| Value::Bool(l < 3 || l % 4 == 2)).collect();
    let mut all: Vec<(&str, Value)> = sizes.map(|(name, size)| (name, Value::U32(size))).to_vec();
    all.extend(floats.map(|(name, value)| (name, Value::F32(value))));
    all.push(("expert_weights_norm", Value::Bool(true)));
    all.push(("rope.dimension_sections", Value::Array(sections)));
    all.push(("attention.indexer.types", Value::Array(indexes)));
    for (name, value) in changes {
        all.retain(|(held, _)| held != name);
        all.extend(value.clone().map(|value| (*name, value)));
    }
    let named = |(name, value)| (format!("glm-loop.{name}"), value);
    all.into_iter().map(named).collect()
}

fn read(changes: Changes) -> Result<Config, ConfigError> {
    Config::from_metadata(&glm(changes))
}

/// The layers from the loop's first to its last run twice in a row, and every other once, in order.
#[test]
fn a_pass_runs_the_loop_twice() {
    let config = read(&[]).unwrap();
    let looped = Loop {
        layers: 26..54,
        window: 128,
    };
    assert_eq!(config.looped, Some(looped));
    let runs: Vec<LayerRun> = config.order().collect();
    let layers: Vec<usize> = runs.iter().map(|run| run.layer).collect();
    assert_eq!(layers, (0..54).chain(26..78).collect::<Vec<_>>());
    let again = |(i, run): (usize, &LayerRun)| run.again == (54..82).contains(&i);
    assert!(runs.iter().enumerate().all(again));
    for once in [("loop.count", None), ("loop.count", Some(Value::U32(1)))] {
        let config = read(&[once]).unwrap();
        let once = config.order().map(|run| (run.layer, run.again));
        assert!(once.eq((0..78).map(|layer| (layer, false))));
    }
}

/// The first layers are dense, and those the file names pick rows for the layers after them.
#[test]
fn layers_are_those_the_file_names() {
    let config = read(&[]).unwrap();
    let layer = |l: usize| Layer {
        indexes: l < 3 || l % 4 == 2,
        routed: l >= 3,
    };
    assert!(config.layers.iter().copied().eq((0..78).map(layer)));
}

/// A position keeps a key of 576 f16 a layer, and an index key of 128 floats for each of the 21 that pick.
#[test]
fn a_position_keeps_a_key_a_layer_and_index_keys() {
    let config = read(&[]).unwrap();
    assert_eq!(
        config.kept_bytes(false, 1),
        Bytes(78 * 576 * 2 + 21 * 128 * 4)
    );
}

/// Settings that the engine does not run are refused by their names.
#[test]
fn unsupported_settings_are_refused() {
    let size = |name, value| (name, Some(Value::U32(value)));
    let types = |types: Vec<bool>| {
        let types = types.into_iter().map(Value::Bool).collect();
        ("attention.indexer.types", Some(Value::Array(types)))
    };
    let late: Vec<bool> = (0..78).map(|l| l > 0).collect();
    for change in [
        size("attention.head_count_kv", 2),
        size("attention.key_length", 512),
        size("attention.value_length", 576),
        size("rope.dimension_count", 256),
        (
            "rope.dimension_sections",
            Some(Value::Array(vec![Value::U32(8)])),
        ),
        size("expert_gating_func", 1),
        size("expert_group_count", 2),
        ("expert_weights_norm", Some(Value::Bool(false))),
        size("leading_dense_block_count", 78),
        types(vec![true; 77]),
        types(late),
        size("loop.count", 3),
        size("loop.start", 2),
        size("loop.end", 79),
        size("loop.end", 26),
        size("attention.sliding_window", 0),
    ] {
        let name = change.0;
        let refused = read(std::slice::from_ref(&change)).unwrap_err().to_string();
        let names = [name, "rope.dimension_count", "loop.end"];
        assert!(
            names.iter().any(|name| refused.contains(name)),
            "{name}: {refused}"
        );
    }
}
