use crate::deepseek41::config::{Config, ConfigError};
use crate::model_files::aether::fixture::{file, sections};
use crate::model_files::aether::parse;
use crate::model_files::fixture::spec;
use crate::model_files::{Metadata, NumberFormat};
use serde_json::{Value as Json, json};

/// What Aether's file of DeepSeek-V4.1-Flash states, with `more` stated too or in its place.
fn stated(more: &Json) -> Json {
    let ratios = [vec![0; 2], vec![2; 18], vec![1; 20]].concat();
    let mut settings = json!({
        "general.architecture": "deepseek41",
        "deepseek41.block_count": 40,
        "deepseek41.context_length": 1_048_576,
        "deepseek41.embedding_length": 5120,
        "deepseek41.attention.head_count": 64,
        "deepseek41.attention.head_count_kv": 1,
        "deepseek41.attention.key_length": 512,
        "deepseek41.attention.value_length": 512,
        "deepseek41.attention.q_lora_rank": 1280,
        "deepseek41.attention.sliding_window": 128,
        "deepseek41.attention.output_group_count": 8,
        "deepseek41.attention.output_lora_rank": 1024,
        "deepseek41.rope.dimension_count": 64,
        "deepseek41.rope.freq_base": 10000.0,
        "deepseek41.attention.compress_rope_freq_base": 160_000.0,
        "deepseek41.rope.scaling.factor": 16.0,
        "deepseek41.rope.scaling.original_context_length": 65536,
        "deepseek41.attention.layer_norm_rms_epsilon": 1e-20,
        "deepseek41.expert_count": 384,
        "deepseek41.expert_used_count": 6,
        "deepseek41.expert_shared_count": 1,
        "deepseek41.expert_feed_forward_length": 2304,
        "deepseek41.expert_gating_func": 3,
        "deepseek41.expert_weights_scale": 1.5,
        "deepseek41.expert_weights_norm": true,
        "deepseek41.swiglu_clamp_exp": vec![10.0; 40],
        "deepseek41.swiglu_clamp_shexp": vec![10.0; 40],
        "deepseek41.attention.indexer.head_count": 32,
        "deepseek41.attention.indexer.key_length": 128,
        "deepseek41.attention.indexer.top_k": 512,
        "deepseek41.attention.compress_ratios": ratios,
        "deepseek41.hyper_connection.count": 4,
        "deepseek41.hyper_connection.sinkhorn_iterations": 20,
        "deepseek41.hyper_connection.epsilon": 1e-6,
        "deepseek41.hash_layer_count": 2,
        "deepseek41.ple.layers": [1, 14],
        "deepseek41.ple.ngram_size": 4,
        "deepseek41.ple.heads_per_ngram": 8,
        "deepseek41.embedding_length_per_layer_input": 256,
        "deepseek41.engram.pad_token_id": 2,
    });
    let more = more.as_object().unwrap().clone();
    settings.as_object_mut().unwrap().extend(more);
    settings
}

/// The settings that yas reads from a file of `settings` whose layers compress and index as DeepSeek-V4.1-Flash's do.
fn read(settings: &Json) -> Metadata {
    let held = |layers: &[usize], part: &str| {
        let name = |layer| format!("blk.{layer}.{part}.weight");
        let made = |layer| spec(&name(layer), NumberFormat::F32, &[1], vec![0; 4]);
        layers.iter().copied().map(made).collect::<Vec<_>>()
    };
    let mut tensors = held(&[20, 2, 8, 14], "attn_compressor_kv");
    tensors.extend(held(&[2, 8, 14, 20, 24, 28, 32, 36], "indexer.attn_q_b"));
    let tensors: Vec<_> = tensors.into_iter().map(|tensor| ("gguf", tensor)).collect();
    let file = file(&sections(settings, &tensors, &[], &[]));
    parse(&[&file]).ok().unwrap().metadata
}

/// The model's sizes by a file of `settings`.
fn config(settings: &Json) -> Result<Config, ConfigError> {
    Config::from_metadata(&read(settings))
}

/// What the published file leaves to the engine, as the model's GGUFs state it.
fn left_out() -> Json {
    json!({
        "deepseek41.rope.scaling.type": "yarn",
        "deepseek41.rope.scaling.yarn_beta_fast": 32.0,
        "deepseek41.rope.scaling.yarn_beta_slow": 1.0,
        "deepseek41.attention.kv_source_layers": [2, 8, 14, 20],
        "deepseek41.attention.indexer.source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
        "deepseek41.attention.indexer.candidate_source_layer": 20,
        "deepseek41.attention.indexer.candidate_top_k_blocks": 2048,
        "deepseek41.attention.indexer.candidate_block_size": 8,
        "deepseek41.expert_gating_func": 4,
        "deepseek41.hash_layer_count": 0,
    })
}

/// A file gives the model its GGUFs give, whether it leaves settings to the engine or states them all.
#[test]
fn a_file_that_leaves_settings_out_gives_the_same_model() {
    let whole = config(&stated(&left_out())).unwrap();
    assert_eq!(config(&stated(&json!({}))).unwrap(), whole);
}

/// Each setting that a file states itself counts, those that yas would add among them.
#[test]
fn what_a_file_states_counts() {
    let whole = config(&stated(&json!({}))).unwrap();
    let others = [
        ("rope.scaling.yarn_beta_fast", json!(16.0)),
        ("rope.scaling.yarn_beta_slow", json!(2.0)),
        ("attention.indexer.source_layers", json!([2, 8, 14, 20, 30])),
        ("attention.indexer.candidate_source_layer", json!(24)),
        ("attention.indexer.candidate_top_k_blocks", json!(64)),
        ("attention.indexer.candidate_block_size", json!(4)),
    ];
    for (name, value) in others {
        let other = config(&stated(&json!({format!("deepseek41.{name}"): value})));
        assert_ne!(other.unwrap(), whole, "{name}");
    }
    let refused = [
        ("rope.scaling.type", json!("linear")),
        ("expert_gating_func", json!(1)),
        ("hash_layer_count", json!(3)),
    ];
    for (name, value) in refused {
        let other = config(&stated(&json!({format!("deepseek41.{name}"): value})));
        assert!(other.is_err(), "{name}");
    }
}

/// The tokens that begin the turns of a chat steer the model, though the file lists them with the marks of its text.
#[test]
fn the_tokens_of_turns_steer_the_model() {
    let settings = read(&stated(&json!({
        "tokenizer.ggml.tokens": ["a", "<｜User｜>", "<|EOT|>", "<think>", "｜DSML｜", "</dsml:", "<｜end▁of▁sentence｜>"],
        "tokenizer.ggml.token_type": [1, 4, 4, 4, 4, 4, 3],
    })));
    let types = settings.u64s("tokenizer.ggml.token_type").unwrap();
    assert_eq!(types, [1, 3, 3, 4, 4, 4, 3]);
}
