use super::{Attention, Candidates, Config, ConfigError, Indexer};
use crate::gguf::{Metadata, Value};
use crate::tokens::TokenId;

fn ints(values: &[u32]) -> Value {
    Value::Array(values.iter().copied().map(Value::U32).collect())
}

/// DeepSeek-V4.1-Flash's metadata as its GGUFs carry it, with `changes` applied; `None` removes.
fn flash(changes: &[(&str, Option<Value>)]) -> Metadata {
    let mut ratios = vec![0, 0];
    ratios.extend([2; 18]);
    ratios.extend([1; 20]);
    ratios.extend([0; 3]);
    let a = "deepseek41.";
    let mut pairs: Vec<(String, Value)> = [
        ("block_count", Value::U32(40)),
        ("context_length", Value::U32(1_048_576)),
        ("embedding_length", Value::U32(5120)),
        ("attention.head_count", Value::U32(64)),
        ("attention.head_count_kv", Value::U32(1)),
        ("attention.key_length", Value::U32(512)),
        ("attention.value_length", Value::U32(512)),
        ("rope.dimension_count", Value::U32(64)),
        ("attention.q_lora_rank", Value::U32(1280)),
        ("attention.output_group_count", Value::U32(8)),
        ("attention.output_lora_rank", Value::U32(1024)),
        ("attention.sliding_window", Value::U32(128)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-20)),
        ("rope.freq_base", Value::F32(10000.0)),
        ("attention.compress_rope_freq_base", Value::F32(160_000.0)),
        ("rope.scaling.type", Value::String("yarn".into())),
        ("rope.scaling.factor", Value::F32(16.0)),
        ("rope.scaling.original_context_length", Value::U32(65536)),
        ("rope.scaling.yarn_beta_fast", Value::F32(32.0)),
        ("rope.scaling.yarn_beta_slow", Value::F32(1.0)),
        ("expert_count", Value::U32(384)),
        ("expert_used_count", Value::U32(6)),
        ("expert_feed_forward_length", Value::U32(2304)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_weights_scale", Value::F32(1.5)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_scoring_func", Value::String("sqrtsoftplus".into())),
        ("swiglu_clamp_exp", Value::Array(vec![Value::F32(10.0); 40])),
        (
            "swiglu_clamp_shexp",
            Value::Array(vec![Value::F32(10.0); 40]),
        ),
        ("attention.indexer.head_count", Value::U32(32)),
        ("attention.indexer.key_length", Value::U32(128)),
        ("attention.indexer.top_k", Value::U32(512)),
        ("attention.compress_ratios", ints(&ratios)),
        ("kv_source_layer_ids", ints(&[2, 8, 14, 20])),
        (
            "index_source_layer_ids",
            ints(&[2, 8, 14, 20, 24, 28, 32, 36]),
        ),
        ("attention.candidate_source_layer_id", Value::I32(20)),
        ("attention.candidate_topk_blocks", Value::U32(2048)),
        ("attention.candidate_block_size", Value::U32(8)),
        ("hyper_connection.count", Value::U32(4)),
        ("hyper_connection.sinkhorn_iterations", Value::U32(20)),
        ("hyper_connection.epsilon", Value::F32(1e-6)),
        ("hash_layer_count", Value::U32(0)),
        ("engram.present", Value::Bool(true)),
        ("engram.layer_ids", ints(&[1, 14])),
        ("engram_max_ngram_size", Value::U32(4)),
        ("engram_n_heads", Value::U32(8)),
        ("engram_head_dim", Value::U32(256)),
        ("engram_pad_token_id", Value::U32(2)),
    ]
    .into_iter()
    .map(|(key, value)| (format!("{a}{key}"), value))
    .collect();
    for (key, change) in changes {
        let key = format!("{a}{key}");
        pairs.retain(|(k, _)| *k != key);
        if let Some(value) = change {
            pairs.push((key, value.clone()));
        }
    }
    pairs.into_iter().collect()
}

fn layer_error(changes: &[(&str, Option<Value>)]) -> usize {
    match Config::from_metadata(&flash(changes)) {
        Err(ConfigError::Layer { layer, .. }) => layer,
        other => panic!("expected a layer error, got {other:?}"),
    }
}

#[test]
fn reads_the_flash_model() {
    let config = Config::from_metadata(&flash(&[])).unwrap();
    assert_eq!(config.dim, 5120);
    assert_eq!(config.context, 1_048_576);
    assert_eq!(config.norm_eps.to_bits(), 1e-20_f32.to_bits());
    assert_eq!(config.attention.heads, 64);
    assert_eq!(config.attention.head_dim, 512);
    assert_eq!(config.attention.rope_dim, 64);
    assert_eq!(config.attention.q_rank, 1280);
    assert_eq!(config.attention.out_groups, 8);
    assert_eq!(config.attention.out_rank, 1024);
    assert_eq!(config.attention.window, 128);
    assert_eq!(config.rope.window_theta.to_bits(), 10000_f32.to_bits());
    assert_eq!(
        config.rope.compressed_theta.to_bits(),
        160_000_f32.to_bits()
    );
    assert_eq!(config.rope.yarn.factor.to_bits(), 16_f32.to_bits());
    assert_eq!(config.rope.yarn.original_context, 65536);
    assert_eq!(config.rope.yarn.beta_fast.to_bits(), 32_f32.to_bits());
    assert_eq!(config.rope.yarn.beta_slow.to_bits(), 1_f32.to_bits());
    assert_eq!(config.indexer.heads, 32);
    assert_eq!(config.indexer.head_dim, 128);
    assert_eq!(config.indexer.top_k, 512);
    assert_eq!(
        config.indexer.candidates,
        Some(Candidates {
            blocks: 2048,
            block_size: 8
        })
    );
    assert_eq!(config.moe.experts, 384);
    assert_eq!(config.moe.used, 6);
    assert_eq!(config.moe.hidden, 2304);
    assert_eq!(config.moe.scale.to_bits(), 1.5_f32.to_bits());
    assert!(config.moe.normalize);
    assert_eq!(config.hyper.copies, 4);
    assert_eq!(config.hyper.iterations, 20);
    assert_eq!(config.hyper.eps.to_bits(), 1e-6_f32.to_bits());
    let engram = config.engram.unwrap();
    assert_eq!(engram.max_ngram, 4);
    assert_eq!(engram.heads, 8);
    assert_eq!(engram.head_dim, 256);
    assert_eq!(engram.pad, TokenId(2));
    assert_eq!(config.layers.len(), 40);
    for (i, layer) in config.layers.iter().enumerate() {
        assert_eq!(layer.engram, i == 1 || i == 14, "layer {i}");
        assert_eq!(layer.swiglu_limit.to_bits(), 10_f32.to_bits());
        assert_eq!(layer.shared_swiglu_limit.to_bits(), 10_f32.to_bits());
    }
}

#[test]
fn layers_take_their_roles_in_the_shared_attention() {
    let config = Config::from_metadata(&flash(&[])).unwrap();
    let roles: Vec<Attention> = config.layers.iter().map(|layer| layer.attention).collect();
    let role = |ratio, compresses, indexer| Attention::Compressed {
        ratio,
        compresses,
        indexer,
    };
    let mut expected = vec![Attention::Window; 2];
    for i in 2..40 {
        let ratio = if i < 20 { 2 } else { 1 };
        let compresses = [2, 8, 14, 20].contains(&i);
        let indexer = match i {
            20 => Some(Indexer::CandidateSource),
            24 | 28 | 32 | 36 => Some(Indexer::Candidates),
            2 | 8 | 14 => Some(Indexer::Plain),
            _ => None,
        };
        expected.push(role(ratio, compresses, indexer));
    }
    assert_eq!(roles, expected);
}

#[test]
fn candidates_are_optional() {
    let config = Config::from_metadata(&flash(&[(
        "attention.candidate_source_layer_id",
        Some(Value::I32(-1)),
    )]))
    .unwrap();
    assert_eq!(config.indexer.candidates, None);
    assert_eq!(
        config.layers[24].attention,
        Attention::Compressed {
            ratio: 1,
            compresses: false,
            indexer: Some(Indexer::Plain)
        }
    );
    let config =
        Config::from_metadata(&flash(&[("attention.candidate_source_layer_id", None)])).unwrap();
    assert_eq!(config.indexer.candidates, None);
}

#[test]
fn engram_is_optional() {
    let config = Config::from_metadata(&flash(&[
        ("engram.present", Some(Value::Bool(false))),
        ("engram.layer_ids", None),
    ]))
    .unwrap();
    assert!(config.engram.is_none());
    assert!(config.layers.iter().all(|layer| !layer.engram));
    let config = Config::from_metadata(&flash(&[("engram.present", None)])).unwrap();
    assert!(config.engram.is_none());
}

#[test]
fn layers_without_a_source_are_refused() {
    // A compressed layer before any layer that compresses has no cache to read.
    let mut ratios = vec![0, 2];
    ratios.extend([2; 18]);
    ratios.extend([1; 20]);
    assert_eq!(
        layer_error(&[("attention.compress_ratios", Some(ints(&ratios)))]),
        1
    );
    // Layer 20 reads layer 14's cache, compressed at another ratio.
    assert_eq!(
        layer_error(&[("kv_source_layer_ids", Some(ints(&[2, 8, 14])))]),
        20
    );
    // Layer 3 would reuse picks made over another layer's positions.
    assert_eq!(
        layer_error(&[(
            "index_source_layer_ids",
            Some(ints(&[3, 8, 14, 20, 24, 28, 32, 36]))
        )]),
        2
    );
    // A window layer cannot index.
    assert_eq!(
        layer_error(&[(
            "index_source_layer_ids",
            Some(ints(&[1, 2, 8, 14, 20, 24, 28, 32, 36]))
        )]),
        1
    );
    // Layer 24 would filter by candidates over positions of another ratio.
    assert_eq!(
        layer_error(&[("attention.candidate_source_layer_id", Some(Value::I32(14)))]),
        20
    );
    // The candidate source must run an indexer.
    assert_eq!(
        layer_error(&[("attention.candidate_source_layer_id", Some(Value::I32(21)))]),
        21
    );
    assert_eq!(
        layer_error(&[("engram.layer_ids", Some(ints(&[1, 40])))]),
        40
    );
}

#[test]
fn unsupported_settings_are_refused() {
    let refused =
        |key: &str, value: Value| match Config::from_metadata(&flash(&[(key, Some(value))])) {
            Err(ConfigError::Invalid { key: named, .. }) => {
                assert_eq!(named, format!("deepseek41.{key}"));
            }
            other => panic!("{key}: expected it refused, got {other:?}"),
        };
    refused("attention.head_count_kv", Value::U32(2));
    refused("attention.value_length", Value::U32(256));
    refused("expert_scoring_func", Value::String("softmax".into()));
    refused("expert_shared_count", Value::U32(2));
    refused("rope.scaling.type", Value::String("linear".into()));
    refused("hash_layer_count", Value::U32(3));
    refused("swiglu_clamp_exp", Value::Array(vec![Value::F32(10.0); 39]));
    refused("attention.compress_ratios", ints(&[0; 39]));
    refused("rope.dimension_count", Value::U32(513));
    refused("attention.output_group_count", Value::U32(3));
    refused("expert_used_count", Value::U32(385));
    refused("block_count", Value::U32(0));
    refused("attention.key_length", Value::U32(500));
    refused("hyper_connection.sinkhorn_iterations", Value::U32(0));
    refused("engram_max_ngram_size", Value::U32(1));
    assert!(matches!(
        Config::from_metadata(&flash(&[("embedding_length", None)])),
        Err(ConfigError::Metadata(_))
    ));
}
