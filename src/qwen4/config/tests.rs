use super::{Config, ConfigError, Mixer};
use crate::gpu::{Bytes, GpuError, in_turn};
use crate::model_files::{Metadata, MetadataError, Value};
use crate::qwen4::kernels::Kernels;
use crate::tokens::TokenId;

fn u32s(values: &[u32]) -> Value {
    Value::Array(values.iter().copied().map(Value::U32).collect())
}

fn u64s(values: &[u64]) -> Value {
    Value::Array(values.iter().copied().map(Value::U64).collect())
}

/// Qwen4-35B-A3B's metadata as its GGUFs carry it, with `changes` applied; `None` removes.
fn qwen4(changes: &[(&str, Option<Value>)]) -> Metadata {
    let recurrent = (0..41)
        .map(|l| Value::Bool(l % 4 != 3 && l != 40))
        .collect();
    let ratios: Vec<u32> = (0..41)
        .map(|l| if l % 4 == 3 || l == 40 { 4 } else { 0 })
        .collect();
    let mut pairs: Vec<(String, Value)> = [
        ("block_count", Value::U32(41)),
        ("context_length", Value::U32(1_048_576)),
        ("embedding_length", Value::U32(2048)),
        ("attention.head_count", Value::U32(16)),
        ("attention.head_count_kv", Value::U32(2)),
        ("attention.key_length", Value::U32(256)),
        ("attention.value_length", Value::U32(256)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("rope.dimension_count", Value::U32(64)),
        ("rope.freq_base", Value::F32(1e7)),
        ("rope.dimension_sections", u32s(&[11, 11, 10, 0])),
        ("expert_count", Value::U32(256)),
        ("expert_used_count", Value::U32(8)),
        ("expert_feed_forward_length", Value::U32(512)),
        ("expert_shared_feed_forward_length", Value::U32(512)),
        ("nextn_predict_layers", Value::U32(1)),
        ("ssm.conv_kernel", Value::U32(4)),
        ("ssm.state_size", Value::U32(128)),
        ("ssm.group_count", Value::U32(16)),
        ("ssm.time_step_rank", Value::U32(32)),
        ("ssm.inner_size", Value::U32(4096)),
        ("attention.recurrent_layers", Value::Array(recurrent)),
        ("hyper_connection.count", Value::U32(4)),
        ("hyper_connection.low_rank", Value::U32(256)),
        ("attention.indexer.head_count", Value::U32(4)),
        ("attention.indexer.key_length", Value::U32(128)),
        ("attention.indexer.top_k", Value::U32(2048)),
        ("attention.compress_ratios", u32s(&ratios)),
        ("ple.layers", u32s(&[1])),
        ("ple.ngram_size", Value::U32(3)),
        ("ple.heads_per_ngram", Value::U32(8)),
        ("ple.conv_kernel", Value::U32(4)),
        ("ple.eos_token_id", Value::U32(248_044)),
        ("embedding_length_per_layer_input", Value::U32(128)),
        (
            "ple.layer_multipliers",
            u64s(&[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
        ),
        (
            "ple.head_offsets",
            u64s(&(0..16).map(|h| h * 10_000_000).collect::<Vec<_>>()),
        ),
        ("ple.head_vocab_sizes", u64s(&[10_000_019; 16])),
    ]
    .into_iter()
    .map(|(k, v)| (format!("qwen4exp.{k}"), v))
    .collect();
    for (key, value) in changes {
        let key = format!("qwen4exp.{key}");
        pairs.retain(|(k, _)| *k != key);
        if let Some(value) = value {
            pairs.push((key, value.clone()));
        }
    }
    pairs.into_iter().collect()
}

#[test]
fn the_models_metadata_reads_as_its_shape() {
    let config = Config::from_metadata(&qwen4(&[])).unwrap();
    assert_eq!((config.dim, config.norm_eps), (2048, 1e-6));
    assert_eq!(config.layers.len(), 40, "the next-token layer is apart");
    let attended: Vec<usize> = (0..40)
        .filter(|&l| config.layers[l] == Mixer::Attention)
        .collect();
    assert_eq!(attended, (0..10).map(|i| 4 * i + 3).collect::<Vec<_>>());
    let attention = &config.attention;
    assert_eq!(
        (
            attention.heads,
            attention.kv_heads,
            attention.head_dim,
            attention.rope_dim,
            attention.rope_base
        ),
        (16, 2, 256, 64, 1e7)
    );
    let delta = &config.delta;
    assert_eq!(
        (
            delta.key_dim,
            delta.key_heads,
            delta.value_heads,
            delta.taps
        ),
        (128, 16, 32, 4)
    );
    let moe = &config.moe;
    assert_eq!(
        (moe.experts, moe.used, moe.hidden, moe.shared_hidden),
        (256, 8, 512, 512)
    );
    assert_eq!((config.hyper.copies, config.hyper.rank), (4, 256));
    let indexer = &config.indexer;
    assert_eq!(
        (
            indexer.heads,
            indexer.head_dim,
            indexer.top_k,
            indexer.ratio
        ),
        (4, 128, 2048, 4)
    );
    let ple = &config.ple;
    assert_eq!(
        (ple.layer, ple.ngram, ple.heads, ple.taps, ple.head_dim),
        (1, 3, 8, 4, 128)
    );
    assert_eq!(ple.eos, TokenId(248_044));
    assert_eq!(ple.multipliers[2], 8_052_911_324_071);
    assert_eq!((ple.offsets[1], ple.buckets[15]), (10_000_000, 10_000_019));
}

/// Reading the model's settings leaves unread only what the engine does not act on.
#[test]
fn settings_nothing_acts_on_stay_unread() {
    let metadata = qwen4(&[]);
    Config::from_metadata(&metadata).unwrap();
    let unread = metadata.unread("qwen4exp.");
    assert_eq!(unread, ["qwen4exp.rope.dimension_sections"]);
}

/// The layer after the trunk is the next-token layer, read apart from the trunk's layers; a model
/// that states none has none.
#[test]
fn the_next_token_layer_is_the_one_after_the_trunk() {
    let config = Config::from_metadata(&qwen4(&[])).unwrap();
    assert_eq!(config.next, Some(Mixer::Attention));
    for absent in [None, Some(Value::U32(0))] {
        let config = Config::from_metadata(&qwen4(&[("nextn_predict_layers", absent)])).unwrap();
        assert_eq!(config.next, None);
        assert_eq!(config.layers.len(), 41, "every layer in the trunk");
    }
}

/// A model without a next-token layer takes the one of a drafter's file, which need not describe the
/// rest of the model, and refuses a file that has none or continues a trunk of another length.
#[test]
fn a_drafters_file_gives_the_next_token_layer() {
    let alone = [
        ("block_count", Some(Value::U32(40))),
        ("nextn_predict_layers", None),
    ];
    let model = Config::from_metadata(&qwen4(&alone)).unwrap();
    assert_eq!(model.next, None);
    let with = |changes: &[_]| model.clone().with_next_of(&qwen4(changes));
    let whole = Config::from_metadata(&qwen4(&[])).unwrap();
    assert_eq!(with(&[("ple.layers", None)]).unwrap(), whole);
    let none = ("nextn_predict_layers", None);
    let longer = ("nextn_predict_layers", Some(Value::U32(2)));
    for (changes, name) in [
        (&alone[..], "nextn_predict_layers"),
        (&[none], "nextn_predict_layers"),
        (&[longer], "block_count"),
    ] {
        match with(changes) {
            Err(ConfigError::Invalid { key, .. }) => assert_eq!(key, format!("qwen4exp.{name}")),
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// A file that gives only how often a layer attends reads as one that lists the layers: every such
/// layer of the trunk attends, and so do the next-token layers.
#[test]
fn an_interval_gives_the_layers_that_attend() {
    let every = |interval| {
        [
            ("attention.recurrent_layers", None),
            ("full_attention_interval", interval),
        ]
    };
    let read = |changes: &[(&str, Option<Value>)]| Config::from_metadata(&qwen4(changes));
    let fourth = read(&every(Some(Value::U32(4)))).unwrap();
    assert_eq!(fourth, read(&[]).unwrap());
    match read(&every(Some(Value::U32(0)))) {
        Err(ConfigError::Invalid { key, .. }) => {
            assert_eq!(key, "qwen4exp.full_attention_interval");
        }
        other => panic!("{other:?}"),
    }
    match read(&every(None)) {
        Err(ConfigError::Missing { keys }) => assert_eq!(keys.len(), 2, "either setting will do"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn shapes_the_engine_does_not_run_are_named() {
    let refused =
        |changes: &[(&str, Option<Value>)]| Config::from_metadata(&qwen4(changes)).unwrap_err();
    let key = |error: ConfigError| match error {
        ConfigError::Invalid { key, .. }
        | ConfigError::Metadata(MetadataError::Type { key, .. }) => key,
        error => panic!("{error}"),
    };
    let named = |name: &str| Value::String(name.into());
    let mut ratios: Vec<u32> = (0..41).map(|_| 4).collect();
    ratios[7] = 2;
    let cases = [
        ("attention.head_count_kv", Value::U32(3)),
        ("ssm.time_step_rank", Value::U32(24)),
        ("ssm.inner_size", Value::U32(2048)),
        ("rope.dimension_count", Value::U32(300)),
        ("embedding_length_per_layer_input", Value::U32(100)),
        ("ple.layers", u32s(&[1, 2])),
        ("ple.layers", u32s(&[40])),
        ("expert_used_count", Value::U32(257)),
        ("expert_gating_func", Value::U32(2)),
        ("expert_scoring_func", named("sigmoid")),
        ("expert_weights_scale", Value::F32(1.5)),
        ("expert_weights_norm", Value::Bool(false)),
        ("attention.causal", Value::Bool(false)),
        ("rope.scaling.type", named("linear")),
        ("rope.scaling.factor", Value::F32(2.0)),
        ("attention.compress_ratios", u32s(&ratios)),
        ("attention.indexer.top_k", Value::U32(3)),
        ("nextn_predict_layers", Value::String("one".into())),
    ];
    for (name, value) in cases {
        assert_eq!(
            key(refused(&[(name, Some(value))])),
            format!("qwen4exp.{name}")
        );
    }
    assert!(matches!(
        refused(&[("ssm.state_size", None)]),
        ConfigError::Missing { .. }
    ));
}

/// The kernels take the model's sizes, and name those that none of them takes as they are made.
#[test]
fn sizes_no_kernel_takes_are_named_at_load() {
    for gpu in in_turn() {
        let made = |changes: &[(&str, Option<Value>)]| {
            let config = Config::from_metadata(&qwen4(changes)).unwrap();
            Kernels::for_model(gpu, &config).map(drop)
        };
        made(&[]).unwrap();
        made(&[("attention.head_count", Some(Value::U32(24)))]).unwrap();
        let widths = ["attention.key_length", "attention.value_length"];
        for (names, value, named) in [
            (&widths[..], 128, "head_dim: 128"),
            (&["attention.indexer.key_length"], 100, "head_dim: 100"),
            (&["ple.conv_kernel"], 7, "18 earlier rows"),
            (&["expert_count"], 2048, "8 of 2048 experts"),
            (&["expert_used_count"], 33, "33 of 256 experts"),
        ] {
            let changes = names.iter().map(|&name| (name, Some(Value::U32(value))));
            match made(&changes.collect::<Vec<_>>()) {
                Err(GpuError::Shape(sizes)) => assert!(sizes.contains(named), "{sizes}"),
                other => panic!("{names:?} of {value}: {other:?}"),
            }
        }
    }
}

/// A token takes rows of every attention layer, the next-token layer's where it drafts.
#[test]
fn a_token_takes_rows_of_each_attention_layer() {
    let config = Config::from_metadata(&qwen4(&[])).unwrap();
    // Per attention layer: the key and value rows in f16, and a quarter of its block's pooled index
    // key in f32.
    let layer = 2 * 2 * 256 * 2 + 128 * 4 / 4;
    assert_eq!(config.row_bytes(false), Bytes(10 * layer));
    assert_eq!(config.row_bytes(true), Bytes(11 * layer));
}
