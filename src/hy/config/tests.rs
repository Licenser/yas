use super::{Config, ConfigError, Feed, Over, PICTURE};
use crate::attention::at::InTurn;
use crate::model_files::{Metadata, Value};
use crate::tokens::{TokenCount, TokenId};

type Changes<'a> = &'a [(&'a str, Option<Value>)];

/// The layers of Hy4.1 Flash that pick their rows, and those with an engram.
const PICKING: [usize; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
const HASHING: [usize; 4] = [1, 11, 21, 31];

/// A value for each of `layers` layers: `of` gives layer `l`'s.
fn each(layers: usize, of: impl Fn(usize) -> Value) -> Value {
    Value::Array((0..layers).map(of).collect())
}

/// The lists of the model's layers, `drafts` of them next-token layers, each under its name.
fn lists(drafts: u32) -> [(&'static str, Option<Value>); 6] {
    let count = 42 + drafts as usize;
    let picks = |l: usize| l >= 42 || PICKING.contains(&l);
    [
        ("block_count", Some(Value::U32(42 + drafts))),
        (
            "nextn_predict_layers",
            (drafts > 0).then_some(Value::U32(drafts)),
        ),
        (
            "attention.head_count",
            Some(each(count, |l| Value::U32(if picks(l) { 32 } else { 64 }))),
        ),
        (
            "attention.sliding_window_pattern",
            Some(each(count, |l| Value::Bool(!picks(l)))),
        ),
        (
            "attention.indexer.types",
            Some(each(42, |l| Value::Bool(picks(l)))),
        ),
        ("swiglu_clamp_exp", Some(each(count, |_| Value::F32(10.0)))),
    ]
}

/// How many pairs of a head turn by a picture's time, rows and columns.
fn sections(pairs: &[u32]) -> Value {
    Value::Array(pairs.iter().map(|&pairs| Value::U32(pairs)).collect())
}

/// Hy4.1 Flash's metadata as its GGUFs carry it, with `changes` applied; `None` removes.
fn flash(changes: Changes) -> Metadata {
    let layers = HASHING.map(|l| Value::U32(u32::try_from(l).unwrap()));
    let mut pairs: Vec<(String, Value)> = [
        ("context_length", Value::U32(1_048_576)),
        ("embedding_length", Value::U32(3072)),
        ("feed_forward_length", Value::U32(13824)),
        ("leading_dense_block_count", Value::U32(1)),
        ("attention.head_count_kv", Value::U32(1)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.key_length", Value::U32(576)),
        ("attention.value_length", Value::U32(512)),
        ("attention.key_length_mla", Value::U32(256)),
        ("attention.value_length_mla", Value::U32(256)),
        ("attention.q_lora_rank", Value::U32(1024)),
        ("attention.kv_lora_rank", Value::U32(512)),
        ("attention.sliding_window", Value::U32(512)),
        ("attention.indexer.head_count", Value::U32(16)),
        ("attention.indexer.key_length", Value::U32(128)),
        ("attention.indexer.top_k", Value::U32(2048)),
        ("rope.dimension_sections", sections(&[12, 10, 10, 0])),
        ("attention.indexer.kpool", Value::U32(4)),
        ("attention.indexer.kpool_select_tail", Value::Bool(true)),
        ("rope.dimension_count", Value::U32(64)),
        ("rope.freq_base", Value::F32(1e7)),
        ("rope.freq_base_swa", Value::F32(1e4)),
        ("expert_count", Value::U32(512)),
        ("expert_used_count", Value::U32(16)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_feed_forward_length", Value::U32(1536)),
        ("expert_latent_length", Value::U32(1536)),
        ("expert_weights_scale", Value::F32(3.998)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_gating_func", Value::U32(2)),
        ("hyper_connection.count", Value::U32(4)),
        ("hyper_connection.epsilon", Value::F32(1e-6)),
        ("hyper_connection.magnitude", Value::F32(2.0)),
        ("ple.layers", Value::Array(layers.into())),
        ("ple.ngram_size", Value::U32(3)),
        ("ple.heads_per_ngram", Value::U32(8)),
        ("embedding_length_per_layer_input", Value::U32(96)),
        ("engram.pad_token_id", Value::U32(120_002)),
        ("vocab_size", Value::U32(120_832)),
    ]
    .map(|(k, v)| (format!("hy_v4_flash.{k}"), v))
    .into();
    for (key, value) in lists(0).iter().chain(changes) {
        let key = if key.starts_with("tokenizer.") {
            (*key).to_owned()
        } else {
            format!("hy_v4_flash.{key}")
        };
        pairs.retain(|(k, _)| *k != key);
        if let Some(value) = value {
            pairs.push((key, value.clone()));
        }
    }
    pairs.into_iter().collect()
}

#[test]
fn the_models_metadata_reads_as_its_shape() {
    let metadata = flash(&[]);
    let config = Config::from_metadata(&metadata).unwrap();
    assert_eq!((config.dim, config.next), (3072, false));
    assert_eq!(config.window, TokenCount(512));
    let hyper = config.hyper;
    assert_eq!((hyper.copies, hyper.magnitude), (4, 2.0));
    let attention = config.attention;
    assert_eq!((attention.key(), attention.latent), (576, 512));
    assert_eq!((attention.plain(), attention.turned), (192, 64));
    assert_eq!((attention.query_rank, attention.output), (1024, 256));
    let indexer = config.indexer;
    assert_eq!((indexer.heads, indexer.head_dim), (16, 128));
    assert_eq!((indexer.top_k, indexer.ratio), (2048, 4));
    let moe = config.moe;
    assert_eq!((moe.experts, moe.used), (512, 16));
    assert_eq!((moe.hidden, moe.latent), (1536, 1536));
    let engram = &config.engram;
    assert_eq!((engram.width(), engram.pad), (1536, TokenId(120_002)));
    let unread = metadata.unread("hy_v4_flash.");
    assert_eq!(unread, ["hy_v4_flash.vocab_size"]);
}

/// The model sees pictures where its vocabulary has their token and its file tells how heads turn by them.
#[test]
fn pictures_need_their_token_and_how_heads_turn() {
    let told = Some(sections(&[12, 10, 10, 0]));
    let read = |token: &str, sections: Option<Value>| {
        let texts = ["a", token].map(|text| Value::String(text.into()));
        let changes = [
            ("tokenizer.ggml.tokens", Some(Value::Array(texts.into()))),
            ("rope.dimension_sections", sections),
        ];
        let config = Config::from_metadata(&flash(&changes)).unwrap();
        (config.picture, config.attention.in_turn)
    };
    assert_eq!(read(PICTURE, told.clone()), (Some(TokenId(1)), InTurn(30)));
    assert_eq!(read("b", told), (None, InTurn(30)));
    assert_eq!(read(PICTURE, None), (None, InTurn(0)));
}

/// Each layer attends as the lists say, over picks with the far base or in the window with the near one;
/// only the first is dense.
#[test]
fn layers_are_made_of_what_the_lists_give_them() {
    let layers = Config::from_metadata(&flash(&[])).unwrap().layers;
    assert_eq!(layers.len(), 42);
    for (l, layer) in layers.iter().enumerate() {
        let (heads, base, over) = if PICKING.contains(&l) {
            (32, 1e7_f32, Over::Picks)
        } else {
            (64, 1e4, Over::Window)
        };
        assert_eq!((layer.heads, layer.over), (heads, over), "layer {l}");
        assert_eq!(layer.rope_base.to_bits(), base.to_bits(), "layer {l}");
        let feed = match l {
            0 => Feed::Dense { hidden: 13824 },
            _ => Feed::Experts { limit: 10.0 },
        };
        assert_eq!(layer.feed, feed, "layer {l}");
        assert_eq!(layer.engram, HASHING.contains(&l), "layer {l}");
    }
}

/// A next-token layer counts among the file's blocks and not among the trunk's, whether or not every
/// list tells of it.
#[test]
fn a_next_token_layer_follows_the_trunk() {
    let config = Config::from_metadata(&flash(&lists(1))).unwrap();
    assert_eq!((config.layers.len(), config.next), (42, true));
}

/// What a file states and the engine does not run is refused by its name.
#[test]
fn settings_outside_what_runs_are_named() {
    let list = |values: &[u32]| {
        Some(Value::Array(
            values.iter().map(|v| Value::U32(*v)).collect(),
        ))
    };
    let cases = [
        ("attention.head_count_kv", Some(Value::U32(32))),
        ("attention.key_length", Some(Value::U32(512))),
        ("attention.value_length", Some(Value::U32(256))),
        ("attention.indexer.top_k", Some(Value::U32(2047))),
        ("rope.dimension_sections", Some(sections(&[11, 10, 11, 0]))),
        (
            "attention.indexer.kpool_select_tail",
            Some(Value::Bool(false)),
        ),
        ("attention.head_count", list(&[32; 41])),
        ("attention.sliding_window", Some(Value::U32(0))),
        ("expert_gating_func", Some(Value::U32(1))),
        ("expert_weights_norm", Some(Value::Bool(false))),
        ("nextn_predict_layers", Some(Value::U32(2))),
        ("ple.layers", list(&[11, 1])),
        ("ple.layers", list(&[42])),
        ("rope.dimension_count", Some(Value::U32(256))),
        ("rope.scaling.factor", Some(Value::F32(2.0))),
        (
            "swiglu_clamp_shexp",
            Some(Value::Array(vec![Value::F32(10.0)])),
        ),
    ];
    for (key, value) in cases {
        let error = Config::from_metadata(&flash(&[(key, value)])).unwrap_err();
        let full = format!("hy_v4_flash.{key}");
        assert!(
            matches!(&error, ConfigError::Invalid { key, .. } if *key == full),
            "{key}: {error}"
        );
    }
}

/// A layer has a window or an indexer, never both or neither.
#[test]
fn a_layer_attends_in_one_way() {
    for windowed in [false, true] {
        let all = Some(each(42, |_| Value::Bool(windowed)));
        let changes = [
            ("attention.sliding_window_pattern", all.clone()),
            ("attention.indexer.types", all),
        ];
        let error = Config::from_metadata(&flash(&changes)).unwrap_err();
        assert!(
            matches!(&error, ConfigError::Layer { layer: 0, .. }),
            "{error}"
        );
    }
}
