use super::{Config, ConfigError, Feed, Layer, Mixer};
use crate::attention::kept::Precision;
use crate::delta::OutputGate;
use crate::gpu::Bytes;
use crate::model_files::{Metadata, Value};
use crate::rows::Biased;
use crate::tokens::{LineEnds, PictureTokens, TokenId};

type Changes<'a> = &'a [(&'a str, Option<Value>)];

/// A value for each layer: `of` gives layer `l`'s.
fn each(layers: u32, of: impl Fn(u32) -> u32) -> Value {
    Value::Array((0..layers).map(|l| Value::U32(of(l))).collect())
}

/// The layers of Mistral 5 Nano that attend, and those that have neither experts nor a dense layer.
const ATTENDING: [u32; 8] = [3, 7, 12, 17, 22, 27, 32, 36];
const BARE: [u32; 8] = [2, 6, 11, 16, 21, 26, 31, 35];

/// The lists of Nano's layers, `drafts` of them next-token layers, each under its name.
fn lists(drafts: u32) -> [(&'static str, Option<Value>); 5] {
    let count = 40 + drafts;
    let dense = |l: u32| l < 2 || (38..40).contains(&l);
    let routed = move |l: u32| !dense(l) && !BARE.contains(&l);
    [
        ("block_count", Some(Value::U32(count))),
        (
            "nextn_predict_layers",
            (drafts > 0).then_some(Value::U32(drafts)),
        ),
        (
            "attention.head_count_kv",
            Some(each(count, |l| {
                u32::from(ATTENDING.contains(&l) || l >= 40)
            })),
        ),
        (
            "feed_forward_length",
            Some(each(count, |l| if dense(l) { 12288 } else { 0 })),
        ),
        (
            "expert_feed_forward_length",
            Some(each(count, |l| if routed(l) { 4096 } else { 0 })),
        ),
    ]
}

/// Mistral 5 Nano's metadata as its GGUFs carry it, with `changes` applied; `None` removes.
fn nano(changes: Changes) -> Metadata {
    settings(changes).into_iter().collect()
}

/// The settings of [`nano`].
fn settings(changes: Changes) -> Vec<(String, Value)> {
    let named = |name: &str| Value::String(name.into());
    let mut pairs: Vec<(String, Value)> = [
        ("context_length", Value::U32(1_048_576)),
        ("embedding_length", Value::U32(3072)),
        ("attention.head_count", Value::U32(16)),
        ("rope.freq_base", Value::F32(1e4)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.key_length", Value::U32(256)),
        ("attention.value_length", Value::U32(256)),
        ("expert_count", Value::U32(512)),
        ("expert_used_count", Value::U32(10)),
        ("expert_shared_count", Value::U32(1)),
        ("expert_weights_scale", Value::F32(3.16)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_gating_func", Value::U32(2)),
        ("moe_latent_size", Value::U32(768)),
        ("attention.indexer.head_count", Value::U32(4)),
        ("attention.indexer.key_length", Value::U32(128)),
        ("attention.indexer.top_k", Value::U32(2048)),
        ("attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("ssm.conv_kernel", Value::U32(4)),
        ("ssm.group_count", Value::U32(24)),
        ("ssm.state_size", Value::U32(128)),
        ("ssm.time_step_rank", Value::U32(24)),
        ("ssm.inner_size", Value::U32(1536)),
        ("router_bias_space", named("score")),
        ("hyper_connection.count", Value::U32(3)),
        ("vocab_size", Value::U32(262_144)),
    ]
    .map(|(k, v)| (format!("nemochonk.{k}"), v))
    .into();
    for (key, value) in lists(0).iter().chain(changes) {
        let key = format!("nemochonk.{key}");
        pairs.retain(|(k, _)| *k != key);
        if let Some(value) = value {
            pairs.push((key, value.clone()));
        }
    }
    pairs
}

#[test]
fn the_models_metadata_reads_as_its_shape() {
    let metadata = nano(&[]);
    let config = Config::from_metadata(&metadata).unwrap();
    assert_eq!((config.dim, config.streams, config.next), (3072, 3, false));
    let heads = config.attention;
    assert_eq!((heads.queries, heads.keys, heads.dim), (16, 1, 256));
    let delta = config.delta;
    assert_eq!((delta.key_dim, delta.value_dim), (128, 64));
    assert_eq!((delta.key_heads, delta.value_heads), (24, 24));
    assert_eq!((delta.updates, delta.taps), (3, 4));
    assert_eq!(config.delta_rules.gate, OutputGate::First);
    let moe = config.moe;
    assert_eq!((moe.experts, moe.used), (512, 10));
    assert_eq!((moe.hidden, moe.latent), (4096, 768));
    let indexer = config.indexer;
    assert_eq!(
        (indexer.heads, indexer.head_dim, indexer.top_k),
        (4, 128, 2048)
    );
    let unread = metadata.unread("nemochonk.");
    assert_eq!(unread, ["nemochonk.rope.freq_base", "nemochonk.vocab_size"]);
}

/// Each layer mixes and computes as the lists say: the first and last two have a dense layer, and a
/// layer without one or experts ends after its mixer.
#[test]
fn layers_are_made_of_what_the_lists_give_them() {
    let layers = Config::from_metadata(&nano(&[])).unwrap().layers;
    let of = |kept: &dyn Fn(&Layer) -> bool| -> Vec<u32> {
        let kept = (0..).zip(&layers).filter(|(_, layer)| kept(layer));
        kept.map(|(l, _)| l).collect()
    };
    assert_eq!(layers.len(), 40);
    assert_eq!(of(&|layer| layer.mixer == Mixer::Attention), ATTENDING);
    assert_eq!(of(&|layer| layer.feed.is_none()), BARE);
    let dense = Some(Feed::Dense { hidden: 12288 });
    assert_eq!(of(&|layer| layer.feed == dense), [0, 1, 38, 39]);
}

/// The vocabulary tells the tokens of a picture by their names; one that lacks any of them has none.
#[test]
fn a_pictures_tokens_are_those_of_the_vocabulary() {
    let of = |names: &[&str]| {
        let texts = names.iter().map(|&name| Value::String(name.into()));
        let mut pairs = settings(&[]);
        pairs.push((
            "tokenizer.ggml.tokens".into(),
            Value::Array(texts.collect()),
        ));
        let config = Config::from_metadata(&pairs.into_iter().collect()).unwrap();
        config.picture
    };
    let ends = LineEnds {
        line: TokenId(3),
        picture: TokenId(0),
    };
    let tokens = PictureTokens {
        row: TokenId(2),
        ends: Some(ends),
    };
    assert_eq!(
        of(&["[IMG_END]", "a", "[IMG]", "[IMG_BREAK]"]),
        Some(tokens)
    );
    assert_eq!(of(&["[IMG_END]", "a", "[IMG]"]), None);
    assert_eq!(Config::from_metadata(&nano(&[])).unwrap().picture, None);
}

/// What sets Flash apart beside its sizes: its bias steers the logits, and its decay is bounded.
#[test]
fn the_bias_and_the_least_decay_are_the_models_own() {
    let config = Config::from_metadata(&nano(&[])).unwrap();
    assert_eq!(config.moe.biased, Biased::Score);
    assert!(config.delta_rules.least_decay.is_infinite());
    let flash = [
        ("router_bias_space", Some(Value::String("logit".into()))),
        ("ssm.decay_min", Some(Value::F32(-20.0))),
    ];
    let config = Config::from_metadata(&nano(&flash)).unwrap();
    assert_eq!(config.moe.biased, Biased::Logit);
    assert_eq!(
        config.delta_rules.least_decay.to_bits(),
        (-20.0_f32).to_bits()
    );
}

/// A model takes the next-token layer of a drafter's file, and refuses a file that has none or whose
/// other layers are not its own.
#[test]
fn a_drafters_file_gives_the_next_token_layer() {
    let model = Config::from_metadata(&nano(&[])).unwrap();
    let with = |changes: Changes| model.clone().with_next_of(&nano(changes));
    let drafting = with(&lists(1)).unwrap();
    assert!(drafting.next);
    assert_eq!(drafting, Config::from_metadata(&nano(&lists(1))).unwrap());
    let mut other = lists(1);
    other[3].1 = Some(each(41, |l| if l < 2 { 12288 } else { 0 }));
    for (changes, name) in [(&[][..], "nextn_predict_layers"), (&other, "block_count")] {
        match with(changes) {
            Err(ConfigError::Invalid { key, .. }) => assert_eq!(key, format!("nemochonk.{name}")),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn shapes_the_engine_does_not_run_are_named() {
    let cases = [
        ("attention.head_count_kv", each(40, |_| 2)),
        ("attention.key_length", Value::U32(128)),
        ("attention.value_length", Value::U32(128)),
        ("attention.indexer.top_k", Value::U32(0)),
        ("expert_feed_forward_length", each(40, |l| l)),
        ("expert_feed_forward_length", each(39, |_| 0)),
        ("expert_gating_func", Value::U32(1)),
        ("expert_shared_count", Value::U32(2)),
        ("expert_used_count", Value::U32(513)),
        ("expert_weights_norm", Value::Bool(false)),
        ("hyper_connection.count", Value::U32(0)),
        ("router_bias_space", Value::String("rank".into())),
        ("ssm.inner_size", Value::U32(1000)),
        ("ssm.time_step_rank", Value::U32(48)),
    ];
    for (name, value) in cases {
        match Config::from_metadata(&nano(&[(name, Some(value))])) {
            Err(ConfigError::Invalid { key, .. }) => assert_eq!(key, format!("nemochonk.{name}")),
            other => panic!("{name}: {other:?}"),
        }
    }
    // A layer of both kinds, and a next-token layer that carries a state.
    let both = [("feed_forward_length", Some(each(40, |_| 12288)))];
    let mut carries = lists(1);
    carries[2].1 = Some(each(41, |l| u32::from(ATTENDING.contains(&l))));
    for (changes, wrong) in [(&both[..], 3), (&carries, 40)] {
        match Config::from_metadata(&nano(changes)) {
            Err(ConfigError::Layer { layer, .. }) => assert_eq!(layer, wrong),
            other => panic!("layer {wrong}: {other:?}"),
        }
    }
}

/// A token takes a row of every attention layer, the next-token layer's where it drafts: a key and a
/// value in f16 or in 8 bits with an f16 scale for each 32, and an index key in f32.
#[test]
fn a_token_takes_rows_of_each_attention_layer() {
    let mut config = Config::from_metadata(&nano(&lists(1))).unwrap();
    for (kept, value) in [
        (Precision::Halves, 256 * 2),
        (Precision::Bytes, 256 + 8 * 2),
    ] {
        config.kept = kept;
        let layer = 2 * value + 128 * 4;
        assert_eq!(config.row_bytes(false), Bytes(8 * layer));
        assert_eq!(config.row_bytes(true), Bytes(9 * layer));
    }
}
