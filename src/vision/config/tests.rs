use super::{Config, ConfigError, Parts, Sizes};
use crate::model_files::{Metadata, Value};

/// The metadata of the encoder beside Qwen4-35B-A3B as its GGUFs carry it, with `changes` applied; `None` removes.
fn qwen(changes: &[(&str, Option<Value>)]) -> Metadata {
    let floats = |values: [f32; 3]| Value::Array(values.map(Value::F32).to_vec());
    let mut pairs: Vec<(&str, Value)> = vec![
        ("has_vision_encoder", Value::Bool(true)),
        ("projector_type", Value::String("qwen3vl_merger".into())),
        ("use_gelu", Value::Bool(true)),
        ("vision.projection_dim", Value::U32(2048)),
        ("vision.image_size", Value::U32(768)),
        ("vision.patch_size", Value::U32(16)),
        ("vision.embedding_length", Value::U32(1152)),
        ("vision.feed_forward_length", Value::U32(4304)),
        ("vision.block_count", Value::U32(27)),
        ("vision.attention.head_count", Value::U32(16)),
        ("vision.attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("vision.image_mean", floats([0.5, 0.25, 0.75])),
        ("vision.image_std", floats([0.5, 1.0, 2.0])),
        ("vision.spatial_merge_size", Value::U32(2)),
        (
            "vision.is_deepstack_layers",
            Value::Array(vec![Value::Bool(false); 27]),
        ),
    ];
    for (key, value) in changes {
        pairs.retain(|(stated, _)| stated != key);
        pairs.extend(value.clone().map(|value| (*key, value)));
    }
    let pairs = pairs.into_iter();
    pairs
        .map(|(key, value)| (format!("clip.{key}"), value))
        .collect()
}

#[test]
fn the_encoders_metadata_reads_as_its_shape() {
    let metadata = qwen(&[]);
    let want = Config {
        dim: 1152,
        hidden: 4304,
        heads: 16,
        blocks: 27,
        norm_eps: 1e-6,
        patch: 16,
        grid: Some(48),
        merge: 2,
        sizes: Sizes::Pixels {
            min: 65_536,
            max: 16_777_216,
        },
        out: 2048,
        mean: [0.5, 0.25, 0.75],
        std: [0.5, 1.0, 2.0],
        parts: Parts::QWENS,
    };
    assert_eq!(Config::from_metadata(&metadata).unwrap(), want);
    assert_eq!(metadata.unread("clip."), Vec::<&str>::new());
    let number = |key, n| (key, Some(Value::U32(n)));
    let limited = qwen(&[
        number("vision.image_min_pixels", 1024),
        number("vision.image_max_pixels", 4096),
    ]);
    let limited = Config::from_metadata(&limited).unwrap();
    let sizes = Sizes::Pixels {
        min: 1024,
        max: 4096,
    };
    assert_eq!(limited.sizes, sizes);
    // Older files leave out what they do as others.
    let sparse = qwen(
        &[
            "has_vision_encoder",
            "use_gelu",
            "vision.is_deepstack_layers",
        ]
        .map(|key| (key, None)),
    );
    assert_eq!(Config::from_metadata(&sparse).unwrap(), want);
}

/// The settings of Mistral 5 Nano's encoder as Maya's GGUF of it states them; its colours are those of Mistral's
/// `preprocessor_config.json`.
#[test]
fn mistrals_metadata_reads_as_its_shape() {
    let settings = [
        ("has_vision_encoder", Value::Bool(true)),
        ("projector_type", Value::String("nemochonk".into())),
        ("vision.embedding_length", Value::U32(2048)),
        ("vision.feed_forward_length", Value::U32(6144)),
        ("vision.block_count", Value::U32(30)),
        ("vision.attention.head_count", Value::U32(16)),
        ("vision.patch_size", Value::U32(14)),
        ("vision.image_size", Value::U32(1540)),
        ("vision.spatial_merge_size", Value::U32(2)),
        ("vision.projection_dim", Value::U32(3072)),
        ("vision.rope.freq_base", Value::F32(10_000.0)),
    ];
    let metadata = |settings: &[(&str, Value)]| -> Metadata {
        let settings = settings.iter().cloned();
        settings
            .map(|(key, value)| (format!("clip.{key}"), value))
            .collect()
    };
    let want = Config {
        dim: 2048,
        hidden: 6144,
        heads: 16,
        blocks: 30,
        norm_eps: 1e-5,
        patch: 14,
        grid: None,
        merge: 2,
        sizes: Sizes::Sides(1540),
        out: 3072,
        mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        parts: Parts::MISTRALS,
    };
    let stated = metadata(&settings);
    assert_eq!(Config::from_metadata(&stated).unwrap(), want);
    assert_eq!(stated.unread("clip."), Vec::<&str>::new());
    let mut faster = settings.clone();
    faster[10].1 = Value::F32(1_000.0);
    let refused = Config::from_metadata(&metadata(&faster));
    let named = matches!(&refused, Err(ConfigError::Invalid { key, .. }) if key == "clip.vision.rope.freq_base");
    assert!(named, "{refused:?}");
}

/// The settings of the encoder beside DeepSeek V4.1 Flash 1214 as its GGUF states them.
#[test]
fn deepseeks_metadata_reads_as_its_shape() {
    let floats = |value| Value::Array(vec![Value::F32(value); 3]);
    let settings = [
        ("has_vision_encoder", Value::Bool(true)),
        ("vision.projection_dim", Value::U32(5120)),
        ("vision.image_size", Value::U32(672)),
        ("vision.patch_size", Value::U32(14)),
        ("vision.embedding_length", Value::U32(1024)),
        ("vision.feed_forward_length", Value::U32(2816)),
        ("vision.block_count", Value::U32(32)),
        ("vision.attention.head_count", Value::U32(16)),
        ("vision.image_mean", floats(0.5)),
        ("vision.image_std", floats(0.5)),
        ("projector_type", Value::String("deepseek41v".into())),
        ("vision.attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("use_silu", Value::Bool(true)),
        ("vision.projector.scale_factor", Value::U32(3)),
        ("vision.image_min_pixels", Value::U32(295_936)),
    ];
    let settings = settings.into_iter();
    let metadata: Metadata = settings
        .map(|(key, value)| (format!("clip.{key}"), value))
        .collect();
    let want = Config {
        dim: 1024,
        hidden: 2816,
        heads: 16,
        blocks: 32,
        norm_eps: 1e-6,
        patch: 14,
        grid: None,
        merge: 3,
        sizes: Sizes::Tokens {
            min: 295_936,
            most: 1024,
        },
        out: 5120,
        mean: [0.5; 3],
        std: [0.5; 3],
        parts: Parts::DEEPSEEKS,
    };
    assert_eq!(Config::from_metadata(&metadata).unwrap(), want);
    assert_eq!(metadata.unread("clip."), Vec::<&str>::new());
    let curved = metadata.with("clip.use_silu", Value::Bool(false));
    let refused = Config::from_metadata(&curved);
    let named = matches!(&refused, Err(ConfigError::Invalid { key, .. }) if key == "clip.use_silu");
    assert!(named, "{refused:?}");
}

/// The settings of the encoder beside Hy4.1 Flash as its GGUF states them.
#[test]
fn hys_metadata_reads_as_its_shape() {
    let floats = |value| Value::Array(vec![Value::F32(value); 3]);
    let settings = [
        ("has_vision_encoder", Value::Bool(true)),
        ("vision.projection_dim", Value::U32(3072)),
        ("vision.image_size", Value::U32(2048)),
        ("vision.patch_size", Value::U32(16)),
        ("vision.embedding_length", Value::U32(1152)),
        ("vision.feed_forward_length", Value::U32(4304)),
        ("vision.block_count", Value::U32(27)),
        ("vision.attention.head_count", Value::U32(16)),
        ("vision.image_mean", floats(0.5)),
        ("vision.image_std", floats(0.5)),
        ("projector_type", Value::String("hy_v4_flash".into())),
        ("use_gelu", Value::Bool(true)),
        ("vision.attention.layer_norm_epsilon", Value::F32(1e-5)),
        ("vision.spatial_merge_size", Value::U32(2)),
        ("vision.image_min_pixels", Value::U32(4096)),
        ("vision.image_max_pixels", Value::U32(4_194_304)),
    ];
    let settings = settings.into_iter();
    let metadata: Metadata = settings
        .map(|(key, value)| (format!("clip.{key}"), value))
        .collect();
    let want = Config {
        dim: 1152,
        hidden: 4304,
        heads: 16,
        blocks: 27,
        norm_eps: 1e-5,
        patch: 16,
        grid: Some(128),
        merge: 2,
        sizes: Sizes::Pixels {
            min: 4096,
            max: 4_194_304,
        },
        out: 3072,
        mean: [0.5; 3],
        std: [0.5; 3],
        parts: Parts::HYS,
    };
    assert_eq!(Config::from_metadata(&metadata).unwrap(), want);
    assert_eq!(metadata.unread("clip."), Vec::<&str>::new());
}

#[test]
fn an_encoder_that_yas_does_not_run_is_refused_by_the_setting() {
    let number = |key, n| (key, Value::U32(n));
    let flags = |flag| Value::Array(vec![Value::Bool(false), Value::Bool(flag)]);
    let floats = |values: &[f32]| Value::Array(values.iter().copied().map(Value::F32).collect());
    for (key, value) in [
        ("has_vision_encoder", Value::Bool(false)),
        ("projector_type", Value::String("pixtral".into())),
        ("use_gelu", Value::Bool(false)),
        ("use_silu", Value::Bool(true)),
        ("vision.is_deepstack_layers", flags(true)),
        number("vision.attention.head_count", 0),
        // A head whose width is no multiple of 4, and one of heads of unequal widths.
        number("vision.attention.head_count", 64),
        number("vision.attention.head_count", 7),
        number("vision.patch_size", 0),
        number("vision.image_size", 760),
        number("vision.spatial_merge_size", 0),
        number("vision.image_min_pixels", 0),
        number("vision.image_max_pixels", 65_535),
        ("vision.image_mean", floats(&[0.5; 2])),
        ("vision.image_std", floats(&[0.5, 0.0, 0.5])),
    ] {
        let refused = Config::from_metadata(&qwen(&[(key, Some(value.clone()))]));
        let named = matches!(&refused, Err(ConfigError::Invalid { key: named, .. }) if *named == format!("clip.{key}"));
        assert!(named, "{key} {value:?}: {refused:?}");
    }
    let without = Config::from_metadata(&qwen(&[("projector_type", None)]));
    assert!(
        matches!(without, Err(ConfigError::Missing { .. })),
        "{without:?}"
    );
}
