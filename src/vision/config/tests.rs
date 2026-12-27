use super::{Config, ConfigError};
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
        grid: 48,
        merge: 2,
        min_pixels: 65_536,
        max_pixels: 16_777_216,
        out: 2048,
        mean: [0.5, 0.25, 0.75],
        std: [0.5, 1.0, 2.0],
    };
    assert_eq!(Config::from_metadata(&metadata).unwrap(), want);
    assert_eq!(metadata.unread("clip."), Vec::<&str>::new());
    let number = |key, n| (key, Some(Value::U32(n)));
    let limited = qwen(&[
        number("vision.image_min_pixels", 1024),
        number("vision.image_max_pixels", 4096),
    ]);
    let limited = Config::from_metadata(&limited).unwrap();
    assert_eq!([limited.min_pixels, limited.max_pixels], [1024, 4096]);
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

#[test]
fn an_encoder_that_yas_does_not_run_is_refused_by_the_setting() {
    let number = |key, n| (key, Value::U32(n));
    let flags = |flag| Value::Array(vec![Value::Bool(false), Value::Bool(flag)]);
    let floats = |values: &[f32]| Value::Array(values.iter().copied().map(Value::F32).collect());
    for (key, value) in [
        ("has_vision_encoder", Value::Bool(false)),
        ("projector_type", Value::String("pixtral".into())),
        ("use_gelu", Value::Bool(false)),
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
