//! An image encoder made up for the tests: the parts of Qwen's, few and small, with random weights.

use crate::model_files::fixture::{Drawing, model};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::vision::config::{ARCHITECTURE, Config};
use crate::vision::picture::{Picture, Size};
use sha2::{Digest, Sha256};
use std::fmt::Write;

/// The settings of the made encoder, for a model whose rows have `out` values. Counts and widths that mean different
/// things are different numbers.
fn metadata(out: u32) -> Vec<(String, Value)> {
    let colours = Value::Array(vec![Value::F32(0.5); 3]);
    let settings = [
        ("projector_type", Value::String("qwen3vl_merger".into())),
        ("vision.projection_dim", Value::U32(out)),
        ("vision.image_size", Value::U32(24)),
        ("vision.patch_size", Value::U32(4)),
        ("vision.image_min_pixels", Value::U32(256)),
        ("vision.image_max_pixels", Value::U32(4096)),
        ("vision.embedding_length", Value::U32(64)),
        ("vision.feed_forward_length", Value::U32(96)),
        ("vision.block_count", Value::U32(3)),
        ("vision.attention.head_count", Value::U32(8)),
        ("vision.attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("vision.image_mean", colours.clone()),
        ("vision.image_std", colours),
        ("vision.spatial_merge_size", Value::U32(2)),
    ];
    let settings = settings.map(|(key, value)| (format!("{ARCHITECTURE}.{key}"), value));
    let architecture = Value::String(ARCHITECTURE.into());
    [("general.architecture".into(), architecture)]
        .into_iter()
        .chain(settings)
        .collect()
}

/// The made encoder, the same every time.
pub fn tiny() -> ModelFiles {
    tiny_for(128)
}

/// The made encoder for a model whose rows have `out` values.
pub fn tiny_for(out: u32) -> ModelFiles {
    let metadata = metadata(out);
    let config = Config::from_metadata(&metadata.iter().cloned().collect()).unwrap();
    let mut draw = Drawing::new(7);
    let (dim, patch, joined) = (
        config.dim,
        config.patch,
        config.dim * config.merge * config.merge,
    );
    for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        draw.floats(name, &[patch, patch, 3, dim], -0.1..0.1);
    }
    draw.floats("v.patch_embd.bias", &[dim], -0.1..0.1);
    draw.floats(
        "v.position_embd.weight",
        &[dim, config.grid * config.grid],
        -1.0..1.0,
    );
    let norm = |draw: &mut Drawing, name: &str| {
        draw.floats(&format!("{name}.weight"), &[dim], 0.5..1.5);
        draw.floats(&format!("{name}.bias"), &[dim], -0.1..0.1);
    };
    let linear = |draw: &mut Drawing, name: &str, [cols, rows]: [usize; 2]| {
        draw.matrix(&format!("{name}.weight"), NumberFormat::BF16, [cols, rows]);
        draw.floats(&format!("{name}.bias"), &[rows], -0.1..0.1);
    };
    for l in 0..config.blocks {
        let name = |part: &str| format!("v.blk.{l}.{part}");
        norm(&mut draw, &name("ln1"));
        linear(&mut draw, &name("attn_qkv"), [dim, 3 * dim]);
        linear(&mut draw, &name("attn_out"), [dim, dim]);
        norm(&mut draw, &name("ln2"));
        linear(&mut draw, &name("ffn_up"), [dim, config.hidden]);
        linear(&mut draw, &name("ffn_down"), [config.hidden, dim]);
    }
    norm(&mut draw, "v.post_ln");
    linear(&mut draw, "mm.0", [joined, joined]);
    linear(&mut draw, "mm.2", [joined, config.out]);
    model(&metadata, &draw.tensors)
}

/// A picture made up of `width` by `height` pixels: every line, column and colour has values of its own.
pub fn picture(width: usize, height: usize) -> Picture {
    let value = |x: usize, y: usize, colour: usize| x * x * 7 + y * 31 + colour * 85 + x * y * 3;
    let pixels = (0..height * width * 3)
        .map(|at| value(at / 3 % width, at / 3 / width, at % 3).to_le_bytes()[0])
        .collect();
    Picture {
        size: Size { width, height },
        pixels,
    }
}

/// The SHA-256 of `bytes` as text.
pub fn digest(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().fold(String::new(), |mut text, byte| {
        write!(text, "{byte:02x}").unwrap();
        text
    })
}
