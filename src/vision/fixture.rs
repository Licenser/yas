//! Image encoders made up for the tests: the parts of Qwen's or Mistral's, few and small, with random weights.

use crate::model_files::fixture::{Drawing, model};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::vision::config::{ARCHITECTURE, Config, Feed, MISTRAL, Norms};
use crate::vision::picture::{Picture, Size};
use sha2::{Digest, Sha256};
use std::fmt::Write;

/// The settings of Qwen's made encoder, for a model whose rows have `out` values. Counts and widths that mean
/// different things are different numbers.
fn qwens(out: u32) -> Vec<(String, Value)> {
    let colours = Value::Array(vec![Value::F32(0.5); 3]);
    stated(vec![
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
    ])
}

/// The settings of Mistral's made encoder.
fn mistrals() -> Vec<(String, Value)> {
    stated(vec![
        ("projector_type", Value::String(MISTRAL.into())),
        ("vision.projection_dim", Value::U32(128)),
        ("vision.image_size", Value::U32(40)),
        ("vision.patch_size", Value::U32(4)),
        ("vision.embedding_length", Value::U32(64)),
        ("vision.feed_forward_length", Value::U32(96)),
        ("vision.block_count", Value::U32(3)),
        ("vision.attention.head_count", Value::U32(4)),
        ("vision.spatial_merge_size", Value::U32(2)),
    ])
}

/// `settings` as a file states them.
fn stated(settings: Vec<(&str, Value)>) -> Vec<(String, Value)> {
    let settings = settings.into_iter();
    let settings = settings.map(|(key, value)| (format!("{ARCHITECTURE}.{key}"), value));
    let architecture = Value::String(ARCHITECTURE.into());
    [("general.architecture".into(), architecture)]
        .into_iter()
        .chain(settings)
        .collect()
}

/// Qwen's made encoder, the same every time.
pub fn tiny() -> ModelFiles {
    tiny_for(128)
}

/// Qwen's made encoder for a model whose rows have `out` values.
pub fn tiny_for(out: u32) -> ModelFiles {
    made(&qwens(out))
}

/// Mistral's made encoder, the same every time.
pub fn tiny_mistral() -> ModelFiles {
    made(&mistrals())
}

/// An encoder with the settings `metadata` and random weights.
fn made(metadata: &[(String, Value)]) -> ModelFiles {
    let config = Config::from_metadata(&metadata.iter().cloned().collect()).unwrap();
    let (dim, patch, hidden, out) = (config.dim, config.patch, config.hidden, config.out);
    let (all, parts) = (dim * config.merge * config.merge, config.parts);
    let mut draw = Drawing::new(7);
    let bias = |draw: &mut Drawing, name: &str, width: usize| {
        if parts.biased {
            draw.floats(&format!("{name}.bias"), &[width], -0.1..0.1);
        }
    };
    draw.floats("v.patch_embd.weight", &[patch, patch, 3, dim], -0.1..0.1);
    for frame in 1..parts.frames {
        let name = format!("v.patch_embd.weight.{frame}");
        draw.floats(&name, &[patch, patch, 3, dim], -0.1..0.1);
    }
    bias(&mut draw, "v.patch_embd", dim);
    if let Some(grid) = config.grid {
        draw.floats("v.position_embd.weight", &[dim, grid * grid], -1.0..1.0);
    }
    let norm = |draw: &mut Drawing, name: &str| {
        draw.floats(&format!("{name}.weight"), &[dim], 0.5..1.5);
        if parts.norms == Norms::Layer {
            draw.floats(&format!("{name}.bias"), &[dim], -0.1..0.1);
        }
    };
    let linear = |draw: &mut Drawing, name: &str, [cols, rows]: [usize; 2]| {
        draw.matrix(&format!("{name}.weight"), NumberFormat::BF16, [cols, rows]);
        bias(draw, name, rows);
    };
    if parts.normed_first {
        norm(&mut draw, "v.pre_ln");
    }
    for l in 0..config.blocks {
        let name = |part: &str| format!("v.blk.{l}.{part}");
        norm(&mut draw, &name("ln1"));
        linear(&mut draw, &name("attn_qkv"), [dim, 3 * dim]);
        linear(&mut draw, &name("attn_out"), [dim, dim]);
        norm(&mut draw, &name("ln2"));
        if parts.feed == Feed::Gated {
            linear(&mut draw, &name("ffn_gate"), [dim, hidden]);
        }
        linear(&mut draw, &name("ffn_up"), [dim, hidden]);
        linear(&mut draw, &name("ffn_down"), [hidden, dim]);
    }
    if parts.merged {
        norm(&mut draw, "mm.input_norm");
        linear(&mut draw, "mm.patch_merger", [all, dim]);
        linear(&mut draw, "mm.1", [dim, out]);
        linear(&mut draw, "mm.2", [out, out]);
    } else {
        norm(&mut draw, "v.post_ln");
        linear(&mut draw, "mm.0", [all, all]);
        linear(&mut draw, "mm.2", [all, out]);
    }
    model(metadata, &draw.tensors)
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
