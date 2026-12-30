//! Image encoders made up for the tests: the parts of each maker's, few and small, with random weights.

use crate::model_files::fixture::{Drawing, Spec, model, spec};
use crate::model_files::{ModelFiles, NumberFormat, Value};
use crate::vision::config::{
    ARCHITECTURE, Biased, Config, DEEPSEEK, Feed, HY, Join, MERGE, MISTRAL, Marked, Norms,
};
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

/// The settings of DeepSeek's made encoder.
fn deepseeks() -> Vec<(String, Value)> {
    let colours = Value::Array(vec![Value::F32(0.5); 3]);
    stated(vec![
        ("projector_type", Value::String(DEEPSEEK.into())),
        ("vision.projection_dim", Value::U32(128)),
        ("vision.image_size", Value::U32(24)),
        ("vision.patch_size", Value::U32(4)),
        ("vision.image_min_pixels", Value::U32(256)),
        ("vision.embedding_length", Value::U32(64)),
        ("vision.feed_forward_length", Value::U32(96)),
        ("vision.block_count", Value::U32(2)),
        ("vision.attention.head_count", Value::U32(4)),
        ("vision.attention.layer_norm_epsilon", Value::F32(1e-6)),
        ("vision.image_mean", colours.clone()),
        ("vision.image_std", colours),
        (MERGE, Value::U32(3)),
    ])
}

/// The settings of Hy's made encoder.
fn hys() -> Vec<(String, Value)> {
    let colours = Value::Array(vec![Value::F32(0.5); 3]);
    stated(vec![
        ("projector_type", Value::String(HY.into())),
        ("vision.projection_dim", Value::U32(128)),
        ("vision.image_size", Value::U32(20)),
        ("vision.patch_size", Value::U32(4)),
        ("vision.image_min_pixels", Value::U32(256)),
        ("vision.image_max_pixels", Value::U32(4096)),
        ("vision.embedding_length", Value::U32(64)),
        ("vision.feed_forward_length", Value::U32(96)),
        ("vision.block_count", Value::U32(2)),
        ("vision.attention.head_count", Value::U32(8)),
        ("vision.attention.layer_norm_epsilon", Value::F32(1e-5)),
        ("vision.image_mean", colours.clone()),
        ("vision.image_std", colours),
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
    let settings = qwens(out);
    model(&settings, &drawn(&settings))
}

/// Mistral's made encoder, the same every time.
pub fn tiny_mistral() -> ModelFiles {
    let settings = mistrals();
    model(&settings, &drawn(&settings))
}

/// The settings and tensors of DeepSeek's made encoder as a file has them, the same every time.
pub fn deepseeks_parts() -> (Vec<(String, Value)>, Vec<Spec>) {
    let settings = deepseeks();
    let tensors = drawn(&settings);
    (settings, tensors)
}

/// The settings and tensors of Hy's made encoder as a file has them, the same every time.
pub fn hys_parts() -> (Vec<(String, Value)>, Vec<Spec>) {
    let settings = hys();
    let dim = 64;
    let mut tensors = Vec::new();
    for mut tensor in drawn(&settings) {
        if let Some((block, of)) = tensor.name.split_once(".attn_qkv.") {
            let dims = &[dim, dim][..if of == "bias" { 1 } else { 2 }];
            let parts = tensor.data.chunks_exact(tensor.data.len() / 3);
            tensors.extend(["q", "k", "v"].iter().zip(parts).map(|(part, data)| {
                let name = format!("{block}.attn_{part}.{of}");
                spec(&name, tensor.kind, dims, data.to_vec())
            }));
            continue;
        }
        match &*tensor.name {
            "mm.0.weight" => tensor.dims = vec![2, 2, dim, 4 * dim],
            "mm.2.weight" => tensor.dims = vec![1, 1, 4 * dim, 128],
            "v.post_ln.weight" => tensor.name = "mm.pre_norm.weight".into(),
            _ => {}
        }
        tensors.push(tensor);
    }
    (settings, tensors)
}

/// The tensors of an encoder with the settings `metadata`, of random values.
fn drawn(metadata: &[(String, Value)]) -> Vec<Spec> {
    let config = Config::from_metadata(&metadata.iter().cloned().collect()).unwrap();
    let (dim, patch, hidden, out) = (config.dim, config.patch, config.hidden, config.out);
    let (all, parts) = (dim * config.merge * config.merge, config.parts);
    let mut draw = Drawing::new(7);
    let bias = |draw: &mut Drawing, name: &str, width: usize| {
        let feeds = name.contains(".ffn_") && parts.biased == Biased::OutsideFeed;
        if parts.biased != Biased::Nowhere && !feeds {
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
    let norm = |draw: &mut Drawing, name: &str, norms: Norms| {
        draw.floats(&format!("{name}.weight"), &[dim], 0.5..1.5);
        if norms == Norms::Layer {
            draw.floats(&format!("{name}.bias"), &[dim], -0.1..0.1);
        }
    };
    let linear = |draw: &mut Drawing, name: &str, [cols, rows]: [usize; 2]| {
        draw.matrix(&format!("{name}.weight"), NumberFormat::BF16, [cols, rows]);
        bias(draw, name, rows);
    };
    if parts.normed_first {
        norm(&mut draw, "v.pre_ln", parts.norms);
    }
    for l in 0..config.blocks {
        let name = |part: &str| format!("v.blk.{l}.{part}");
        norm(&mut draw, &name("ln1"), parts.norms);
        linear(&mut draw, &name("attn_qkv"), [dim, 3 * dim]);
        linear(&mut draw, &name("attn_out"), [dim, dim]);
        norm(&mut draw, &name("ln2"), parts.norms);
        if parts.feed == Feed::Gated {
            linear(&mut draw, &name("ffn_gate"), [dim, hidden]);
        }
        linear(&mut draw, &name("ffn_up"), [dim, hidden]);
        linear(&mut draw, &name("ffn_down"), [hidden, dim]);
    }
    let (after, joins) = match parts.join {
        Join::Wide => (
            "v.post_ln",
            vec![("mm.0", [all, all]), ("mm.2", [all, out])],
        ),
        Join::Narrow => (
            "v.post_ln",
            vec![("mm.1", [all, out]), ("mm.2", [out, out])],
        ),
        Join::Merged => {
            let merge = ("mm.patch_merger", [all, dim]);
            let joins = vec![merge, ("mm.1", [dim, out]), ("mm.2", [out, out])];
            ("mm.input_norm", joins)
        }
    };
    norm(&mut draw, after, parts.after);
    for (name, shape) in joins {
        linear(&mut draw, name, shape);
    }
    let marks: &[&str] = match parts.marked {
        Marked::Nowhere => &[],
        Marked::Lines => &["v.image_newline"],
        Marked::Around => &[
            "v.token_embd.img_start",
            "v.image_newline",
            "v.token_embd.img_end",
        ],
    };
    for name in marks {
        draw.floats(name, &[out], -1.0..1.0);
    }
    draw.tensors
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
