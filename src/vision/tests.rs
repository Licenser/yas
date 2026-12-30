use super::fixture::{deepseeks_parts, hys_parts, tiny, tiny_mistral};
use super::{Encoder, Linear, LoadError, Norm};
use crate::model_files::ModelFiles;
use crate::model_files::fixture::{model, parts};
use crate::tensors::TensorError;

/// The bytes of tensor `name` in `files`.
fn bytes<'a>(files: &'a ModelFiles, name: &str) -> &'a [u8] {
    files.tensor(name).unwrap().mapped().unwrap()
}

/// The values of the f32 tensor `name` in `files`.
fn floats(files: &ModelFiles, name: &str) -> Vec<f32> {
    let (values, _) = bytes(files, name).as_chunks::<4>();
    values.iter().copied().map(f32::from_le_bytes).collect()
}

/// Whether `norm` holds the tensors `name` of `files`.
fn is_norm(files: &ModelFiles, norm: &Norm, name: &str) {
    let [scale, shift] = ["weight", "bias"].map(|part| format!("{name}.{part}"));
    assert_eq!(norm.scale, floats(files, &scale), "{name}");
    let shift = files.tensor(&shift).map(|_| floats(files, &shift));
    assert_eq!(norm.shift, shift, "{name}");
}

/// Whether `linear` holds the tensors `name` of `files`.
fn is_linear(files: &ModelFiles, linear: &Linear, name: &str) {
    let [weight, bias] = ["weight", "bias"].map(|part| format!("{name}.{part}"));
    let held = linear.weights.mapped().unwrap();
    assert_eq!(held.bytes(), bytes(files, &weight), "{name}");
    let bias = files.tensor(&bias).map(|_| floats(files, &bias));
    assert_eq!(linear.bias, bias, "{name}");
}

/// Every weight of Qwen's encoder is that of its place in the file, and what reads a patch adds up what reads
/// each of two frames, as a still picture is both.
#[test]
fn an_encoder_holds_the_weights_of_its_file() {
    let files = tiny();
    let encoder = Encoder::open(&files).unwrap();
    let is_norm = |norm: &Norm, name: &str| is_norm(&files, norm, name);
    let is_linear = |linear: &Linear, name: &str| is_linear(&files, linear, name);
    assert_eq!(encoder.blocks.len(), encoder.config.blocks);
    for (l, block) in encoder.blocks.iter().enumerate() {
        let name = |part: &str| format!("v.blk.{l}.{part}");
        is_norm(&block.before_attention, &name("ln1"));
        is_linear(&block.qkv, &name("attn_qkv"));
        is_linear(&block.out, &name("attn_out"));
        is_norm(&block.before_mlp, &name("ln2"));
        is_linear(&block.up, &name("ffn_up"));
        is_linear(&block.down, &name("ffn_down"));
    }
    is_norm(&encoder.norm, "v.post_ln");
    is_linear(&encoder.join[0], "mm.0");
    is_linear(&encoder.join[1], "mm.2");
    let places = encoder.places.unwrap();
    assert_eq!(places, floats(&files, "v.position_embd.weight"));

    let frames = ["v.patch_embd.weight", "v.patch_embd.weight.1"].map(|name| floats(&files, name));
    let both: Vec<f32> = frames[0]
        .iter()
        .zip(&frames[1])
        .map(|(a, b)| a + b)
        .collect();
    let patches = encoder.patches.weights.in_memory().unwrap();
    assert_eq!((patches.cols(), patches.rows()), (3 * 4 * 4, 64));
    let mut row = vec![0.0; patches.cols()];
    for (at, want) in both.chunks_exact(patches.cols()).enumerate() {
        patches.row(at, &mut row);
        assert_eq!(row, want, "row {at}");
    }
    let bias = encoder.patches.bias.unwrap();
    assert_eq!(bias, floats(&files, "v.patch_embd.bias"));
}

/// Every weight of Mistral's encoder is that of its place in the file, and it has none of Qwen's own.
#[test]
fn mistrals_encoder_holds_the_weights_of_its_file() {
    let files = tiny_mistral();
    let encoder = Encoder::open(&files).unwrap();
    assert_eq!(encoder.blocks.len(), encoder.config.blocks);
    for (l, block) in encoder.blocks.iter().enumerate() {
        let name = |part: &str| format!("v.blk.{l}.{part}");
        is_norm(&files, &block.before_attention, &name("ln1"));
        is_linear(&files, &block.qkv, &name("attn_qkv"));
        is_linear(&files, &block.out, &name("attn_out"));
        is_norm(&files, &block.before_mlp, &name("ln2"));
        is_linear(&files, block.gate.as_ref().unwrap(), &name("ffn_gate"));
        is_linear(&files, &block.up, &name("ffn_up"));
        is_linear(&files, &block.down, &name("ffn_down"));
    }
    is_norm(&files, &encoder.first.unwrap(), "v.pre_ln");
    is_norm(&files, &encoder.norm, "mm.input_norm");
    is_linear(&files, &encoder.merge.unwrap(), "mm.patch_merger");
    is_linear(&files, &encoder.join[0], "mm.1");
    is_linear(&files, &encoder.join[1], "mm.2");
    assert!(encoder.places.is_none() && encoder.patches.bias.is_none());
    let patches = encoder.patches.weights.in_memory().unwrap();
    let held = floats(&files, "v.patch_embd.weight");
    let mut row = vec![0.0; patches.cols()];
    for (at, want) in held.chunks_exact(patches.cols()).enumerate() {
        patches.row(at, &mut row);
        assert_eq!(row, want, "row {at}");
    }
}

/// Every weight of DeepSeek's encoder is that of its place in the file, with the rows that stand around a picture's.
#[test]
fn deepseeks_encoder_holds_the_weights_of_its_file() {
    let (settings, tensors) = deepseeks_parts();
    let files = model(&settings, &tensors);
    let encoder = Encoder::open(&files).unwrap();
    assert_eq!(encoder.blocks.len(), encoder.config.blocks);
    for (l, block) in encoder.blocks.iter().enumerate() {
        let name = |part: &str| format!("v.blk.{l}.{part}");
        is_norm(&files, &block.before_attention, &name("ln1"));
        is_linear(&files, &block.qkv, &name("attn_qkv"));
        is_linear(&files, &block.out, &name("attn_out"));
        is_norm(&files, &block.before_mlp, &name("ln2"));
        is_linear(&files, block.gate.as_ref().unwrap(), &name("ffn_gate"));
        is_linear(&files, &block.up, &name("ffn_up"));
        is_linear(&files, &block.down, &name("ffn_down"));
    }
    is_norm(&files, &encoder.norm, "v.post_ln");
    is_linear(&files, &encoder.join[1], "mm.2");
    let first = &encoder.join[0];
    assert_eq!((first.weights.cols(), first.weights.rows()), (9 * 64, 128));
    assert_eq!(first.bias, Some(floats(&files, "mm.1.bias")));
    let bias = encoder.patches.bias.unwrap();
    assert_eq!(bias, floats(&files, "v.patch_embd.bias"));
    assert!(encoder.places.is_none() && encoder.first.is_none() && encoder.merge.is_none());
    let marks = encoder.marks.unwrap();
    assert_eq!(marks.start, floats(&files, "v.token_embd.img_start"));
    assert_eq!(marks.line, floats(&files, "v.image_newline"));
    assert_eq!(marks.end, floats(&files, "v.token_embd.img_end"));
}

/// Hy's encoder has a row to end each line of a picture's tokens with, and none before or after them all.
#[test]
fn hys_encoder_holds_the_weights_of_its_file() {
    let (settings, tensors) = hys_parts();
    let files = model(&settings, &tensors);
    let encoder = Encoder::open(&files).unwrap();
    assert_eq!(encoder.blocks.len(), encoder.config.blocks);
    for (l, block) in encoder.blocks.iter().enumerate() {
        let name = |part: &str| format!("v.blk.{l}.{part}");
        is_norm(&files, &block.before_attention, &name("ln1"));
        assert_eq!(
            (block.qkv.weights.cols(), block.qkv.weights.rows()),
            (64, 192)
        );
        is_linear(&files, &block.out, &name("attn_out"));
        is_norm(&files, &block.before_mlp, &name("ln2"));
        is_linear(&files, &block.up, &name("ffn_up"));
        is_linear(&files, &block.down, &name("ffn_down"));
    }
    is_norm(&files, &encoder.norm, "v.post_ln");
    assert!(encoder.norm.shift.is_none() && encoder.first.is_none() && encoder.merge.is_none());
    assert_eq!(
        encoder.places.unwrap(),
        floats(&files, "v.position_embd.weight")
    );
    let marks = encoder.marks.unwrap();
    assert_eq!(marks.line, floats(&files, "v.image_newline"));
    assert!(marks.start.is_empty() && marks.end.is_empty());
}

/// A file that lacks any of an encoder's tensors is refused by the name of the one.
#[test]
fn a_file_without_one_of_the_tensors_is_refused_by_its_name() {
    for (settings, tensors) in [parts(&tiny()), parts(&tiny_mistral()), deepseeks_parts()] {
        for at in 0..tensors.len() {
            let mut others = tensors.clone();
            let lacks = others.remove(at).name;
            let files = model(&settings, &others);
            let refused = Encoder::open(&files).map(|_| ());
            let named = matches!(&refused, Err(LoadError::Tensor(TensorError::Missing(names))) if *names == [&*lacks]);
            assert!(named, "without {lacks}: {refused:?}");
        }
    }
}
