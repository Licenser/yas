use super::fixture::tiny;
use super::{Encoder, LayerNorm, Linear, LoadError};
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

/// Every weight of an encoder is that of its place in the file, and what reads a patch adds up what reads
/// each of two frames, as a still picture is both.
#[test]
fn an_encoder_holds_the_weights_of_its_file() {
    let files = tiny();
    let encoder = Encoder::open(&files).unwrap();
    let is_norm = |norm: &LayerNorm, name: &str| {
        assert_eq!(
            norm.scale,
            floats(&files, &format!("{name}.weight")),
            "{name}"
        );
        assert_eq!(
            norm.shift,
            floats(&files, &format!("{name}.bias")),
            "{name}"
        );
    };
    let is_linear = |linear: &Linear, name: &str| {
        let held = linear.weights.mapped().unwrap();
        assert_eq!(
            held.bytes(),
            bytes(&files, &format!("{name}.weight")),
            "{name}"
        );
        assert_eq!(
            linear.bias,
            floats(&files, &format!("{name}.bias")),
            "{name}"
        );
    };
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
    assert_eq!(encoder.places, floats(&files, "v.position_embd.weight"));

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
    assert_eq!(encoder.patches.bias, floats(&files, "v.patch_embd.bias"));
}

/// A file that lacks any of an encoder's tensors is refused by the name of the one.
#[test]
fn a_file_without_one_of_the_tensors_is_refused_by_its_name() {
    let (settings, tensors) = parts(&tiny());
    for at in 0..tensors.len() {
        let mut others = tensors.clone();
        let lacks = others.remove(at).name;
        let files = model(&settings, &others);
        let refused = Encoder::open(&files).map(|_| ());
        let named = matches!(&refused, Err(LoadError::Tensor(TensorError::Missing(names))) if *names == [&*lacks]);
        assert!(named, "without {lacks}: {refused:?}");
    }
}
