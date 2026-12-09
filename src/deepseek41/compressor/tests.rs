use super::{Compressor, CompressorWeights, Pending};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::tokens::Position;
use proptest::prelude::*;

/// The tiny model's compressing layers, with their ratios.
fn compressing(config: &Config) -> Vec<(usize, usize)> {
    let layers = config.layers.iter().enumerate();
    let compressing: Vec<(usize, usize)> = layers
        .filter_map(|(i, layer)| match layer.attention {
            config::Attention::Compressed {
                ratio,
                compresses: true,
                ..
            } => Some((i, ratio)),
            _ => None,
        })
        .collect();
    assert_eq!(compressing, [(2, 2), (4, 1)]);
    compressing
}

/// Layer `layer`'s compressor in the tiny model.
fn compressor<'a>(
    tiny: &'a Reference,
    config: &Config,
    layer: usize,
    ratio: usize,
) -> Compressor<'a> {
    let name = |part: &str| format!("blk.{layer}.attn_compressor_{part}.weight");
    let weights = CompressorWeights {
        kv: tiny.matrix(&name("kv")),
        gate: (ratio > 1).then(|| tiny.matrix(&name("gate"))),
        norm: tiny.floats(&name("norm")),
    };
    Compressor::new(weights, config, layer)
}

/// The latents and keys of `input` fed from position 0 in chunks of `chunks` tokens, each flattened.
fn run(
    compressor: &Compressor,
    config: &Config,
    ratio: usize,
    input: &[f32],
    chunks: &[usize],
) -> (Vec<f32>, Vec<f32>) {
    let mut pending = Pending::new(ratio, config.attention.head_dim);
    let (mut latents, mut keys) = (Vec::new(), Vec::new());
    let mut start = 0;
    for &tokens in chunks {
        let span = start * config.dim..(start + tokens) * config.dim;
        let position = Position(u32::try_from(start).unwrap());
        for compressed in compressor.compress(&input[span], position, &mut pending) {
            latents.extend(compressed.latent);
            keys.extend(compressed.key);
        }
        start += tokens;
    }
    (latents, keys)
}

#[test]
fn latents_and_keys_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let attention = Reference::open("attention.gguf");
    let reference = Reference::open("compressor.gguf");
    for (layer, ratio) in compressing(&config) {
        let input = attention.floats(&format!("attn.{layer}.input"));
        // Chunks of one and of several tokens, some ending inside a group.
        let compressor = compressor(&tiny, &config, layer, ratio);
        let (latents, keys) = run(&compressor, &config, ratio, &input, &[1, 3, 5, 11]);
        let want = |part: &str| reference.floats(&format!("compressor.{layer}.{part}"));
        assert_close(
            &latents,
            &want("latents"),
            1e-6,
            &format!("layer {layer} latents"),
        );
        assert_close(&keys, &want("keys"), 1e-6, &format!("layer {layer} keys"));
    }
}

proptest! {
    // Each case runs twenty tokens through a compressor twice.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// However a sequence is cut into chunks, its groups compress as when fed token by token.
    #[test]
    fn chunks_compress_as_single_tokens(cuts in proptest::collection::vec(1_usize..20, 0..6), which: bool) {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let (layer, ratio) = compressing(&config)[usize::from(which)];
        let compressor = compressor(&tiny, &config, layer, ratio);
        let input = Reference::open("attention.gguf").floats(&format!("attn.{layer}.input"));
        let mut cuts = cuts;
        cuts.extend([0, 20]);
        cuts.sort_unstable();
        cuts.dedup();
        let chunks: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
        let bits = |(latents, keys): (Vec<f32>, Vec<f32>)| {
            latents.into_iter().chain(keys).map(f32::to_bits).collect::<Vec<_>>()
        };
        let alone = bits(run(&compressor, &config, ratio, &input, &[1; 20]));
        prop_assert_eq!(bits(run(&compressor, &config, ratio, &input, &chunks)), alone);
    }
}
