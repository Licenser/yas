use super::{Attention, AttentionWeights, Window};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::tokens::Position;
use proptest::prelude::*;

/// Layer `layer` of the tiny model.
fn attention<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Attention<'a> {
    let name = |part: &str| format!("blk.{layer}.{part}.weight");
    let weights = AttentionWeights {
        q_a: tiny.matrix(&name("attn_q_a")),
        q_norm: tiny.floats(&name("attn_q_a_norm")),
        q_b: tiny.matrix(&name("attn_q_b")),
        kv: tiny.matrix(&name("attn_kv")),
        kv_norm: tiny.floats(&name("attn_kv_a_norm")),
        out_a: tiny.stack(&name("attn_output_a")),
        out_b: tiny.matrix(&name("attn_output_b")),
        sinks: tiny.floats(&name("attn_sinks")),
    };
    Attention::new(weights, config, layer)
}

/// The tiny model's window layers.
fn window_layers(config: &Config) -> Vec<usize> {
    let layers = config.layers.iter().enumerate();
    let windows: Vec<usize> = layers
        .filter(|(_, layer)| layer.attention == config::Attention::Window)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(windows, [0, 1]);
    windows
}

/// Runs layer `layer` over `input` from position 0, fed in chunks of `chunks` tokens.
fn run(attention: &Attention, config: &Config, input: &[f32], chunks: &[usize]) -> Vec<f32> {
    let mut window = Window::new(&config.attention);
    let mut out = vec![0.0; input.len()];
    let mut start = 0;
    for &tokens in chunks {
        let span = start * config.dim..(start + tokens) * config.dim;
        let position = Position(u32::try_from(start).unwrap());
        attention.forward(&input[span.clone()], position, &mut window, &mut out[span]);
        start += tokens;
    }
    assert_eq!(start * config.dim, input.len());
    out
}

#[test]
fn window_layers_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = Reference::open("attention.gguf");
    for layer in window_layers(&config) {
        let input = reference.floats(&format!("attn.{layer}.input"));
        // Chunks of one and of several tokens, one longer than the window.
        let out = run(
            &attention(&tiny, &config, layer),
            &config,
            &input,
            &[1, 3, 5, 11],
        );
        let expected = reference.floats(&format!("attn.{layer}.output"));
        assert_close(&out, &expected, 1e-6, &format!("layer {layer}"));
    }
}

proptest! {
    // Each case runs twenty tokens through a layer twice.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// However a sequence is cut into chunks, each token attends as it does fed alone.
    #[test]
    fn chunks_attend_as_single_tokens(cuts in proptest::collection::vec(1_usize..20, 0..6), which: bool) {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let layer = window_layers(&config)[usize::from(which)];
        let attention = attention(&tiny, &config, layer);
        let input = Reference::open("attention.gguf").floats(&format!("attn.{layer}.input"));
        let mut cuts = cuts;
        cuts.extend([0, 20]);
        cuts.sort_unstable();
        cuts.dedup();
        let chunks: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let alone = bits(run(&attention, &config, &input, &[1; 20]));
        prop_assert_eq!(bits(run(&attention, &config, &input, &chunks)), alone);
    }
}
