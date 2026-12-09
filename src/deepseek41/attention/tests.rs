use super::{Attention, Handoff, Memory};
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::tokens::Position;
use proptest::prelude::*;
use std::collections::BTreeMap;

/// Layer `layer` of the tiny model, with the compressor and indexer its role needs.
fn attention<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Attention<'a> {
    let (compressor, indexer) = match config.layers[layer].attention {
        config::Attention::Window => (None, None),
        config::Attention::Compressed {
            ratio,
            compresses,
            indexer,
        } => (
            compresses.then(|| tiny.compressor_weights(layer, ratio)),
            indexer.map(|_| tiny.indexer_weights(layer, compresses)),
        ),
    };
    Attention::new(
        tiny.attention_weights(layer),
        compressor,
        indexer,
        config,
        layer,
    )
}

/// What the tiny model's attention layers give for inputs fed from position 0 in chunks.
#[derive(Debug, PartialEq)]
struct Run {
    /// Each layer's outputs.
    outputs: Vec<Vec<f32>>,
    /// Each index layer's picks, a list per token.
    picks: BTreeMap<usize, Vec<Vec<usize>>>,
    /// The candidate source's blocks, a list per token.
    candidates: Vec<Vec<usize>>,
}

/// Runs every layer over its `inputs`, a chunk of `chunks` tokens at a time, layer after layer.
fn run(tiny: &Reference, config: &Config, inputs: &[Vec<f32>], chunks: &[usize]) -> Run {
    let layers: Vec<Attention> = (0..config.layers.len())
        .map(|l| attention(tiny, config, l))
        .collect();
    let mut memory = Memory::new(config);
    let mut run = Run {
        outputs: inputs.iter().map(|input| vec![0.0; input.len()]).collect(),
        picks: BTreeMap::new(),
        candidates: Vec::new(),
    };
    let mut start = 0;
    for &tokens in chunks {
        let span = start * config.dim..(start + tokens) * config.dim;
        let position = Position(u32::try_from(start).unwrap());
        let mut handoff = Handoff::new(tokens);
        for (layer, attention) in layers.iter().enumerate() {
            let out = &mut run.outputs[layer][span.clone()];
            attention.forward(
                &inputs[layer][span.clone()],
                position,
                &mut memory,
                &mut handoff,
                out,
            );
            if let config::Attention::Compressed {
                indexer: Some(role),
                ..
            } = config.layers[layer].attention
            {
                run.picks
                    .entry(layer)
                    .or_default()
                    .extend(handoff.picks.iter().cloned());
                if role == config::Indexer::CandidateSource {
                    run.candidates.extend(handoff.candidates.iter().cloned());
                }
            }
        }
        start += tokens;
    }
    run
}

/// The reference's attention inputs, a list per layer.
fn inputs(config: &Config) -> Vec<Vec<f32>> {
    let reference = Reference::open("attention.gguf");
    (0..config.layers.len())
        .map(|l| reference.floats(&format!("attn.{l}.input")))
        .collect()
}

#[test]
fn layers_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    // Chunks of one and of several tokens, some ending inside a group, one longer than the window.
    let run = run(&tiny, &config, &inputs(&config), &[1, 3, 5, 11]);
    let attention = Reference::open("attention.gguf");
    for (layer, out) in run.outputs.iter().enumerate() {
        let want = attention.floats(&format!("attn.{layer}.output"));
        assert_close(out, &want, 1e-6, &format!("layer {layer}"));
    }
    let indexer = Reference::open("indexer.gguf");
    let rows = |name: &str, width: usize| -> Vec<Vec<i32>> {
        indexer
            .ints(name)
            .chunks_exact(width)
            .map(<[i32]>::to_vec)
            .collect()
    };
    assert_eq!(run.picks.keys().copied().collect::<Vec<_>>(), [2, 4, 6]);
    for (layer, picks) in &run.picks {
        let want = rows(&format!("indexer.{layer}.picks"), config.indexer.top_k);
        let want: Vec<Vec<usize>> = want
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .filter_map(|p| usize::try_from(p).ok())
                    .collect()
            })
            .collect();
        assert_eq!(picks, &want, "layer {layer} picks");
    }
    let block = config.indexer.candidates.unwrap().block_size;
    let want = rows("indexer.4.candidates", 20);
    for (position, (blocks, mask)) in run.candidates.iter().zip(want).enumerate() {
        let kept: Vec<usize> = (0..=position).filter(|p| mask[*p] == 1).collect();
        let ours: Vec<usize> = blocks
            .iter()
            .flat_map(|b| b * block..((b + 1) * block).min(position + 1))
            .collect();
        assert_eq!(ours, kept, "candidates at {position}");
    }
}

proptest! {
    // Each case runs twenty tokens through every layer twice.
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// However a sequence is cut into chunks, each token attends as it does fed alone.
    #[test]
    fn chunks_attend_as_single_tokens(cuts in proptest::collection::vec(1_usize..20, 0..6)) {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let inputs = inputs(&config);
        let mut cuts = cuts;
        cuts.extend([0, 20]);
        cuts.sort_unstable();
        cuts.dedup();
        let chunks: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
        let bits = |run: Run| {
            let outputs = run.outputs.into_iter().flatten().map(f32::to_bits).collect::<Vec<_>>();
            (outputs, run.picks, run.candidates)
        };
        let alone = bits(run(&tiny, &config, &inputs, &[1; 20]));
        prop_assert_eq!(bits(run(&tiny, &config, &inputs, &chunks)), alone);
    }
}
