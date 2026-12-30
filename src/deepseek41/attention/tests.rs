use super::{Attention, GpuHandoff, Handoff, Memory, key_bytes};
use crate::attention::fours;
use crate::deepseek41::config::{self, Config};
use crate::deepseek41::fixture::{Reference, assert_close, onto};
use crate::deepseek41::kernels::Kernels;
use crate::deepseek41::load::Loader;
use crate::gpu::{Bytes, Gpu, architecture, gpu_of, in_turn};
use crate::sequence::fixture::{MOST, Only, only};
use crate::sequence::{Sequence, room_for};
use crate::tokens::Position;
use crate::weights::{Weights, read_in};
use proptest::prelude::*;
use std::collections::BTreeMap;

/// Layer `layer` of the tiny model, with the compressor and indexer its role needs.
fn attention<'a>(tiny: &'a Reference, config: &Config, layer: usize) -> Attention<'a> {
    let loader = Loader::new(tiny.gguf(), config.clone());
    let mut attention = loader.attention(layer).unwrap();
    read_in(tiny.gguf(), attention.weights_mut()).unwrap();
    attention
}

/// What the tiny model's attention layers give for inputs fed from position 0 in chunks.
#[derive(Debug, PartialEq)]
pub(super) struct Run {
    /// Each layer's outputs.
    pub(super) outputs: Vec<Vec<f32>>,
    /// Each index layer's picks, a list per token.
    picks: BTreeMap<usize, Vec<Vec<usize>>>,
    /// The candidate source's blocks, a list per token.
    candidates: Vec<Vec<usize>>,
}

/// Runs every layer over its `inputs`, a chunk of `chunks` tokens at a time, layer after layer;
/// on `gpu` when there is one, every weight moved there.
fn run(
    tiny: &Reference,
    config: &Config,
    inputs: &[Vec<f32>],
    chunks: &[usize],
    gpu: Option<&Gpu>,
) -> Run {
    run_keeping(tiny, config, inputs, chunks, gpu).0
}

/// [`run`], and the sequence it leaves.
fn run_keeping(
    tiny: &Reference,
    config: &Config,
    inputs: &[Vec<f32>],
    chunks: &[usize],
    gpu: Option<&Gpu>,
) -> (Run, Sequence<Only<Memory>>) {
    let layers = (0..config.layers.len())
        .map(|l| attention(tiny, config, l))
        .collect();
    run_layers(layers, config, inputs, chunks, gpu)
}

/// [`run_keeping`] of `layers`.
pub(super) fn run_layers<'a>(
    mut layers: Vec<Attention<'a>>,
    config: &Config,
    inputs: &[Vec<f32>],
    chunks: &[usize],
    gpu: Option<&'a Gpu>,
) -> (Run, Sequence<Only<Memory>>) {
    let on_gpu = gpu.map(|gpu| {
        let weights = layers.iter_mut().flat_map(Attention::weights_mut);
        for weights in weights.filter(|weights| matches!(weights, Weights::Host(_))) {
            onto(weights, gpu);
        }
        let vectors: Vec<_> = layers.iter().map(|l| l.vectors(gpu).unwrap()).collect();
        (Kernels::new(gpu).unwrap(), vectors)
    });
    let mut sequence = only(Memory::new(config), Memory::walk);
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
        let mut on_gpu_handoff = GpuHandoff::new(tokens);
        let end = Position(u32::try_from(start + tokens).unwrap());
        sequence.make_room(gpu, end).unwrap();
        let memory = &mut sequence.parts_mut().held;
        for (layer, attention) in layers.iter().enumerate() {
            let out = &mut run.outputs[layer][span.clone()];
            let x = &inputs[layer][span.clone()];
            match &on_gpu {
                None => attention.forward(x, position, memory, &mut handoff, out),
                Some((kernels, vectors)) => {
                    let gpu = kernels.gpu;
                    let x = gpu.upload(x).unwrap();
                    let gpu_handoff = &mut on_gpu_handoff;
                    let got = attention.forward_on_gpu(
                        kernels,
                        &vectors[layer],
                        &x,
                        position,
                        memory,
                        gpu_handoff,
                    );
                    out.copy_from_slice(&gpu.download(&got.unwrap()).unwrap());
                    (handoff.picks, handoff.candidates) = on_gpu_handoff.download(gpu);
                }
            }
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
        sequence.read_to(end);
        start += tokens;
    }
    (run, sequence)
}

/// The reference's attention inputs, a list per layer.
pub(super) fn inputs(config: &Config) -> Vec<Vec<f32>> {
    let reference = Reference::open("attention.gguf");
    (0..config.layers.len())
        .map(|l| reference.floats(&format!("attn.{l}.input")))
        .collect()
}

/// Chunks of one and of several tokens, some ending inside a group, one longer than the window.
const CHUNKS: [usize; 4] = [1, 3, 5, 11];

#[test]
fn layers_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let run = run(&tiny, &config, &inputs(&config), &CHUNKS, None);
    assert_matches_the_reference(&run, &config, 1e-6);
}

#[test]
fn layers_on_the_gpu_match_the_reference() {
    for gpu in in_turn() {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let run = run(&tiny, &config, &inputs(&config), &CHUNKS, Some(gpu));
        assert_matches_the_reference(&run, &config, 1e-6);
    }
}

/// The GPU keeps each compressing layer's rows of a sequence, keys then index keys, in the room
/// `room_for` gives them, within what `key_bytes` counts.
#[test]
fn the_gpu_keeps_the_compressed_rows_counted() {
    for gpu in in_turn() {
        let tiny = Reference::open("tiny.gguf");
        let config = Config {
            context: MOST.0 as usize,
            ..tiny.config()
        };
        let inputs = inputs(&config);
        let tokens = inputs[0].len() / config.dim;
        let (_, mut sequence) = run_keeping(&tiny, &config, &inputs, &[tokens], Some(gpu));
        let room = room_for(tokens, config.context);
        let keys_row = fours::row_bytes(config.attention.head_dim);
        let index_row = config.indexer.head_dim;
        let mut bytes = 0;
        let layers = config
            .layers
            .iter()
            .zip(&sequence.parts_mut().held.compressed);
        for (layer, held) in layers {
            let config::Attention::Compressed {
                ratio,
                compresses: true,
                ..
            } = layer.attention
            else {
                assert!(held.is_none());
                continue;
            };
            let held = held.as_ref().unwrap();
            let rows = room.div_ceil(ratio);
            let (keys, index_keys) = (held.keys.on_gpu(), held.index_keys.on_gpu());
            assert_eq!(keys.len(), rows * keys_row);
            assert_eq!(index_keys.len(), rows * index_row);
            bytes += keys.len() + index_keys.len() * size_of::<f32>();
        }
        assert!(bytes > 0 && key_bytes(&config, tokens) >= Bytes(bytes));
    }
}

/// A layer over handed keys, given a compressed layer's window before a token but its oldest key
/// and the groups the token picks, gives that layer's output for the token: it rotates as
/// compressed layers do.
#[test]
fn a_layer_over_handed_keys_attends_as_the_compressed_layer_it_reads() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let (dim, top_k) = (config.dim, config.indexer.top_k);
    let inputs = inputs(&config);
    let indexer = Reference::open("indexer.gguf");
    let picks = indexer.ints("indexer.2.picks");
    let reference = Reference::open("attention.gguf");
    // Positions where the groups a token sees are those its predecessors completed.
    for at in [8, 10, 16] {
        let before: Vec<Vec<f32>> = inputs.iter().map(|x| x[..at * dim].to_vec()).collect();
        let (_, sequence) = run_keeping(&tiny, &config, &before, &[at], None);
        let memory = &sequence.parts().held;
        let last = Position(u32::try_from(at - 1).unwrap());
        let chosen: Vec<usize> = (picks[at * top_k..(at + 1) * top_k].iter())
            .filter_map(|p| usize::try_from(*p).ok())
            .collect();
        for layer in [2, 3] {
            let context = attention(&tiny, &config, layer)
                .context(memory, last, &chosen, None)
                .unwrap();
            let mut handed = config.clone();
            handed.layers[layer].attention = config::Attention::Handed;
            let rows: Vec<&[f32]> = context.chunks_exact(config.attention.head_dim).collect();
            let rows = &rows[1..];
            let x = &inputs[layer][at * dim..(at + 1) * dim];
            let mut out = vec![0.0; dim];
            attention(&tiny, &handed, layer).draft_over(x, last, rows, &mut out, None);
            let want = reference.floats(&format!("attn.{layer}.output"));
            let want = &want[at * dim..(at + 1) * dim];
            assert_close(&out, want, 1e-6, &format!("layer {layer} at {at}"));
        }
    }
}

/// Asserts each layer's outputs are within `tolerance` of the reference's, and the picks and
/// candidates are the reference's.
fn assert_matches_the_reference(run: &Run, config: &Config, tolerance: f32) {
    let attention = Reference::open("attention.gguf");
    for (layer, out) in run.outputs.iter().enumerate() {
        let want = attention.floats(&format!("attn.{layer}.output"));
        assert_close(out, &want, tolerance, &format!("layer {layer}"));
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
        let alone = bits(run(&tiny, &config, &inputs, &[1; 20], None));
        prop_assert_eq!(bits(run(&tiny, &config, &inputs, &chunks, None)), alone);
    }

    /// On the GPU too, however a sequence is cut into chunks, each token attends as it does fed
    /// alone.
    #[test]
    fn chunks_attend_on_the_gpu_as_single_tokens(
        architecture in architecture(),cuts in proptest::collection::vec(1_usize..20, 0..6)) {
        let gpu = gpu_of(architecture);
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
        let alone = bits(run(&tiny, &config, &inputs, &[1; 20], Some(gpu)));
        prop_assert_eq!(bits(run(&tiny, &config, &inputs, &chunks, Some(gpu))), alone);
    }
}
