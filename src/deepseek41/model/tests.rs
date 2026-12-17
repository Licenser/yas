use super::{
    Backed, Block, Copied, ExpertPlace, HALVED_OVER, Heats, Held, LEAST_KEPT, LENT_AHEAD,
    LOCKED_PER_TABLE_BYTE, Limits, MARKS, Model, Move, PREFETCH_TOKENS, Place, Rows, Sequence,
    Share, Spots, Taps, Trade, even_pass_tokens, fits, hottest, kept, moves, pass_bytes,
    pass_tokens, placement, plan_dense, plan_experts, ranked, reaching, room, sequence_tokens,
    shares, unused,
};
use crate::deepseek41::attention::key_bytes;
use crate::deepseek41::config::Config;
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::load::Loader;
use crate::deepseek41::moe::{DECODED, ExpertId, Picks, STEP_TOKENS};
use crate::deepseek41::profile::Profile;
use crate::gguf::GgmlType;
use crate::gpu::{Arena, Bytes, Gpu, SPAN_ALIGN};
use crate::matrix::Matrix;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::Weights;
use crate::weights::plan::{Placed, Plan, Planned, Readers};
use proptest::collection::{btree_set, vec};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

/// The reference's tokens.
fn tokens(reference: &Reference) -> Vec<TokenId> {
    let ids = reference.ints("model.tokens").into_iter();
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// How many tokens the reference runs.
const TOKENS: usize = 20;

/// A pass that takes every chunk the tests feed whole.
const WHOLE: TokenCount = TokenCount(64);

/// How many picks a layer counts for each expert a token uses, in a pass it runs `tokens` of.
fn counted(tokens: usize) -> usize {
    if tokens <= STEP_TOKENS {
        tokens * DECODED.0 as usize
    } else {
        tokens
    }
}

/// The logits after the last token of each chunk, `tokens` fed to a new sequence a chunk of
/// `chunks` tokens at a time.
fn logits(model: &Model, tokens: &[TokenId], chunks: &[usize]) -> Vec<f32> {
    let mut sequence = model.sequence();
    let mut logits = Vec::new();
    let mut start = 0;
    for &chunk in chunks {
        logits.extend(model.forward(&tokens[start..start + chunk], &mut sequence));
        start += chunk;
    }
    logits
}

/// The logits after each token, `tokens` fed to a new sequence a chunk of `chunks` tokens at a time.
fn each(model: &Model, tokens: &[TokenId], chunks: &[usize]) -> Vec<f32> {
    let mut sequence = model.sequence();
    let mut logits = Vec::new();
    let mut start = 0;
    for &chunk in chunks {
        logits.extend(model.forward_each(&tokens[start..start + chunk], &mut sequence));
        start += chunk;
    }
    logits
}

/// Each chunk's last row of `logits`, which holds a row per token.
fn ends(logits: &[f32], chunks: &[usize]) -> Vec<f32> {
    let vocab = logits.len() / TOKENS;
    let mut end = 0;
    let mut rows = Vec::new();
    for chunk in chunks {
        end += chunk;
        rows.extend_from_slice(&logits[(end - 1) * vocab..end * vocab]);
    }
    rows
}

/// The logits after each of the reference's tokens, fed one at a time.
static ALONE: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(
        tiny.gguf(),
        tiny.config(),
        &[],
        Readers::default(),
        WHOLE,
        None,
    )
    .unwrap();
    logits(
        &model,
        &tokens(&Reference::open("model.gguf")),
        &[1; TOKENS],
    )
});

#[test]
fn logits_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(
        tiny.gguf(),
        tiny.config(),
        &[],
        Readers::default(),
        WHOLE,
        None,
    )
    .unwrap();
    let shown = format!("{model:?}");
    assert!(
        !shown.contains("Mapped(") && !shown.contains("GpuMatrix"),
        "every multiplied weight in memory"
    );
    let reference = Reference::open("model.gguf");
    let want = reference.floats("model.logits");
    // Rounding gathers over the eight layers and the head.
    assert_close(&ALONE, &want, 4e-6, "logits");
    // Chunks of one and of several tokens, some ending inside a group, one longer than the window.
    let chunks = [1, 3, 5, 11];
    let chunked = logits(&model, &tokens(&reference), &chunks);
    assert_close(&chunked, &ends(&want, &chunks), 4e-6, "chunked logits");
    let likeliest = |logits: &[f32]| -> Vec<usize> {
        let rows = logits.chunks_exact(model.vocab());
        rows.map(|row| {
            (0..row.len())
                .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                .unwrap()
        })
        .collect()
    };
    assert_eq!(likeliest(&ALONE), likeliest(&want));
}

/// A chunk gives the logits after each of its tokens that each gets fed alone, also where it
/// takes several passes.
#[test]
fn a_chunk_gives_the_logits_after_each_of_its_tokens() {
    let tiny = Reference::open("tiny.gguf");
    let readers = Readers::default();
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), &[], readers, pass, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let got = each(&model, &tokens, &[1, 3, 5, 11]);
    assert_eq!(bits(&got), bits(&ALONE));
}

/// The layers whose inputs the generator's draft stages read: two take an engram lookup first.
const TARGETS: [usize; 3] = [1, 4, 6];

/// The logits after each token, or the last of each chunk, and the inputs of the [`TARGETS`] for
/// the last `tapped` tokens of each chunk.
fn tapped(
    model: &Model,
    tokens: &[TokenId],
    chunks: &[usize],
    rows: Rows,
    tapped: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut sequence = model.sequence();
    let (mut logits, mut hidden) = (Vec::new(), Vec::new());
    let mut start = 0;
    for &chunk in chunks {
        let taps = Taps {
            layers: &TARGETS,
            tokens: tapped.min(chunk),
            ..Taps::default()
        };
        let got = model.forward_tapped(&tokens[start..start + chunk], &mut sequence, rows, taps);
        logits.extend(got.logits);
        hidden.extend(got.hidden);
        start += chunk;
    }
    (logits, hidden)
}

/// The rows of `hidden`, a row per token, of each chunk's last `tapped` tokens.
fn last_rows(hidden: &[f32], chunks: &[usize], tapped: usize) -> Vec<f32> {
    let width = hidden.len() / TOKENS;
    let mut end = 0;
    let mut rows = Vec::new();
    for chunk in chunks {
        end += chunk;
        rows.extend_from_slice(&hidden[(end - tapped.min(*chunk)) * width..end * width]);
    }
    rows
}

/// A forward hands out its last tokens' inputs to the tapped layers, averaged over their copies,
/// as the reference's draft stages read them; the logits stay those of a forward without taps.
#[test]
fn a_forward_hands_out_the_inputs_of_the_layers_it_taps() {
    let tiny = Reference::open("tiny.gguf");
    let readers = Readers::default();
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), &[], readers, pass, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let want = Reference::open("dspark.gguf").floats("draft.hidden");
    let chunks = [1, 3, 5, 11];
    let (logits, hidden) = tapped(&model, &tokens, &chunks, Rows::Each, TOKENS);
    assert_eq!(bits(&logits), bits(&ALONE));
    assert_close(&hidden, &want, 4e-6, "each token's");
    // Five tokens of the last chunk, which takes three passes, so two of the second pass.
    let (logits, hidden) = tapped(&model, &tokens, &chunks, Rows::Last, 5);
    assert_eq!(bits(&logits), bits(&ends(&ALONE, &chunks)));
    assert_eq!(
        bits(&hidden),
        bits(&last_rows(&want_of(&model, &tokens), &chunks, 5))
    );
}

/// The layers whose picks the generator records: those that index.
const INDEXERS: [usize; 3] = [2, 4, 6];

/// Each layer of [`INDEXERS`]'s picks of each token, the rows the head read and the logits, the
/// tokens fed a chunk of `chunks` at a time with every token tapped.
fn handed(
    model: &Model,
    tokens: &[TokenId],
    chunks: &[usize],
) -> (Vec<Vec<Vec<usize>>>, Vec<f32>, Vec<f32>) {
    let mut sequence = model.sequence();
    let mut picks = vec![Vec::new(); INDEXERS.len()];
    let (mut normed, mut logits) = (Vec::new(), Vec::new());
    let mut start = 0;
    for &chunk in chunks {
        let taps = Taps {
            picks: &INDEXERS,
            tokens: chunk,
            ..Taps::default()
        };
        let chunk = &tokens[start..start + chunk];
        let got = model.forward_tapped(chunk, &mut sequence, Rows::Each, taps);
        for token in got.picks {
            for (layer, token) in picks.iter_mut().zip(token) {
                layer.push(token);
            }
        }
        normed.extend(got.normed);
        logits.extend(got.logits);
        start += chunk.len();
    }
    (picks, normed, logits)
}

/// Each layer of [`INDEXERS`]'s picks as the reference recorded them, a list a position.
fn recorded_picks(top_k: usize) -> Vec<Vec<Vec<usize>>> {
    let indexer = Reference::open("indexer.gguf");
    let rows = |layer: usize| -> Vec<Vec<usize>> {
        let ints = indexer.ints(&format!("indexer.{layer}.picks"));
        let kept = |row: &[i32]| {
            row.iter()
                .filter_map(|p| usize::try_from(*p).ok())
                .collect()
        };
        ints.chunks_exact(top_k).map(kept).collect()
    };
    INDEXERS.iter().map(|layer| rows(*layer)).collect()
}

/// A forward hands out its tokens' picks at the layers asked for, as the reference's indexers
/// picked them, and the rows its head reads, which give its logits.
#[test]
fn a_forward_hands_out_the_picks_and_the_rows_its_head_reads() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let readers = Readers::default();
    let model = Model::load(
        tiny.gguf(),
        config.clone(),
        &[],
        readers,
        TokenCount(4),
        None,
    )
    .unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let (picks, normed, logits) = handed(&model, &tokens, &[1, 3, 5, 11]);
    assert_eq!(picks, recorded_picks(config.indexer.top_k));
    let mut read = vec![0.0; logits.len()];
    model.head.apply(&normed, &mut read);
    assert_eq!(bits(&read), bits(&logits));
    assert_eq!(bits(&logits), bits(&ALONE));
}

/// After the reference's tokens, the keys a draft reads at each of [`INDEXERS`]: the window's,
/// oldest first, then the compressed keys the layer reads at its last picks, as the reference's
/// compressor wrote them; on the GPU the same within its rounding.
#[test]
fn a_sequence_hands_out_the_keys_a_layer_reads() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let tokens = tokens(&Reference::open("model.gguf"));
    let picks = recorded_picks(config.indexer.top_k);
    let compressor = Reference::open("compressor.gguf");
    let head_dim = config.attention.head_dim;
    let window = config.attention.window.min(TOKENS);
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let readers = Readers::default;
    let host = Model::load(tiny.gguf(), config.clone(), &[], readers(), WHOLE, None).unwrap();
    let on_gpu = std::slice::from_ref(&gpu);
    let model = Model::load(tiny.gguf(), config.clone(), on_gpu, readers(), WHOLE, None).unwrap();
    let (mut sequence, mut held) = (host.sequence(), model.sequence());
    host.forward(&tokens, &mut sequence);
    model.forward(&tokens, &mut held);
    // Layer 6 reads the keys layer 4 compresses.
    for (layer, source, picks) in [(2, 2, &picks[0]), (4, 4, &picks[1]), (6, 4, &picks[2])] {
        let picks = &picks[TOKENS - 1];
        let keys = host.context(&sequence, layer, picks);
        assert_eq!(
            keys.len(),
            (window + picks.len()) * head_dim,
            "layer {layer}"
        );
        let rows = compressor.floats(&format!("compressor.{source}.keys"));
        let want: Vec<f32> = (picks.iter())
            .flat_map(|p| rows[p * head_dim..(p + 1) * head_dim].iter().copied())
            .collect();
        let named = format!("layer {layer} compressed keys");
        assert_close(&keys[window * head_dim..], &want, 1e-5, &named);
        let named = format!("layer {layer} on the GPU");
        assert_close(&model.context(&held, layer, picks), &keys, 1e-5, &named);
    }
}

/// Each token's inputs to the [`TARGETS`], fed one at a time.
fn want_of(model: &Model, tokens: &[TokenId]) -> Vec<f32> {
    tapped(model, tokens, &[1; TOKENS], Rows::Each, 1).1
}

/// The model hands out each layer's picks of each expert once, a few tokens' as `DECODED` each.
#[test]
fn each_layers_picks_are_handed_out_once() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let readers = Readers::default();
    let model = Model::load(tiny.gguf(), config.clone(), &[], readers, WHOLE, None).unwrap();
    let chunks = [10, 1, 5, 1];
    logits(&model, &tokens(&Reference::open("model.gguf")), &chunks);
    let fed: usize = chunks.iter().copied().map(counted).sum();
    let picks = model.take_picks();
    assert_eq!(picks.len(), config.layers.len());
    for (layer, picks) in picks.iter().enumerate() {
        assert_eq!(picks.len(), config.moe.experts, "layer {layer}");
        let picked: usize = picks.iter().map(|picks| picks.0 as usize).sum();
        assert_eq!(picked, fed * config.moe.used, "layer {layer}");
    }
    let left = model.take_picks();
    assert!(left.iter().flatten().all(|picks| *picks == Picks(0)));
}

proptest! {
    // Each case runs twenty tokens through the whole model.
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// However a sequence is cut into chunks, and however few tokens a pass takes, a chunk's last
    /// token gets the logits it gets fed alone.
    #[test]
    fn chunks_give_the_logits_of_single_tokens(
        cuts in proptest::collection::vec(1_usize..20, 0..6),
        pass in 1_u32..24,
    ) {
        let tiny = Reference::open("tiny.gguf");
        let readers = Readers::default();
        let model = Model::load(tiny.gguf(), tiny.config(), &[], readers, TokenCount(pass), None).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        let mut cuts = cuts;
        cuts.extend([0, TOKENS]);
        cuts.sort_unstable();
        cuts.dedup();
        let chunks: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
        let bits = |logits: Vec<f32>| logits.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        prop_assert_eq!(bits(logits(&model, &tokens, &chunks)), bits(ends(&ALONE, &chunks)));
    }
}

/// The bits of `logits`.
fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().copied().map(f32::to_bits).collect()
}

/// A sequence of `model` that reads `tokens` up to each of `marks` and marks there, reads
/// `detour`, goes back to its last mark at or before `to` and reads the rest of `tokens`, then
/// goes back to that mark and reads the rest again: the mark's position and the logits after
/// each reading. `None` when no mark is at or before `to`.
fn detoured(
    model: &Model,
    tokens: &[TokenId],
    marks: &[usize],
    detour: &[TokenId],
    to: usize,
) -> Option<(usize, [Vec<f32>; 2])> {
    detoured_through(model, tokens, marks, detour, to, |sequence| sequence)
}

/// [`detoured`] with the sequence handed `through` after the detour.
fn detoured_through(
    model: &Model,
    tokens: &[TokenId],
    marks: &[usize],
    detour: &[TokenId],
    to: usize,
    through: impl FnOnce(Sequence) -> Sequence,
) -> Option<(usize, [Vec<f32>; 2])> {
    let position = |at: usize| Position(u32::try_from(at).unwrap());
    let mut sequence = model.sequence();
    let mut read = 0;
    for &mark in marks {
        if mark > read {
            model.forward(&tokens[read..mark], &mut sequence);
            read = mark;
        }
        model.mark(&mut sequence).unwrap();
    }
    if !detour.is_empty() {
        model.forward(detour, &mut sequence);
    }
    let mut sequence = through(sequence);
    let at = model.rewind(&mut sequence, position(to)).unwrap()?;
    let rest = &tokens[at.0 as usize..];
    let first = model.forward(rest, &mut sequence);
    let back = model.rewind(&mut sequence, position(tokens.len()));
    assert_eq!(back.unwrap(), Some(at), "the marks after it are gone");
    Some((at.0 as usize, [first, model.forward(rest, &mut sequence)]))
}

/// A sequence keeps its `MARKS` latest marks, each at a position of its own, and goes back to the
/// last of them at or before the position asked for, which drops the marks after it.
#[test]
fn a_sequence_goes_back_to_the_last_of_its_latest_marks_at_or_before_a_position() {
    let tiny = Reference::open("tiny.gguf");
    let readers = Readers::default();
    let model = Model::load(tiny.gguf(), tiny.config(), &[], readers, WHOLE, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let mut sequence = model.sequence();
    // A mark after each of the first tokens, one more than a sequence keeps.
    for token in &tokens[..=MARKS] {
        model.forward(std::slice::from_ref(token), &mut sequence);
        model.mark(&mut sequence).unwrap();
    }
    // A second mark at the last one's position.
    model.mark(&mut sequence).unwrap();
    let last = u32::try_from(MARKS).unwrap() + 1;
    let mut back = |to| model.rewind(&mut sequence, Position(to)).unwrap();
    assert_eq!(back(1), None, "the earliest mark");
    assert_eq!(
        back(last - 1),
        Some(Position(last - 1)),
        "a mark's position"
    );
    assert_eq!(back(last), Some(Position(last - 1)), "past a dropped mark");
    assert_eq!(back(2), Some(Position(2)), "the earliest mark kept");
}

/// A sequence drops its latest mark only at the position asked for, and then goes back to the
/// marks before it; it tells the position of its next token throughout.
#[test]
fn a_sequence_drops_its_latest_mark_and_keeps_the_earlier_ones() {
    let tiny = Reference::open("tiny.gguf");
    let readers = Readers::default();
    let model = Model::load(tiny.gguf(), tiny.config(), &[], readers, WHOLE, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let mut sequence = model.sequence();
    assert_eq!(sequence.next(), Position(0));
    model.forward(&tokens[..2], &mut sequence);
    model.mark(&mut sequence).unwrap();
    model.forward(&tokens[2..5], &mut sequence);
    assert_eq!(sequence.next(), Position(5));
    assert!(model.mark(&mut sequence).unwrap(), "a new mark");
    assert!(!model.mark(&mut sequence).unwrap(), "one mark a position");
    model.unmark(&mut sequence, Position(4));
    model.forward(&tokens[5..7], &mut sequence);
    assert_eq!(
        model.rewind(&mut sequence, Position(6)).unwrap(),
        Some(Position(5)),
        "a mark at another position stays"
    );
    model.unmark(&mut sequence, Position(5));
    assert_eq!(
        model.rewind(&mut sequence, Position(6)).unwrap(),
        Some(Position(2)),
        "the mark before the dropped one"
    );
    assert_eq!(sequence.next(), Position(2));
}

/// A sequence taken back to a mark goes on as one that stopped there: whatever it read past the
/// mark, the rest of its tokens gets the logits of a sequence that read them once, and gets them
/// again from the same mark.
#[test]
fn a_sequence_taken_back_to_a_mark_goes_on_as_one_that_stopped_there() {
    let tiny = Reference::open("tiny.gguf");
    let readers = Readers::default();
    let model = Model::load(tiny.gguf(), tiny.config(), &[], readers, WHOLE, None).unwrap();
    // Twelve tokens pass the window of four three times and end six groups.
    let tokens = &tokens(&Reference::open("model.gguf"))[..12];
    let straight = bits(&model.forward(tokens, &mut model.sequence()));
    let check = |marks: &[usize], detour: &[TokenId], to: usize| {
        let latest = &marks[marks.len().saturating_sub(MARKS)..];
        let expected = latest.iter().copied().rfind(|mark| *mark <= to);
        let got = detoured(&model, tokens, marks, detour, to);
        prop_assert_eq!(got.as_ref().map(|(at, _)| *at), expected);
        for logits in got.iter().flat_map(|(_, logits)| logits) {
            prop_assert_eq!(&bits(logits), &straight);
        }
        Ok(())
    };
    // A mark inside a group, whose first token's key the detour's next group replaces.
    check(&[7], &tokens[..3], 7).unwrap();
    let vocab = u32::try_from(model.vocab()).unwrap();
    proptest!(ProptestConfig::with_cases(4), |(
        marks in btree_set(0..tokens.len(), 1..=MARKS + 1),
        detour in vec(0..vocab, 0..8),
        to in 0..tokens.len() + 4,
    )| {
        let marks: Vec<usize> = marks.into_iter().collect();
        let detour: Vec<TokenId> = detour.into_iter().map(TokenId).collect();
        check(&marks, &detour, to)?;
    });
}

/// Blocks up to the last that compresses or looks up run every token; each later one runs a
/// window more than the next, less the prompt's tokens after the pass.
#[test]
fn blocks_past_the_last_writer_run_the_windows_reach() {
    let mut config = Reference::open("tiny.gguf").config();
    let window = config.attention.window;
    let last = config.layers.len() - 1;
    let reach = |config: &Config, ahead| {
        (0..=last)
            .map(|l| reaching(config, l, ahead))
            .collect::<Vec<_>>()
    };
    let all = usize::MAX;
    assert_eq!(
        reach(&config, 0),
        [all, all, all, all, all, 3 * window, 2 * window, window]
    );
    assert_eq!(
        reach(&config, window + 1)[5..],
        [2 * window - 1, window - 1, 0]
    );
    // A lookup takes every token of its pass.
    config.layers[6].engram = true;
    assert_eq!(reach(&config, 0)[5..], [all, all, window]);
}

/// A model on the GPU gives the reference's logits.
#[test]
fn a_model_on_the_gpu_gives_the_references_logits() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    // Passes shorter than the window's reach, so a chunk's earlier passes stop before the last block.
    let model = Model::load(
        tiny.gguf(),
        tiny.config(),
        std::slice::from_ref(&gpu),
        Readers::default(),
        TokenCount(4),
        None,
    )
    .unwrap();
    let shown = format!("{model:?}");
    assert!(shown.contains("GpuMatrix"), "weights on the GPU");
    assert!(
        !shown.contains("Host("),
        "every multiplied weight on the GPU"
    );
    let reference = Reference::open("model.gguf");
    let want = reference.floats("model.logits");
    let tokens = tokens(&reference);
    // The GPU sums in other orders than the CPU, which rounds no further from the reference.
    assert_close(&logits(&model, &tokens, &[1; TOKENS]), &want, 4e-6, "alone");
    let chunks = [1, 3, 5, 11];
    let got = logits(&model, &tokens, &chunks);
    assert_close(&got, &ends(&want, &chunks), 4e-6, "chunked");
    let each = each(&model, &tokens, &chunks);
    assert_close(&each, &want, 4e-6, "each");
    let (logits, hidden) = tapped(&model, &tokens, &chunks, Rows::Each, TOKENS);
    assert_eq!(
        bits(&logits),
        bits(&each),
        "the logits of a forward without taps"
    );
    let reference = Reference::open("dspark.gguf").floats("draft.hidden");
    assert_close(&hidden, &reference, 4e-6, "the tapped inputs");
    // A single token's pass taps.
    let (logits, hidden) = tapped(&model, &tokens, &[1; TOKENS], Rows::Each, 1);
    assert_close(&logits, &want, 4e-6, "alone");
    assert_close(&hidden, &reference, 4e-6, "the tapped inputs alone");
    let (picks, normed, logits) = handed(&model, &tokens, &[1, 3, 5, 11]);
    assert_eq!(picks, recorded_picks(model.config.indexer.top_k));
    let host = Model::load(
        tiny.gguf(),
        tiny.config(),
        &[],
        Readers::default(),
        WHOLE,
        None,
    );
    let host_rows = handed(&host.unwrap(), &tokens, &[TOKENS]).1;
    assert_close(&normed, &host_rows, 4e-6, "the head's rows");
    assert_close(&logits, &want, 4e-6, "handed out");
}

/// Single tokens on the GPU, each block's work up to its routes captured into a graph, give the
/// logits of the same work queued directly, bit for bit.
#[test]
fn single_tokens_through_graphs_give_the_logits_of_their_work_queued() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let (gpus, readers) = (std::slice::from_ref(&gpu), Readers::default());
    // Short passes, so the keys' rows grow within the captures.
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), gpus, readers, pass, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    // Captured first, while the memory the passes free is new to the model.
    let captured = logits(&model, &tokens, &[1; TOKENS]);
    assert!(format!("{model:?}").contains("captured: true"), "captured");
    gpu.set_captures(false);
    let queued = logits(&model, &tokens, &[1; TOKENS]);
    assert!(bits(&captured) == bits(&queued), "the same logits");
}

/// Single tokens on the GPU that hand out the inputs of the layers they tap capture each block's
/// work up to its routes into a graph, and give the logits and taps of that work queued directly.
#[test]
fn single_tokens_tapped_through_graphs_give_what_their_work_queued_gives() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let (gpus, readers) = (std::slice::from_ref(&gpu), Readers::default());
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), gpus, readers, pass, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let captured = tapped(&model, &tokens, &[1; TOKENS], Rows::Each, 1);
    assert!(format!("{model:?}").contains("captured: true"), "captured");
    gpu.set_captures(false);
    let queued = tapped(&model, &tokens, &[1; TOKENS], Rows::Each, 1);
    assert_eq!(bits(&captured.0), bits(&queued.0), "the same logits");
    assert_eq!(bits(&captured.1), bits(&queued.1), "the same taps");
}

/// Passes of a few tokens on the GPU, of changing sizes, that tap each token capture each block's
/// work up to its routes into a graph, and give the logits and taps of that work queued directly.
#[test]
fn few_tokens_tapped_through_graphs_give_what_their_work_queued_gives() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let (gpus, readers) = (std::slice::from_ref(&gpu), Readers::default());
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), gpus, readers, pass, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let chunks = [3, 2, 4, 3, 4, 4];
    let captured = tapped(&model, &tokens, &chunks, Rows::Each, 4);
    assert!(format!("{model:?}").contains("captured: true"), "captured");
    gpu.set_captures(false);
    let queued = tapped(&model, &tokens, &chunks, Rows::Each, 4);
    assert_eq!(bits(&captured.0), bits(&queued.0), "the same logits");
    assert_eq!(bits(&captured.1), bits(&queued.1), "the same taps");
}

/// Passes of a few tokens on the GPU, its room too small for every expert, give the reference's
/// logits after each; untracked, they stream none of the experts in memory to the GPU.
#[test]
fn few_tokens_beside_experts_in_memory_give_the_references_logits() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    // A routed expert of the tiny model is three BF16 matrices.
    let expert = 3 * config.dim * config.moe.hidden * 2;
    let room = Bytes(2 * config.moe.experts * expert);
    let gpus = std::slice::from_ref(&gpu);
    let readers = Readers::default();
    let model = Model::load_within(
        tiny.gguf(),
        config,
        gpus,
        readers.into(),
        WHOLE,
        None,
        gpu_only(room),
    );
    let model = model.unwrap();
    let reference = Reference::open("model.gguf");
    let want = reference.floats("model.logits");
    let chunks = [8, 8, 4];
    let got = logits(&model, &tokens(&reference), &chunks);
    assert_close(&got, &ends(&want, &chunks), 4e-6, "few tokens a pass");
}

/// On the GPU, where a chunk's earlier passes stop before the last block, a sequence taken back
/// to a mark goes on as one that stopped there: to a mark inside a group after a detour past the
/// window, to the earlier of two marks, and to a mark before its first token.
#[test]
fn a_sequence_on_the_gpu_goes_on_from_a_mark_as_one_that_stopped_there() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let (gpus, readers) = (std::slice::from_ref(&gpu), Readers::default());
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), gpus, readers, pass, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let detour: Vec<TokenId> = tokens.iter().rev().copied().collect();
    for (marks, away, to) in [(&[7][..], 9, 7), (&[4, 10], 3, 9), (&[0], 5, 3)] {
        let (at, went) = detoured(&model, &tokens, marks, &detour[..away], to).unwrap();
        assert_eq!(at, marks[0], "{marks:?}");
        // The same chunks, read once.
        let chunks: Vec<usize> = [at, TOKENS - at].into_iter().filter(|c| *c > 0).collect();
        let straight = logits(&model, &tokens, &chunks);
        let straight = bits(&straight[straight.len() - model.vocab()..]);
        for logits in &went {
            assert_eq!(bits(logits), straight, "{marks:?}");
        }
    }
}

/// A sequence on the GPU cut back inside the pass it read after a mark goes on as one that read
/// up to the cut: cuts inside a group, at a group's end and at the mark; a cut past the window
/// leaves the sequence as it is.
#[test]
fn a_sequence_on_the_gpu_cut_inside_its_last_pass_goes_on_as_one_that_read_up_to_the_cut() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let (gpus, readers) = (std::slice::from_ref(&gpu), Readers::default());
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), gpus, readers, pass, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let position = |at: usize| Position(u32::try_from(at).unwrap());
    for (at, read, to) in [(7, 4, 9), (7, 4, 8), (10, 3, 10), (5, 4, 8), (12, 2, 13)] {
        let mut sequence = model.sequence();
        model.forward(&tokens[..at], &mut sequence);
        assert!(model.mark(&mut sequence).unwrap());
        model.forward(&tokens[at..at + read], &mut sequence);
        let cut = model.cut(&mut sequence, position(to), &tokens[at..to]);
        assert!(cut.unwrap(), "{at} {read} {to}");
        let went = model.forward(&tokens[to..], &mut sequence);
        let chunks = [at, to - at, TOKENS - to].into_iter().filter(|c| *c > 0);
        let straight = logits(&model, &tokens, &chunks.collect::<Vec<_>>());
        let straight = bits(&straight[straight.len() - model.vocab()..]);
        assert_eq!(bits(&went), straight, "{at} {read} {to}");
    }
    let mut sequence = model.sequence();
    model.forward(&tokens[..7], &mut sequence);
    model.mark(&mut sequence).unwrap();
    model.forward(&tokens[7..13], &mut sequence);
    assert!(
        !model
            .cut(&mut sequence, position(9), &tokens[7..9])
            .unwrap()
    );
    assert_eq!(sequence.next(), position(13), "left as it is");
}

/// A sequence saved to host memory, dropped from the GPU and put back goes on from its marks as one
/// that stayed: the rest of its tokens gets the logits of a sequence that read them in the same
/// chunks, on the GPU and on the host.
#[test]
fn a_sequence_saved_to_the_host_goes_on_from_its_marks_as_one_that_stayed() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let tokens = tokens(&Reference::open("model.gguf"));
    let detour: Vec<TokenId> = tokens.iter().rev().copied().collect();
    // Saved where it stands, or past its marks after a detour.
    let on_gpu = [(&[12][..], 0, 12), (&[0, 5, 9], 5, 6)];
    let on_host = [(&[4, 10][..], 3, 9)];
    let on = [(std::slice::from_ref(&gpu), &on_gpu[..]), (&[], &on_host)];
    for (gpus, cases) in on {
        let readers = Readers::default();
        let model = Model::load(
            tiny.gguf(),
            tiny.config(),
            gpus,
            readers,
            TokenCount(4),
            None,
        );
        let model = model.unwrap();
        let saved = |sequence: Sequence| {
            let saved = model.save(&sequence).unwrap();
            drop(sequence);
            model.restore(&saved).unwrap()
        };
        for &(marks, away, to) in cases {
            let went = detoured_through(&model, &tokens, marks, &detour[..away], to, saved);
            let (at, went) = went.unwrap();
            let chunks: Vec<usize> = [at, TOKENS - at].into_iter().filter(|c| *c > 0).collect();
            let straight = logits(&model, &tokens, &chunks);
            let straight = bits(&straight[straight.len() - model.vocab()..]);
            for logits in &went {
                assert_eq!(bits(logits), straight, "{marks:?} on {} GPUs", gpus.len());
            }
        }
    }
}

/// A model on the GPU counts each layer's picks of the tokens the layer runs: a few tokens' as
/// `DECODED` each, and of a longer pass those of the last tokens the layer reaches.
#[test]
fn a_model_on_the_gpu_counts_the_picks_of_the_tokens_each_layer_runs() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let (gpus, readers) = (std::slice::from_ref(&gpu), Readers::default());
    let model = Model::load(tiny.gguf(), config.clone(), gpus, readers, WHOLE, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    for chunks in [&[1; TOKENS][..], &[1, 3, 5, 11]] {
        logits(&model, &tokens, chunks);
        for (layer, picks) in model.take_picks().iter().enumerate() {
            let ran = |chunk: &usize| counted((*chunk).min(reaching(&config, layer, 0)));
            let ran: usize = chunks.iter().map(ran).sum();
            let picked: usize = picks.iter().map(|picks| picks.0 as usize).sum();
            assert_eq!(picked, ran * config.moe.used, "layer {layer} of {chunks:?}");
        }
    }
}

/// At most `gpu` bytes of each GPU for routed experts, none of them in host memory as well.
fn gpu_only(gpu: Bytes) -> Limits {
    Limits { gpu, ram: Bytes(0) }
}

/// A profile of `config`'s layers whose counts `picks` gives for each layer and expert.
fn profile_by(config: &Config, picks: impl Fn(usize, usize) -> u32) -> Profile {
    let experts = config.moe.experts;
    let bytes: Vec<u8> = (0..config.layers.len())
        .flat_map(|layer| (0..experts).map(move |e| (layer, e)))
        .flat_map(|(layer, e)| picks(layer, e).to_le_bytes())
        .collect();
    Profile::from_bytes(&bytes, experts).unwrap()
}

/// A model placed by a profile takes its lists of the hottest experts from each profile it follows;
/// one placed without a profile keeps copying every streamed expert ahead.
#[test]
fn a_model_takes_its_lists_of_hottest_experts_from_the_profile_it_follows() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let (layers, experts) = (config.layers.len(), config.moe.experts);
    let placing = profile_by(&config, |_, e| u32::try_from(e).unwrap());
    let followed = profile_by(&config, |layer, e| {
        u32::try_from((e * 7 + layer) % experts).unwrap()
    });
    let load = |profile| {
        Model::load(
            tiny.gguf(),
            config.clone(),
            &[],
            Readers::default(),
            WHOLE,
            profile,
        )
        .unwrap()
    };
    let mut placed = load(Some(&placing));
    placed.follow(&followed);
    let by_share = shares(&followed, layers, experts);
    assert_eq!(placed.ranks, Some(ranked(&by_share)));
    assert_eq!(placed.hottest, Some(hottest(&by_share)));
    let mut bare = load(None);
    bare.follow(&followed);
    assert_eq!((bare.ranks, bare.hottest), (None, None));
}

/// A model on the GPU that follows a profile moves its experts until it holds what a start placed by
/// the profile holds, layers giving room to others, and still gives the reference's logits.
#[test]
fn a_model_on_the_gpu_moves_toward_what_a_start_by_the_profile_holds() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    // A routed expert of the tiny model is three BF16 matrices.
    let expert = 3 * config.dim * config.moe.hidden * 2;
    // Layer 5 picks its experts alike, so a start gives its room to other layers' hottest.
    let placing = profile_by(&config, |_, e| 1 << (experts - 1 - e));
    let followed = profile_by(&config, |layer, e| if layer == 5 { 1 } else { 1 << e });
    let load = |profile| {
        let gpus = std::slice::from_ref(&gpu);
        let room = Bytes(2 * experts * expert);
        Model::load_within(
            tiny.gguf(),
            config.clone(),
            gpus,
            Readers::default().into(),
            WHOLE,
            Some(profile),
            gpu_only(room),
        )
        .unwrap()
    };
    let on = |model: &Model| -> Vec<Vec<ExpertId>> {
        let on = |block: &Block| block.moe.on(&gpu).collect();
        model.blocks.iter().map(on).collect()
    };
    let mut model = load(&placing);
    let want = on(&load(&followed));
    let counts = |on: &[Vec<ExpertId>]| on.iter().map(Vec::len).collect::<Vec<_>>();
    assert_ne!(counts(&on(&model)), counts(&want));
    assert!(model.follow(&followed) > 0);
    assert_eq!(model.follow(&followed), 0);
    assert_eq!(on(&model), want);
    let reference = Reference::open("model.gguf");
    let want = reference.floats("model.logits");
    let tokens = tokens(&reference);
    assert_close(&logits(&model, &tokens, &[1; TOKENS]), &want, 4e-6, "alone");
    let chunks = [1, 3, 5, 11];
    let got = logits(&model, &tokens, &chunks);
    assert_close(&got, &ends(&want, &chunks), 4e-6, "chunked");
}

/// A model tells where a single token runs each expert: on the first GPU those it holds, on the
/// cache GPU those with a copy there, the others on the host; and once single tokens have run,
/// from copies kept on the first GPU the hottest of those it does not hold. It tells the shares it places them by, and those of its picks since.
#[test]
fn a_model_tells_where_a_single_token_runs_each_expert() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let (layers, experts) = (config.layers.len(), config.moe.experts);
    // A routed expert of the tiny model is three BF16 matrices.
    let expert = 3 * config.dim * config.moe.hidden * 2;
    // A layer's first expert is its hottest, and each GPU has room for a layer's worth.
    let profile = profile_by(&config, |_, e| 1 << (experts - 1 - e));
    let (readers, room) = (Readers::default(), Bytes(experts * expert));
    // A pass long enough to keep memory for copies.
    let pass = TokenCount(u32::try_from(PREFETCH_TOKENS).unwrap());
    let model = Model::load_within(
        tiny.gguf(),
        config.clone(),
        &gpus,
        readers.into(),
        pass,
        Some(&profile),
        gpu_only(room),
    )
    .unwrap();
    let by_share = shares(&profile, layers, experts);
    assert_eq!(model.shares(), Some(&by_share[..]));
    assert_eq!(model.picked(), vec![vec![0.0; experts]; layers]);

    let loaded = model.places(&gpus);
    let count =
        |places: &[Vec<Place>], place| places.iter().flatten().filter(|p| **p == place).count();
    for (block, places) in model.blocks.iter().zip(&loaded) {
        let held: Vec<ExpertId> = block.moe.on(&gpus[0]).collect();
        for (e, place) in places.iter().enumerate() {
            assert_eq!(
                *place == Place::Gpu,
                held.contains(&ExpertId(e)),
                "expert {e}"
            );
        }
    }
    let [first, cache, host] =
        [Place::Gpu, Place::Cache(1), Place::Host].map(|p| count(&loaded, p));
    assert!(first > 0 && cache > 0 && host > 0, "{first} {cache} {host}");
    assert_eq!(first + cache + host, layers * experts);

    let tokens = tokens(&Reference::open("model.gguf"));
    logits(&model, &tokens, &[1; 2]);
    let kept = model.places(&gpus);
    let off = |&&(layer, id): &&(usize, ExpertId)| loaded[layer][id.0] != Place::Gpu;
    let &(layer, id) = model.hottest.as_ref().unwrap().iter().find(off).unwrap();
    assert_eq!(kept[layer][id.0], Place::Gpu, "layer {layer} {id:?}");
    let places = || loaded.iter().flatten().zip(kept.iter().flatten());
    let now_kept = places().filter(|&(before, _)| *before == Place::Host);
    let now_kept = now_kept.filter(|&(_, after)| *after == Place::Gpu);
    assert!(now_kept.count() > 0, "kept from the host");
    assert!(places().all(|(before, after)| *before != Place::Gpu || *after == Place::Gpu));
    for (layer, shares) in model.picked().iter().enumerate() {
        let all: f64 = shares.iter().sum();
        assert!((all - 1.0).abs() < 1e-9, "layer {layer} shares {all}");
    }
}

/// Between long passes, the room they leave unused holds copies of every expert off the GPU that
/// the memory of long passes' copies lacks room for; a long pass after them takes the room back
/// and gives the logits it gave before, as does a sequence that outgrows it.
#[test]
fn the_room_of_long_passes_holds_kept_copies_between_them() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    let profile = profile_by(&config, |_, e| 1 << (experts - 1 - e));
    let gpus = std::slice::from_ref(&gpu);
    let readers = Readers::default();
    let pass = TokenCount(8 * u32::try_from(PREFETCH_TOKENS).unwrap());
    let (profile, most) = (Some(&profile), Bytes(0));
    let model = Model::load_within(
        tiny.gguf(),
        config,
        gpus,
        readers.into(),
        pass,
        profile,
        gpu_only(most),
    );
    let model = model.unwrap();
    let lent = || {
        let copies = model.on_gpu.as_ref().unwrap().copies.lock().unwrap();
        copies.lent.as_ref().map(|lent| lent.beside)
    };
    let reference = Reference::open("model.gguf");
    let (tokens, want) = (tokens(&reference), reference.floats("model.logits"));
    let long: Vec<TokenId> = (tokens.iter().copied().cycle())
        .take(PREFETCH_TOKENS)
        .collect();
    let before = logits(&model, &long, &[long.len()]);
    assert_eq!(lent(), None);
    let chunks = [1, 4, 1, 1, 4, 4, 4, 1];
    for _ in 0..2 {
        let got = logits(&model, &tokens, &chunks);
        assert_close(&got, &ends(&want, &chunks), 4e-6, "few tokens a pass");
    }
    assert_eq!(lent(), Some(LENT_AHEAD));
    let places = model.places(gpus);
    assert!(places.iter().flatten().all(|place| *place == Place::Gpu));
    let after = logits(&model, &long, &[long.len()]);
    assert_eq!(bits(&after), bits(&before));
    assert_eq!(lent(), None);

    let mut sequence = model.sequence();
    model.forward(&tokens[..4], &mut sequence);
    let copies = &model.on_gpu.as_ref().unwrap().copies;
    copies.lock().unwrap().lent.as_mut().unwrap().beside = 4;
    model.forward(&tokens[4..8], &mut sequence);
    assert_eq!(lent(), Some(4 + LENT_AHEAD));
    let saved = model.save(&sequence).unwrap();
    copies.lock().unwrap().lent.as_mut().unwrap().beside = 7;
    model.restore(&saved).unwrap();
    assert_eq!(lent(), None);
}

/// The tiny model's routed experts of its first two layers, in order.
fn experts(tiny: &Reference) -> Vec<[Matrix<'_>; 3]> {
    let loader = Loader::new(tiny.gguf(), tiny.config());
    let layer = |layer| {
        let mut moe = loader.moe(layer).unwrap();
        let (_, routed) = moe.weights_mut();
        let matrices = routed.map(|expert| expert.map(|weights| weights.mapped().unwrap()));
        matrices.collect::<Vec<_>>()
    };
    (0..2).flat_map(layer).collect()
}

/// Which of `gpus` the weights `planned` placed were read onto, if any.
fn gpu_of(placed: &mut Placed, planned: Planned, gpus: &[Gpu]) -> Option<usize> {
    match placed.take(planned) {
        Weights::Gpu(gpu, _) => gpus.iter().position(|g| std::ptr::eq(g, gpu)),
        Weights::Host(_) => None,
        Weights::Mapped(_) => panic!("planned weights are read"),
    }
}

/// Which of `gpus` each expert `planned` placed was read onto, if any.
fn gpus_of(placed: &mut Placed, planned: Vec<[Planned; 3]>, gpus: &[Gpu]) -> Vec<Option<usize>> {
    let expert = |expert: [Planned; 3]| {
        let [gate, up, down] = expert.map(|planned| gpu_of(placed, planned, gpus));
        assert!(gate == up && up == down, "an expert's matrices go together");
        gate
    };
    planned.into_iter().map(expert).collect()
}

/// Where `planned` put each expert's matrices, its copies on a later GPU aside.
fn matrices(planned: Vec<ExpertPlace>) -> Vec<[Planned; 3]> {
    planned.into_iter().map(|p| p.matrices).collect()
}

/// The tiny model's config, read once.
static TINY: LazyLock<Config> = LazyLock::new(|| Reference::open("tiny.gguf").config());

proptest! {
    /// Without a profile, routed experts take GPU memory from the last on; with one, the largest
    /// shares of their layers' picks first, the later of two equal ones before the other.
    #[test]
    fn the_hottest_experts_take_the_gpu_first(picks in vec(0_u32..100, 64)) {
        let config = &*TINY;
        let experts = config.moe.experts;
        let owners: Vec<(usize, ExpertId)> = (0..config.layers.len())
            .flat_map(|layer| (0..experts).map(move |e| (layer, ExpertId(e))))
            .collect();
        let last_first: Vec<usize> = (0..owners.len()).rev().collect();
        prop_assert_eq!(placement(None, &owners), last_first);
        let bytes: Vec<u8> = picks.iter().flat_map(|p| p.to_le_bytes()).collect();
        let profile = Profile::from_bytes(&bytes, experts).unwrap();
        let order = placement(Some(&profile), &owners);
        let mut every = order.clone();
        every.sort_unstable();
        prop_assert_eq!(every, (0..owners.len()).collect::<Vec<_>>());
        let share = |i: &usize| profile.share(owners[*i].0, owners[*i].1);
        prop_assert!(order.is_sorted_by(|a, b| (share(a), a) >= (share(b), b)));
    }
}

/// Routed experts fill each GPU in turn, in their order; a later GPU's stay in memory as well.
#[test]
fn routed_experts_fill_each_gpu_in_turn() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    // A routed expert of the tiny model is three BF16 matrices.
    let expert = 3 * config.dim * config.moe.hidden * 2;
    let experts = experts(&tiny);
    let mut plan = Plan::new(tiny.gguf());
    let mut rooms = [
        (&gpus[0], Bytes(expert + expert / 2)),
        (&gpus[1], Bytes(2 * expert + expert / 4)),
    ];
    let order: Vec<usize> = (0..experts.len()).rev().collect();
    let planned = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), Bytes(0))
        .unwrap()
        .places;
    let left = rooms.map(|(_, room)| room);
    assert_eq!(left, [Bytes(expert / 2), Bytes(expert / 4)]);
    let last = experts.len() - 3;
    let (mut held, mut cached) = (vec![None; experts.len()], vec![None; experts.len()]);
    held[last + 2] = Some(0);
    cached[last..last + 2].copy_from_slice(&[Some(1), Some(1)]);
    let (matrices, copies): (Vec<_>, Vec<_>) = (planned.into_iter())
        .map(|p| (p.matrices, p.cached))
        .unzip();
    let mut placed = plan.read(Readers::default()).unwrap();
    assert_eq!(gpus_of(&mut placed, matrices, &gpus), held);
    let copies: Vec<Option<usize>> = (copies.into_iter())
        .map(|copy| copy.and_then(|(_, copy)| gpus_of(&mut placed, vec![copy], &gpus)[0]))
        .collect();
    assert_eq!(copies, cached);
}

/// A later GPU takes the experts after those the first keeps copies of in the memory lent to it,
/// and those too where it has room left.
#[test]
fn a_later_gpu_takes_the_experts_after_those_in_lent_memory() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let experts = experts(&tiny);
    let span = Arena::span(experts[0].map(|m| Bytes(m.bytes().len()))).0;
    let order: Vec<usize> = (0..experts.len()).collect();
    for (room, cached) in [
        (2, vec![4, 5]),
        (experts.len(), (1..experts.len()).collect()),
    ] {
        let mut plan = Plan::new(tiny.gguf());
        let mut rooms = [
            (&gpus[0], Bytes(span + span / 2)),
            (&gpus[1], Bytes(room * span + span / 2)),
        ];
        let lent = Bytes(3 * span + span / 2);
        let spots = plan_experts(&mut plan, &experts, &order, &mut rooms, lent, Bytes(0)).unwrap();
        let places = spots.places.iter().enumerate();
        let on: Vec<usize> = (places.filter(|(_, place)| place.cached.is_some()))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(on, cached, "room for {room}");
    }
}

/// The first GPU's experts lie back to back in one arena of their size, which the plan gives;
/// copies on a later GPU lie in memory of their own.
#[test]
fn the_first_gpus_experts_lie_back_to_back_in_one_arena() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let experts = experts(&tiny);
    let span = Arena::span(experts[0].map(|m| Bytes(m.bytes().len()))).0;
    let mut plan = Plan::new(tiny.gguf());
    let mut rooms = [
        (&gpus[0], Bytes(3 * span + span / 2)),
        (&gpus[1], Bytes(span + span / 2)),
    ];
    let order: Vec<usize> = (0..experts.len()).rev().collect();
    let Spots {
        places: planned,
        arena,
        ..
    } = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), Bytes(0)).unwrap();
    let arena = arena.unwrap();
    let mut placed = plan.read(Readers::default()).unwrap();
    let mut ranges = Vec::new();
    for place in planned {
        let on = place.matrices.map(|planned| placed.take(planned));
        if let [
            Weights::Gpu(_, gate),
            Weights::Gpu(_, up),
            Weights::Gpu(_, down),
        ] = &on
        {
            ranges.push(arena.range([gate, up, down]).unwrap());
        }
        if let Some((_, copy)) = place.cached {
            let copy = copy.map(|planned| placed.take(planned));
            let [
                Weights::Gpu(_, gate),
                Weights::Gpu(_, up),
                Weights::Gpu(_, down),
            ] = &copy
            else {
                panic!("a copy on the later GPU");
            };
            assert_eq!(arena.range([gate, up, down]), None);
        }
    }
    assert_eq!(ranges, [0..span, span..2 * span, 2 * span..3 * span]);
    assert_eq!(arena.holes().free(), Bytes(0));
}

/// An expert goes to a GPU only with room left for the page tables each GPU keeps of the memory
/// locked for them: what is planned in memory, and the experts that stay there.
#[test]
fn experts_leave_room_for_the_page_tables_of_locked_memory() {
    let gpus = [Gpu::new(Gpu::roomiest().unwrap()).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let dense = tiny.matrix("blk.0.attn_q_a.weight");
    let experts = experts(&tiny);
    let size = |expert: &[Matrix; 3]| expert.iter().map(|m| m.bytes().len()).sum::<usize>();
    let two = size(&experts[0]) + size(&experts[1]);
    let stays = dense.bytes().len() + experts.iter().map(size).sum::<usize>() - two;
    let tables = stays.div_ceil(LOCKED_PER_TABLE_BYTE);
    for (room, on_gpu) in [(two + tables - 1, 1), (two + tables, 2)] {
        let mut plan = Plan::new(tiny.gguf());
        plan.memory(dense);
        let mut rooms = [(&gpus[0], Bytes(room))];
        let order: Vec<usize> = (0..experts.len()).rev().collect();
        let planned = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), Bytes(0))
            .unwrap()
            .places;
        let mut placed = plan.read(Readers::default()).unwrap();
        let placed = gpus_of(&mut placed, matrices(planned), &gpus);
        assert_eq!(
            placed.iter().flatten().count(),
            on_gpu,
            "a room of {room} bytes"
        );
    }
}

/// Weights of a type without a GPU kernel go into memory and take none of the GPU's room.
#[test]
fn weights_of_a_type_without_a_gpu_kernel_go_into_memory() {
    let gpus = [Gpu::new(Gpu::roomiest().unwrap()).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let bf16 = tiny.matrix("blk.0.attn_q_a.weight");
    let dims = [bf16.cols(), bf16.rows()].map(|n| u64::try_from(n).unwrap());
    // F16 takes the BF16 tensor's bytes, and only the CPU decodes it.
    let f16 = Matrix::new(GgmlType::F16, &dims, bf16.bytes()).unwrap();
    let mut plan = Plan::new(tiny.gguf());
    let dense = [f16, bf16].map(|matrix| plan_dense(&mut plan, Some(&gpus[0]), matrix).unwrap());
    let mut rooms = [(&gpus[0], Bytes(usize::MAX))];
    let planned = plan_experts(
        &mut plan,
        &[[f16; 3], [bf16; 3]],
        &[1, 0],
        &mut rooms,
        Bytes(0),
        Bytes(0),
    )
    .unwrap()
    .places;
    assert_eq!(rooms[0].1, Bytes(usize::MAX - 3 * bf16.bytes().len()));
    let mut placed = plan.read(Readers::default()).unwrap();
    let dense = dense.map(|planned| gpu_of(&mut placed, planned, &gpus));
    assert_eq!(dense, [None, Some(0)]);
    assert_eq!(
        gpus_of(&mut placed, matrices(planned), &gpus),
        [None, Some(0)]
    );
}

proptest! {
    /// The experts kept are the hottest of those that stream, in order, each memory taking the
    /// next while it fits in its room and handing the rest to the memory after it.
    #[test]
    fn the_hottest_streamed_experts_fill_each_memory_in_turn(
        sizes in vec(prop::option::of(1_usize..100), 0..40),
        rooms in vec(0_usize..300, 0..4),
    ) {
        let hottest: Vec<(usize, ExpertId)> = (0..sizes.len()).map(|i| (i % 3, ExpertId(i))).collect();
        let bytes = |_: usize, id: ExpertId| sizes[id.0].map(Bytes);
        let rooms: Vec<Bytes> = rooms.into_iter().map(Bytes).collect();
        let memories = kept(&hottest, bytes, &rooms);
        prop_assert_eq!(memories.len(), rooms.len());
        let streaming: Vec<(usize, ExpertId)> = (hottest.iter().copied())
            .filter(|&(layer, id)| bytes(layer, id).is_some())
            .collect();
        let taken: Vec<(usize, ExpertId)> = memories.iter().flatten().copied().collect();
        prop_assert_eq!(&taken[..], &streaming[..taken.len()]);
        let size = |&(layer, id): &(usize, ExpertId)| bytes(layer, id).unwrap().0;
        let mut next = 0;
        for (memory, room) in memories.iter().zip(&rooms) {
            let used: usize = memory.iter().map(size).sum();
            prop_assert!(used <= room.0);
            next += memory.len();
            if let Some(after) = streaming.get(next) {
                prop_assert!(used + size(after) > room.0);
            }
        }
    }

    /// A picked expert not kept takes the place of the coldest copy in use of its sizes that memory
    /// holds too, by the picks each got, halved every [`HALVED_OVER`] passes since, and only of a
    /// colder one; the copies kept stay as many. A trade brings a copy back to memory for a hotter
    /// one of its layer, so each layer has as many in memory as before.
    #[test]
    fn hotter_experts_take_the_place_of_the_coldest_copy_of_their_sizes(
        shares in vec(vec(0.0_f64..0.05, 30), 3),
        passes in vec(vec((0_usize..3, 0_usize..30, 1_u32..4), 0..6), 1..80),
    ) {
        let sizes = |(layer, _): (usize, ExpertId)| [Bytes(1 + layer % 2), Bytes(2), Bytes(3)];
        let every = || (0..3).flat_map(|layer| (0..30).map(move |e| (layer, ExpertId(e))));
        let each = 6;
        let mut kept: BTreeSet<(usize, ExpertId)> = every().filter(|(_, e)| e.0 < 20).collect();
        let count = kept.len();
        let mut heats = Heats::new(&shares, Picks(each));
        for &copy in &kept {
            let backed = if copy.1.0 < 2 { Backed::Yes } else { Backed::No };
            heats.start(copy, sizes(copy), true, backed);
            heats.arrived(copy);
        }
        let mut alone: BTreeSet<(usize, ExpertId)> =
            kept.iter().copied().filter(|(_, e)| e.0 >= 2).collect();
        let halved = (-1.0 / HALVED_OVER).exp2();
        let steady = |(layer, e): (usize, ExpertId)| {
            shares[layer][e.0] * f64::from(each) / (1.0 - halved)
        };
        let mut weights: BTreeMap<(usize, ExpertId), f64> =
            every().map(|expert| (expert, steady(expert))).collect();
        let mut arriving = Vec::new();
        for picks in passes {
            heats.next();
            for weight in weights.values_mut() {
                *weight *= halved;
            }
            for expert in arriving.drain(..) {
                heats.arrived(expert);
                kept.insert(expert);
            }
            let picks: BTreeMap<(usize, ExpertId), u32> =
                picks.into_iter().map(|(layer, e, tokens)| ((layer, ExpertId(e)), tokens)).collect();
            for (expert, tokens) in picks {
                *weights.get_mut(&expert).unwrap() += f64::from(tokens);
                let wanted = heats.picked(expert, Picks(tokens));
                let copied = kept.contains(&expert) || arriving.contains(&expert);
                prop_assert_eq!(wanted.is_none(), copied);
                if wanted.is_none() {
                    continue;
                }
                let backed = kept.iter().filter(|copy| !alone.contains(copy));
                let coldest = (backed.filter(|&&copy| sizes(copy) == sizes(expert)))
                    .map(|copy| weights[copy])
                    .min_by(f64::total_cmp);
                let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.max(b);
                if let Some(copy) = heats.place(expert, sizes(expert)) {
                    prop_assert!(kept.remove(&copy) && !alone.contains(&copy));
                    prop_assert_eq!(sizes(copy), sizes(expert));
                    prop_assert!(near(weights[&copy], coldest.unwrap()));
                    prop_assert!(weights[&copy] <= weights[&expert] * (1.0 + 1e-9));
                    arriving.push(expert);
                } else {
                    let least = weights[&expert] * (1.0 - 1e-9);
                    prop_assert!(coldest.is_none_or(|c| c >= least));
                }
            }
            prop_assert_eq!(kept.len() + arriving.len(), count);
            for Trade { layer, back, from } in heats.trades() {
                prop_assert!(alone.remove(&(layer, back)));
                prop_assert!(kept.contains(&(layer, from)) && alone.insert((layer, from)));
                prop_assert!(weights[&(layer, from)] >= weights[&(layer, back)] * (1.0 - 1e-9));
                heats.returned((layer, back));
            }
        }
    }
}

/// Passes of a few tokens make kept copies and replace them by the experts they miss, and each
/// gives the reference's logits.
#[test]
fn passes_of_a_few_tokens_replace_kept_copies() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    // The profile's hottest experts are kept first, whichever the tokens pick.
    let profile = profile_by(&config, |_, e| 1 << (experts - 1 - e));
    let gpus = std::slice::from_ref(&gpu);
    let readers = Readers::default();
    // A pass long enough to keep memory for copies, and no room for experts beside it.
    let pass = TokenCount(u32::try_from(PREFETCH_TOKENS).unwrap());
    let (profile, room) = (Some(&profile), Bytes(0));
    let model = Model::load_within(
        tiny.gguf(),
        config,
        gpus,
        readers.into(),
        pass,
        profile,
        gpu_only(room),
    );
    let model = model.unwrap();
    let reference = Reference::open("model.gguf");
    let (tokens, want) = (tokens(&reference), reference.floats("model.logits"));
    let kept = || -> BTreeSet<(usize, ExpertId)> {
        let copies = model.on_gpu.as_ref().unwrap().copies.lock().unwrap();
        let kept = copies.kept.as_ref().expect("kept copies");
        let every = (0..kept.layers.len()).flat_map(|layer| (0..experts).map(move |e| (layer, e)));
        (every.map(|(layer, e)| (layer, ExpertId(e))))
            .filter(|&expert| kept.heats.holds(expert))
            .collect()
    };
    // The first pass starts the copies, which later passes replace.
    logits(&model, &tokens[..4], &[4]);
    let first = kept();
    let chunks = [4; TOKENS / 4];
    for _ in 0..2 {
        let got = logits(&model, &tokens, &chunks);
        assert_close(&got, &ends(&want, &chunks), 4e-6, "few tokens a pass");
    }
    let then = kept();
    assert_eq!(then.len(), first.len());
    assert_ne!(then, first);
}

/// The later GPUs' experts change with those the passes pick, each pass gives the reference's
/// logits, and no expert a GPU took in stays behind on a GPU after it as the hottest.
#[test]
fn later_gpus_take_in_the_experts_passes_leave() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus: Vec<Gpu> = (0..3).map(|_| Gpu::new(ordinal).unwrap()).collect();
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    // So little apart that a few picks make others hotter.
    let profile = profile_by(&config, |_, e| u32::try_from(1000 - e).unwrap());
    let pass = TokenCount(u32::try_from(PREFETCH_TOKENS).unwrap());
    let room = Bytes(experts * 3 * config.dim * config.moe.hidden * 2);
    let (reading, profile) = (Readers::default().into(), Some(&profile));
    let limits = gpu_only(room);
    let model = Model::load_within(tiny.gguf(), config, &gpus, reading, pass, profile, limits);
    let model = model.unwrap();
    let on = |gpu: &Gpu| -> Vec<Vec<ExpertId>> {
        let blocks = model.blocks.iter();
        blocks.map(|block| block.moe.cached(gpu)).collect()
    };
    let first = [on(&gpus[1]), on(&gpus[2])];
    let count = |on: &[Vec<ExpertId>]| on.iter().map(Vec::len).sum::<usize>();
    assert!(count(&first[0]) > 0 && count(&first[1]) > 0, "{first:?}");
    let reference = Reference::open("model.gguf");
    let (tokens, want) = (tokens(&reference), reference.floats("model.logits"));
    for chunks in [vec![4; TOKENS / 4], vec![1; TOKENS], vec![4; TOKENS / 4]] {
        let got = logits(&model, &tokens, &chunks);
        assert_close(&got, &ends(&want, &chunks), 4e-6, "few tokens a pass");
    }
    for (gpu, first) in gpus[1..].iter().zip(&first) {
        let then = on(gpu);
        assert_ne!(&then, first, "the experts stayed");
        assert!(count(&then) <= count(first));
    }
}

/// With host memory for all of them, the first GPU's experts stay through long passes and make way
/// for those short passes miss.
#[test]
fn experts_on_the_gpu_make_way_where_memory_holds_them_all() {
    let traded = standing_copies_make_way(Bytes(usize::MAX));
    assert!(!traded, "memory holds each expert from the start");
}

/// With host memory for a few of them, they make way as well, those that leave trading places in
/// memory with those that came.
#[test]
fn experts_on_the_gpu_trade_places_in_memory_where_it_holds_a_few() {
    let config = Reference::open("tiny.gguf").config();
    let expert = 3 * config.dim * config.moe.hidden * 2;
    let traded = standing_copies_make_way(Bytes(3 * expert));
    assert!(traded, "experts brought back to memory");
}

/// Runs short passes between two long ones by a model whose first GPU holds a layer's count of
/// experts, the last of them in `ram` bytes of host memory too: they stay through the long passes
/// and change in the short ones, and each pass gives the reference's logits. Gives whether experts
/// that no memory held at first are in memory.
fn standing_copies_make_way(ram: Bytes) -> bool {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    // Each layer's first expert is the hottest, by so little that a few picks make others hotter.
    let profile = profile_by(&config, |_, e| u32::try_from(1000 - e).unwrap());
    let gpus = std::slice::from_ref(&gpu);
    let pass = TokenCount(u32::try_from(PREFETCH_TOKENS).unwrap());
    // Room for a layer's experts, each three BF16 matrices, and the page tables.
    let expert = 3 * (config.dim * config.moe.hidden * 2 + SPAN_ALIGN);
    let limits = Limits {
        gpu: Bytes((experts + 1) * expert),
        ram,
    };
    let (reading, profile) = (Readers::default().into(), Some(&profile));
    let model = Model::load_within(tiny.gguf(), config, gpus, reading, pass, profile, limits);
    let model = model.unwrap();
    let standing = || -> BTreeSet<(usize, ExpertId)> {
        let copies = model.on_gpu.as_ref().unwrap().copies.lock().unwrap();
        let layers = &copies.kept.as_ref().expect("kept copies").heats.experts;
        let every = (0..layers.len()).flat_map(|layer| (0..experts).map(move |e| (layer, e)));
        (every.filter(|&(layer, e)| layers[layer][e].copy.is_some_and(|copy| copy.stays)))
            .map(|(layer, e)| (layer, ExpertId(e)))
            .collect()
    };
    let in_memory = || -> BTreeSet<(usize, ExpertId)> {
        let copies = model.on_gpu.as_ref().unwrap().copies.lock().unwrap();
        let layers = &copies.kept.as_ref().expect("kept copies").heats.experts;
        let every = (0..layers.len()).flat_map(|layer| (0..experts).map(move |e| (layer, e)));
        let alone = |copy: Option<Copied>| copy.is_some_and(|copy| copy.backed != Backed::Yes);
        (every.filter(|&(layer, e)| !alone(layers[layer][e].copy)))
            .map(|(layer, e)| (layer, ExpertId(e)))
            .collect()
    };
    let held = in_memory();
    let first = standing();
    assert!(first.len() >= experts);
    let mut fixed = model.blocks.iter().flat_map(|block| block.moe.on(&gpu));
    assert_eq!(fixed.next(), None);
    let reference = Reference::open("model.gguf");
    let (tokens, want) = (tokens(&reference), reference.floats("model.logits"));
    let long: Vec<TokenId> = (tokens.iter().copied().cycle())
        .take(PREFETCH_TOKENS)
        .collect();
    let before = logits(&model, &long, &[long.len()]);
    assert_eq!(standing(), first);
    let chunks = [4; TOKENS / 4];
    for _ in 0..2 {
        let got = logits(&model, &tokens, &chunks);
        assert_close(&got, &ends(&want, &chunks), 4e-6, "few tokens a pass");
    }
    let then = standing();
    assert_eq!(then.len(), first.len());
    assert_ne!(then, first);
    let after = logits(&model, &long, &[long.len()]);
    assert_close(&after, &before, 4e-6, "a long pass");
    assert_eq!(standing(), then);
    !in_memory().is_subset(&held)
}

/// The last of the first GPU's experts, by order, stay in memory too, as many as the memory given
/// for them holds, with room for copies of as many; those before lie in the arena.
#[test]
fn the_last_experts_on_the_gpu_stay_in_memory_too() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let experts = experts(&tiny);
    let expert: usize = experts[0].iter().map(|m| m.bytes().len()).sum();
    let span = Arena::span(experts[0].map(|m| Bytes(m.bytes().len())));
    let order: Vec<usize> = (0..experts.len()).rev().collect();
    for both in [0, 3, experts.len()] {
        let mut plan = Plan::new(tiny.gguf());
        let mut rooms = [(&gpu, Bytes(1 << 30))];
        let ram = Bytes(both * expert + expert / 2);
        let spots = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), ram).unwrap();
        assert_eq!(spots.standing, Bytes(both * span.0));
        let mut placed = plan.read(Readers::default()).unwrap();
        let on = gpus_of(
            &mut placed,
            matrices(spots.places),
            std::slice::from_ref(&gpu),
        );
        let want = (0..experts.len()).map(|i| (i >= both).then_some(0));
        assert_eq!(on, want.collect::<Vec<_>>(), "{both} in memory too");
    }
}

proptest! {
    /// A pass on the GPU fits beside the keys it leaves and takes every token that fits, at most
    /// `pass`; a sequence's first pass takes as many as a pass holds.
    #[test]
    fn passes_take_what_fits_beside_the_keys(
        pass in 1_usize..80,
        held in 0_usize..6000,
        left in 1_usize..100,
    ) {
        let (tokens, most) = (pass_tokens(&TINY, pass, held, left), pass.min(left));
        prop_assert!(tokens <= most);
        prop_assert!(tokens == 0 || fits(&TINY, pass, held, tokens));
        prop_assert!(tokens == most || !fits(&TINY, pass, held, tokens + 1));
        prop_assert_eq!(pass_tokens(&TINY, pass, 0, left), most);
    }

    /// Every pass too short to copy experts ahead fits beside the memory lent to kept copies, while
    /// the sequence holds no more tokens than that counts on.
    #[test]
    fn short_passes_fit_beside_the_memory_lent(
        pass in 1_usize..20_000,
        held in 0_usize..40_000,
        tokens in 1_usize..PREFETCH_TOKENS,
        more in 0_usize..10_000,
    ) {
        let lent = unused(&TINY, pass, held + tokens + more).0;
        let needs = pass_bytes(&TINY, tokens).0 + key_bytes(&TINY, held + tokens).0;
        prop_assert!(lent == 0 || needs + lent <= room(&TINY, pass).0);
    }

    /// A sequence holds what its passes reach: below that each length takes a pass of a token, at
    /// it none; and the keys of at least [`LEAST_KEPT`] tokens.
    #[test]
    fn a_sequence_holds_what_its_passes_reach(pass in 1_usize..80) {
        let held = sequence_tokens(&TINY, pass, 1 << 20);
        prop_assert!(held >= LEAST_KEPT);
        prop_assert_eq!(pass_tokens(&TINY, pass, held - 1, 1), 1);
        prop_assert_eq!(pass_tokens(&TINY, pass, held, 1), 0);
    }
}

/// The passes `next` cuts `left` tokens into after `held`; none when a token does not fit.
fn cut(
    next: impl Fn(&Config, usize, usize, usize) -> usize,
    pass: usize,
    mut held: usize,
    mut left: usize,
) -> Option<Vec<usize>> {
    let mut passes = Vec::new();
    while left > 0 {
        let tokens = next(&TINY, pass, held, left);
        if tokens == 0 {
            return None;
        }
        passes.push(tokens);
        held += tokens;
        left -= tokens;
    }
    Some(passes)
}

/// A prompt longer than a pass is read in even passes, one that a pass holds in one.
#[test]
fn a_prompt_is_cut_into_even_passes() {
    assert_eq!(cut(even_pass_tokens, 64, 0, 80), Some(vec![40, 40]));
    assert_eq!(cut(even_pass_tokens, 64, 0, 150), Some(vec![50, 50, 50]));
    assert_eq!(cut(even_pass_tokens, 64, 0, 64), Some(vec![64]));
}

proptest! {
    /// Even passes cost no pass and leave no smaller rest: they read every token in as few passes
    /// as passes of all that fits, each fits beside the keys it leaves, and the smallest is at
    /// least the smallest of those. Tokens that do not all fit start as such a pass does.
    #[test]
    fn even_passes_are_as_few_and_no_smaller(
        pass in 1_usize..80,
        held in 0_usize..6000,
        left in 1_usize..400,
    ) {
        let Some(full) = cut(pass_tokens, pass, held, left) else {
            let most = pass_tokens(&TINY, pass, held, left);
            prop_assert_eq!(even_pass_tokens(&TINY, pass, held, left), most);
            return Ok(());
        };
        let even = cut(even_pass_tokens, pass, held, left).expect("passes for all the tokens");
        prop_assert_eq!(even.iter().sum::<usize>(), left);
        prop_assert_eq!(even.len(), full.len());
        let mut at = held;
        for &tokens in &even {
            prop_assert!(fits(&TINY, pass, at, tokens));
            at += tokens;
        }
        prop_assert!(even.iter().min() >= full.iter().min());
    }
}

/// The bytes of the arena: those free and those `experts` on the GPU take.
fn room_of(experts: &[Held], free: Bytes) -> usize {
    let on = experts.iter().filter(|held| held.on);
    on.filter_map(|held| held.span)
        .map(|span| span.0)
        .sum::<usize>()
        + free.0
}

/// Which of `experts` fit in `room` taken in `order`, each in what is left, and the bytes of
/// those up to each in that order.
fn fitting(experts: &[Held], order: &[usize], room: usize) -> (Vec<bool>, Vec<usize>) {
    let (mut fits, mut end) = (vec![false; experts.len()], vec![0; experts.len()]);
    let (mut left, mut before) = (room, 0);
    for &i in order {
        let Some(span) = experts[i].span else {
            continue;
        };
        fits[i] = span.0 <= left;
        left -= if fits[i] { span.0 } else { 0 };
        before += span.0;
        end[i] = before;
    }
    (fits, end)
}

/// `experts` and their `free` bytes once each move of `moves` is made.
fn moved(experts: &[Held], free: Bytes, moves: &[Move]) -> (Vec<Held>, Bytes) {
    let (mut after, mut free) = (experts.to_vec(), free.0);
    let at = |expert: (usize, ExpertId)| expert.0 * 8 + expert.1.0;
    for step in moves {
        for &out in &step.out {
            after[at(out)].on = false;
            free += after[at(out)].span.unwrap().0;
        }
        after[at(step.into)].on = true;
        free -= after[at(step.into)].span.unwrap().0;
    }
    (after, Bytes(free))
}

proptest! {
    /// A plan brings onto the GPU experts whose spans fit in the arena taken in `order`, each that
    /// fits in what is left, into free bytes or those left by experts past them and past `stay` of
    /// the arena, which leave the last first, only while the free bytes fall short of the coming
    /// one: each expert once, those coming earliest first, at most as many as asked. After its moves
    /// no expert left off fits the free bytes were every leaving one gone, a new plan finds none,
    /// and with no band the GPU holds exactly the experts that fit.
    #[test]
    fn moves_bring_the_first_experts_that_fit_onto_the_gpu(
        (held, order) in vec((1_usize..8, any::<bool>(), any::<bool>()), 0..48)
            .prop_flat_map(|held| {
                let order: Vec<usize> = (0..held.len()).collect();
                (Just(held), Just(order).prop_shuffle())
            }),
        free in 0_usize..12,
        (part, whole) in (1_usize..4).prop_flat_map(|whole| (whole..=2 * whole, Just(whole))),
        most in 0_usize..12,
    ) {
        let experts: Vec<Held> = (held.iter().enumerate())
            .map(|(i, &(span, on, streams))| Held {
                expert: (i / 8, ExpertId(i % 8)),
                span: (on || streams).then_some(Bytes(span)),
                on,
            })
            .collect();
        let (free, index) = (Bytes(free), |expert: (usize, ExpertId)| expert.0 * 8 + expert.1.0);
        let span = |i: usize| experts[i].span.unwrap().0;
        let (room, stay) = (room_of(&experts, free), Share { part, whole });
        let all = moves(&experts, &order, free, stay, usize::MAX);
        let some = moves(&experts, &order, free, stay, most);
        prop_assert_eq!(&some[..], &all[..most.min(all.len())]);
        let (fits, end) = fitting(&experts, &order, room);
        let leaving = |i: usize, now: &[Held]| now[i].on && !fits[i] && end[i] > stay.of(room);
        let (mut after, mut pool, mut seen) = (experts.clone(), free.0, BTreeSet::new());
        for step in &all {
            let into = index(step.into);
            prop_assert!(!after[into].on && fits[into]);
            prop_assert!(seen.insert(step.into));
            for &out in &step.out {
                prop_assert!(leaving(index(out), &after) && pool < span(into));
                prop_assert!(seen.insert(out));
                after[index(out)].on = false;
                pool += span(index(out));
            }
            prop_assert!(pool >= span(into));
            pool -= span(into);
            after[into].on = true;
        }
        let place = |expert| order.iter().position(|&i| i == index(expert));
        prop_assert!(all.iter().map(|step| place(step.into)).is_sorted());
        let leaving_order = all.iter().flat_map(|step| step.out.iter().map(|&out| place(out)));
        prop_assert!(leaving_order.collect::<Vec<_>>().is_sorted_by(|a, b| a > b));
        let left = pool + (0..experts.len()).filter(|&i| leaving(i, &after)).map(span).sum::<usize>();
        for i in (0..experts.len()).filter(|&i| fits[i] && !after[i].on) {
            prop_assert!(left < span(i), "{}", i);
        }
        prop_assert_eq!(moves(&after, &order, Bytes(pool), stay, usize::MAX), Vec::new());
        let whole = Share { part: 1, whole: 1 };
        let (after, _) = moved(&experts, free, &moves(&experts, &order, free, whole, usize::MAX));
        for (i, held) in after.iter().enumerate() {
            prop_assert_eq!(held.on, fits[i], "{}", i);
        }
    }
}
