use super::{
    Hidden, Keeps, LEAST_KEPT, MARKS, Model, PASS, Rows, Sequence, Taps, keeps, lengths,
    pass_bytes, room,
};
use crate::deepseek41::attention::key_bytes;
use crate::deepseek41::config::{ARCHITECTURE, Config};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::experts::limits::PREFETCH_TOKENS;
use crate::experts::places::{Places, Settings};
use crate::experts::profile::Profile;
use crate::experts::{DECODED, Picks, PlaceId, STEP_TOKENS};
use crate::gpu::{
    Bytes, MATRIX_ALIGN, Own, own_of_each_architecture, own_of_each_cuda_architecture,
    several_of_each_architecture,
};
use crate::logits::Logits;
use crate::lookup::given::{Entering, Given};
use crate::lora::Loras;
use crate::lora::fixture::adapted;
use crate::model_files::ModelFiles;
use crate::model_files::fixture::{model, parts};
use crate::pass::length::SLACK;
use crate::pass::reach::reaches;
use crate::sequence::window_slots;
use crate::tokens::{Position, TokenCount, TokenId};
use proptest::collection::{btree_set, vec};
use proptest::prelude::*;
use std::slice;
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
    let model = Model::load(tiny.gguf(), tiny.config(), &[], WHOLE, None).unwrap();
    logits(
        &model,
        &tokens(&Reference::open("model.gguf")),
        &[1; TOKENS],
    )
});

#[test]
fn logits_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], WHOLE, None).unwrap();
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

/// Rows given for some tokens change the logits from the first of them on, alike in chunks that start and end
/// anywhere among them.
#[test]
fn given_rows_are_read_at_their_positions_in_any_chunks() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], WHOLE, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let (from, to) = (6, 13);
    let mut given = Given::default();
    let other: Vec<TokenId> = (tokens[from..to].iter().map(|token| TokenId(token.0 ^ 1))).collect();
    let rows = model.embeddings(Entering::from(&other[..]));
    given.give(Position::after(from)..Position::after(to), rows.into());
    let read = |chunks: &[usize]| {
        let mut sequence = model.sequence();
        sequence.give(given.clone());
        let mut rest = &tokens[..];
        let mut logits = Vec::new();
        for &chunk in chunks {
            let (now, after) = rest.split_at(chunk);
            logits.extend(model.forward_each(now, &mut sequence));
            rest = after;
        }
        logits
    };
    let alone = read(&[1; TOKENS]);
    let vocab = alone.len() / TOKENS;
    let same = |at: &usize| alone[at * vocab..][..vocab] == ALONE[at * vocab..][..vocab];
    let unchanged: Vec<usize> = (0..TOKENS).filter(same).collect();
    assert_eq!(unchanged, Vec::from_iter(0..from));
    for chunks in [&[TOKENS][..], &[8, 12], &[6, 7, 7], &[3, 7, 1, 9]] {
        assert_close(&read(chunks), &alone, 4e-6, &format!("{chunks:?}"));
    }
}

/// The tiny model's file, each router's bias turned back to front where `turned`, and with the bias that
/// gives as the one for pictures where `both`.
fn with_biases(tiny: &Reference, turned: bool, both: bool) -> ModelFiles {
    let (settings, mut tensors) = parts(tiny.gguf());
    let mut of_pictures = Vec::new();
    for bias in &mut tensors {
        let Some(layer) = bias.name.strip_suffix(".exp_probs_b.bias") else {
            continue;
        };
        let (values, _) = bias.data.as_chunks::<4>();
        let back: Vec<u8> = values.iter().rev().flatten().copied().collect();
        if both {
            let mut own = bias.clone();
            own.name = format!("{layer}.exp_probs_b_vl.bias");
            own.data.clone_from(&back);
            of_pictures.push(own);
        }
        if turned {
            bias.data = back;
        }
    }
    assert_eq!(!of_pictures.is_empty(), both, "a bias to go by");
    tensors.extend(of_pictures);
    model(&settings, &tensors)
}

/// A picture's tokens pick their experts by the bias the file has for them and those of text by the
/// other, alike in chunks that start and end anywhere among them.
#[test]
fn a_pictures_tokens_pick_by_a_bias_of_their_own_in_any_chunks() {
    const PICTURE: TokenId = TokenId(299);
    let tiny = Reference::open("tiny.gguf");
    let config = Config {
        picture: Some(PICTURE),
        ..tiny.config()
    };
    let [text, picture, both] = [(false, false), (true, false), (false, true)]
        .map(|(turned, both)| with_biases(&tiny, turned, both));
    let load = |files| Model::load(files, config.clone(), &[], WHOLE, None).unwrap();
    let [text, picture, both] = [&text, &picture, &both].map(load);
    let mut tokens = tokens(&Reference::open("model.gguf"));
    let shown = [PICTURE; TOKENS];
    let alone = [1; TOKENS];
    let of_picture = each(&both, &shown, &alone);
    assert_eq!(bits(&of_picture), bits(&each(&picture, &shown, &alone)));
    assert_ne!(bits(&of_picture), bits(&each(&text, &shown, &alone)));
    assert_eq!(
        bits(&each(&both, &tokens, &alone)),
        bits(&each(&text, &tokens, &alone))
    );
    tokens[5..12].fill(PICTURE);
    let want = each(&both, &tokens, &alone);
    for chunks in [&[TOKENS][..], &[8, 12], &[5, 7, 8], &[3, 7, 1, 9]] {
        let what = format!("{chunks:?}");
        assert_close(&each(&both, &tokens, chunks), &want, 4e-6, &what);
        let last = logits(&both, &tokens, chunks);
        assert_close(&last, &ends(&want, chunks), 4e-6, &what);
    }
}

/// A chunk gives the logits after each of its tokens that each gets fed alone, also where it
/// takes several passes.
#[test]
fn a_chunk_gives_the_logits_after_each_of_its_tokens() {
    let tiny = Reference::open("tiny.gguf");
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), &[], pass, None).unwrap();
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
        let reader = &mut |rows: Hidden| hidden.extend(rows.on_host().unwrap());
        let chunk_tokens = &tokens[start..start + chunk];
        let got = model.forward_tapped(chunk_tokens, &mut sequence, rows, taps, reader);
        logits.extend(got.logits.into_iter().flat_map(Logits::into_all));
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
    let pass = TokenCount(4);
    let model = Model::load(tiny.gguf(), tiny.config(), &[], pass, None).unwrap();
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
        let got = model.forward_tapped(chunk, &mut sequence, Rows::Each, taps, &mut |_| ());
        for token in got.picks {
            for (layer, token) in picks.iter_mut().zip(token) {
                layer.push(token);
            }
        }
        normed.extend(got.normed);
        logits.extend(got.logits.into_iter().flat_map(Logits::into_all));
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
    let model = Model::load(tiny.gguf(), config.clone(), &[], TokenCount(4), None).unwrap();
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
    for gpu in own_of_each_architecture() {
        let host = Model::load(tiny.gguf(), config.clone(), &[], WHOLE, None).unwrap();
        let on_gpu = slice::from_ref(&*gpu);
        let model = Model::load(tiny.gguf(), config.clone(), on_gpu, WHOLE, None).unwrap();
        let (mut sequence, mut held) = (host.sequence(), model.sequence());
        host.forward(&tokens, &mut sequence);
        model.forward(&tokens, &mut held);
        // Layer 6 reads the keys layer 4 compresses.
        for (layer, source, picks) in [(2, 2, &picks[0]), (4, 4, &picks[1]), (6, 4, &picks[2])] {
            let picks = &picks[TOKENS - 1];
            let keys = host.keys_read(&sequence, layer, picks);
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
            assert_close(&model.keys_read(&held, layer, picks), &keys, 1e-5, &named);
        }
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
    let model = Model::load(tiny.gguf(), config.clone(), &[], WHOLE, None).unwrap();
    let chunks = [10, 1, 5, 1];
    logits(&model, &tokens(&Reference::open("model.gguf")), &chunks);
    let fed: usize = chunks.iter().copied().map(counted).sum();
    let picks = model.places().take_picks();
    assert_eq!(picks.len(), config.layers.len());
    for (layer, picks) in picks.iter().enumerate() {
        assert_eq!(picks.len(), config.moe.experts, "layer {layer}");
        let picked: usize = picks.iter().map(|picks| picks.0 as usize).sum();
        assert_eq!(picked, fed * config.moe.used, "layer {layer}");
    }
    let left = model.places().take_picks();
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
        let model = Model::load(tiny.gguf(), tiny.config(), &[], TokenCount(pass), None).unwrap();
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
        sequence.mark(model.gpu()).unwrap();
    }
    if !detour.is_empty() {
        model.forward(detour, &mut sequence);
    }
    let mut sequence = through(sequence);
    let at = sequence.rewind(model.gpu(), position(to)).unwrap()?;
    let rest = &tokens[at.0 as usize..];
    let first = model.forward(rest, &mut sequence);
    let back = sequence.rewind(model.gpu(), position(tokens.len()));
    assert_eq!(back.unwrap(), Some(at), "the marks after it are gone");
    Some((at.0 as usize, [first, model.forward(rest, &mut sequence)]))
}

/// A sequence keeps its `MARKS` latest marks, each at a position of its own, and goes back to the
/// last of them at or before the position asked for, which drops the marks after it.
#[test]
fn a_sequence_goes_back_to_the_last_of_its_latest_marks_at_or_before_a_position() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], WHOLE, None).unwrap();
    let tokens = tokens(&Reference::open("model.gguf"));
    let mut sequence = model.sequence();
    // A mark after each of the first tokens, one more than a sequence keeps.
    for token in &tokens[..=MARKS] {
        model.forward(slice::from_ref(token), &mut sequence);
        sequence.mark(model.gpu()).unwrap();
    }
    // A second mark at the last one's position.
    sequence.mark(model.gpu()).unwrap();
    let last = u32::try_from(MARKS).unwrap() + 1;
    let mut back = |to| sequence.rewind(model.gpu(), Position(to)).unwrap();
    assert_eq!(back(1), None, "the earliest mark");
    assert_eq!(
        back(last - 1),
        Some(Position(last - 1)),
        "a mark's position"
    );
    assert_eq!(back(last), Some(Position(last - 1)), "past a dropped mark");
    assert_eq!(back(2), Some(Position(2)), "the earliest mark kept");
}

/// A sequence taken back to a mark goes on as one that stopped there: whatever it read past the
/// mark, the rest of its tokens gets the logits of a sequence that read them once, and gets them
/// again from the same mark.
#[test]
fn a_sequence_taken_back_to_a_mark_goes_on_as_one_that_stopped_there() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], WHOLE, None).unwrap();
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
        marks in btree_set(1..tokens.len(), 1..=MARKS + 1),
        detour in vec(0..vocab, 0..8),
        to in 0..tokens.len() + 4,
    )| {
        let marks: Vec<usize> = marks.into_iter().collect();
        let detour: Vec<TokenId> = detour.into_iter().map(TokenId).collect();
        check(&marks, &detour, to)?;
    });
}

/// A block that compresses or looks up keeps something of every token; the others keep a window of
/// keys.
#[test]
fn blocks_that_write_keep_every_token() {
    let mut config = Reference::open("tiny.gguf").config();
    let of = |config: &Config| -> Vec<Keeps> {
        let layers = config.layers.iter();
        layers.map(|layer| keeps(config, layer)).collect()
    };
    let (all, window) = (Keeps::All, Keeps::Window(config.attention.window));
    assert_eq!(of(&config)[4..], [all, window, window, window]);
    config.layers[6].engram = true;
    assert_eq!(of(&config)[4..], [all, window, all, window]);
}

/// A pass of more tokens than the blocks' windows reach gives each token the logits that the host's
/// pass gives it.
#[test]
fn each_token_of_a_pass_past_the_windows_gets_its_logits() {
    let tiny = Reference::open("tiny.gguf");
    let tokens = tokens(&Reference::open("model.gguf"));
    assert!(TOKENS > tiny.config().attention.window * 2);
    let config = || tiny.config();
    let host = Model::load(tiny.gguf(), config(), &[], WHOLE, None).unwrap();
    let want = host.forward_each(&tokens, &mut host.sequence());
    for gpu in own_of_each_architecture() {
        let gpus = slice::from_ref(&*gpu);
        let model = Model::load(tiny.gguf(), config(), gpus, WHOLE, None).unwrap();
        let got = model.forward_each(&tokens, &mut model.sequence());
        assert_close(&got, &want, 4e-6, &format!("{:?}", gpu.architecture()));
    }
}

/// A model on the GPU gives the reference's logits.
#[test]
fn a_model_on_the_gpu_gives_the_references_logits() {
    for gpu in own_of_each_architecture() {
        let tiny = Reference::open("tiny.gguf");
        // Passes shorter than the window's reach, so a chunk's earlier passes stop before the last block.
        let model = Model::load(
            tiny.gguf(),
            tiny.config(),
            slice::from_ref(&*gpu),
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
        let host = Model::load(tiny.gguf(), tiny.config(), &[], WHOLE, None);
        let host_rows = handed(&host.unwrap(), &tokens, &[TOKENS]).1;
        assert_close(&normed, &host_rows, 4e-6, "the head's rows");
        assert_close(&logits, &want, 4e-6, "handed out");
    }
}

/// A model on a GPU gives the same logits whatever type its file holds the hyper-connections' mixers in.
#[test]
fn mixers_of_another_type_give_the_logits_of_their_values() {
    let files = Reference::of_mixers_in_half("tiny.gguf");
    let tokens = tokens(&Reference::open("model.gguf"));
    for gpu in own_of_each_architecture() {
        let [half, floats] = files.each_ref().map(|tiny| {
            let gpus = slice::from_ref(&*gpu);
            let model = Model::load(tiny.gguf(), tiny.config(), gpus, WHOLE, None).unwrap();
            bits(&logits(&model, &tokens, &[1, 3, 5, 11]))
        });
        assert_eq!(half, floats);
    }
}

/// Single tokens on a GPU that captures, each block's work up to its routes captured into a
/// graph, give the logits of the same work queued directly, bit for bit.
#[test]
fn single_tokens_through_graphs_give_the_logits_of_their_work_queued() {
    for gpu in own_of_each_cuda_architecture() {
        let tiny = Reference::open("tiny.gguf");
        let gpus = slice::from_ref(&*gpu);
        // Short passes, so the keys' rows grow within the captures.
        let pass = TokenCount(4);
        let model = Model::load(tiny.gguf(), tiny.config(), gpus, pass, None).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        // Captured first, while the memory the passes free is new to the model.
        let captured = logits(&model, &tokens, &[1; TOKENS]);
        assert!(format!("{model:?}").contains("captured: true"), "captured");
        gpu.set_captures(false);
        let queued = logits(&model, &tokens, &[1; TOKENS]);
        assert!(bits(&captured) == bits(&queued), "the same logits");
    }
}

/// Single tokens on a GPU that captures, which hand out the inputs of the layers they tap, capture
/// each block's work up to its routes into a graph, and give the logits and taps of that work
/// queued directly.
#[test]
fn single_tokens_tapped_through_graphs_give_what_their_work_queued_gives() {
    for gpu in own_of_each_cuda_architecture() {
        let tiny = Reference::open("tiny.gguf");
        let gpus = slice::from_ref(&*gpu);
        let pass = TokenCount(4);
        let model = Model::load(tiny.gguf(), tiny.config(), gpus, pass, None).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        let captured = tapped(&model, &tokens, &[1; TOKENS], Rows::Each, 1);
        assert!(format!("{model:?}").contains("captured: true"), "captured");
        gpu.set_captures(false);
        let queued = tapped(&model, &tokens, &[1; TOKENS], Rows::Each, 1);
        assert_eq!(bits(&captured.0), bits(&queued.0), "the same logits");
        assert_eq!(bits(&captured.1), bits(&queued.1), "the same taps");
    }
}

/// Passes of a few tokens on a GPU that captures, of changing sizes, that tap each token capture
/// each block's work up to its routes into a graph, and give the logits and taps of that work
/// queued directly.
#[test]
fn few_tokens_tapped_through_graphs_give_what_their_work_queued_gives() {
    for gpu in own_of_each_cuda_architecture() {
        let tiny = Reference::open("tiny.gguf");
        let gpus = slice::from_ref(&*gpu);
        let pass = TokenCount(4);
        let model = Model::load(tiny.gguf(), tiny.config(), gpus, pass, None).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        let chunks = [3, 2, 4, 3, 4, 4];
        let captured = tapped(&model, &tokens, &chunks, Rows::Each, 4);
        assert!(format!("{model:?}").contains("captured: true"), "captured");
        gpu.set_captures(false);
        let queued = tapped(&model, &tokens, &chunks, Rows::Each, 4);
        assert_eq!(bits(&captured.0), bits(&queued.0), "the same logits");
        assert_eq!(bits(&captured.1), bits(&queued.1), "the same taps");
    }
}

/// On the GPU, where a chunk's earlier passes stop before the last block, a sequence taken back
/// to a mark goes on as one that stopped there: to a mark inside a group after a detour past the
/// window, and to the earlier of two marks.
#[test]
fn a_sequence_on_the_gpu_goes_on_from_a_mark_as_one_that_stopped_there() {
    for gpu in one_card() {
        let tiny = Reference::open("tiny.gguf");
        let gpus = slice::from_ref(&*gpu);
        let pass = TokenCount(4);
        let model = Model::load(tiny.gguf(), tiny.config(), gpus, pass, None).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        let detour: Vec<TokenId> = tokens.iter().rev().copied().collect();
        for (marks, away, to) in [(&[7][..], 9, 7), (&[4, 10], 3, 9)] {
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
}

/// A sequence on the GPU cut back inside its last pass, one whose every row it gave, goes on as one
/// that read up to the cut: cuts inside a group and at a group's end. One that gave its last row
/// alone and one cut at its start stay as they are.
#[test]
fn a_sequence_on_the_gpu_cut_inside_its_last_pass_goes_on_as_one_that_read_up_to_the_cut() {
    for gpu in one_card() {
        let tiny = Reference::open("tiny.gguf");
        let gpus = slice::from_ref(&*gpu);
        let pass = TokenCount(4);
        let model = Model::load(tiny.gguf(), tiny.config(), gpus, pass, None).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        let position = |at: usize| Position(u32::try_from(at).unwrap());
        for (at, read, to) in [(7, 4, 9), (7, 4, 8), (5, 4, 8), (12, 2, 13)] {
            let mut sequence = model.sequence();
            model.forward(&tokens[..at], &mut sequence);
            model.forward_each(&tokens[at..at + read], &mut sequence);
            assert!(
                model.cut(&mut sequence, position(to)).unwrap(),
                "{at} {read} {to}"
            );
            let went = model.forward(&tokens[to..], &mut sequence);
            let chunks = [at, to - at, TOKENS - to].into_iter().filter(|c| *c > 0);
            let straight = logits(&model, &tokens, &chunks.collect::<Vec<_>>());
            let straight = bits(&straight[straight.len() - model.vocab()..]);
            assert_eq!(bits(&went), straight, "{at} {read} {to}");
        }
        for (read, each, to) in [(4, false, 9), (4, true, 7)] {
            let mut sequence = model.sequence();
            model.forward(&tokens[..7], &mut sequence);
            if each {
                model.forward_each(&tokens[7..7 + read], &mut sequence);
            } else {
                model.forward(&tokens[7..7 + read], &mut sequence);
            }
            assert!(!model.cut(&mut sequence, position(to)).unwrap());
            assert_eq!(sequence.next(), position(7 + read), "left as it is");
        }
    }
}

/// Cut back inside a pass of more tokens than the window reaches, whose keys went past the end of
/// the window's ring, a sequence goes on as one that never read the tokens cut off.
#[test]
fn a_sequence_cut_inside_a_pass_past_the_rings_end_goes_on_as_one_that_read_up_to_the_cut() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config(), &[], WHOLE, None).unwrap();
    let vocab = u32::try_from(model.vocab()).unwrap();
    let ids = |from: u32, step: u32| (0..48).map(move |i| TokenId((from + step * i) % vocab));
    let (tokens, others): (Vec<_>, Vec<_>) = (ids(3, 7).collect(), ids(5, 11).collect());
    let slots = window_slots(tiny.config().attention.window);
    for (at, read, kept) in [
        (slots - 1, 6, 2),
        (slots + 1, 16, 1),
        (2 * slots - 3, 16, 9),
    ] {
        let to = at + kept;
        let mut sequence = model.sequence();
        model.forward(&tokens[..at], &mut sequence);
        let pass = [&tokens[at..to], &others[kept..read]].concat();
        model.forward_each(&pass, &mut sequence);
        assert!(model.cut(&mut sequence, Position::after(to)).unwrap());
        let went = model.forward(&tokens[to..to + 2], &mut sequence);
        let mut uncut = model.sequence();
        model.forward(&tokens[..at], &mut uncut);
        model.forward_each(&tokens[at..to], &mut uncut);
        let straight = model.forward(&tokens[to..to + 2], &mut uncut);
        assert_eq!(bits(&went), bits(&straight), "{at} {read} {kept}");
    }
}

/// A sequence saved to host memory, dropped from the GPU and put back goes on from its marks as one
/// that stayed: the rest of its tokens gets the logits of a sequence that read them in the same
/// chunks, on the GPU and on the host.
#[test]
fn a_sequence_saved_to_the_host_goes_on_from_its_marks_as_one_that_stayed() {
    for gpu in one_card() {
        let tiny = Reference::open("tiny.gguf");
        let tokens = tokens(&Reference::open("model.gguf"));
        let detour: Vec<TokenId> = tokens.iter().rev().copied().collect();
        // Saved where it stands, or past its marks after a detour.
        let on_gpu = [(&[12][..], 0, 12), (&[2, 5, 9], 5, 6)];
        let on_host = [(&[4, 10][..], 3, 9)];
        let on = [(slice::from_ref(&*gpu), &on_gpu[..]), (&[], &on_host)];
        for (gpus, cases) in on {
            let model = Model::load(tiny.gguf(), tiny.config(), gpus, TokenCount(4), None);
            let model = model.unwrap();
            let saved = |mut sequence: Sequence| {
                let saved = sequence.save(model.gpu()).unwrap();
                drop(sequence);
                model.restore(saved).unwrap()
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
}

/// A model on the GPU counts each layer's picks of the tokens the layer runs: a few tokens' as
/// `DECODED` each, and of a longer pass those of the last tokens the layer reaches.
#[test]
fn a_model_on_the_gpu_counts_the_picks_of_the_tokens_each_layer_runs() {
    for gpu in one_card() {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let gpus = slice::from_ref(&*gpu);
        let model = Model::load(tiny.gguf(), config.clone(), gpus, WHOLE, None).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        for chunks in [&[1; TOKENS][..], &[1, 3, 5, 11]] {
            logits(&model, &tokens, chunks);
            for (layer, picks) in model.places().take_picks().iter().enumerate() {
                let ran = |chunk: &usize| {
                    let keeps: Vec<Keeps> =
                        config.layers.iter().map(|l| keeps(&config, l)).collect();
                    counted(reaches(&keeps, Rows::Last, *chunk, 0)[layer].experts)
                };
                let ran: usize = chunks.iter().map(ran).sum();
                let picked: usize = picks.iter().map(|picks| picks.0 as usize).sum();
                assert_eq!(picked, ran * config.moe.used, "layer {layer} of {chunks:?}");
            }
        }
    }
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

/// The bytes of a routed expert of the tiny model, three BF16 matrices, on a GPU.
fn expert_bytes(config: &Config) -> usize {
    3 * (config.dim * config.moe.hidden * 2).next_multiple_of(MATRIX_ALIGN)
}

/// Room on a GPU for `experts` of the tiny model's experts, beside the page tables of the others.
fn room_for(config: &Config, experts: usize) -> Bytes {
    Bytes(expert_bytes(config) * experts + expert_bytes(config) / 2)
}

/// The settings of the `tiny` model with a context that holds the longest pass of a test.
fn with_long_context(tiny: &Reference) -> Config {
    Config {
        context: LEAST_KEPT,
        ..tiny.config()
    }
}

/// The tiny model among `gpus` from `settings`, its passes of up to `pass` tokens in the room that
/// they ask for, as on a GPU whose other memory the experts take.
fn among<'a>(tiny: &'a Reference, gpus: &'a [Own], pass: usize, settings: Settings) -> Model<'a> {
    let places = Places::new(gpus.iter().map(|own| &**own), settings).unwrap();
    let pass = TokenCount(u32::try_from(pass).unwrap());
    let mut model =
        Model::load_among(tiny.gguf(), None, with_long_context(tiny), pass, places).unwrap();
    let room = lengths(&model.config, model.pass).room();
    model.on_gpu.as_mut().unwrap().room = room;
    model
}

/// Leaves `model` the room that a pass of `tokens` takes with its sequence, so that it lends nothing
/// beside one.
fn leave_room(model: &mut Model, tokens: usize) {
    let held = model.sequence().room_to(Position::after(tokens));
    let unused = model.lengths().unwrap().unused(tokens, held);
    model.on_gpu.as_mut().unwrap().room.0 -= unused.0;
}

/// The first card, as what yas does with sequences, picks and places is the same on any card.
pub(super) fn one_card() -> impl Iterator<Item = Own> {
    own_of_each_architecture().take(1)
}

/// How many experts lie in each of `places` places.
fn counts(model: &Model, places: usize) -> Vec<usize> {
    let lie = model.places().places();
    let at = |place| lie.iter().flatten().filter(|at| at.0 == place).count();
    (0..places).map(at).collect()
}

/// A model places its hottest experts first, tells the shares it places them by and those of its
/// picks since, and between long passes keeps copies of the hottest of the others on the first GPU.
#[test]
fn a_model_tells_where_its_experts_lie() {
    for gpus in several_of_each_architecture::<2>().take(1) {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let (layers, experts) = (config.layers.len(), config.moe.experts);
        // A layer's first expert is its hottest, and each GPU has room for a layer's worth.
        let profile = profile_by(&config, |_, e| 1 << (experts - 1 - e));
        let settings = Settings {
            profile: Some(&profile),
            card: room_for(&config, experts),
            ..Settings::default()
        };
        let model = among(&tiny, &gpus, PREFETCH_TOKENS, settings);
        let shares = model.places().shares().unwrap();
        assert!(shares.iter().all(|layer| layer.is_sorted_by(|a, b| a >= b)));
        assert_eq!(model.places().picked(), vec![vec![0.0; experts]; layers]);
        let loaded = model.places().places();
        assert!(
            loaded.iter().all(|layer| layer[0] == PlaceId(0)),
            "{loaded:?}"
        );
        assert_eq!(counts(&model, 3)[0], experts, "{loaded:?}");
        assert!(
            counts(&model, 3).iter().all(|&count| count > 0),
            "{loaded:?}"
        );

        let tokens = tokens(&Reference::open("model.gguf"));
        logits(&model, &tokens, &[1; 2]);
        assert!(counts(&model, 3)[0] > experts, "copies between long passes");
        let lent = counts(&model, 3)[0] - experts;
        let card = model.places().contents()[0].card.unwrap();
        assert_eq!(card.fixed.slots.count.0, experts);
        assert_eq!((card.fixed.experts.0, card.lent.experts.0), (experts, lent));
        let marked = model.places().lent().concat();
        assert_eq!(marked.iter().filter(|lent| **lent).count(), lent);
        for (layer, shares) in model.places().picked().iter().enumerate() {
            let all: f64 = shares.iter().sum();
            assert!((all - 1.0).abs() < 1e-9, "layer {layer} shares {all}");
        }
    }
}

/// The tiny model's settings.
static TINY: LazyLock<Config> = LazyLock::new(|| Reference::open("tiny.gguf").config());

proptest! {
    /// The longest pass and its sequence have room for the tokens of a context that one pass reads, and no more.
    #[test]
    fn a_pass_has_no_more_room_than_the_context_fills(context in 1..=PASS.0) {
        let tokens = context as usize;
        let config = Config {
            context: tokens,
            ..TINY.clone()
        };
        let fills = pass_bytes(&config, tokens).0 + key_bytes(&config, tokens).0;
        prop_assert_eq!(room(&config, PASS), Bytes(fills + SLACK.0));
        prop_assert_eq!(lengths(&config, PASS.0 as usize).longest(0, usize::MAX), tokens);
    }
}

/// A pass holds no more memory than is counted for its tokens, and not much less.
#[test]
fn a_pass_holds_what_is_counted_for_its_tokens() {
    let tiny = Reference::open("tiny.gguf");
    for gpu in own_of_each_architecture() {
        let gpus = slice::from_ref(&*gpu);
        let (config, pass) = (with_long_context(&tiny), TokenCount(256));
        let model = Model::load(tiny.gguf(), config, gpus, pass, None).unwrap();
        let mut sequence = model.sequence();
        (sequence.make_room(Some(&gpu), Position(512))).unwrap();
        model.forward(&[TokenId(7); 40], &mut sequence);
        let (_, held) = gpu.held_by(|| model.forward(&[TokenId(7); 256], &mut sequence));
        let counted = pass_bytes(&model.config, 256).0;
        let what = format!("{:?}: {held:?} of {counted}", gpu.architecture());
        assert!(held.0 <= counted, "{what}");
        assert!(held.0 > counted / 2, "{what}");
    }
}

/// Wherever the experts start, those that passes of a few tokens pick move
/// forward, each place keeping as many as it has room for, and each pass gives the reference's
/// logits: copied into the memory of long passes alone, over slots with a few in memory too, and
/// among three GPUs.
#[test]
fn experts_move_with_the_text_and_passes_give_the_references_logits() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let experts = config.moe.experts;
    let expert = expert_bytes(&config);
    // So little apart that a few picks make others hotter.
    let profile = profile_by(&config, |_, e| u32::try_from(1000 - e).unwrap());
    let reference = Reference::open("model.gguf");
    let (tokens, want) = (tokens(&reference), reference.floats("model.logits"));
    for gpus in several_of_each_architecture::<3>().take(1) {
        for (count, card, ram) in [
            (1, Bytes(0), 0),
            (1, room_for(&config, experts), 3 * expert),
            (3, room_for(&config, experts), 6 * expert),
        ] {
            let what = format!("{count} GPUs, {card:?} and {ram} bytes");
            let settings = Settings {
                profile: Some(&profile),
                card,
                ram: Some(Bytes(ram)),
                most: None,
                bonus: None,
                drafts: None,
            };
            let mut model = among(&tiny, &gpus[..count], PREFETCH_TOKENS, settings);
            // Without memory lent, where every expert would lie, each must take a place of its own.
            leave_room(&mut model, 1);
            // The first pass fills the memory of long passes.
            logits(&model, &tokens[..4], &[4]);
            let (first, held) = (model.places().places(), counts(&model, count));
            for chunks in [vec![4; TOKENS / 4], vec![1; TOKENS]] {
                let got = logits(&model, &tokens, &chunks);
                assert_close(&got, &ends(&want, &chunks), 4e-6, &what);
            }
            assert_ne!(model.places().places(), first, "{what}: the experts stayed");
            assert_eq!(counts(&model, 1), held[..1], "{what}");
            let got = logits(&model, &tokens, &[TOKENS]);
            assert_close(&got, &ends(&want, &[TOKENS]), 4e-6, &what);
        }
    }
}

/// A LoRA that changes a tensor other than as a matrix to multiply with is refused by its name.
#[test]
fn a_lora_the_model_cannot_take_on_is_refused_by_the_tensor() {
    let tiny = Reference::open("tiny.gguf");
    for name in [
        "token_embd.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.0.hc_attn_fn.weight",
    ] {
        let (lora, _) = adapted(tiny.gguf(), 1, |tensor| tensor == name);
        let loras = Loras::open(&[lora], ARCHITECTURE).unwrap();
        let places = Places::new([], Settings::default()).unwrap();
        let model = Model::load_among(tiny.gguf(), Some(&loras), tiny.config(), WHOLE, places);
        let error = model.map(drop).unwrap_err().to_string();
        let fault = format!("changes {name}, which yas cannot change");
        assert!(error.contains(&fault), "{error}, not {fault}");
    }
}
