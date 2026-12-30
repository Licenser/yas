use super::SignalWeights;
use crate::deepseek41::config::Config;
use crate::deepseek41::fixture::{Reference, assert_close, onto};
use crate::deepseek41::load::Loader;
use crate::fixture::values;
use crate::gpu::{Lane, own_of_each_architecture};
use crate::ngram::{Lookback, NgramHash};
use crate::rows::RowKernels;
use crate::tokens::TokenId;
use crate::weights::read_in;
use proptest::prelude::*;

/// The tiny model's n-gram hash.
fn ngram_hash(tiny: &Reference, config: &Config) -> NgramHash {
    Loader::new(tiny.gguf(), config.clone())
        .ngram_hash()
        .unwrap()
        .unwrap()
}

/// The rows of `tokens` hashed a chunk of `chunks` tokens at a time; per token, per engram
/// layer, its rows.
fn rows(ngrams: &NgramHash, tokens: &[TokenId], chunks: &[usize]) -> Vec<usize> {
    let mut lookback = Lookback::default();
    let mut rows = Vec::new();
    let mut start = 0;
    for &chunk in chunks {
        let hashes = ngrams.hash(&tokens[start..start + chunk], &mut lookback);
        for t in 0..chunk {
            for layer in 0..ngrams.layers() {
                rows.extend(&hashes.layer(layer)[t * hashes.cols()..(t + 1) * hashes.cols()]);
            }
        }
        start += chunk;
    }
    rows
}

/// The reference's tokens.
fn tokens(reference: &Reference) -> Vec<TokenId> {
    let ids = reference.ints("engram.tokens").into_iter();
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// Chunks of one and of several tokens, short and longer than the n-grams.
const CHUNKS: [usize; 4] = [1, 3, 5, 11];

#[test]
fn rows_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let reference = Reference::open("engram.gguf");
    let rows = rows(
        &ngram_hash(&tiny, &tiny.config()),
        &tokens(&reference),
        &CHUNKS,
    );
    let want: Vec<usize> = reference
        .ints("engram.rows")
        .into_iter()
        .map(|r| usize::try_from(r).unwrap())
        .collect();
    assert_eq!(rows, want);
}

#[test]
fn lookups_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let ngrams = ngram_hash(&tiny, &config);
    let reference = Reference::open("engram.gguf");
    let tokens = tokens(&reference);
    let width = config.hyper.copies * config.dim;
    for layer in [1, 4] {
        let engram = Loader::new(tiny.gguf(), config.clone()).engram(layer, &ngrams);
        let mut engram = engram.unwrap().unwrap();
        read_in(tiny.gguf(), [engram.weights_mut()].into_iter()).unwrap();
        let mut stream = reference.floats(&format!("engram.{layer}.input"));
        let mut lookback = Lookback::default();
        let mut start = 0;
        for chunk in CHUNKS {
            let hashes = ngrams.hash(&tokens[start..start + chunk], &mut lookback);
            engram.apply(&hashes, &mut stream[start * width..(start + chunk) * width]);
            start += chunk;
        }
        let want = reference.floats(&format!("engram.{layer}.output"));
        // The gate's square root magnifies rounding where a copy barely matches its key.
        assert_close(&stream, &want, 2e-6, &format!("layer {layer}"));
    }
}

/// A picture's tokens leave the engram with the streams they came with, and the text on each side of
/// it with those it gets alone.
#[test]
fn a_picture_passes_the_engram_unchanged() {
    const PICTURE: TokenId = TokenId(299);
    let tiny = Reference::open("tiny.gguf");
    let mut config = tiny.config();
    config.picture = Some(PICTURE);
    let ngrams = ngram_hash(&tiny, &config);
    let engram = Loader::new(tiny.gguf(), config.clone()).engram(1, &ngrams);
    let mut engram = engram.unwrap().unwrap();
    read_in(tiny.gguf(), [engram.weights_mut()].into_iter()).unwrap();
    let input = Reference::open("engram.gguf").floats("engram.1.input");
    let width = config.hyper.copies * config.dim;
    let parts = [vec![5, 6, 7], vec![PICTURE.0; 4], vec![6, 7, 8, 9]];
    let through = |ids: &[u32], input: &[f32]| {
        let tokens: Vec<TokenId> = ids.iter().copied().map(TokenId).collect();
        let mut stream = input.to_vec();
        engram.apply(&ngrams.hash(&tokens, &mut Lookback::default()), &mut stream);
        stream
    };
    let together = through(&parts.concat(), &input[..11 * width]);
    let mut start = 0;
    for ids in &parts {
        let part = start * width..(start + ids.len()) * width;
        let alone = through(ids, &input[part.clone()]);
        assert_eq!(together[part.clone()], alone, "{ids:?}");
        assert_eq!(alone == input[part], ids[0] == PICTURE.0, "{ids:?}");
        start += ids.len();
    }
}

/// Norms, a bias and offsets for an engram of `config`'s shape.
fn signal(config: &Config) -> SignalWeights {
    let sizes = config.engram.as_ref().unwrap();
    let (dim, copies) = (config.dim, config.hyper.copies);
    SignalWeights {
        rows: values(1, sizes.width(), 2.0),
        bias: values(2, (copies + 1) * dim, 0.5),
        value: values(3, dim, 2.0),
        offsets: values(4, copies * dim, 0.3),
    }
}

/// An engram that norms what it looks up leaves a picture's tokens as they are, though it adds a bias, and gives the
/// same on each GPU as on the host.
#[test]
fn normed_lookups_on_the_gpu_match_the_host() {
    const PICTURE: TokenId = TokenId(299);
    let tiny = Reference::open("tiny.gguf");
    let mut config = tiny.config();
    config.picture = Some(PICTURE);
    let ngrams = ngram_hash(&tiny, &config);
    let input = Reference::open("engram.gguf").floats("engram.1.input");
    let width = config.hyper.copies * config.dim;
    let texts: [&[u32]; 2] = [&[5, 6, 7, 299, 299, 6, 7, 8, 9], &[5, 6, 7]];
    for gpu in own_of_each_architecture() {
        let kernels = RowKernels::new(&gpu).unwrap();
        for text in texts {
            let engram = Loader::new(tiny.gguf(), config.clone()).engram(1, &ngrams);
            let mut engram = engram.unwrap().unwrap();
            engram.signal = Some(signal(&config));
            read_in(tiny.gguf(), [engram.weights_mut()].into_iter()).unwrap();
            let tokens: Vec<TokenId> = text.iter().copied().map(TokenId).collect();
            let hashes = ngrams.hash(&tokens, &mut Lookback::default());
            let input = &input[..tokens.len() * width];
            let mut want = input.to_vec();
            engram.apply(&hashes, &mut want);
            for (t, token) in tokens.iter().enumerate() {
                let at = t * width..(t + 1) * width;
                assert_eq!(want[at.clone()] == input[at], *token == PICTURE, "{t}");
            }
            onto(engram.weights_mut(), &gpu);
            let rows = engram.lookup(&hashes).on_gpu(&gpu, Lane::Work).unwrap();
            let apart = hashes.apart().map(|apart| gpu.upload(&apart).unwrap());
            let mut streams = gpu.upload(input).unwrap();
            let apart = apart.as_deref();
            (engram.apply_on_gpu(&kernels, &rows, apart, &mut streams)).unwrap();
            // The gate's square root magnifies rounding where a copy barely matches its key.
            assert_close(&gpu.download(&streams).unwrap(), &want, 1e-3, "streams");
        }
    }
}

/// The GPU adds each token's Engram value as the reference does, a chunk at a time, with the kv
/// matrix on the GPU and in memory, the rows looked up going over on either lane.
#[test]
fn lookups_on_the_gpu_match_the_reference() {
    for gpu in own_of_each_architecture() {
        let kernels = RowKernels::new(&gpu).unwrap();
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let ngrams = ngram_hash(&tiny, &config);
        let reference = Reference::open("engram.gguf");
        let tokens = tokens(&reference);
        let width = config.hyper.copies * config.dim;
        let cases = [
            (1, true, Lane::Copies),
            (4, true, Lane::Copies),
            (1, false, Lane::Copies),
            (1, true, Lane::Work),
        ];
        for (layer, kv_on_gpu, lane) in cases {
            let engram = Loader::new(tiny.gguf(), config.clone()).engram(layer, &ngrams);
            let mut engram = engram.unwrap().unwrap();
            read_in(tiny.gguf(), [engram.weights_mut()].into_iter()).unwrap();
            if kv_on_gpu {
                onto(engram.weights_mut(), &gpu);
            }
            let input = reference.floats(&format!("engram.{layer}.input"));
            let mut lookback = Lookback::default();
            let (mut start, mut stream) = (0, Vec::new());
            for chunk in CHUNKS {
                let hashes = ngrams.hash(&tokens[start..start + chunk], &mut lookback);
                let mut streams = gpu
                    .upload(&input[start * width..(start + chunk) * width])
                    .unwrap();
                let rows = engram.lookup(&hashes).on_gpu(&gpu, lane).unwrap();
                engram
                    .apply_on_gpu(&kernels, &rows, None, &mut streams)
                    .unwrap();
                stream.extend(gpu.download(&streams).unwrap());
                start += chunk;
            }
            let want = reference.floats(&format!("engram.{layer}.output"));
            assert_close(&stream, &want, 2e-6, &format!("layer {layer}, {lane:?}"));
        }
    }
}

proptest! {
    /// However a sequence is cut into chunks, each token hashes as it does fed alone, into a row
    /// its layer's table holds; the lookback keeps only the tokens the longest n-gram reaches.
    #[test]
    fn chunks_hash_as_single_tokens_within_the_tables(
        ids in proptest::collection::vec(0_u32..300, 1..40),
        cuts in proptest::collection::vec(1_usize..40, 0..6),
    ) {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let ngrams = ngram_hash(&tiny, &config);
        let tokens: Vec<TokenId> = ids.into_iter().map(TokenId).collect();
        let mut cuts: Vec<usize> = cuts.into_iter().filter(|c| *c < tokens.len()).collect();
        cuts.extend([0, tokens.len()]);
        cuts.sort_unstable();
        cuts.dedup();
        let chunks: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
        let alone = rows(&ngrams, &tokens, &vec![1; tokens.len()]);
        prop_assert_eq!(&rows(&ngrams, &tokens, &chunks), &alone);
        let mut lookback = Lookback::default();
        let _ = ngrams.hash(&tokens, &mut lookback);
        prop_assert_eq!(lookback.0.len(), tokens.len().min(ngrams.max_ngram() - 1));
        let tables = [0, 1].map(|index| ngrams.reach(index));
        let per_layer = alone.len() / tokens.len() / tables.len();
        for (i, row) in alone.iter().enumerate() {
            let table = tables[i / per_layer % tables.len()];
            prop_assert!(*row < table, "row {row} of {table}");
        }
    }
}
