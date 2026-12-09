use super::Model;
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::tokens::TokenId;
use proptest::prelude::*;
use std::sync::LazyLock;

/// The reference's tokens.
fn tokens(reference: &Reference) -> Vec<TokenId> {
    let ids = reference.ints("model.tokens").into_iter();
    ids.map(|t| TokenId(u32::try_from(t).unwrap())).collect()
}

/// The logits of `tokens` fed to a new sequence a chunk of `chunks` tokens at a time.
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

/// The bits of the logits of the reference's tokens fed one at a time.
static ALONE: LazyLock<Vec<u32>> = LazyLock::new(|| {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config()).unwrap();
    let logits = logits(&model, &tokens(&Reference::open("model.gguf")), &[1; 20]);
    logits.into_iter().map(f32::to_bits).collect()
});

#[test]
fn logits_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let model = Model::load(tiny.gguf(), tiny.config()).unwrap();
    let reference = Reference::open("model.gguf");
    // Chunks of one and of several tokens, some ending inside a group, one longer than the window.
    let logits = logits(&model, &tokens(&reference), &[1, 3, 5, 11]);
    let want = reference.floats("model.logits");
    // Rounding gathers over the eight layers and the head.
    assert_close(&logits, &want, 4e-6, "logits");
    let likeliest = |logits: &[f32]| -> Vec<usize> {
        let rows = logits.chunks_exact(model.vocab());
        rows.map(|row| {
            (0..row.len())
                .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                .unwrap()
        })
        .collect()
    };
    assert_eq!(likeliest(&logits), likeliest(&want));
}

proptest! {
    // Each case runs twenty tokens through the whole model.
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// However a sequence is cut into chunks, each token gets the logits it gets fed alone.
    #[test]
    fn chunks_give_the_logits_of_single_tokens(cuts in proptest::collection::vec(1_usize..20, 0..6)) {
        let tiny = Reference::open("tiny.gguf");
        let model = Model::load(tiny.gguf(), tiny.config()).unwrap();
        let tokens = tokens(&Reference::open("model.gguf"));
        let mut cuts = cuts;
        cuts.extend([0, 20]);
        cuts.sort_unstable();
        cuts.dedup();
        let chunks: Vec<usize> = cuts.windows(2).map(|w| w[1] - w[0]).collect();
        let chunked: Vec<u32> = logits(&model, &tokens, &chunks).into_iter().map(f32::to_bits).collect();
        prop_assert_eq!(&chunked, &*ALONE);
    }
}
