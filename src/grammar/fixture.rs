//! Grammars over the test vocabulary, and models that write in them, for the tests of those who make them.

use super::{Grammar, Vocabulary};
use crate::openai::Seed;
use crate::sampler::{Sampler, Settings};
use crate::tokenizer::fixture::{TOKENIZER, tokenizer};
use crate::tokens::TokenId;
use std::sync::{Arc, LazyLock};

/// The token that ends an answer in the test vocabulary.
pub const END: TokenId = TokenId(1);

/// The test vocabulary as grammars read it.
pub static WORDS: LazyLock<Vocabulary> =
    LazyLock::new(|| Vocabulary::new(Arc::new(tokenizer()), &[END]).unwrap());

/// How many bytes of `text` a model may write in `grammar`, and whether the answer may end after them. Each of
/// its tokens is the longest of those allowed.
///
/// # Panics
///
/// When the grammar gives up.
pub fn written(grammar: &mut Grammar, text: &str) -> (usize, bool) {
    let mut at = 0;
    while at < text.len() {
        let allowed = grammar.allowed(None).unwrap();
        let fits = |token: TokenId| {
            let bytes = TOKENIZER.bytes(token).unwrap();
            let fits = !bytes.is_empty() && text.as_bytes()[at..].starts_with(bytes);
            (fits && allowed.holds(token)).then_some((bytes.len(), token))
        };
        let next = (0..TOKENIZER.count().0).map(TokenId).filter_map(fits);
        let Some((bytes, token)) = next.max_by_key(|&(bytes, _)| bytes) else {
            break;
        };
        grammar.take(token).unwrap();
        at += bytes;
    }
    (at, grammar.allowed(None).unwrap().holds(END))
}

/// What a model writes in `grammar` that picks among all allowed tokens alike, by the numbers of `seed`; none
/// where that takes more than `most` tokens.
///
/// # Panics
///
/// When the grammar gives up, or allows what is no text.
pub fn wandered(grammar: &mut Grammar, seed: i64, most: usize) -> Option<String> {
    let settings = Settings {
        seed: Some(Seed(seed)),
        ..Settings::default()
    };
    let mut sampler = Sampler::new(settings, &[]);
    let mut bytes = Vec::new();
    for _ in 0..most {
        let mut logits = vec![0.0; TOKENIZER.count().0 as usize];
        let token = sampler.pick_among(&mut logits, grammar.allowed(None).unwrap());
        if token == END {
            return Some(String::from_utf8(bytes).unwrap());
        }
        bytes.extend_from_slice(TOKENIZER.bytes(token).unwrap());
        grammar.take(token).unwrap();
    }
    None
}
