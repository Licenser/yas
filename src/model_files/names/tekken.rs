//! What Mistral's `tekken.json` leaves to be derived of its vocabulary.

use std::collections::HashMap;

/// The merges of BPE, best first, for the tokens of `texts` that are `plain`, which are in the order of
/// their ranks: every cut of a token into two others, as the lower rank of what a cut gives goes first.
pub(super) fn merges(texts: &[&str], plain: impl Fn(usize) -> bool) -> Vec<String> {
    let ranks: HashMap<&str, usize> = (texts.iter().enumerate())
        .filter(|(rank, _)| plain(*rank))
        .map(|(rank, text)| (*text, rank))
        .collect();
    let mut merges = Vec::new();
    for text in texts
        .iter()
        .enumerate()
        .filter_map(|(rank, text)| plain(rank).then_some(*text))
    {
        let cuts = text.char_indices().skip(1).map(|(at, _)| text.split_at(at));
        let mut cuts: Vec<_> = cuts
            .filter_map(|(a, b)| Some((ranks.get(a)?, ranks.get(b)?, a, b)))
            .collect();
        cuts.sort_unstable();
        merges.extend(cuts.into_iter().map(|(.., a, b)| format!("{a} {b}")));
    }
    merges
}
