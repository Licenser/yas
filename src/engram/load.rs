//! Reads the hash tables of an engram from a model's settings, and its rows from the table its layers share.

use super::EngramSizes;
use crate::matrix::Table;
use crate::ngram::{Before, HashTables, NgramHash, NgramRules};
use crate::settings::{ConfigError, Settings};
use crate::tensors::{TensorError, Tensors};
use crate::tokens::TokenId;

/// The table that holds every engram layer's rows, one layer's after another's, in files that keep them together.
pub(crate) const JOINT_TABLE: &str = "per_layer_token_embd.weight";

/// The sizes of the engram that the settings `read` describe.
pub(crate) fn sizes(read: &Settings) -> Result<EngramSizes, ConfigError> {
    let max_ngram = read.size("ple.ngram_size")?;
    read.check("ple.ngram_size", max_ngram >= 2, "must be at least 2")?;
    Ok(EngramSizes {
        max_ngram,
        heads: read.size("ple.heads_per_ngram")?,
        head_dim: read.size("embedding_length_per_layer_input")?,
        pad: TokenId(read.integer("engram.pad_token_id")?),
    })
}

/// How the n-grams of an engram of `sizes` hash by `tables`: `picture`'s tokens take no part, and none end at the tokens
/// `silent`.
pub(crate) fn ngram_hash(
    tables: HashTables,
    sizes: &EngramSizes,
    picture: Option<TokenId>,
    silent: Vec<TokenId>,
) -> NgramHash {
    let rules = NgramRules {
        max_ngram: sizes.max_ngram,
        heads: sizes.heads,
        before: Before::Pad(sizes.pad),
        picture,
        silent,
    };
    NgramHash::new(tables, &rules)
}

/// The hash tables that the settings `read` hold for `layers` engrams of `sizes` over a vocabulary of `vocab` tokens.
/// Their offsets run on through one table of every layer's rows; each layer's offsets here count from its own first row.
pub(crate) fn hash_tables(
    read: &Settings,
    sizes: &EngramSizes,
    layers: usize,
    vocab: usize,
) -> Result<HashTables, ConfigError> {
    let cols = sizes.cols();
    let mut offsets: Vec<i64> = read.listed(
        "ple.head_offsets",
        cols * layers,
        0,
        "first rows fit in i64",
    )?;
    for layer in offsets.chunks_exact_mut(cols) {
        let first = layer.iter().copied().min().unwrap_or(0);
        for offset in layer {
            *offset -= first;
        }
    }
    Ok(HashTables {
        token_map: Some(read.listed("engram.token_map", vocab, 0, "token ids fit in u32")?),
        multipliers: read.listed(
            "ple.layer_multipliers",
            sizes.max_ngram * layers,
            0,
            "multipliers fit in i64",
        )?,
        primes: read.listed(
            "ple.head_vocab_sizes",
            cols * layers,
            1,
            "bucket counts are positive and fit in i64",
        )?,
        offsets,
    })
}

/// The rows of `cols` floats that the engram `index` hashes to by `ngrams`, of [`JOINT_TABLE`] in `tensors`.
pub(crate) fn joint_rows<'a>(
    tensors: &Tensors<'a>,
    cols: usize,
    ngrams: &NgramHash,
    index: usize,
) -> Result<Table<'a>, TensorError> {
    let first = (0..index).map(|before| ngrams.reach(before)).sum();
    let end = first + ngrams.reach(index);
    Ok(tensors.table(JOINT_TABLE, cols, end)?.part(first..end))
}
