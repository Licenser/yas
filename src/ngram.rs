//! Hashes the n-grams that end at each token into rows of a table, as models that look up
//! n-gram embeddings do (DeepSeek-V4.1's engram, Qwen4's per-layer embedding).

#[cfg(test)]
mod tests;

use crate::tokens::TokenId;

/// The tables that turn n-grams into rows of each hashed layer's table.
#[derive(Clone, Debug)]
pub struct HashTables {
    /// Each token's id among the tokens that normalize alike; tokens stand for themselves without.
    pub token_map: Option<Vec<u32>>,
    /// Per hashed layer, a multiplier per token of the longest n-gram.
    pub multipliers: Vec<i64>,
    /// Per hashed layer, n-gram length and head: how many rows its range holds.
    pub primes: Vec<i64>,
    /// Per hashed layer, n-gram length and head: the first row of its range.
    pub offsets: Vec<i64>,
}

/// What the n-grams read where a token has no token before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Before {
    /// This token, at each position before the sequence.
    Pad(TokenId),
    /// This token, at each position before the sequence and before each of its occurrences.
    Cut(TokenId),
}

/// How a model hashes its n-grams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramRules {
    /// The longest n-gram hashed; each position hashes the 2-grams up to it.
    pub max_ngram: usize,
    /// Hash heads per n-gram length.
    pub heads: usize,
    pub before: Before,
}

/// Hashes the n-grams that end at each token into the rows each hashed layer reads.
#[derive(Debug)]
pub struct NgramHash {
    tables: HashTables,
    /// The id that stands in for tokens before the sequence starts, and whether it cuts.
    before: i64,
    cuts: bool,
    max_ngram: usize,
    heads: usize,
    layers: usize,
}

/// The ids of a sequence's last tokens, oldest first, as far back as the longest n-gram reaches.
#[derive(Clone, Debug, Default)]
pub struct Lookback(pub(crate) Vec<i64>);

/// The rows each hashed layer reads for a chunk's tokens.
#[derive(Clone, Debug)]
pub struct Hashes {
    /// Per hashed layer, per token, a row per n-gram length and head.
    rows: Vec<usize>,
    tokens: usize,
    cols: usize,
}

impl Hashes {
    /// The rows hashed layer `index` reads, [`Hashes::cols`] per token.
    #[must_use]
    pub fn layer(&self, index: usize) -> &[usize] {
        let width = self.tokens * self.cols;
        &self.rows[index * width..(index + 1) * width]
    }

    /// How many tokens the rows are of.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// How many rows a token reads in each hashed layer.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }
}

impl NgramHash {
    /// A hasher over `tables`, by `rules`.
    ///
    /// # Panics
    ///
    /// When the tables do not fit `rules` or each other.
    #[must_use]
    pub fn new(tables: HashTables, rules: &NgramRules) -> Self {
        let max_ngram = rules.max_ngram;
        let layers = tables.multipliers.len() / max_ngram;
        let cols = (max_ngram - 1) * rules.heads;
        assert!(
            layers > 0 && tables.multipliers.len() == layers * max_ngram,
            "multipliers"
        );
        assert_eq!(tables.primes.len(), layers * cols, "primes");
        assert_eq!(tables.offsets.len(), layers * cols, "offsets");
        assert!(tables.primes.iter().all(|p| *p > 0), "primes");
        assert!(tables.offsets.iter().all(|o| *o >= 0), "offsets");
        let (token, cuts) = match rules.before {
            Before::Pad(token) => (token, false),
            Before::Cut(token) => (token, true),
        };
        let before = Self::id(tables.token_map.as_deref(), token);
        Self {
            tables,
            before,
            cuts,
            max_ngram,
            heads: rules.heads,
            layers,
        }
    }

    /// The id `token` hashes as.
    fn id(token_map: Option<&[u32]>, token: TokenId) -> i64 {
        i64::from(token_map.map_or(token.0, |map| map[token.0 as usize]))
    }

    /// How many layers the hash gives rows for.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// The longest n-gram hashed.
    #[must_use]
    pub fn max_ngram(&self) -> usize {
        self.max_ngram
    }

    /// How many rows hashed layer `index`'s table needs to hold every row its hashes reach.
    ///
    /// # Panics
    ///
    /// When `index` is not one of the tables' hashed layers.
    #[must_use]
    pub fn reach(&self, index: usize) -> usize {
        let cols = (self.max_ngram - 1) * self.heads;
        let primes = &self.tables.primes[index * cols..][..cols];
        let offsets = &self.tables.offsets[index * cols..][..cols];
        let ends = primes
            .iter()
            .zip(offsets)
            .map(|(p, o)| p.saturating_add(*o));
        usize::try_from(ends.max().unwrap_or(0)).expect("rows are non-negative")
    }

    /// Moves `lookback` on past `tokens`, as [`NgramHash::hash`] does.
    ///
    /// # Panics
    ///
    /// When a token is outside the vocabulary.
    pub fn follow(&self, tokens: &[TokenId], lookback: &mut Lookback) {
        for token in tokens {
            let id = Self::id(self.tables.token_map.as_deref(), *token);
            self.push(lookback, id);
        }
    }

    /// Adds `id` to `lookback` as the newest, keeping the ids of the longest n-gram's earlier
    /// tokens.
    fn push(&self, lookback: &mut Lookback, id: i64) {
        lookback.0.push(id);
        if lookback.0.len() == self.max_ngram {
            lookback.0.remove(0);
        }
    }

    /// The rows of the n-grams that end at each of `tokens`, which follow those in `lookback`;
    /// the tokens join `lookback`.
    ///
    /// # Panics
    ///
    /// When a token is outside the vocabulary.
    #[must_use]
    pub fn hash(&self, tokens: &[TokenId], lookback: &mut Lookback) -> Hashes {
        let cols = (self.max_ngram - 1) * self.heads;
        let mut rows = vec![0; self.layers * tokens.len() * cols];
        let mut ngram = vec![0; self.max_ngram];
        for (t, token) in tokens.iter().enumerate() {
            ngram[0] = Self::id(self.tables.token_map.as_deref(), *token);
            let earlier = &lookback.0;
            let mut cut = false;
            for (back, id) in ngram.iter_mut().enumerate().skip(1) {
                let held = earlier.len().checked_sub(back).map(|i| earlier[i]);
                cut |= self.cuts && held.is_none_or(|held| held == self.before);
                *id = held.filter(|_| !cut).unwrap_or(self.before);
            }
            for layer in 0..self.layers {
                let out = (layer * tokens.len() + t) * cols;
                self.rows_of(layer, &ngram, &mut rows[out..out + cols]);
            }
            self.push(lookback, ngram[0]);
        }
        Hashes {
            rows,
            tokens: tokens.len(),
            cols,
        }
    }

    /// The rows hashed layer `layer` reads for `ngram`, the ids of a token and of those before
    /// it, newest first: per n-gram length, a row per head.
    fn rows_of(&self, layer: usize, ngram: &[i64], out: &mut [usize]) {
        let cols = out.len();
        let multipliers = &self.tables.multipliers[layer * self.max_ngram..][..self.max_ngram];
        let primes = &self.tables.primes[layer * cols..][..cols];
        let offsets = &self.tables.offsets[layer * cols..][..cols];
        let per_length = out
            .chunks_exact_mut(self.heads)
            .zip(primes.chunks_exact(self.heads))
            .zip(offsets.chunks_exact(self.heads));
        let mut rolling = ngram[0].wrapping_mul(multipliers[0]);
        for (((out, primes), offsets), (id, multiplier)) in
            per_length.zip(ngram.iter().zip(multipliers).skip(1))
        {
            // Each token further back makes `rolling` the hash of an n-gram one longer.
            rolling ^= id.wrapping_mul(*multiplier);
            for ((row, prime), offset) in out.iter_mut().zip(primes).zip(offsets) {
                *row = usize::try_from(rolling.rem_euclid(*prime) + offset)
                    .expect("rows are non-negative");
            }
        }
    }
}
