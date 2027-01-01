//! Tokens that several threads round, a block at a time.

use super::{BLOCK, Q8Token};
use crate::quant::{Minimums, WeightType};
use crate::tokens::TokenCount;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

/// Tokens whose blocks several threads round, each block one of them.
#[derive(Debug)]
pub struct Q8Blocks {
    kind: WeightType,
    /// The tokens, empty with room for their blocks, until the last block is rounded.
    tokens: Mutex<Vec<Q8Token>>,
    /// Where each of them keeps what it is rounded to.
    places: Vec<Places>,
    /// Whether a thread has taken each block.
    taken: Vec<AtomicBool>,
    left: AtomicUsize,
}

/// Where a token keeps its values, scales and sums.
#[derive(Clone, Copy, Debug)]
struct Places {
    values: *mut i8,
    scales: *mut f32,
    sums: *mut i16,
}

// SAFETY: only the thread that took a block writes to its places, and all are written before a read.
unsafe impl Send for Places {}
// SAFETY: as above.
unsafe impl Sync for Places {}

impl Q8Blocks {
    /// Room for `tokens` tokens of `blocks` blocks each, as [`Q8Token::of`] rounds them for `kind`.
    #[must_use]
    pub fn new(kind: WeightType, blocks: usize, tokens: TokenCount) -> Self {
        // Left unwritten, so a block's memory moves only to the core that rounds it.
        let mut tokens: Vec<Q8Token> = (0..tokens.0)
            .map(|_| Q8Token {
                values: Vec::with_capacity(blocks * BLOCK),
                scales: Vec::with_capacity(blocks),
                sums: Vec::with_capacity(blocks * block_sums(kind)),
            })
            .collect();
        let places = |token: &mut Q8Token| Places {
            values: token.values.as_mut_ptr(),
            scales: token.scales.as_mut_ptr(),
            sums: token.sums.as_mut_ptr(),
        };
        Self {
            kind,
            places: tokens.iter_mut().map(places).collect(),
            tokens: Mutex::new(tokens),
            taken: (0..blocks).map(|_| AtomicBool::new(false)).collect(),
            left: AtomicUsize::new(blocks),
        }
    }

    /// Rounds the block of every token from `x`, token after token; the last block gives them all.
    ///
    /// # Panics
    ///
    /// When the block was rounded before, or `x` is not a block of each token.
    pub fn round(&self, block: usize, x: &[f32]) -> Option<Vec<Q8Token>> {
        let (x, rest) = x.as_chunks::<BLOCK>();
        assert!(
            rest.is_empty() && x.len() == self.places.len(),
            "a block of each token"
        );
        assert!(
            !self.taken[block].swap(true, Ordering::Relaxed),
            "a block rounded once"
        );
        let block_sums = block_sums(self.kind);
        for (x, places) in x.iter().zip(&self.places) {
            let Q8Token {
                values,
                scales,
                sums,
            } = Q8Token::of(self.kind, x);
            assert_eq!(
                [values.len(), scales.len(), sums.len()],
                [BLOCK, 1, block_sums]
            );
            // SAFETY: each token has room for as many blocks as `taken`, and the block's is this
            // thread's alone.
            unsafe {
                let to = places.values.add(block * BLOCK);
                to.copy_from_nonoverlapping(values.as_ptr(), BLOCK);
                places.scales.add(block).write(scales[0]);
                let to = places.sums.add(block * block_sums);
                to.copy_from_nonoverlapping(sums.as_ptr(), block_sums);
            }
        }
        if self.left.fetch_sub(1, Ordering::AcqRel) != 1 {
            return None;
        }
        let mut tokens =
            mem::take(&mut *self.tokens.lock().unwrap_or_else(PoisonError::into_inner));
        let blocks = self.taken.len();
        for token in &mut tokens {
            // SAFETY: each block is written, once by the thread that took it, and `left` orders
            // them before this.
            unsafe {
                token.values.set_len(blocks * BLOCK);
                token.scales.set_len(blocks);
                token.sums.set_len(blocks * block_sums);
            }
        }
        Some(tokens)
    }
}

/// How many sums of a block's values a token has for rows of `kind`.
fn block_sums(kind: WeightType) -> usize {
    match kind.minimums() {
        Minimums::None => 0,
        Minimums::Of8 => BLOCK / 8,
        Minimums::Of16 | Minimums::RaisedHalves => BLOCK / 16,
        Minimums::Of32 | Minimums::Raised => BLOCK / 32,
    }
}
