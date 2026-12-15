//! What the next-token layer has yet to read: token `p` with the trunk's streams after `p - 1`.

#[cfg(test)]
mod tests;

use crate::tokens::TokenId;

/// The positions and tokens the next-token layer has yet to read, beside the trunk's rows it keeps
/// for them: the streams after each position from `from - 1` to the trunk's last, oldest first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Behind {
    /// Position of the first token the layer has yet to read.
    from: usize,
    /// Position of the trunk's next token.
    to: usize,
    /// The tokens the trunk read from `from` on.
    tokens: Vec<TokenId>,
    /// The token the layer read ahead of the trunk, at position `to`.
    ahead: Option<TokenId>,
}

/// A read of the next-token layer: tokens from position `start` on, each with a kept row of the
/// trunk's streams in order from the first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    pub start: usize,
    pub tokens: Vec<TokenId>,
}

impl Behind {
    /// The trunk's rows it keeps: one for each position from `from - 1` to the trunk's last.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.to + 1 - self.from
    }

    /// The tokens the trunk read that the layer has yet to read.
    #[must_use]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// Takes in a pass of the trunk over `tokens` from its next position on, whose rows follow
    /// those kept. A first token the layer read ahead stays read.
    ///
    /// # Panics
    ///
    /// When the layer read ahead a token other than the pass's first.
    pub fn passed(&mut self, tokens: &[TokenId]) {
        let skip = match self.ahead.take() {
            Some(ahead) => {
                assert_eq!(tokens.first(), Some(&ahead), "the token read ahead first");
                1
            }
            None => 0,
        };
        self.tokens.extend_from_slice(&tokens[skip..]);
        self.to += tokens.len();
    }

    /// Takes the trunk back to position `to`, its rows after `to - 1` dropped.
    ///
    /// # Panics
    ///
    /// When `to` is past the trunk's next position or drops a token the layer read.
    pub fn cut(&mut self, to: usize) {
        assert!(
            to <= self.to && to >= self.from.min(self.to),
            "within what the layer has yet to read"
        );
        self.tokens.truncate(to.saturating_sub(self.from));
        self.to = to;
    }

    /// What the layer has yet to read, then `token`, the trunk's next; the layer is then ahead.
    ///
    /// # Panics
    ///
    /// When the layer has read ahead already.
    pub fn read_with(&mut self, token: TokenId) -> Read {
        assert!(self.ahead.is_none(), "a token read ahead at a time");
        let mut tokens = std::mem::take(&mut self.tokens);
        tokens.push(token);
        let start = self.from;
        self.from = self.to + 1;
        self.ahead = Some(token);
        Read { start, tokens }
    }

    /// The read of what the layer has yet to read, which pairs with every kept row but the last,
    /// which stays; none where it read ahead.
    pub fn catch_up(&mut self) -> Read {
        let start = self.from;
        self.from = self.from.max(self.to);
        Read {
            start,
            tokens: std::mem::take(&mut self.tokens),
        }
    }
}
