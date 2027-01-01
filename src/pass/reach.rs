//! Which tokens of a pass each layer has to run: those whose output the caller or the next layer
//! reads, and those that leave what later passes read.

#[cfg(test)]
mod tests;

/// The tokens of a forward whose output is read after the last layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    Last,
    Each,
}

impl Rows {
    /// Those read after the last layer: `each` one's by the caller, or by a next-token layer that `drafts` from them.
    #[must_use]
    pub const fn read_after(each: bool, drafts: bool) -> Self {
        if each || drafts {
            Self::Each
        } else {
            Self::Last
        }
    }

    /// The first of these among `tokens` tokens.
    #[must_use]
    pub const fn first(self, tokens: usize) -> usize {
        match self {
            Self::Last => tokens - 1,
            Self::Each => 0,
        }
    }
}

/// The tokens that leave something in a layer's part of a sequence which a later token reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keeps {
    /// Every one.
    All,
    /// The last of so many before the one that reads.
    Window(usize),
}

/// How many of a pass's last tokens run through a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    /// Through what comes before its experts.
    pub tokens: usize,
    /// Through its experts: none where nothing reads their output.
    pub experts: usize,
}

impl Reach {
    /// Of how many tokens the rows before this layer's experts tell what the router of a later one, which runs `later`,
    /// picks: none where its experts do not run.
    #[must_use]
    pub fn foretells(self, later: Self) -> Option<usize> {
        (later.experts > 0).then_some(self.tokens)
    }
}

/// How a pass of `tokens` tokens, `ahead` more of the prompt after them, runs through layers that
/// keep `keeps`, to give the output after the last layer of the `rows` tokens of the prompt.
pub fn reaches(keeps: &[Keeps], rows: Rows, tokens: usize, ahead: usize) -> Vec<Reach> {
    let in_pass = |last: usize| last.saturating_sub(ahead).min(tokens);
    // Counted from the prompt's end: the tokens whose output is read, and how far before the end they
    // reach.
    let (mut read, mut before) = match rows {
        Rows::Last => (1, 0),
        Rows::Each => (usize::MAX, usize::MAX),
    };
    let mut reaches: Vec<Reach> = (keeps.iter().rev())
        .map(|keeps| {
            let runs = match keeps {
                Keeps::All => usize::MAX,
                Keeps::Window(window) => before.saturating_add(*window),
            };
            let tokens = in_pass(runs);
            let experts = if in_pass(read) > 0 { tokens } else { 0 };
            (read, before) = (runs, runs);
            Reach { tokens, experts }
        })
        .collect();
    reaches.reverse();
    reaches
}
