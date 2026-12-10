//! Ends generated text at the first stop sequence, holding back text that may begin one.

use std::mem;

/// What the filter lets through after a piece of text.
#[derive(Debug, PartialEq, Eq)]
pub enum Passed {
    /// Text that cannot be part of a stop sequence; generation goes on.
    Text(String),
    /// The text before the first stop sequence; generation ends.
    Stopped(String),
}

/// Passes generated text through, up to the first of its stop sequences.
pub struct StopFilter {
    sequences: Vec<String>,
    held: String,
}

impl StopFilter {
    /// A filter for `sequences`; empty sequences never match.
    #[must_use]
    pub fn new(sequences: impl IntoIterator<Item = String>) -> Self {
        Self {
            sequences: sequences.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
        }
    }

    /// Takes the next piece of generated text, and lets through what is settled.
    #[must_use]
    pub fn push(&mut self, text: &str) -> Passed {
        self.held.push_str(text);
        let held = &self.held;
        // The first place a stop sequence starts, whole or cut off by the end of the text so far.
        let keep = held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| {
                let rest = &held[i..];
                (self.sequences.iter()).any(|s| s.starts_with(rest) || rest.starts_with(s.as_str()))
            })
            .unwrap_or(held.len());
        if (self.sequences.iter()).any(|s| held[keep..].starts_with(s.as_str())) {
            self.held.truncate(keep);
            return Passed::Stopped(mem::take(&mut self.held));
        }
        let kept = self.held.split_off(keep);
        Passed::Text(mem::replace(&mut self.held, kept))
    }

    /// The text held back when generation ends, up to the first stop sequence in it.
    #[must_use]
    pub fn finish(mut self) -> Passed {
        let held = &self.held;
        match (self.sequences.iter())
            .filter_map(|s| held.find(s.as_str()))
            .min()
        {
            Some(at) => {
                self.held.truncate(at);
                Passed::Stopped(self.held)
            }
            None => Passed::Text(self.held),
        }
    }
}

#[cfg(test)]
mod tests;
