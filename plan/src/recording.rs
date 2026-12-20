//! Picks recorded from a model that ran, for the simulator to play back instead of drawing its own.

#[cfg(test)]
mod tests;

use crate::model::Model;
use crate::units::{Cycle, ExpertId, ExpertIndex, Layer, Tokens};
use thiserror::Error;

/// The experts that each token of some answers picked in each layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Recording {
    /// The layers of each token.
    layers: usize,
    /// The picks of each token's layers, token by token.
    picks: Vec<Vec<ExpertIndex>>,
}

/// What makes a recording unusable.
#[derive(Debug, Error, PartialEq)]
pub enum RecordingError {
    #[error("no answer's tokens are in it")]
    Empty,
    #[error("line {0} is no answer, pass or pick")]
    Line(usize),
    #[error("{0} is no expert of the model")]
    Unknown(ExpertId),
    #[error("token {} picks {got} experts in layer {}, which is not what the model picks", .token.0, .layer.0)]
    Picks {
        token: Cycle,
        layer: Layer,
        got: usize,
    },
}

/// What a line of a recording tells.
enum Line {
    /// An answer starts or is done.
    Answer,
    /// A pass of so many tokens starts.
    Pass(u32),
    Pick(ExpertId),
}

impl Line {
    fn of(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let number = |word: &str| word.parse::<u32>().ok();
        match words[..] {
            ["answer", prompt] => number(prompt).map(|_| Self::Answer),
            ["done"] => Some(Self::Answer),
            ["pass", tokens, position] => number(position).and(number(tokens)).map(Self::Pass),
            [layer, expert, tokens] => {
                let expert = ExpertId::new(number(layer)?, number(expert)?);
                number(tokens).map(|_| Self::Pick(expert))
            }
            _ => None,
        }
    }
}

impl Recording {
    /// Reads what `tools/trace/picks.bt` wrote of answers by `model`, from the first answer on. The
    /// passes of several tokens, which read prompts, are left out.
    pub fn parse(text: &str, model: &Model) -> Result<Self, RecordingError> {
        let layers = model.layers.0 as usize;
        let mut picks: Vec<Vec<ExpertIndex>> = Vec::new();
        // Whether the pass is one of a single token.
        let mut single = false;
        let lines = (1..).zip(text.lines());
        let lines = lines.filter(|(_, line)| !line.is_empty());
        for (number, line) in lines.skip_while(|(_, line)| !line.starts_with("answer ")) {
            match Line::of(line).ok_or(RecordingError::Line(number))? {
                Line::Answer => single = false,
                Line::Pass(tokens) => {
                    single = tokens == 1;
                    if single {
                        picks.resize(picks.len() + layers, Vec::new());
                    }
                }
                Line::Pick(expert) if !model.shape().has(expert) => {
                    return Err(RecordingError::Unknown(expert));
                }
                Line::Pick(expert) if single => {
                    let token = picks.len() - layers;
                    picks[token + expert.layer.0 as usize].push(expert.index);
                }
                Line::Pick(_) => {}
            }
        }
        if picks.is_empty() {
            return Err(RecordingError::Empty);
        }
        let wrong = |picks: &Vec<ExpertIndex>| picks.len() != model.picks.0 as usize;
        if let Some(at) = picks.iter().position(wrong) {
            return Err(RecordingError::Picks {
                token: Cycle((at / layers) as u32),
                layer: Layer((at % layers) as u32),
                got: picks[at].len(),
            });
        }
        Ok(Self { layers, picks })
    }

    /// How many tokens it has.
    pub fn tokens(&self) -> Tokens {
        Tokens((self.picks.len() / self.layers) as u32)
    }

    /// The experts that the token of `cycle` picked in `layer`.
    pub fn picks(&self, cycle: Cycle, layer: Layer) -> &[ExpertIndex] {
        &self.picks[cycle.0 as usize * self.layers + layer.0 as usize]
    }
}
