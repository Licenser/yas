//! What a way that changes a model's numbers costs of its answers. The model reads fixed texts as answers of its own,
//! once as it is and once each way, and the chances that it gives the tokens at each place are held side by side.

#[cfg(test)]
mod tests;

use crate::gpu::GpuError;
use crate::logits::{Logits, Needs};
use crate::model::{Drafting, Model};
use crate::openai::{Content, Message, Thinking};
use crate::prompt::form::Form;
use crate::prompt::{Prompt, PromptError, Prompter};
use crate::replay::{self, replay_with};
use crate::sampler;
use crate::stats::MsPerToken;
use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokens::{TokenCount, TokenId};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;

/// Texts of the kinds that answers are made of: a program, a story and an explanation.
const TEXTS: [&str; 3] = [
    include_str!("losses/texts/code.txt"),
    include_str!("losses/texts/novel.txt"),
    include_str!("losses/texts/technical.txt"),
];

/// The bytes of a text that its prompt shows.
const SHOWN: usize = 600;

/// The most tokens of a text that are read as an answer.
const ANSWER: usize = 256;

/// The likeliest tokens of a place whose chances are kept each, as those of a whole vocabulary would fill memory.
const LIKELIEST: usize = 256;

/// An amount of surprise: a token whose chance is `e` times smaller has one nat more.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Nats(pub f64);

impl fmt::Display for Nats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.3} nats", self.0)
    }
}

/// A mean over tokens, with its standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mean {
    pub nats: Nats,
    pub error: Nats,
}

impl Mean {
    /// That of `each` token's nats.
    fn of(each: &[f64]) -> Self {
        let count = f64::from(TokenCount::of(each.len()).0);
        let mean = each.iter().sum::<f64>() / count;
        let squares: f64 = each.iter().map(|nats| (nats - mean).powi(2)).sum();
        Self {
            nats: Nats(mean),
            error: Nats((squares / (count - 1.0) / count).sqrt()),
        }
    }
}

/// What turns the logits of a place into the logarithms of chances.
#[derive(Clone, Copy, Debug)]
struct Norm {
    most: f32,
    sum: f64,
}

impl Norm {
    fn of(logits: &[f32]) -> Self {
        let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let chances = logits.iter().map(|logit| f64::from(logit - most).exp());
        let sum = chances.sum::<f64>().ln();
        Self { most, sum }
    }

    /// The logarithm of the chance of a token of `logit`.
    fn ln(self, logit: f32) -> f64 {
        f64::from(logit - self.most) - self.sum
    }
}

/// The chances that a model gives the tokens of a place: the logarithm of each of the likeliest's, and that of all
/// others together.
#[derive(Clone, Debug)]
struct Chances {
    likeliest: Vec<(TokenId, f64)>,
    others: f64,
}

impl Chances {
    /// Those that `logits` give, with the `kept` likeliest tokens each by itself.
    fn of(logits: &[f32], kept: usize) -> Self {
        let mut likeliest = Vec::new();
        sampler::likeliest(logits, f32::NEG_INFINITY, kept, &mut likeliest);
        let norm = Norm::of(logits);
        let likeliest: Vec<_> = (likeliest.into_iter())
            .map(|(logit, id)| (TokenId(id), norm.ln(logit)))
            .collect();
        let others = others(likeliest.iter().map(|(_, ln)| *ln));
        Self { likeliest, others }
    }

    /// How much more a token drawn from these chances surprises a model that gives `logits`: their divergence as far
    /// as the tokens kept tell it, which is never more than the whole.
    fn apart(&self, logits: &[f32]) -> f64 {
        let norm = Norm::of(logits);
        let there = |token: TokenId| norm.ln(logits[token.0 as usize]);
        let theirs = others(self.likeliest.iter().map(|&(token, _)| there(token)));
        let each = self.likeliest.iter().map(|&(token, ln)| (ln, there(token)));
        each.chain([(self.others, theirs)])
            .filter(|(ln, _)| *ln > f64::NEG_INFINITY)
            .map(|(ln, theirs)| ln.exp() * (ln - theirs))
            .sum()
    }
}

/// The logarithm of the chance that is left beside those of `each`.
fn others(each: impl Iterator<Item = f64>) -> f64 {
    let left = 1.0 - each.map(f64::exp).sum::<f64>();
    // Rounding can take the sum of all chances past 1.
    left.max(f64::EPSILON).ln()
}

/// A text that a model reads as its own answer to a prompt.
#[derive(Debug)]
pub struct Text {
    prompt: Prompt,
    answer: Vec<TokenId>,
}

/// Why the texts cannot be read by a model.
#[derive(Debug, thiserror::Error)]
pub enum TextError {
    #[error("the model cannot be asked to go on with a text: {0}")]
    Prompt(#[from] PromptError),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
}

impl Text {
    /// yas's own texts, as answers to prompts that `prompter` writes.
    ///
    /// # Errors
    ///
    /// [`TextError`] when the model takes no such prompt.
    pub fn all(prompter: &Prompter, tokenizer: &Tokenizer) -> Result<Vec<Self>, TextError> {
        let read = |text: &str| {
            let (shown, rest) = text.split_at(text.floor_char_boundary(SHOWN));
            let asking = Message::User {
                name: None,
                content: Content::Text(format!(
                    "Continue this text exactly where it stops. Write only the text.\n\n{shown}"
                )),
            };
            let mut answer = tokenizer.encode(rest)?;
            answer.truncate(ANSWER);
            let prompt = prompter.prompt(&[asking], &[], Thinking::Off)?;
            Ok(Self { prompt, answer })
        };
        TEXTS.into_iter().map(read).collect()
    }
}

/// A model that reads texts as its answers, with drafts where it answers with them.
#[derive(Clone, Copy)]
pub struct Reader<'r, 'm, 'a> {
    pub model: &'r Model<'a>,
    pub drafting: Option<&'r Drafting<'m, 'a>>,
    pub form: &'r Form,
    pub texts: &'r [Text],
}

impl Reader<'_, '_, '_> {
    /// Reads all texts, with `see` shown the logits of each of their tokens' places and the token; gives the time that
    /// a token took.
    fn read(&self, mut see: impl FnMut(&[f32], TokenId)) -> Result<MsPerToken, GpuError> {
        let (mut took, mut tokens) = (Duration::ZERO, 0);
        for text in self.texts {
            let mut answer = text.answer.iter();
            let seen = |logits: &Logits| {
                if let Some(&token) = answer.next() {
                    see(logits.all(), token);
                }
                Ok(())
            };
            let needs = replay::Logits::Read(Needs::All);
            let (model, drafting) = (self.model, self.drafting);
            let replay = replay_with(
                model,
                drafting,
                &text.prompt,
                self.form,
                &text.answer,
                needs,
                seen,
            )?;
            model.places().end_read();
            took += replay.steps.iter().map(|step| step.time).sum::<Duration>();
            tokens += text.answer.len();
        }
        let tokens = f64::from(TokenCount::of(tokens).0);
        Ok(MsPerToken(took.as_secs_f64() * 1e3 / tokens))
    }

    /// Reads all texts with the model as it is, for other readings to be held against.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn reference(&self) -> Result<Reference, GpuError> {
        let mut places = Vec::new();
        self.read(|logits, token| {
            let surprise = -Norm::of(logits).ln(logits[token.0 as usize]);
            places.push((Chances::of(logits, LIKELIEST), surprise));
        })?;
        Ok(Reference(places))
    }

    /// Reads all texts with the model as it is now, and holds what it foresees against `reference`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn against(&self, reference: &Reference) -> Result<Reading, GpuError> {
        let mut places = reference.0.iter();
        let (mut apart, mut texts) = (Vec::new(), Vec::new());
        let pace = self.read(|logits, token| {
            let (chances, surprise) = places.next().expect("the same texts");
            apart.push(chances.apart(logits));
            texts.push(-Norm::of(logits).ln(logits[token.0 as usize]) - surprise);
        })?;
        Ok(Reading {
            pace,
            apart: Mean::of(&apart),
            texts: Mean::of(&texts),
        })
    }
}

/// What a model as it is foresees at each token of all texts: the chances it gives, and how much the token surprises it.
#[derive(Clone, Debug)]
pub struct Reference(Vec<(Chances, f64)>);

/// A reading of all texts, held against the reference.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub pace: MsPerToken,
    /// How much more the tokens that the model as it is would write surprise it now.
    pub apart: Mean,
    /// How much more the tokens of the texts surprise it.
    pub texts: Mean,
}
