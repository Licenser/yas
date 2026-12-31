//! What a way that changes a model's numbers costs of its answers. The model reads fixed texts as answers of its own,
//! once as it is and once each way, and the chances that it gives the tokens at each place are held side by side.

#[cfg(test)]
mod tests;

use crate::experts::ExpertBonus;
use crate::gpu::GpuError;
use crate::logits::{Logits, Needs};
use crate::model::{Drafting, Model};
use crate::openai::{Content, Message, Thinking};
use crate::prompt::form::Form;
use crate::prompt::{Prompt, PromptError, Prompter};
use crate::replay::ready::Ready;
use crate::replay::{self, replay_with};
use crate::sampler;
use crate::stats::MsPerToken;
use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokens::{TokenCount, TokenId};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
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

/// Why a text is no limit to a loss.
#[derive(Debug, thiserror::Error)]
#[error("a loss is a number of nats from 0 up, not {0:?}")]
pub struct NatsError(String);

impl FromStr for Nats {
    type Err = NatsError;

    fn from_str(text: &str) -> Result<Self, NatsError> {
        let nats = text.parse().ok();
        let nats = nats.filter(|nats: &f64| nats.is_finite() && *nats >= 0.0);
        nats.map(Self).ok_or_else(|| NatsError(text.to_owned()))
    }
}

/// A mean over tokens, with its standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mean {
    pub nats: Nats,
    pub error: Nats,
}

impl fmt::Display for Mean {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.4} ± {:.4} nats", self.nats.0, self.error.0)
    }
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
    ///
    /// # Panics
    ///
    /// When `reference` is of fewer tokens than the texts have.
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

impl fmt::Display for Reading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { pace, apart, texts } = self;
        let pace = pace.0;
        write!(
            f,
            "{pace:.1} ms a token, {apart} from the model as it is, the texts {texts} harder"
        )
    }
}

/// The share of its time that a token must take less for a bonus to be worth what it costs.
const WORTH: f64 = 0.02;

/// The bonuses to try, from the least up.
fn steps() -> impl Iterator<Item = ExpertBonus> {
    // TODO: try smaller steps where the first one costs more than it may.
    (1..=10_u8).filter_map(|tenth| ExpertBonus::try_from(f32::from(tenth) / 10.0).ok())
}

/// A bonus that steers a model's picks, with what it costs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Steered {
    pub bonus: ExpertBonus,
    /// How much more the tokens that the model would write without it surprise the model.
    pub loss: Nats,
}

impl fmt::Display for Steered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { bonus, loss } = self;
        write!(f, "an expert bonus of {bonus}, at a loss of {loss} a token")
    }
}

/// A bonus tried on a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tried {
    pub bonus: ExpertBonus,
    pub pace: MsPerToken,
    /// How much more the tokens that the model would write without it surprise it, beyond what they do when the same
    /// is read again.
    pub loss: Nats,
}

impl From<Tried> for Steered {
    /// The loss is told to a thousandth of a nat, as readings tell no more.
    fn from(Tried { bonus, loss, .. }: Tried) -> Self {
        let loss = Nats((loss.0 * 1e3).round() / 1e3);
        Self { bonus, loss }
    }
}

/// What trying bonuses on a model came to.
#[derive(Clone, Debug, PartialEq)]
pub struct Search {
    /// The time that a token takes without a bonus.
    pub plain: MsPerToken,
    pub tried: Vec<Tried>,
    /// The last whose loss is within the limit and that was worth it, if any was.
    pub best: Option<Tried>,
}

impl Search {
    /// Has `read` read all texts with each of `bonuses` until one costs more than `most` or is not worth it after the one
    /// before, beside a `plain` reading without any.
    fn run<E>(
        plain: &Reading,
        most: Nats,
        bonuses: impl IntoIterator<Item = ExpertBonus>,
        mut read: impl FnMut(ExpertBonus) -> Result<Reading, E>,
    ) -> Result<Self, E> {
        let (mut tried, mut best) = (Vec::new(), None);
        let mut before = plain.pace.0;
        for bonus in bonuses {
            let Reading { pace, apart, .. } = read(bonus)?;
            let loss = Nats((apart.nats.0 - plain.apart.nats.0).max(0.0));
            let this = Tried { bonus, pace, loss };
            tried.push(this);
            if loss > most || pace.0 >= before * (1.0 - WORTH) {
                break;
            }
            (before, best) = (pace.0, Some(this));
        }
        Ok(Self {
            plain: plain.pace,
            tried,
            best,
        })
    }

    /// Tries bonuses on the model that is `ready`, or `only` one, with a loss of up to `most`; none where the GPUs run
    /// every expert, or the model has none.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn of(
        ready: Ready,
        texts: &[Text],
        most: Nats,
        only: Option<ExpertBonus>,
    ) -> Result<Option<Self>, GpuError> {
        let places = ready.model.places();
        if !places.steerable() {
            return Ok(None);
        }
        let reader = Reader {
            model: ready.model,
            drafting: ready.drafting,
            form: ready.prompter.form(),
            texts,
        };
        let reference = reader.reference()?;
        // Timed in the second reading, which finds the texts' experts where the first one had them moved.
        let plain = reader.against(&reference)?;
        tracing::info!("the texts read again without a bonus: {plain}");
        let bonuses = only.into_iter().chain(steps().filter(|_| only.is_none()));
        let search = Self::run(&plain, most, bonuses, |bonus| {
            places.steer(Some(bonus));
            let reading = reader.against(&reference)?;
            tracing::info!("the texts read with a bonus of {bonus}: {reading}");
            Ok(reading)
        });
        places.steer(None);
        search.map(Some)
    }
}

impl fmt::Display for Search {
    /// A table of what was tried, a line each.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let speed = |pace: MsPerToken| 1e3 / pace.0;
        writeln!(f, "  bonus  tok/s  loss in nats a token")?;
        write!(f, "   none {:6.1}", speed(self.plain))?;
        for Tried { bonus, pace, loss } in &self.tried {
            let kept = self.best.is_some_and(|best| best.bonus == *bonus);
            let kept = if kept { "  kept" } else { "" };
            write!(
                f,
                "\n  {bonus:>5} {:6.1}  {:.3}{kept}",
                speed(*pace),
                loss.0
            )?;
        }
        Ok(())
    }
}
