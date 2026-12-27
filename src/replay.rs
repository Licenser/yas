//! A fixed answer fed through a model one token at a time, as the server decodes it, and timed, so
//! that setups compared on it decode the same tokens.

pub mod ready;
#[cfg(test)]
mod tests;

use crate::drafting::{DraftCounts, DraftTook, Pass};
use crate::engine::Conversation;
use crate::gpu::{Gpu, GpuError};
use crate::logits::{self, Needs};
use crate::model::{Drafting, Model};
use crate::payoff::Phase;
use crate::probes;
use crate::prompt::Prompt;
use crate::prompt::form::Form;
use crate::sampler;
use crate::threads::waits::CoreWaits;
use crate::tokens::{TokenCount, TokenId};
use std::fmt;
use std::time::{Duration, Instant};

/// A step that feeds one token of an answer.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// What the answer does after the token.
    pub phase: Phase,
    /// How long the step took, next to nothing where the token is a draft that was read.
    pub time: Duration,
}

/// The times a replay of an answer took, and how often the model's own pick was the answer's.
#[derive(Clone, Debug)]
pub struct Replay {
    /// Reading the prompt.
    pub prompt: Duration,
    /// Each answer token's step.
    pub steps: Vec<Step>,
    /// Steps whose greedy pick is the answer's token.
    pub agreed: TokenCount,
    /// How many of the answer's first tokens are the model's greedy answer.
    pub greedy: TokenCount,
    /// The drafts read and kept.
    pub drafts: DraftCounts,
    /// The passes of an answer with drafts, each of a step's token and of the drafts kept after it.
    pub passes: Vec<Pass>,
    /// What making the drafts took, where there were a few.
    pub drafting: Option<DraftTook>,
    /// How long this thread waited for its core in the prompt's read, then in each step, where the system tells.
    pub waits: Option<Vec<Duration>>,
    /// When the replay hashed them, a hash of the logits after the prompt, then after each step.
    pub hashes: Vec<Hash>,
}

/// A hash of the bits of logits, the same from every build of yas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hash(u64);

impl Hash {
    /// The hash of `logits`.
    #[must_use]
    pub fn of(logits: &[f32]) -> Self {
        Self::mixed(logits.iter().map(|logit| u64::from(logit.to_bits())))
    }

    /// One hash of all of `hashes` in their order.
    #[must_use]
    pub fn all(hashes: &[Self]) -> Self {
        Self::mixed(hashes.iter().map(|hash| hash.0))
    }

    /// FNV-1a over `words`, as it is written down and so stays the same.
    fn mixed(words: impl Iterator<Item = u64>) -> Self {
        Self(words.fold(0xcbf2_9ce4_8422_2325, |hash, word| {
            (hash ^ word).wrapping_mul(0x0100_0000_01b3)
        }))
    }
}

impl fmt::Display for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Whether a replay hashes the logits, between the timed passes.
#[derive(Clone, Copy, Debug)]
pub enum Logits<'a> {
    /// Has the model give them all and hashes them once these GPUs finished all their work, copies of experts
    /// included. A differing hash counts only where one card holds every expert: elsewhere a step takes a plan once made.
    Hash(&'a [Gpu]),
    /// Has the model give what a sampler needs of them.
    Read(Needs),
}

/// The model's greedy answer to `prompt`, `count` tokens long, past any end of text.
///
/// # Panics
///
/// As [`Model::forward`], and when the GPU cannot run a pass.
#[must_use]
pub fn greedy(model: &Model, prompt: &[TokenId], count: TokenCount) -> Vec<TokenId> {
    let mut sequence = model.sequence();
    let mut next = |tokens: &[TokenId]| {
        (model.forward(tokens, &mut sequence))
            .unwrap_or_else(|err| panic!("the GPU cannot run the pass: {err}"))
    };
    let mut logits = next(prompt);
    let mut answer = Vec::new();
    while answer.len() < count.0 as usize {
        let token = sampler::greedy(&logits);
        answer.push(token);
        if answer.len() < count.0 as usize {
            logits = next(&[token]);
        }
    }
    answer
}

/// Replays `answer` behind `prompt` in a new conversation as a server's answer, timing each step.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
///
/// # Panics
///
/// As [`Model::forward`].
pub fn replay(
    model: &Model,
    drafting: Option<&Drafting>,
    prompt: &Prompt,
    form: &Form,
    answer: &[TokenId],
    logits: Logits,
) -> Result<Replay, GpuError> {
    replay_with(model, drafting, prompt, form, answer, logits, || Ok(()))
}

/// As [`replay`], with `after` done after the prompt's read and after each step, outside of their times.
///
/// # Errors
///
/// As [`replay`], and those of `after`.
///
/// # Panics
///
/// As [`Model::forward`].
pub fn replay_with(
    model: &Model,
    drafting: Option<&Drafting>,
    prompt: &Prompt,
    form: &Form,
    answer: &[TokenId],
    logits: Logits,
    mut after: impl FnMut() -> Result<(), GpuError>,
) -> Result<Replay, GpuError> {
    let needs = match logits {
        Logits::Hash(_) => Needs::All,
        Logits::Read(needs) => needs,
    };
    let mut hashes = Vec::new();
    let mut note = |of: &logits::Logits| {
        if let Logits::Hash(gpus) = logits {
            gpus.iter().try_for_each(Gpu::synchronize)?;
            hashes.push(Hash::of(of.all()));
        }
        after()
    };
    let mut conversation = Conversation::new(model, drafting.map(Drafting::fresh));
    let (_, marks) = conversation.resume(&prompt.tokens, &prompt.users, model, form);
    model.places().answers();
    let mut stage = form.start(&prompt.tokens);
    let mut gave = None;
    // TODO: tell the waits of the crew's threads too, which hold a pass up where the CPU runs experts.
    let mut core = CoreWaits::of_this_thread();
    let mut waits = core.as_ref().map(|_| Vec::with_capacity(1 + answer.len()));
    // The model learns what steps take from when their logits came, as it does while it serves.
    let mut feed = |conversation: &mut Conversation<'_, '_>, tokens: &[TokenId], phase| {
        model.places().logits_given(gave);
        core.as_mut().map(CoreWaits::since);
        let start = Instant::now();
        let logits = conversation.feed(tokens, phase, needs, model, &marks)?;
        let end = Instant::now();
        if let (Some(core), Some(waits)) = (&mut core, &mut waits) {
            waits.push(core.since());
        }
        gave = Some(end);
        Ok::<_, GpuError>((logits, end - start))
    };
    let (mut last, read) = feed(&mut conversation, &prompt.tokens, stage.phase())?;
    note(&last)?;
    let (mut steps, mut agreed) = (Vec::with_capacity(answer.len()), 0);
    let mut passes: Vec<Pass> = Vec::new();
    let mut greedy = None;
    for &token in answer {
        if last.greedy() == token {
            agreed += 1;
        } else {
            greedy.get_or_insert(steps.len());
        }
        stage = form.after(stage, token);
        let phase = stage.phase();
        let (logits, time) = feed(&mut conversation, &[token], phase)?;
        last = logits;
        steps.push(Step { phase, time });
        if let Some(pass) = conversation.pass() {
            // A draft kept is of the pass before, which is told anew with it.
            if pass.kept > 0 {
                passes.pop();
            }
            passes.push(pass);
        }
        note(&last)?;
    }
    let drafts = conversation.settle(model, DraftCounts::default())?;
    let greedy = u32::try_from(greedy.unwrap_or(steps.len())).unwrap_or(u32::MAX);
    Ok(Replay {
        prompt: read,
        steps,
        agreed: TokenCount(agreed),
        greedy: TokenCount(greedy),
        drafts,
        passes,
        drafting: conversation.drafting(),
        waits,
        hashes,
    })
}

/// Reads `prompt` as [`replay`] does, then has every token of `answer` begin a step, whose drafts are read
/// and then taken back: a tracer sees what drafting from each token would give.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
///
/// # Panics
///
/// As [`Model::forward`].
pub fn draft_everywhere(
    model: &Model,
    drafting: Option<&Drafting>,
    prompt: &Prompt,
    form: &Form,
    answer: &[TokenId],
) -> Result<DraftCounts, GpuError> {
    let mut conversation = Conversation::new(model, drafting.map(Drafting::fresh));
    let (_, marks) = conversation.resume(&prompt.tokens, &prompt.users, model, form);
    model.places().answers();
    let mut stage = form.start(&prompt.tokens);
    probes::answer_start(TokenCount::of(prompt.tokens.len()));
    conversation.feed(&prompt.tokens, stage.phase(), Needs::All, model, &marks)?;
    let mut drafts = DraftCounts::default();
    for &token in answer {
        stage = form.after(stage, token);
        conversation.feed(&[token], stage.phase(), Needs::All, model, &marks)?;
        drafts = conversation.settle(model, DraftCounts::default())?;
    }
    probes::answer_done();
    Ok(drafts)
}

/// `tokens` as bytes, each a little-endian u32.
#[must_use]
pub fn to_bytes(tokens: &[TokenId]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| token.0.to_le_bytes())
        .collect()
}

/// The tokens [`to_bytes`] wrote into `bytes`, none when they are not whole tokens.
#[must_use]
pub fn from_bytes(bytes: &[u8]) -> Option<Vec<TokenId>> {
    let (tokens, rest) = bytes.as_chunks::<4>();
    rest.is_empty().then(|| {
        (tokens.iter())
            .map(|token| TokenId(u32::from_le_bytes(*token)))
            .collect()
    })
}
