//! How the model reads prompts, from short to long.

use super::clocks::{self, OnGpu};
use super::decoding::{REPLAYS, Waits, waits};
use crate::gpu::{GpuError, Watch};
use crate::logits::Needs;
use crate::prompt::Prompt;
use crate::replay::ready::Ready;
use crate::replay::{Logits, replay_with};
use crate::stats::Milliseconds;
use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokens::{TokenCount, TokenId};
use serde::Serialize;
use std::iter;
use std::time::{Duration, Instant};

/// What the prompts are the start of: the licence first, which stays the same between versions of yas, and then code
/// for the long ones.
const TEXTS: [&str; 9] = [
    include_str!("../../LICENSE-APACHE"),
    include_str!("../../gui/stats.js"),
    include_str!("../../gui/experts.js"),
    include_str!("../../gui/chat.js"),
    include_str!("../../gui/glados.js"),
    include_str!("../../gui/charts.js"),
    include_str!("../../gui/catalog.js"),
    include_str!("../../gui/models.js"),
    include_str!("../../gui/app.js"),
];

/// The shortest prompt; each one after it is twice as long.
const SHORTEST: TokenCount = TokenCount(16);

/// The longest that one read should take, by what the last one took.
const LONGEST: Duration = Duration::from_secs(3);

/// The steps after each read without drafts, which attend to all of it.
const STEPS: usize = 4;

/// The reads of prompts of one length, each in a new conversation.
#[derive(Debug, Serialize)]
pub(super) struct Reads {
    pub(super) tokens: TokenCount,
    /// Whether the network that drafts read the prompts too.
    drafts: bool,
    milliseconds: Vec<Milliseconds>,
    /// The GPUs' clocks and power during every read.
    clocks: Vec<Vec<OnGpu>>,
    /// The steps of a token each after every read.
    step_milliseconds: Vec<Vec<Milliseconds>>,
    core_wait_milliseconds: Vec<Waits>,
}

/// The tokens of [`TEXTS`], after the one that starts a sentence where `tokenizer` has one.
pub(super) fn text(tokenizer: &Tokenizer) -> Result<Vec<TokenId>, TokenizerError> {
    let tokens = tokenizer.encode(&TEXTS.concat())?;
    Ok(tokenizer.bos().into_iter().chain(tokens).collect())
}

/// The length after `tokens`, the reads of which took up to `took`; none where it would pass `most` or [`LONGEST`].
pub(super) fn next(tokens: TokenCount, took: Duration, most: TokenCount) -> Option<TokenCount> {
    let next = TokenCount(tokens.0.checked_mul(2)?);
    (next <= most && took * 2 <= LONGEST).then_some(next)
}

/// The prompt of the first `tokens` of `text`, which starts anew at its end, and the tokens of the steps after it.
pub(super) fn prompt(text: &[TokenId], tokens: TokenCount) -> (Prompt, Vec<TokenId>) {
    let mut text = text.iter().copied().cycle();
    let prompt = Prompt {
        text: String::new(),
        tokens: text.by_ref().take(tokens.0 as usize).collect(),
        users: Vec::new(),
    };
    (prompt, text.take(STEPS).collect())
}

impl Reads {
    /// The model that is `ready` reading more and more of `text`.
    pub(super) fn of(ready: Ready, watch: &Watch, text: &[TokenId]) -> Result<Vec<Self>, GpuError> {
        let steps = u32::try_from(STEPS).expect("a few steps");
        let most = TokenCount(ready.model.context().0.saturating_sub(steps));
        let mut all = Vec::new();
        let mut length = (SHORTEST <= most).then_some(SHORTEST);
        while let Some(tokens) = length {
            let mut took = Duration::ZERO;
            for drafts in iter::once(false).chain(ready.drafting.map(|_| true)) {
                let (one, longest) = Self::one(ready, watch, text, tokens, drafts)?;
                took = took.max(longest);
                all.push(one);
            }
            length = next(tokens, took, most);
        }
        Ok(all)
    }

    /// The reads of the first `tokens` of `text`, with the network that drafts or without, and the longest of them.
    fn one(
        ready: Ready,
        watch: &Watch,
        text: &[TokenId],
        tokens: TokenCount,
        drafts: bool,
    ) -> Result<(Self, Duration), GpuError> {
        let (prompt, mut after) = prompt(text, tokens);
        if drafts {
            after.clear();
        }
        let mut longest = Duration::ZERO;
        let mut timed = Self {
            tokens,
            drafts,
            milliseconds: Vec::new(),
            clocks: Vec::new(),
            step_milliseconds: Vec::new(),
            core_wait_milliseconds: Vec::new(),
        };
        for _ in 0..REPLAYS {
            ready.time_ways()?;
            let drafting = ready.drafting.filter(|_| drafts);
            let form = ready.prompter.form();
            let needs = Logits::Read(Needs::Greedy);
            let mut read = None;
            let ended = || {
                read.get_or_insert_with(Instant::now);
                Ok(())
            };
            let replayed = replay_with(ready.model, drafting, &prompt, form, &after, needs, ended)?;
            ready.model.places().end_read();
            longest = longest.max(replayed.prompt);
            timed.milliseconds.push(replayed.prompt.into());
            let read = read.expect("the read ended");
            (timed.clocks).push(clocks::told(watch, read, replayed.prompt));
            timed.core_wait_milliseconds.push(waits(&replayed));
            if !drafts {
                let steps = replayed.steps.iter().map(|step| step.time.into());
                timed.step_milliseconds.push(steps.collect());
            }
        }
        Ok((timed, longest))
    }
}
