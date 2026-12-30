//! What each kernel takes of the read of a prompt and of the steps after it.

use super::{clocks, reading};
use crate::gpu::{During, Gpu, GpuError, Ordinal, Streams, Watch};
use crate::logits::Needs;
use crate::prompt::Prompt;
use crate::replay::ready::Ready;
use crate::replay::{Logits, Step, replay_with};
use crate::stats::Milliseconds;
use crate::tokens::{TokenCount, TokenId};
use serde::Serialize;
use std::time::{Duration, Instant};

/// What the GPUs did in passes of a conversation. Timing their work holds passes up: one kernel starts after another.
#[derive(Debug, Serialize)]
pub(super) struct Passes {
    prompt_tokens: TokenCount,
    part: Part,
    drafts: bool,
    /// How many tokens they read: of the prompt, or of the answer, the drafts among them.
    tokens: TokenCount,
    /// What the passes took as the host saw them.
    milliseconds: Milliseconds,
    gpus: Vec<OnGpu>,
}

/// The part of a conversation that passes are of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Part {
    /// The read of the prompt.
    Read,
    /// The step after the read.
    FirstStep,
    /// The steps after that one.
    Steps,
}

/// What a GPU did.
#[derive(Debug, Serialize)]
struct OnGpu {
    gpu: Ordinal,
    /// Its clocks and power meanwhile.
    clocks: During,
    #[serde(flatten)]
    streams: Streams,
}

/// Every pass of the `answer` to `question`, without drafts and with them, then the read of the first tokens of `text`
/// for each of `lengths`, and the steps after the longest.
pub(super) fn passes(
    ready: Ready,
    watch: &Watch,
    (question, answer): (&Prompt, &[TokenId]),
    text: &[TokenId],
    lengths: &[TokenCount],
) -> Result<Vec<Passes>, GpuError> {
    let time_work = |on: bool| ready.gpus.iter().for_each(|gpu| gpu.time_work(on));
    time_work(true);
    let mut all = timed(ready, watch, question, answer, false)?;
    if ready.drafting.is_some() {
        all.extend(timed(ready, watch, question, answer, true)?);
    }
    for &tokens in lengths {
        let (prompt, after) = reading::prompt(text, tokens);
        let longest = lengths.last() == Some(&tokens);
        let of = timed(
            ready,
            watch,
            &prompt,
            if longest { &after } else { &[] },
            false,
        )?;
        all.extend(of);
    }
    time_work(false);
    Ok(all)
}

/// The passes of a replay of `answer` behind `prompt`, by their part.
fn timed(
    ready: Ready,
    watch: &Watch,
    prompt: &Prompt,
    answer: &[TokenId],
    drafts: bool,
) -> Result<Vec<Passes>, GpuError> {
    let drafting = ready.drafting.filter(|_| drafts);
    let (mut did, mut fed) = (Vec::new(), 0);
    let after = |_: &_| {
        if let Some(part) = Part::ended(fed, answer.len()) {
            let end = Instant::now();
            let worked = ready.gpus.iter().map(Gpu::take_worked);
            did.push((part, end, worked.collect::<Result<Vec<_>, _>>()?));
        }
        fed += 1;
        Ok(())
    };
    let form = ready.prompter.form();
    let needs = Logits::Read(Needs::Greedy);
    let replay = replay_with(ready.model, drafting, prompt, form, answer, needs, after)?;
    ready.model.places().end_read();
    let steps = |steps: &[Step]| (steps.len(), steps.iter().map(|step| step.time).sum());
    let told = |(part, end, worked): (_, Instant, Vec<Streams>)| {
        let (tokens, time): (_, Duration) = match part {
            Part::Read => (prompt.tokens.len(), replay.prompt),
            Part::FirstStep => steps(&replay.steps[..1]),
            Part::Steps => steps(&replay.steps[1..]),
        };
        let clocks = watch.during(&clocks::span(end, time)).into_iter();
        let on_gpu = |((gpu, clocks), streams)| OnGpu {
            gpu,
            clocks,
            streams,
        };
        Passes {
            prompt_tokens: TokenCount::of(prompt.tokens.len()),
            part,
            drafts,
            tokens: TokenCount::of(tokens),
            milliseconds: time.into(),
            gpus: clocks.zip(worked).map(on_gpu).collect(),
        }
    };
    Ok(did.into_iter().map(told).collect())
}

impl Part {
    /// The part that ends once `fed` of the `answer` tokens behind a prompt are read.
    pub(super) fn ended(fed: usize, answer: usize) -> Option<Self> {
        match fed {
            0 => Some(Self::Read),
            1 => Some(Self::FirstStep),
            _ => (fed == answer).then_some(Self::Steps),
        }
    }
}
