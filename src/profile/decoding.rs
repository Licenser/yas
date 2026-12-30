//! How the model decodes its answers to questions that every profile asks.

use super::clocks::{self, OnGpu};
use crate::drafting::{DraftTook, Pass};
use crate::experts::Planning;
use crate::gpu::{GpuError, Watch};
use crate::logits::Needs;
use crate::model::Drafting;
use crate::openai::{Content, Message, Thinking};
use crate::prompt::{Prompt, PromptError, Prompter};
use crate::replay::ready::Ready;
use crate::replay::{Logits, Replay, Step, greedy, replay_with};
use crate::stats::{Milliseconds, Took};
use crate::tokens::{TokenCount, TokenId};
use serde::Serialize;
use std::time::Instant;

/// A question by what its answer is like, as drafts hit differently in each. Any model takes more than [`ANSWER`] tokens
/// to answer it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Question {
    /// Prose behind a short prompt.
    Prose,
    /// A program behind a short prompt.
    Code,
    /// Quotes from the long text in its prompt, with prose between them.
    Quotes,
}

impl Question {
    pub(super) const ALL: [Self; 3] = [Self::Prose, Self::Code, Self::Quotes];

    fn text(self) -> String {
        match self {
            Self::Prose => "Explain in detail how the memory of a computer is organised, from registers and caches to \
                            main memory and disks, and what makes a program use each of them well."
                .to_owned(),
            Self::Code => "Write a program in Rust that reads a text file and prints its twenty most frequent words \
                           with how often each occurs, with unit tests. Answer with the code alone."
                .to_owned(),
            Self::Quotes => format!(
                "Go through this licence section by section: quote each section word for word, then say in one \
                 sentence what it means.\n\n{}",
                include_str!("../../LICENSE-APACHE")
            ),
        }
    }

    /// The question as `prompter` writes it.
    pub(super) fn prompt(self, prompter: &Prompter) -> Result<Prompt, PromptError> {
        let asking = Message::User {
            name: None,
            content: Content::Text(self.text()),
        };
        prompter.prompt(&[asking], &[], Thinking::Off)
    }
}

/// The tokens of the answer, enough for experts to settle where an answer's steps have them.
const ANSWER: TokenCount = TokenCount(128);

/// How often an answer or a prompt is replayed with drafts and without, to tell the times' spread.
pub(super) const REPLAYS: usize = 2;

/// The answer and the times of its replays.
#[derive(Debug, Serialize)]
pub(super) struct Decoding {
    question: Question,
    prompt_tokens: TokenCount,
    /// The model's greedy answer, which every replay goes on with, to have the same picks elsewhere.
    pub(super) answer: Vec<TokenId>,
    runs: Vec<Run>,
}

/// What a run of replays tells beside its times.
pub(super) struct Told {
    pub(super) decoding: Decoding,
    /// What followed the logits of steps without drafts.
    pub(super) sampling: Option<Took>,
    /// What making drafts took.
    pub(super) drafting: Option<DraftTook>,
}

/// Replays with drafts, or without.
#[derive(Debug, Serialize)]
struct Run {
    drafts: bool,
    replays: Vec<Replayed>,
    /// The plan that the last one's steps went by, and what they waited for.
    plan: Option<Planning>,
}

/// How long the engine's thread waited in a replay's read of the prompt, then in each step, as something else ran on
/// its core; none where the system does not tell.
pub(super) type Waits = Option<Vec<Milliseconds>>;

pub(super) fn waits(replay: &Replay) -> Waits {
    let waits = replay.waits.as_ref()?;
    Some(waits.iter().map(|&wait| wait.into()).collect())
}

/// The times of a replay.
#[derive(Debug, Serialize)]
struct Replayed {
    prompt_milliseconds: Milliseconds,
    /// The GPUs' clocks and power during the prompt's read, then during all steps.
    prompt_clocks: Vec<OnGpu>,
    step_clocks: Vec<OnGpu>,
    /// Of each of the answer's tokens, next to nothing where it is a draft that was read.
    step_milliseconds: Vec<Milliseconds>,
    core_wait_milliseconds: Waits,
    /// How many of the answer's first tokens were the greedy picks again.
    greedy_tokens: TokenCount,
    /// The passes with drafts, the drafts that they read and those of them that were the answer's.
    draft_steps: usize,
    drafted: usize,
    drafts_kept: usize,
    passes: Vec<Drafted>,
}

/// A pass with drafts.
#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Drafted {
    /// All of its step, with taking back the drafts passed over before it.
    pub(super) milliseconds: Milliseconds,
    first_draft_milliseconds: Milliseconds,
    further_drafts_milliseconds: Milliseconds,
    /// The model reading the token and the drafts.
    model_milliseconds: Milliseconds,
    /// The chance of each draft that the drafter scored, that it and all before it hit.
    chances: Vec<f32>,
    /// The drafts read, those of them that were copied from the text, and those that were the answer's.
    read: usize,
    copied: usize,
    pub(super) kept: usize,
}

impl Drafted {
    /// The `passes` that `steps` fell into.
    pub(super) fn all(passes: &[Pass], steps: &[Step]) -> Vec<Self> {
        let mut at = 0;
        let told = |pass: &Pass| {
            let step = steps[at].time;
            at += 1 + pass.kept;
            Self {
                milliseconds: step.into(),
                first_draft_milliseconds: pass.first.into(),
                further_drafts_milliseconds: pass.further.into(),
                model_milliseconds: pass.time.saturating_sub(pass.first + pass.further).into(),
                chances: pass.chances.clone(),
                read: pass.read,
                copied: pass.copied,
                kept: pass.kept,
            }
        };
        passes.iter().map(told).collect()
    }
}

impl Replayed {
    /// What `replay` took, whose prompt's read and last step ended at `ends`, with what `watch` saw of the GPUs.
    fn of(replay: &Replay, ends: (Instant, Instant), watch: &Watch) -> Self {
        let steps = replay.steps.iter().map(|step| step.time).sum();
        Self {
            prompt_milliseconds: replay.prompt.into(),
            prompt_clocks: clocks::told(watch, ends.0, replay.prompt),
            step_clocks: clocks::told(watch, ends.1, steps),
            step_milliseconds: (replay.steps.iter()).map(|step| step.time.into()).collect(),
            core_wait_milliseconds: waits(replay),
            greedy_tokens: replay.greedy,
            draft_steps: replay.drafts.steps,
            drafted: replay.drafts.drafted,
            drafts_kept: replay.drafts.kept,
            passes: Drafted::all(&replay.passes, &replay.steps),
        }
    }
}

impl Decoding {
    /// Whether a conversation of `context` tokens holds `prompt` and its answer.
    pub(super) fn fits(prompt: &Prompt, context: TokenCount) -> bool {
        TokenCount::of(prompt.tokens.len()).0 + ANSWER.0 <= context.0
    }

    /// The model that is `ready` answering `question`, whose prompt is `prompt`, [`REPLAYS`] times without drafts and
    /// then as often with its own.
    pub(super) fn of(
        ready: Ready,
        watch: &Watch,
        question: Question,
        prompt: &Prompt,
    ) -> Result<Told, GpuError> {
        let (model, places) = (ready.model, ready.model.places());
        places.answers();
        let answer = greedy(model, &prompt.tokens, ANSWER);
        let run = |drafting: Option<&Drafting>| {
            let (mut replays, mut took) = (Vec::new(), None);
            for _ in 0..REPLAYS {
                ready.time_ways()?;
                let form = ready.prompter.form();
                let needs = Logits::Read(Needs::Greedy);
                let mut ends = None;
                let ended = |_: &_| {
                    let now = Instant::now();
                    ends.get_or_insert((now, now)).1 = now;
                    Ok(())
                };
                let replayed = replay_with(model, drafting, prompt, form, &answer, needs, ended)?;
                let ends = ends.expect("the read ended");
                replays.push(Replayed::of(&replayed, ends, watch));
                took = replayed.drafting.or(took);
            }
            let run = Run {
                drafts: drafting.is_some(),
                replays,
                plan: places.planning(),
            };
            Ok::<_, GpuError>((run, took))
        };
        let (alone, _) = run(None)?;
        let sampling = places.sampling();
        let drafted = ready.drafting.map(|drafting| run(Some(drafting)));
        let (drafted, drafting) = drafted.transpose()?.unzip();
        ready.time_ways()?;
        Ok(Told {
            decoding: Self {
                question,
                prompt_tokens: TokenCount::of(prompt.tokens.len()),
                answer,
                runs: [alone].into_iter().chain(drafted).collect(),
            },
            sampling,
            drafting: drafting.flatten(),
        })
    }
}
