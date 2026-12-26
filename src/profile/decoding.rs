//! How the model decodes its answer to a question that every profile asks.

use crate::drafting::DraftTook;
use crate::experts::Planning;
use crate::gpu::GpuError;
use crate::logits::Needs;
use crate::model::Drafting;
use crate::openai::{Content, Message, Thinking};
use crate::prompt::{Prompt, PromptError, Prompter};
use crate::replay::ready::Ready;
use crate::replay::{Logits, Replay, greedy, replay};
use crate::stats::{Milliseconds, Took};
use crate::tokens::{TokenCount, TokenId};
use serde::Serialize;

/// The question, which takes any model more than [`ANSWER`] tokens to answer.
const QUESTION: &str = "Explain in detail how the memory of a computer is organised, from registers and caches to main \
                        memory and disks, and what makes a program use each of them well.";

/// The tokens of the answer, enough for experts to settle where an answer's steps have them.
const ANSWER: TokenCount = TokenCount(128);

/// How often the answer is replayed with drafts and without, to tell the times' spread.
const REPLAYS: usize = 2;

/// The answer and the times of its replays.
#[derive(Debug, Serialize)]
pub(super) struct Decoding {
    prompt_tokens: TokenCount,
    /// The model's greedy answer, which every replay goes on with, to have the same picks elsewhere.
    answer: Vec<TokenId>,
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

/// The times of a replay.
#[derive(Debug, Serialize)]
struct Replayed {
    prompt_milliseconds: Milliseconds,
    /// Of each of the answer's tokens, next to nothing where it is a draft that was read.
    step_milliseconds: Vec<Milliseconds>,
    /// How many of the answer's first tokens were the greedy picks again.
    greedy_tokens: TokenCount,
    /// The passes with drafts, the drafts that they read and those of them that were the answer's.
    draft_steps: usize,
    drafted: usize,
    drafts_kept: usize,
}

impl From<&Replay> for Replayed {
    fn from(replay: &Replay) -> Self {
        Self {
            prompt_milliseconds: replay.prompt.into(),
            step_milliseconds: (replay.steps.iter()).map(|step| step.time.into()).collect(),
            greedy_tokens: replay.greedy,
            draft_steps: replay.drafts.steps,
            drafted: replay.drafts.drafted,
            drafts_kept: replay.drafts.kept,
        }
    }
}

/// The question as `prompter` writes it.
pub(super) fn question(prompter: &Prompter) -> Result<Prompt, PromptError> {
    let asking = Message::User {
        name: None,
        content: Content::Text(QUESTION.to_owned()),
    };
    prompter.prompt(&[asking], &[], Thinking::Off)
}

/// Times all ways that passes had to choose from and that are yet to be timed, as a server does between answers.
fn time_ways(ready: Ready) -> Result<(), GpuError> {
    for gpu in ready.gpus {
        while gpu.time_tiles()? || gpu.time_products()? {}
    }
    while ready.model.time_order()? || ready.model.time_reads()? {}
    Ok(())
}

impl Decoding {
    /// The model that is `ready` answering `prompt`, [`REPLAYS`] times without drafts and then as often with its own.
    pub(super) fn of(ready: Ready, prompt: &Prompt) -> Result<Told, GpuError> {
        let (model, places) = (ready.model, ready.model.places());
        places.answers();
        let answer = greedy(model, &prompt.tokens, ANSWER);
        let run = |drafting: Option<&Drafting>| {
            let (mut replays, mut took) = (Vec::new(), None);
            for _ in 0..REPLAYS {
                time_ways(ready)?;
                let form = ready.prompter.form();
                let needs = Logits::Read(Needs::Greedy);
                let replayed = replay(model, drafting, prompt, form, &answer, needs)?;
                replays.push(Replayed::from(&replayed));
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
        time_ways(ready)?;
        Ok(Told {
            decoding: Self {
                prompt_tokens: TokenCount::of(prompt.tokens.len()),
                answer,
                runs: [alone].into_iter().chain(drafted).collect(),
            },
            sampling,
            drafting: drafting.flatten(),
        })
    }
}
