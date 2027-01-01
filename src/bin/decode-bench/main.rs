//! Times a model decoding one fixed answer as the server would, so setups decode the same tokens.
//! With `--ab` one process times versions A and B of the code, as [`yas::variant`] switches them.

#[cfg(test)]
mod tests;

use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;
use std::{fs, io};
use tracing_subscriber::EnvFilter;
use yas::cli::{self, ChosenError, ModelOptions};
use yas::config::Kept;
use yas::gpu::{Gpu, GpuError};
use yas::logits::Needs;
use yas::model::load::LoadError;
use yas::model::{Drafting, Model};
use yas::openai::{Content, Message, Thinking};
use yas::payoff::{Chooser, Phase, Plan};
use yas::prompt::{Prompt, PromptError, Prompter};
use yas::replay::ready::{Opening, OpeningError, Ready};
use yas::replay::{
    Hash, Logits, Replay, Step, draft_everywhere, from_bytes, greedy, replay, to_bytes,
};
use yas::tokens::{TokenCount, TokenId};
use yas::variant::{self, Variant};

/// Times a model decoding one fixed answer to a prompt, loaded and run as the server does.
#[derive(Debug, Parser)]
struct Cli {
    /// The name of an installed model, or a model's file, its first part when it is split.
    #[arg(long, env = "YAS_MODEL")]
    model: PathBuf,
    #[command(flatten)]
    options: ModelOptions,
    /// A file whose text is the user's message.
    #[arg(long)]
    prompt: PathBuf,
    /// Has the model reason before it answers, whose steps are then timed apart.
    #[arg(long)]
    thinking: bool,
    /// The answer's tokens, written greedily first when the file is missing.
    #[arg(long)]
    answer: PathBuf,
    /// How many tokens a greedy answer holds.
    #[arg(long, default_value_t = 128)]
    tokens: u32,
    /// How many times the answer is replayed; with `--ab`, how many pairs of replays.
    #[arg(long, default_value_t = 4)]
    repeat: usize,
    /// Has the model give the logits that a request with this `top_k` needs, 0 for all of them, in
    /// place of those of one at temperature 0.
    #[arg(long)]
    top_k: Option<usize>,
    /// Prints a hash of the logits after the prompt and after all steps of a replay of its own, to
    /// compare builds by: a differing hash counts only where one card holds every expert.
    #[arg(long)]
    hash: bool,
    /// Keeps what it times of the GPUs' kernels in this file, as the settings do, and starts with what is there.
    #[arg(long)]
    times: Option<PathBuf>,
    /// Runs the GPUs' kernels as before any was timed, and times none.
    #[arg(long, conflicts_with = "times")]
    as_begun: bool,
    /// Decodes the answer once, drafting from every token as far as the drafter goes, for
    /// `tools/trace/picks.bt` to record what each choice of drafts would have met.
    #[arg(long, conflicts_with = "ab")]
    record: bool,
    /// Times versions A and B of the code in turn, after comparing their logits, whose difference
    /// counts only where one card holds every expert.
    #[arg(long)]
    ab: bool,
}

/// Why the benchmark did not run.
#[derive(Debug, thiserror::Error)]
enum BenchError {
    #[error(transparent)]
    Opening(#[from] OpeningError),
    #[error(transparent)]
    Chosen(#[from] ChosenError),
    #[error(transparent)]
    Model(#[from] LoadError),
    #[error("cannot give the prompt to the model: {0}")]
    Prompt(#[from] PromptError),
    #[error("the GPU cannot finish its work: {0}")]
    Gpu(#[from] GpuError),
    #[error("cannot use {path}: {source}")]
    File {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{0} does not hold whole tokens")]
    Answer(PathBuf),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(io::stderr)
        .init();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!("{err}");
            ExitCode::FAILURE
        }
    }
}

/// What the replays share: the model, the GPUs it runs on, the prompt and the answer.
struct Bench<'m, 'r, 'a> {
    ready: Ready<'r, 'a>,
    model: &'m Model<'a>,
    gpus: &'m [Gpu],
    prompter: &'m Prompter,
    as_begun: bool,
    prompt: &'m Prompt,
    answer: &'m [TokenId],
    needs: Needs,
    repeats: usize,
}

/// Loads and readies the model as the server does, then replays the answer and prints its speeds.
fn run(cli: &Cli) -> Result<(), BenchError> {
    let chosen = (cli.options).choose(&cli.model, cli::installed().as_ref())?;
    let (asked, template) = (chosen.options.asked(), chosen.options.chat_template());
    let mut opening = Opening::open(&chosen.path, asked, template)?;
    if let Some(times) = &cli.times {
        opening = opening.keeping(Kept::open(times.clone()));
    }
    let text = String::from_utf8_lossy(&read(&cli.prompt)?).into_owned();
    let asking = Message::User {
        name: None,
        content: Content::Text(text),
    };
    let thinking = Thinking::from(cli.thinking);
    let prompt = opening.prompter().prompt(&[asking], &[], thinking)?;
    let chooser = if cli.record {
        Chooser::Always(Plan::Count(usize::MAX))
    } else {
        Chooser::default()
    };
    opening.with(chooser, |ready| bench(cli, ready, &prompt))?
}

/// Replays the answer to `prompt` with the model that is `ready`, and prints its speeds.
fn bench(cli: &Cli, ready: Ready, prompt: &Prompt) -> Result<(), BenchError> {
    let Ready {
        model,
        gpus,
        prompter,
        drafting,
        ..
    } = ready;
    let answer = answer(cli, model, &prompt.tokens)?;
    let bench = Bench {
        ready,
        as_begun: cli.as_begun,
        model,
        gpus,
        prompter,
        prompt,
        answer: &answer,
        needs: match cli.top_k {
            None => Needs::Greedy,
            Some(0) => Needs::All,
            Some(top_k) => Needs::Likeliest(top_k),
        },
        repeats: cli.repeat,
    };
    if cli.ab {
        return bench.compare(drafting);
    }
    if cli.record {
        let form = prompter.form();
        let drafts = draft_everywhere(model, drafting, prompt, form, &answer)?;
        println!(
            "recorded {} tokens and {} drafts",
            answer.len(),
            drafts.drafted
        );
        return Ok(());
    }
    bench.time("", None, cli.hash)?;
    if drafting.is_some() {
        bench.time(" with drafts", drafting, cli.hash)?;
    }
    Ok(())
}

/// The bytes of the file at `path`.
fn read(path: &Path) -> Result<Vec<u8>, BenchError> {
    fs::read(path).map_err(|source| BenchError::File {
        path: path.to_owned(),
        source,
    })
}

/// The answer in the file `cli` names, which first gets the greedy answer of `model` to `prompt`
/// when it is missing.
fn answer(cli: &Cli, model: &Model, prompt: &[TokenId]) -> Result<Vec<TokenId>, BenchError> {
    let path = &cli.answer;
    let unusable = |source| BenchError::File {
        path: path.clone(),
        source,
    };
    match fs::read(path) {
        Ok(bytes) => from_bytes(&bytes).ok_or_else(|| BenchError::Answer(path.clone())),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            // The greedy answer's steps move experts by plans, as a server's answer does.
            model.places().answers();
            let answer = greedy(model, prompt, TokenCount(cli.tokens));
            fs::write(path, to_bytes(&answer)).map_err(unusable)?;
            println!("wrote a greedy answer of {} tokens", answer.len());
            Ok(answer)
        }
        Err(source) => Err(unusable(source)),
    }
}

impl Bench<'_, '_, '_> {
    /// The answer decoded with the drafts of `drafting`, if any, its logits hashed or not, after what the engine
    /// times of the model between answers.
    fn replay(&self, drafting: Option<&Drafting>, logits: Logits) -> Result<Replay, BenchError> {
        if !self.as_begun {
            self.ready.time_ways()?;
        }
        let form = self.prompter.form();
        Ok(replay(
            self.model,
            drafting,
            self.prompt,
            form,
            self.answer,
            logits,
        )?)
    }

    /// Times the answer decoded with the drafts of `drafting`, if any, and prints its speeds, the
    /// drafts read, where the greedy answer parts from it, and then where asked a hash of the logits, for the
    /// decoding that `with` names.
    fn time(&self, with: &str, drafting: Option<&Drafting>, hash: bool) -> Result<(), BenchError> {
        let mut replays = Vec::new();
        for repeat in 1..=self.repeats {
            let replayed = self.replay(drafting, Logits::Read(self.needs))?;
            println!(
                "repeat {repeat}{with}: prompt of {} tokens at {:.1} tok/s in {:.1} ms; decode of {} tokens at {}, {}",
                self.prompt.tokens.len(),
                speed(self.prompt.tokens.len(), replayed.prompt),
                1000.0 * replayed.prompt.as_secs_f64(),
                replayed.steps.len(),
                pace(&replayed.steps),
                tally(std::slice::from_ref(&replayed)),
            );
            replays.push(replayed);
        }
        let steps: Vec<Step> = replays.iter().flat_map(|r| &r.steps).copied().collect();
        if let Some(last) = replays.last() {
            println!(
                "mean{with}: decode at {}, {}",
                pace(&steps),
                tally(&replays)
            );
            match last.greedy.0 as usize {
                all if all == self.answer.len() => {
                    println!("greedy{with}: the answer's {all} tokens");
                }
                at => println!("greedy{with}: parts from the answer at token {at}"),
            }
        }
        if hash {
            let hashes = self.replay(drafting, Logits::Hash(self.gpus))?.hashes;
            println!(
                "logits{with}: {} after the prompt, {} after it and {} steps",
                hashes[0],
                Hash::all(&hashes),
                hashes.len() - 1,
            );
        }
        Ok(())
    }

    /// Times versions A and B of the code on the same answer, a pair of replays a repeat, with the drafts of `drafting` too
    /// where given, after replays of A, B and A again that compare their logits after the prompt and after every step.
    fn compare(&self, drafting: Option<&Drafting>) -> Result<(), BenchError> {
        let mut hashes = Vec::new();
        for variant in [Variant::A, Variant::B, Variant::A] {
            variant::set(variant);
            hashes.push(self.replay(None, Logits::Hash(self.gpus))?.hashes);
        }
        let differ = |a: &[Hash], b: &[Hash]| match a.iter().zip(b).position(|(a, b)| a != b) {
            None => "the same after the prompt and every step".to_owned(),
            Some(0) => "first differ after the prompt".to_owned(),
            Some(step) => format!("first differ after step {step}"),
        };
        println!(
            "logits: B against A {}; A against A {}",
            differ(&hashes[0], &hashes[1]),
            differ(&hashes[0], &hashes[2]),
        );
        self.compare_speeds("", None)?;
        if drafting.is_some() {
            // The first drafted replay of a load is slower than those after it.
            self.replay(drafting, Logits::Read(self.needs))?;
            self.compare_speeds(" with drafts", drafting)?;
        }
        variant::set(Variant::A);
        Ok(())
    }

    /// Times both versions in turn with the drafts of `drafting`, if any, which `with` names.
    fn compare_speeds(&self, with: &str, drafting: Option<&Drafting>) -> Result<(), BenchError> {
        let mut timed = Vec::new();
        for (repeat, variant) in variant::alternating(self.repeats).enumerate() {
            variant::set(variant);
            let replayed = self.replay(drafting, Logits::Read(self.needs))?;
            let read = speed(self.prompt.tokens.len(), replayed.prompt);
            let ms = per_token(&replayed.steps);
            let agreed = replayed.agreed.0;
            println!(
                "repeat {} {variant:?}{with}: prompt at {read:.1} tok/s, decode at {ms:.2} ms a token, {agreed} picks agreeing",
                repeat + 1
            );
            timed.push((variant, read, ms));
        }
        let prompts: Vec<_> = timed
            .iter()
            .map(|&(variant, read, _)| (variant, read))
            .collect();
        summary(&format!("prompt{with}"), "tok/s", &prompts);
        let decodes: Vec<_> = timed
            .iter()
            .map(|&(variant, _, ms)| (variant, ms))
            .collect();
        summary(&format!("decode{with}"), "ms a token", &decodes);
        Ok(())
    }
}

/// How fast `steps` decode, and the reasoning and the text apart where they hold both.
fn pace(steps: &[Step]) -> String {
    let told = |steps: &[Step]| {
        let ms = per_token(steps);
        format!("{ms:.2} ms a token ({:.1} tok/s)", 1000.0 / ms)
    };
    let of = |phase: Phase| -> Vec<Step> {
        let of = steps.iter().filter(|step| step.phase == phase);
        of.copied().collect()
    };
    let (reasoning, text) = (of(Phase::Thinking), of(Phase::Answer));
    if reasoning.is_empty() || text.is_empty() {
        return told(steps);
    }
    format!(
        "{}, {} of reasoning at {} and {} of text at {}",
        told(steps),
        reasoning.len(),
        told(&reasoning),
        text.len(),
        told(&text)
    )
}

/// What the steps of `replays` came to, on average: the picks that were the answer's tokens, and the
/// drafts where they read any.
fn tally(replays: &[Replay]) -> String {
    let mean = |of: fn(&Replay) -> usize| {
        let sum: usize = replays.iter().map(of).sum();
        sum as f64 / replays.len().max(1) as f64
    };
    let agreed = mean(|replayed| replayed.agreed.0 as usize);
    let drafts = if replays.iter().any(|replayed| replayed.drafts.steps > 0) {
        format!(
            " in {:.1} steps, {:.1} drafted, {:.1} kept",
            mean(|replayed| replayed.drafts.steps),
            mean(|replayed| replayed.drafts.drafted),
            mean(|replayed| replayed.drafts.kept),
        )
    } else {
        String::new()
    };
    format!("{agreed:.1} picks agreeing{drafts}")
}

/// Prints the means of A and B in `timed`, and the median of B less A over its pairs, in `unit`.
fn summary(what: &str, unit: &str, timed: &[(Variant, f64)]) {
    let mean = |of: Variant| {
        let values: Vec<f64> = (timed.iter())
            .filter(|(variant, _)| *variant == of)
            .map(|(_, value)| *value)
            .collect();
        values.iter().sum::<f64>() / values.len().max(1) as f64
    };
    let mut differences = paired(timed);
    let (low, high) = (differences.iter())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &d| {
            (low.min(d), high.max(d))
        });
    let pairs = differences.len();
    if let Some(middle) = median(&mut differences) {
        println!(
            "{what}: A {:.2}, B {:.2} {unit}; B - A {middle:+.2} {unit}, the median of {pairs} pairs ({low:+.2} to {high:+.2})",
            mean(Variant::A),
            mean(Variant::B),
        );
    }
}

/// Tokens a second, for `tokens` read in `took`.
fn speed(tokens: usize, took: Duration) -> f64 {
    tokens as f64 / took.as_secs_f64()
}

/// Milliseconds a step of `steps`, on average.
fn per_token(steps: &[Step]) -> f64 {
    let decode: f64 = steps.iter().map(|step| step.time.as_secs_f64()).sum();
    1000.0 * decode / steps.len() as f64
}

/// B's value less A's, for each pair of `timed` as [`variant::alternating`] ordered them.
fn paired(timed: &[(Variant, f64)]) -> Vec<f64> {
    (timed.as_chunks::<2>().0.iter())
        .map(|pair| match *pair {
            [(Variant::A, a), (Variant::B, b)] | [(Variant::B, b), (Variant::A, a)] => b - a,
            _ => panic!("a pair holds A and B"),
        })
        .collect()
}

/// The middle of `values`, the mean of the two middle ones when their count is even; none when
/// there are none.
fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    match values.len() {
        0 => None,
        n if n % 2 == 1 => Some(values[half]),
        _ => Some(f64::midpoint(values[half - 1], values[half])),
    }
}
