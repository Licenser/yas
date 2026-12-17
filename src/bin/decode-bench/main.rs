//! Times the model decoding one fixed answer, so that setups compared decode the same tokens: the
//! model loads as the server loads it, reads a prompt, then is fed the answer a token at a time.
//! With `--ab` one process times versions A and B of the code, as [`yas::variant`] switches them.

#[cfg(test)]
mod tests;

use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;
use std::{fs, io};
use tracing_subscriber::EnvFilter;
use yas::deepseek41::config::{Config, ConfigError};
use yas::deepseek41::load::LoadError;
use yas::deepseek41::model::draft::{DraftError, Drafter, Drafting, vocabulary};
use yas::deepseek41::model::{Model, PASS, gpu_context};
use yas::drafting::Verify;
use yas::experts::profile::{Profile, ProfileError};
use yas::gguf::{Gguf, GgufError};
use yas::gpu::{Gpu, GpuError, Ordinal};
use yas::openai::{Content, Message, Thinking};
use yas::prompt::{PromptError, Prompter, PrompterError};
use yas::replay::{
    Logits, Replay, from_bytes, greedy, greedy_drafted, replay, replay_drafted, to_bytes,
};
use yas::threads::{self, ThreadsError};
use yas::tokenizer::{Tokenizer, TokenizerError};
use yas::tokens::{TokenCount, TokenId};
use yas::variant::{self, Variant};
use yas::weights::plan::Readers;

/// Times the model decoding one fixed answer to a prompt.
#[derive(Debug, Parser)]
struct Cli {
    /// The model's first GGUF file.
    #[arg(long)]
    model: PathBuf,
    /// GGUF files of tables the model looks up.
    #[arg(long, value_delimiter = ',')]
    tables: Vec<PathBuf>,
    /// CUDA ordinals of the GPUs, the first holding the weights every token needs.
    #[arg(long = "gpu", value_delimiter = ',')]
    gpus: Vec<Ordinal>,
    /// The profile that places the experts.
    #[arg(long)]
    expert_profile: Option<PathBuf>,
    /// A profile the model trades its experts toward, until it trades none, before the timing.
    #[arg(long)]
    follow: Option<PathBuf>,
    /// A file whose text is the user's message.
    #[arg(long)]
    prompt: PathBuf,
    /// The answer's tokens, written greedily first when the file is missing.
    #[arg(long)]
    answer: PathBuf,
    /// How many tokens a greedy answer holds.
    #[arg(long, default_value_t = 128)]
    tokens: u32,
    /// How many times the answer is replayed; with `--ab`, how many pairs of replays.
    #[arg(long, default_value_t = 4)]
    repeat: usize,
    /// Times versions A and B of the code in turn, after comparing their logits.
    #[arg(long)]
    ab: bool,
    /// A drafter's GGUF file: the answer is decoded with its drafts.
    #[arg(long)]
    drafter: Option<PathBuf>,
    /// The CUDA ordinal of the GPU that holds the drafter's dense weights and hot experts; the
    /// first of `--gpu` when not given.
    #[arg(long)]
    draft_card: Option<Ordinal>,
    /// The rules timed in turn after plain decoding, each telling how many drafts a step reads:
    /// fixed:<drafts>, sure:<chance from 0 to 1> or gated:<drafts kept>:<chance>.
    #[arg(long, value_delimiter = ',', default_value = Verify::DEFAULT)]
    drafts: Vec<Verify>,
}

/// Why the benchmark did not run.
#[derive(Debug, thiserror::Error)]
enum BenchError {
    #[error("cannot start the engine's threads: {0}")]
    Threads(#[from] ThreadsError),
    #[error("cannot open the model: {0}")]
    Gguf(#[from] GgufError),
    #[error("cannot read the model's configuration: {0}")]
    Config(#[from] ConfigError),
    #[error("cannot read the model's tokenizer: {0}")]
    Tokenizer(#[from] TokenizerError),
    #[error("cannot read the model's chat template: {0}")]
    Prompter(#[from] PrompterError),
    #[error("cannot give the prompt to the model: {0}")]
    Prompt(#[from] PromptError),
    #[error("the profile does not fit the model: {0}")]
    Profile(#[from] ProfileError),
    #[error("cannot open the GPU: {0}")]
    Gpu(#[from] GpuError),
    #[error("cannot load the model: {0}")]
    Load(#[from] LoadError),
    #[error("cannot use {path}: {source}")]
    File {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{0} does not hold whole tokens")]
    Answer(PathBuf),
    #[error("cannot load the drafter: {0}")]
    Draft(#[from] DraftError),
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

/// The bytes of the file at `path`.
fn read(path: &Path) -> Result<Vec<u8>, BenchError> {
    fs::read(path).map_err(|source| BenchError::File {
        path: path.to_owned(),
        source,
    })
}

/// Loads the model as the server does, then replays the answer and prints its speeds.
fn run(cli: &Cli) -> Result<(), BenchError> {
    threads::start()?;
    let mut gguf = Gguf::open(&cli.model)?;
    for tables in &cli.tables {
        gguf.add(tables)?;
    }
    let config = Config::from_metadata(gguf.metadata())?;
    let experts = config.moe.experts;
    let profile_in = |path: &Path| Ok::<_, BenchError>(Profile::from_bytes(&read(path)?, experts)?);
    let placing = cli.expert_profile.as_deref().map(profile_in).transpose()?;
    let followed = cli.follow.as_deref().map(profile_in).transpose()?;
    let tokenizer = Arc::new(Tokenizer::from_metadata(gguf.metadata())?);
    let context = gpu_context(&config, PASS);
    let prompter = Prompter::from_metadata(gguf.metadata(), tokenizer, context)?;
    let text = String::from_utf8_lossy(&read(&cli.prompt)?).into_owned();
    let prompt = prompter
        .prompt(
            &[Message::User {
                content: Content::Text(text),
            }],
            &[],
            Thinking::Off,
        )?
        .tokens;
    let gpus = match cli.gpus.as_slice() {
        [] => vec![Gpu::new(Gpu::roomiest()?)?],
        ordinals => (ordinals.iter())
            .map(|&o| Gpu::new(o))
            .collect::<Result<_, _>>()?,
    };
    // The drafter loads first, so the backbone places its experts in the room it leaves.
    let draft_gguf = cli.drafter.as_deref().map(Gguf::open).transpose()?;
    // The drafter's card is the first GPU unless named; a GPU outside `--gpu` is the drafter's.
    let shared = |ordinal: Ordinal| cli.gpus.iter().position(|o| *o == ordinal);
    let own_card = match cli.draft_card {
        Some(ordinal) if draft_gguf.is_some() && shared(ordinal).is_none() => {
            Some(Gpu::new(ordinal)?)
        }
        _ => None,
    };
    let card = own_card
        .as_ref()
        .unwrap_or(&gpus[cli.draft_card.and_then(shared).unwrap_or(0)]);
    let drafter = match &draft_gguf {
        Some(draft_gguf) => {
            let vocab = vocabulary(&gguf);
            let drafter = Drafter::load_on(draft_gguf, &config, vocab, placing.as_ref(), card)?;
            println!("drafter on GPU {}", card.ordinal());
            Some(drafter)
        }
        None => None,
    };
    let readers = Readers::default();
    let mut model = Model::load(&gguf, config, &gpus, readers, PASS, placing.as_ref())?;
    threads::keep_engine_core();
    if let Some(followed) = &followed {
        let mut traded = 0;
        while let swapped @ 1.. = model.follow(followed) {
            traded += swapped;
        }
        println!(
            "traded {traded} experts toward {}",
            cli.follow.as_deref().unwrap_or(Path::new("")).display()
        );
    }
    let answer = match fs::read(&cli.answer) {
        Ok(bytes) => from_bytes(&bytes).ok_or_else(|| BenchError::Answer(cli.answer.clone()))?,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let answer = greedy(&model, &prompt, TokenCount(cli.tokens));
            let written = fs::write(&cli.answer, to_bytes(&answer));
            written.map_err(|source| BenchError::File {
                path: cli.answer.clone(),
                source,
            })?;
            println!("wrote a greedy answer of {} tokens", answer.len());
            answer
        }
        Err(source) => {
            let path = cli.answer.clone();
            return Err(BenchError::File { path, source });
        }
    };
    if cli.ab {
        return compare(&model, &gpus, &prompt, &answer, cli.repeat);
    }
    let (mut ms, mut agreed) = (0.0, 0);
    for repeat in 1..=cli.repeat {
        let replayed = replay(&model, &prompt, &answer, Logits::Skip)?;
        let read = speed(prompt.len(), replayed.prompt);
        let per_token = per_token(&replayed);
        println!(
            "repeat {repeat}: prompt of {} tokens at {read:.1} tok/s; decode of {} tokens at {per_token:.2} ms a token ({:.1} tok/s), {} picks agreeing",
            prompt.len(),
            replayed.steps.len(),
            1000.0 / per_token,
            replayed.agreed.0,
        );
        (ms, agreed) = (ms + per_token, agreed + replayed.agreed.0);
    }
    let repeats = cli.repeat.max(1) as f64;
    println!(
        "mean: decode at {:.2} ms a token ({:.1} tok/s), {:.1} picks agreeing",
        ms / repeats,
        1000.0 * repeats / ms,
        f64::from(agreed) / repeats
    );
    for verify in drafter.iter().flat_map(|_| &cli.drafts) {
        let drafter = drafter.as_ref().expect("rules with a drafter");
        drafted(
            &model, drafter, *verify, cli.repeat, &prompt, &answer, context,
        )?;
    }
    Ok(())
}

/// Replays `answer` to `prompt` `repeats` times through `drafter`'s drafts, as many a step as
/// `verify` reads, and prints its speeds and counts, then
/// decodes greedily with drafts and tells where that answer first parts from `answer`.
fn drafted(
    model: &Model,
    drafter: &Drafter,
    verify: Verify,
    repeats: usize,
    prompt: &[TokenId],
    answer: &[TokenId],
    context: TokenCount,
) -> Result<(), BenchError> {
    let (mut ms, mut kept, mut drafts) = (0.0, 0, 0);
    for repeat in 1..=repeats {
        let mut drafting = Drafting::new(drafter, verify, context);
        let replayed = replay_drafted(model, &mut drafting, prompt, answer)?;
        let (read, per_token) = (speed(prompt.len(), replayed.prompt), per_token(&replayed));
        let counts = drafting.counts();
        println!(
            "repeat {repeat}: prompt at {read:.1} tok/s; decode of {} tokens at {per_token:.2} ms a token ({:.1} tok/s) in {} steps, {} drafted, {} kept",
            replayed.steps.len(),
            1000.0 / per_token,
            counts.steps,
            counts.drafted,
            counts.kept,
        );
        (ms, kept, drafts) = (ms + per_token, kept + counts.kept, drafts + counts.drafted);
    }
    let repeats = repeats.max(1) as f64;
    println!(
        "mean with {verify:?}: decode at {:.2} ms a token ({:.1} tok/s), {:.1} drafted, {:.1} kept",
        ms / repeats,
        1000.0 * repeats / ms,
        drafts as f64 / repeats,
        kept as f64 / repeats,
    );
    let count = TokenCount(u32::try_from(answer.len()).expect("answers fit in u32"));
    let mut drafting = Drafting::new(drafter, verify, context);
    let decoded = greedy_drafted(model, &mut drafting, prompt, count)?;
    match decoded.iter().zip(answer).position(|(a, b)| a != b) {
        None => println!("greedy with drafts: the answer's {} tokens", answer.len()),
        Some(at) => println!("greedy with drafts: parts from the answer at token {at}"),
    }
    Ok(())
}

/// Times versions A and B of the code on the same answer, `pairs` pairs of replays, after replays
/// of A, B and A again that compare their logits after the prompt and after every step.
fn compare(
    model: &Model,
    gpus: &[Gpu],
    prompt: &[TokenId],
    answer: &[TokenId],
    pairs: usize,
) -> Result<(), BenchError> {
    let mut hashes = Vec::new();
    for variant in [Variant::A, Variant::B, Variant::A] {
        variant::set(variant);
        hashes.push(replay(model, prompt, answer, Logits::Hash(gpus))?.hashes);
    }
    let differ = |a: &[u64], b: &[u64]| match a.iter().zip(b).position(|(a, b)| a != b) {
        None => "the same after the prompt and every step".to_owned(),
        Some(0) => "first differ after the prompt".to_owned(),
        Some(step) => format!("first differ after step {step}"),
    };
    println!(
        "logits: B against A {}; A against A {}",
        differ(&hashes[0], &hashes[1]),
        differ(&hashes[0], &hashes[2]),
    );
    let mut timed = Vec::new();
    for (repeat, variant) in variant::alternating(pairs).enumerate() {
        variant::set(variant);
        let replayed = replay(model, prompt, answer, Logits::Skip)?;
        let (read, ms) = (speed(prompt.len(), replayed.prompt), per_token(&replayed));
        let agreed = replayed.agreed.0;
        println!(
            "repeat {} {variant:?}: prompt at {read:.1} tok/s, decode at {ms:.2} ms a token, {agreed} picks agreeing",
            repeat + 1
        );
        timed.push((variant, read, ms));
    }
    variant::set(Variant::A);
    let prompts: Vec<_> = timed
        .iter()
        .map(|&(variant, read, _)| (variant, read))
        .collect();
    summary("prompt", "tok/s", &prompts);
    let decodes: Vec<_> = timed
        .iter()
        .map(|&(variant, _, ms)| (variant, ms))
        .collect();
    summary("decode", "ms a token", &decodes);
    Ok(())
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

/// Milliseconds a step of `replayed`, on average.
fn per_token(replayed: &Replay) -> f64 {
    let decode: f64 = replayed.steps.iter().map(Duration::as_secs_f64).sum();
    1000.0 * decode / replayed.steps.len() as f64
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
