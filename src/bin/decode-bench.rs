//! Times the model decoding one fixed answer, so that setups compared decode the same tokens: the
//! model loads as the server loads it, reads a prompt, then is fed the answer a token at a time.

use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::{fs, io};
use tracing_subscriber::EnvFilter;
use yas::deepseek41::config::{Config, ConfigError};
use yas::deepseek41::load::LoadError;
use yas::deepseek41::model::{Model, PASS, gpu_context};
use yas::deepseek41::profile::{Profile, ProfileError};
use yas::gguf::{Gguf, GgufError};
use yas::gpu::{Gpu, GpuError};
use yas::openai::{Content, Message};
use yas::prompt::{PromptError, Prompter, PrompterError};
use yas::replay::{Logits, from_bytes, greedy, replay, to_bytes};
use yas::threads::{self, ThreadsError};
use yas::tokenizer::{Tokenizer, TokenizerError};
use yas::tokens::TokenCount;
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
    gpus: Vec<usize>,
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
    /// How many times the answer is replayed.
    #[arg(long, default_value_t = 4)]
    repeat: usize,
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
    threads::start(&threads::engine_cpus()?)?;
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
    let prompt = prompter.prompt(&[Message::User {
        content: Content::Text(text),
    }])?;
    let gpus = match cli.gpus.as_slice() {
        [] => vec![Gpu::new(Gpu::roomiest()?)?],
        ordinals => (ordinals.iter())
            .map(|&o| Gpu::new(o))
            .collect::<Result<_, _>>()?,
    };
    let readers = Readers::default();
    let mut model = Model::load(&gguf, config, &gpus, readers, PASS, placing.as_ref())?;
    threads::pin(threads::ENGINE_CPU);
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
    let (mut ms, mut agreed) = (0.0, 0);
    for repeat in 1..=cli.repeat {
        let replayed = replay(&model, &prompt, &answer, Logits::Skip)?;
        let read = prompt.len() as f64 / replayed.prompt.as_secs_f64();
        let decode: f64 = replayed.steps.iter().map(|step| step.as_secs_f64()).sum();
        let per_token = 1000.0 * decode / replayed.steps.len() as f64;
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
    Ok(())
}
