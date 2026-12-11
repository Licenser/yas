#![deny(clippy::pedantic)]

use clap::Parser;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::Instant;
use std::{fs, io, thread};
use tracing_subscriber::EnvFilter;
use yas::api;
use yas::cli::Cli;
use yas::deepseek41::config::{Config, ConfigError};
use yas::deepseek41::load::LoadError;
use yas::deepseek41::model::Model;
use yas::deepseek41::profile::{Profile, ProfileError};
use yas::engine::{self, Engine, Job, QueueDepth};
use yas::gguf::{Gguf, GgufError, MetadataError};
use yas::gpu::{Gpu, GpuError};
use yas::openai::ModelId;
use yas::prompt::{Prompter, PrompterError};
use yas::server::{self, ServeError};
use yas::threads::{self, ThreadsError};
use yas::tokenizer::{Tokenizer, TokenizerError};
use yas::tokens::TokenCount;
use yas::weights::plan::Readers;

/// The most tokens a pass through the model's blocks takes.
const PASS: TokenCount = TokenCount(8192);

/// How many jobs may wait while the engine answers another.
const WAITING: QueueDepth = QueueDepth(16);

fn main() -> ExitCode {
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!("{err}");
            ExitCode::FAILURE
        }
    }
}

/// Why the server did not start, or stopped.
#[derive(Debug, thiserror::Error)]
enum StartError {
    #[error(transparent)]
    Serve(#[from] ServeError),
    #[error("cannot start the engine's threads: {0}")]
    Threads(#[from] ThreadsError),
    #[error("cannot open the model: {0}")]
    Gguf(#[from] GgufError),
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("cannot read the model's configuration: {0}")]
    Config(#[from] ConfigError),
    #[error("cannot read the model's tokenizer: {0}")]
    Tokenizer(#[from] TokenizerError),
    #[error("cannot read the model's chat template: {0}")]
    Prompter(#[from] PrompterError),
    #[error("cannot read the expert profile: {0}")]
    ProfileFile(#[source] io::Error),
    #[error("the expert profile does not fit the model: {0}")]
    Profile(#[from] ProfileError),
    #[error("cannot open the GPU: {0}")]
    Gpu(#[from] GpuError),
    #[error("cannot load the model: {0}")]
    Load(#[from] LoadError),
    #[error("cannot start the engine thread: {0}")]
    Spawn(#[source] io::Error),
    #[error("the engine thread stopped while loading the model")]
    Stopped,
}

/// Serves the API until Ctrl-C, with the model `cli` names loaded.
fn run(cli: &Cli) -> Result<(), StartError> {
    let runtime = server::runtime()?;
    let listener = runtime.block_on(server::bind(cli.addr()))?;
    let engine = cli.model().map(|path| start(cli, path)).transpose()?;
    tracing::info!("listening on {}", cli.addr());
    let routes = api::router(engine, cli.api_key().cloned());
    runtime.block_on(server::serve(listener, routes, ctrl_c()))?;
    Ok(())
}

/// The engine of the model at `path`, loaded on a thread of its own that then answers its jobs.
fn start(cli: &Cli, path: &Path) -> Result<Engine, StartError> {
    let started = Instant::now();
    tracing::info!("loading {}", path.display());
    threads::start(&threads::engine_cpus()?)?;
    let mut gguf = Gguf::open(path)?;
    for tables in cli.tables() {
        gguf.add(tables)?;
    }
    let metadata = gguf.metadata();
    let config = Config::from_metadata(metadata)?;
    let context = TokenCount(u32::try_from(config.context).unwrap_or(u32::MAX));
    let tokenizer = Arc::new(Tokenizer::from_metadata(metadata)?);
    let prompter = Prompter::from_metadata(metadata, Arc::clone(&tokenizer), context)?;
    let id = ModelId(metadata.str("general.name")?.to_owned());
    let profile = match cli.expert_profile() {
        Some(path) => {
            let bytes = fs::read(path).map_err(StartError::ProfileFile)?;
            Some(Profile::from_bytes(&bytes, config.moe.experts)?)
        }
        None => None,
    };
    let ordinals = match cli.gpus() {
        [] => vec![Gpu::roomiest()?],
        ordinals => ordinals.to_vec(),
    };
    let (engine, queue) = Engine::new(id, prompter, WAITING);
    let loading = Loading {
        gguf,
        config,
        ordinals,
        profile,
        tokenizer,
        context,
    };
    let (loaded, load) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("engine".into())
        .spawn(move || loading.run(queue, &loaded))
        .map_err(StartError::Spawn)?;
    load.recv().map_err(|_| StartError::Stopped)??;
    let seconds = started.elapsed().as_secs_f64();
    tracing::info!("loaded {} in {seconds:.1} s", engine.model().0);
    Ok(engine)
}

/// What the engine thread loads the model from, and reads its jobs with.
struct Loading {
    gguf: Gguf,
    config: Config,
    /// The GPUs to open, the first holding the weights every token needs.
    ordinals: Vec<usize>,
    profile: Option<Profile>,
    tokenizer: Arc<Tokenizer>,
    context: TokenCount,
}

impl Loading {
    /// Opens the GPUs and loads the model on this thread, so their contexts are current here;
    /// tells `loaded` how that went, then answers the jobs of `queue`.
    fn run(self, queue: Receiver<Job>, loaded: &SyncSender<Result<(), StartError>>) {
        // A send that fails finds the server gone, with no one left to tell.
        let gpus: Vec<Gpu> = match self.ordinals.into_iter().map(Gpu::new).collect() {
            Ok(gpus) => gpus,
            Err(err) => {
                let _ = loaded.send(Err(StartError::Gpu(err)));
                return;
            }
        };
        let (readers, profile) = (Readers::default(), self.profile.as_ref());
        match Model::load(&self.gguf, self.config, &gpus, readers, PASS, profile) {
            Ok(model) => {
                let _ = loaded.send(Ok(()));
                engine::serve(queue, &model, &self.tokenizer, self.context);
            }
            Err(err) => {
                let _ = loaded.send(Err(StartError::Load(err)));
            }
        }
    }
}

/// Completes on Ctrl-C.
async fn ctrl_c() {
    match tokio::signal::ctrl_c().await {
        Ok(()) => tracing::info!("shutting down"),
        Err(err) => {
            // Without a signal handler the server runs until it is killed.
            tracing::error!("cannot listen for Ctrl-C: {err}");
            std::future::pending::<()>().await;
        }
    }
}
