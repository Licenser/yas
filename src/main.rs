#![deny(clippy::pedantic)]

use clap::Parser;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::Instant;
use std::{fs, io, thread};
use tokio::sync::oneshot;
use tracing_subscriber::EnvFilter;
use yas::api;
use yas::cli::Cli;
use yas::deepseek41::config::{Config, ConfigError};
use yas::deepseek41::load::LoadError;
use yas::deepseek41::model::{Model as DeepSeek, PASS, gpu_context};
use yas::deepseek41::moe::ExpertBonus;
use yas::deepseek41::profile::{Profile, ProfileError};
use yas::engine::{self, Engine, Job, Learned, LearnedError, QueueDepth};
use yas::gguf::{Gguf, GgufError, MetadataError};
use yas::gpu::{Gpu, GpuError};
use yas::gui::{self, Files, NoPage};
use yas::model::Model;
use yas::openai::ModelId;
use yas::prompt::{Prompter, PrompterError};
use yas::qwen4;
use yas::server::{self, ServeError};
use yas::stats::{Board, GpuMemory, Placement};
use yas::threads::{self, ThreadsError};
use yas::tokenizer::{Tokenizer, TokenizerError};
use yas::tokens::TokenCount;
use yas::weights::plan::Readers;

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
    #[error(transparent)]
    Gui(#[from] NoPage),
    #[error("cannot start the engine's threads: {0}")]
    Threads(#[from] ThreadsError),
    #[error("cannot open the model: {0}")]
    Gguf(#[from] GgufError),
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("cannot read the model's configuration: {0}")]
    Config(#[from] ConfigError),
    #[error("cannot read the model's configuration: {0}")]
    Qwen4Config(#[from] qwen4::config::ConfigError),
    #[error("cannot read the model's tokenizer: {0}")]
    Tokenizer(#[from] TokenizerError),
    #[error("cannot read the model's chat template: {0}")]
    Prompter(#[from] PrompterError),
    #[error("cannot read the expert profile: {0}")]
    ProfileFile(#[source] io::Error),
    #[error("the expert profile does not fit the model: {0}")]
    Profile(#[from] ProfileError),
    #[error(transparent)]
    Learned(#[from] LearnedError),
    #[error("cannot open the GPU: {0}")]
    Gpu(#[from] GpuError),
    #[error("cannot load the model: {0}")]
    Load(#[from] LoadError),
    #[error("cannot load the model: {0}")]
    Qwen4Load(#[from] qwen4::model::LoadError),
    #[error("cannot start the engine thread: {0}")]
    Spawn(#[source] io::Error),
    #[error("the engine thread stopped while loading the model")]
    Stopped,
    #[error("the engine thread stopped, so the server has stopped too")]
    EngineStopped,
}

/// Serves the API until Ctrl-C, with the model `cli` names loaded.
fn run(cli: &Cli) -> Result<(), StartError> {
    let files = Files::new(cli.gui())?;
    if let Files::Dir(dir) = &files {
        tracing::info!("serving the GUI from {}", dir.display());
    }
    let runtime = server::runtime()?;
    let listener = runtime.block_on(server::bind(cli.addr()))?;
    let (engine, gone) = match cli.model() {
        Some(path) => {
            let (engine, gone) = start(cli, path)?;
            (Some(engine), Some(gone))
        }
        None => (None, None),
    };
    tracing::info!("listening on {}", cli.addr());
    let routes = api::router(engine, cli.api_key().cloned()).merge(gui::router(files));
    let (report, mut reported) = oneshot::channel();
    runtime.block_on(server::serve(listener, routes, stopped(gone, report)))?;
    match reported.try_recv() {
        Ok(()) => Err(StartError::EngineStopped),
        Err(_) => Ok(()),
    }
}

/// The engine of the model at `path`, loaded on a thread of its own that then answers its jobs,
/// and the receiver that completes once that thread has ended.
fn start(cli: &Cli, path: &Path) -> Result<(Engine, oneshot::Receiver<()>), StartError> {
    let started = Instant::now();
    tracing::info!("loading {}", path.display());
    threads::start(&threads::engine_cpus()?)?;
    let mut gguf = Gguf::open(path)?;
    for tables in cli.tables() {
        gguf.add(tables)?;
    }
    let metadata = gguf.metadata();
    let architecture = match metadata.str("general.architecture")? {
        qwen4::config::ARCHITECTURE => {
            Architecture::Qwen4(qwen4::config::Config::from_metadata(metadata)?)
        }
        _ => Architecture::DeepSeek(Config::from_metadata(metadata)?),
    };
    let context = match &architecture {
        Architecture::DeepSeek(config) => gpu_context(config, PASS),
        Architecture::Qwen4(config) => config.context_tokens(),
    };
    let tokenizer = Arc::new(Tokenizer::from_metadata(metadata)?);
    let prompter = Prompter::from_metadata(metadata, Arc::clone(&tokenizer), context)?;
    let id = ModelId(metadata.str("general.name")?.to_owned());
    let (learned, profile) = match &architecture {
        Architecture::DeepSeek(config) => profiles(cli, config.moe.experts)?,
        Architecture::Qwen4(_) => {
            if cli.expert_profile().is_some() || cli.learned_profile().is_some() {
                tracing::warn!("expert profiles place DeepSeek's experts; this model ignores them");
            }
            (None, None)
        }
    };
    let ordinals = match cli.gpus() {
        [] => vec![Gpu::roomiest()?],
        ordinals => ordinals.to_vec(),
    };
    let (mut engine, queue) = Engine::new(id, prompter, WAITING);
    let loading = Loading {
        board: Arc::clone(engine.board()),
        gguf,
        architecture,
        ordinals,
        profile,
        learned,
        bonus: cli.expert_bonus(),
        tokenizer,
        context,
    };
    let (loaded, load) = mpsc::sync_channel(1);
    let (alive, gone) = oneshot::channel::<()>();
    thread::Builder::new()
        .name("engine".into())
        .spawn(move || loading.run(queue, &loaded, alive))
        .map_err(StartError::Spawn)?;
    let context = load.recv().map_err(|_| StartError::Stopped)??;
    engine.limit(context);
    let seconds = started.elapsed().as_secs_f64();
    let (model, context) = (&engine.model().0, context.0);
    tracing::info!("loaded {model} in {seconds:.1} s, for up to {context} tokens a conversation");
    Ok((engine, gone))
}

/// The learned profile `cli` names and the profile that places the experts, for layers of
/// `experts` routed experts.
fn profiles(cli: &Cli, experts: usize) -> Result<(Option<Learned>, Option<Profile>), StartError> {
    let shipped = (cli.expert_profile())
        .map(|path| profile_in(path, experts))
        .transpose()?;
    Ok(match cli.learned_profile() {
        Some(path) => {
            let (learned, profile) = Learned::open(path, shipped, experts)?;
            (Some(learned), profile)
        }
        None => (None, shipped),
    })
}

/// The architecture of the model to load, with its settings.
enum Architecture {
    DeepSeek(Config),
    Qwen4(qwen4::config::Config),
}

/// The profile in the file at `path`, for layers of `experts` routed experts.
fn profile_in(path: &Path, experts: usize) -> Result<Profile, StartError> {
    let bytes = fs::read(path).map_err(StartError::ProfileFile)?;
    Ok(Profile::from_bytes(&bytes, experts)?)
}

/// What the engine thread loads the model from, and reads its jobs with.
struct Loading {
    /// Where the engine thread tells what its answers came to.
    board: Arc<Board>,
    gguf: Gguf,
    architecture: Architecture,
    /// The GPUs to open, the first holding the weights every token needs.
    ordinals: Vec<usize>,
    /// The profile that places the experts.
    profile: Option<Profile>,
    learned: Option<Learned>,
    /// The bonus that steers an answer's picks toward the experts on the first GPU.
    bonus: Option<ExpertBonus>,
    tokenizer: Arc<Tokenizer>,
    context: TokenCount,
}

impl Loading {
    /// Opens the GPUs and loads the model on this thread, so their contexts are current here;
    /// tells `loaded` how that went, then answers the jobs of `queue` while it holds `alive`.
    fn run(
        self,
        queue: Receiver<Job>,
        loaded: &SyncSender<Result<TokenCount, StartError>>,
        alive: oneshot::Sender<()>,
    ) {
        // A send that fails finds the server gone, with no one left to tell.
        let gpus: Vec<Gpu> = match self.ordinals.into_iter().map(Gpu::new).collect() {
            Ok(gpus) => gpus,
            Err(err) => {
                let _ = loaded.send(Err(StartError::Gpu(err)));
                return;
            }
        };
        let (readers, profile) = (Readers::default(), self.profile.as_ref());
        let loading = match self.architecture {
            Architecture::DeepSeek(config) => {
                DeepSeek::load(&self.gguf, config, &gpus, readers, PASS, profile)
                    .map(|model| Model::DeepSeek(Box::new(model)))
                    .map_err(StartError::Load)
            }
            Architecture::Qwen4(_) => qwen4::model::Model::load(&self.gguf, &gpus[0])
                .map(|model| Model::Qwen4(Box::new(model)))
                .map_err(StartError::Qwen4Load),
        };
        match loading {
            Ok(mut model) => {
                // Dropped before the model, whose memory takes seconds to free, also in a panic.
                let _alive = alive;
                let context = match &model {
                    Model::DeepSeek(_) => self.context,
                    Model::Qwen4(model) => self.context.min(model.context()),
                };
                let _ = loaded.send(Ok(context));
                // Pinned once the load's threads have started, which then keep every CPU.
                threads::pin(threads::ENGINE_CPU);
                if let Model::DeepSeek(model) = &mut model {
                    model.steer(self.bonus);
                }
                let board = self.board;
                let place = |model: &Model| {
                    board.gpus(memory(&gpus));
                    if let Model::DeepSeek(model) = model {
                        board.placement(Placement::of(model, &gpus));
                    }
                };
                place(&model);
                engine::serve(
                    queue,
                    &mut model,
                    &self.tokenizer,
                    context,
                    self.learned,
                    |answered, model| {
                        board.record(answered.into());
                        place(model);
                    },
                );
            }
            Err(err) => {
                let _ = loaded.send(Err(err));
            }
        }
    }
}

/// The memory of each of `gpus` as it stands, of those that tell it.
fn memory(gpus: &[Gpu]) -> Vec<GpuMemory> {
    let told = gpus.iter().map(GpuMemory::of);
    told.filter_map(Result::ok).collect()
}

/// Completes on Ctrl-C, or once the engine thread `gone` waits on has ended, which it tells `report`.
async fn stopped(gone: Option<oneshot::Receiver<()>>, report: oneshot::Sender<()>) {
    let engine = async {
        match gone {
            Some(gone) => drop(gone.await),
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        () = ctrl_c() => {}
        () = engine => {
            tracing::error!("the engine thread has stopped");
            let _ = report.send(());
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
