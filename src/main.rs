#![deny(clippy::pedantic)]

use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};
use std::{fs, io, thread};
use tokio::sync::oneshot;
use tracing_subscriber::EnvFilter;
use yas::api::{self, Load};
use yas::calls::CallLog;
use yas::cli::Cli;
use yas::console::Console;
use yas::deepseek41::config::{Config, ConfigError};
use yas::deepseek41::load::LoadError;
use yas::deepseek41::model::draft::{
    Breaker, DraftError, Drafter, Drafting, Kind, Verify, vocabulary,
};
use yas::deepseek41::model::{Model as DeepSeek, PASS, gpu_context};
use yas::deepseek41::moe::ExpertBonus;
use yas::deepseek41::profile::{Profile, ProfileError};
use yas::engine::{self, Engine, Holding, Job, Learned, LearnedError, QueueDepth, Slots};
use yas::gguf::{Absent, Gguf, GgufError, Metadata, MetadataError};
use yas::gpu::{Bytes, Gpu, GpuError};
use yas::gui::{self, Files, NoPage};
use yas::model::Model;
use yas::openai::ModelId;
use yas::payoff::Rule;
use yas::progress::{LoadProgress, Phase};
use yas::prompt::{Prompter, PrompterError};
use yas::qwen4;
use yas::server::{self, ServeError};
use yas::stats::{Board, GpuMemory, Placement};
use yas::threads::{self, ThreadsError};
use yas::tokenizer::{Tokenizer, TokenizerError};
use yas::tokens::TokenCount;
use yas::weights::plan::{Readers, Reading};

/// How many jobs may wait while the engine answers another.
const WAITING: QueueDepth = QueueDepth(16);
/// How often the console's bars catch up with the load.
const TICK: Duration = Duration::from_millis(100);

fn main() -> ExitCode {
    let cli = Arc::new(Cli::parse());
    let console = Console::stderr();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(console.clone())
        .init();
    match run(&cli, &console) {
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
    #[error("cannot read the chat template {}: {source}", path.display())]
    Template { path: PathBuf, source: io::Error },
    #[error("cannot read the expert profile: {0}")]
    ProfileFile(#[source] io::Error),
    #[error("cannot open the call log {}: {source}", path.display())]
    Log { path: PathBuf, source: io::Error },
    #[error("the expert profile does not fit the model: {0}")]
    Profile(#[from] ProfileError),
    #[error(transparent)]
    Learned(#[from] LearnedError),
    #[error("cannot open the GPU: {0}")]
    Gpu(#[from] GpuError),
    #[error("cannot load the model: {0}")]
    Load(#[from] LoadError),
    #[error("cannot load the model: {source}, and {absent}")]
    Absent {
        source: LoadError,
        absent: Box<Absent>,
    },
    #[error("cannot load the model: {0}")]
    Qwen4Load(#[from] qwen4::model::LoadError),
    #[error("cannot open the drafter: {0}")]
    DraftFile(#[source] GgufError),
    #[error("cannot load the drafter: {0}")]
    Draft(#[from] DraftError),
    #[error("--drafter-out needs a gated rule: --drafts gated:<kept>:<chance>")]
    Ungated,
    #[error("cannot start a thread: {0}")]
    Spawn(#[source] io::Error),
    #[error("the engine thread stopped while loading the model")]
    Stopped,
    #[error("the engine thread stopped, so the server has stopped too")]
    EngineStopped,
}

impl StartError {
    /// The load's failure, told with the shards not on disk when it misses a tensor.
    fn load(err: LoadError, absent: Option<&Absent>) -> Self {
        match (err, absent) {
            (source @ LoadError::Missing { .. }, Some(absent)) => Self::Absent {
                source,
                absent: Box::new(absent.clone()),
            },
            (err, _) => Self::Load(err),
        }
    }
}

/// Serves the API until Ctrl-C, while the model `cli` names loads and `console` shows how far, then
/// with that model.
fn run(cli: &Arc<Cli>, console: &Console) -> Result<(), StartError> {
    let files = Files::new(cli.gui())?;
    if let Files::Dir(dir) = &files {
        tracing::info!("serving the GUI from {}", dir.display());
    }
    let runtime = server::runtime()?;
    let listener = runtime.block_on(server::bind(cli.addr()))?;
    let (load, loading) = match cli.model() {
        Some(path) => {
            let load = Arc::new(Load::default());
            let loading = spawn_load(cli, path, console, &load)?;
            (Some(load), Some(loading))
        }
        None => (None, None),
    };
    tracing::info!("listening on {}", cli.addr());
    let routes = api::router(load, cli.api_key().cloned()).merge(gui::router(files));
    let (report, mut reported) = oneshot::channel();
    runtime.block_on(server::serve(listener, routes, stopped(loading, report)))?;
    match reported.try_recv() {
        Ok(error) => Err(error),
        Err(_) => Ok(()),
    }
}

/// How a model's load ended: with the receiver that completes once its engine thread has ended,
/// or with why it failed.
type Loaded = Result<oneshot::Receiver<()>, StartError>;

/// Loads the model at `path` into `load` on a thread of its own; the receiver tells how that went.
fn spawn_load(
    cli: &Arc<Cli>,
    path: &Path,
    console: &Console,
    load: &Arc<Load>,
) -> Result<oneshot::Receiver<Loaded>, StartError> {
    let (told, loaded) = oneshot::channel();
    let (cli, path) = (Arc::clone(cli), path.to_owned());
    let (console, load) = (console.clone(), Arc::clone(load));
    thread::Builder::new()
        .name("load".into())
        .spawn(move || {
            let started = start(&cli, &path, &console, &load);
            if started.is_err() {
                load.progress().enter(Phase::Failed);
            }
            // A send that fails finds the server gone, with no one left to tell.
            let _ = told.send(started);
        })
        .map_err(StartError::Spawn)?;
    Ok(loaded)
}

/// Loads the model at `path` on a thread of its own that then answers its jobs, and hands its
/// engine to `load`; the receiver completes once that thread has ended.
fn start(
    cli: &Cli,
    path: &Path,
    console: &Console,
    load: &Load,
) -> Result<oneshot::Receiver<()>, StartError> {
    let started = Instant::now();
    let log = (cli.log())
        .map(|path| {
            CallLog::open(path).map_err(|source| StartError::Log {
                path: path.to_owned(),
                source,
            })
        })
        .transpose()?;
    tracing::info!("loading {}", path.display());
    threads::start(&threads::engine_cpus()?)?;
    let mut gguf = Gguf::open(path)?;
    if let Some(absent) = gguf.absent() {
        tracing::warn!("{absent}");
    }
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
    let own_drafts = own_drafts(cli, &mut gguf, &architecture)?;
    let metadata = gguf.metadata();
    let context = match &architecture {
        Architecture::DeepSeek(config) => gpu_context(config, PASS),
        Architecture::Qwen4(config) => config.context_tokens(),
    };
    let tokenizer = Arc::new(Tokenizer::from_metadata(metadata)?);
    let prompter = prompter(cli, metadata, Arc::clone(&tokenizer), context)?;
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
    if cli.expert_ram() > Bytes(0) && profile.is_none() {
        tracing::warn!("no expert profile tells which experts make way; --expert-ram does nothing");
    }
    let drafts = match &architecture {
        Architecture::DeepSeek(_) => {
            if cli.own_drafts().is_some() {
                tracing::warn!(
                    "own drafts come from Qwen4's next-token layer; this model ignores them"
                );
            }
            cli.drafter().map(drafts(cli)).transpose()?
        }
        Architecture::Qwen4(_) => None,
    };
    let ordinals = match cli.gpus() {
        [] => vec![Gpu::roomiest()?],
        ordinals => ordinals.to_vec(),
    };
    let (mut engine, queue) = Engine::new(id, prompter, WAITING);
    let loading = Loading {
        progress: Arc::clone(load.progress()),
        board: Arc::clone(engine.board()),
        gguf,
        architecture,
        ordinals,
        profile,
        learned,
        bonus: cli.expert_bonus(),
        log,
        tokenizer,
        context,
        drafts,
        own_drafts,
        slots: cli.slots(),
        saved: cli.cache_ram(),
        expert_ram: cli.expert_ram(),
    };
    let (loaded, outcome) = mpsc::sync_channel(1);
    let (alive, gone) = oneshot::channel::<()>();
    thread::Builder::new()
        .name("engine".into())
        .spawn(move || loading.run(queue, &loaded, alive))
        .map_err(StartError::Spawn)?;
    let context = wait(&outcome, load.progress(), console)?;
    engine.limit(context);
    let seconds = started.elapsed().as_secs_f64();
    let (model, context) = (&engine.model().0, context.0);
    tracing::info!("loaded {model} in {seconds:.1} s, for up to {context} tokens a conversation");
    load.ready(engine);
    Ok(gone)
}

/// The prompter of the model whose metadata is `metadata`, with the chat template `cli` names in
/// place of the model's, if any.
fn prompter(
    cli: &Cli,
    metadata: &Metadata,
    tokenizer: Arc<Tokenizer>,
    context: TokenCount,
) -> Result<Prompter, StartError> {
    let Some(path) = cli.chat_template() else {
        return Ok(Prompter::from_metadata(metadata, tokenizer, context)?);
    };
    let source = fs::read_to_string(path).map_err(|source| StartError::Template {
        path: path.to_owned(),
        source,
    })?;
    tracing::info!("writing prompts with the chat template {}", path.display());
    Ok(Prompter::with_template(
        source, metadata, tokenizer, context,
    )?)
}

/// Waits for the engine thread to tell how the load went, drawing its `progress` on `console`: the
/// most tokens a conversation holds.
fn wait(
    load: &Receiver<Result<TokenCount, StartError>>,
    progress: &LoadProgress,
    console: &Console,
) -> Result<TokenCount, StartError> {
    let mut bars = console.load();
    loop {
        bars.show(progress.snapshot());
        match load.recv_timeout(TICK) {
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(StartError::Stopped),
            Ok(loaded) => return loaded,
        }
    }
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
    /// Where the engine thread tells how far the load has come.
    progress: Arc<LoadProgress>,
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
    /// Where the engine thread logs each answered request.
    log: Option<CallLog>,
    tokenizer: Arc<Tokenizer>,
    context: TokenCount,
    /// The drafter, when the model decodes with drafts.
    drafts: Option<Drafts>,
    /// The rule of the drafts of the model's own next-token layer, when it decodes with them.
    own_drafts: Option<Rule>,
    slots: Slots,
    /// Host memory for conversations that left the GPU.
    saved: Bytes,
    /// Host memory for experts that are on the first GPU as well.
    expert_ram: Bytes,
}

/// A drafter's file, the ordinal of its GPU when one is named, the rule its drafts are read by,
/// and the breaker that rests it when one is asked for.
struct Drafts {
    gguf: Gguf,
    card: Option<usize>,
    rule: Rule,
    breaker: Option<Breaker>,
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
        // The drafter loads first, so the model places its experts in the room it leaves.
        let own_card = match &self.drafts {
            Some(Drafts {
                card: Some(ordinal),
                ..
            }) if !gpus.iter().any(|gpu| gpu.ordinal() == *ordinal) => match Gpu::new(*ordinal) {
                Ok(gpu) => Some(gpu),
                Err(err) => {
                    let _ = loaded.send(Err(StartError::Gpu(err)));
                    return;
                }
            },
            _ => None,
        };
        let profile = self.profile.as_ref();
        let drafter = match (&self.drafts, &self.architecture) {
            (Some(drafts), Architecture::DeepSeek(config)) => {
                match drafts.load(&self.gguf, config, profile, &gpus, own_card.as_ref()) {
                    Ok(drafter) => Some(drafter),
                    Err(err) => {
                        let _ = loaded.send(Err(StartError::Draft(err)));
                        return;
                    }
                }
            }
            _ => None,
        };
        let drafts = (drafter.as_ref().zip(self.drafts.as_ref())).map(|(drafter, drafts)| {
            let drafting = Drafting::new(drafter, drafts.rule, self.context);
            (drafter, drafting, drafts.breaker(drafter))
        });
        let reading = Reading {
            readers: Readers::default(),
            progress: Some(&self.progress),
        };
        let loading = match self.architecture {
            Architecture::DeepSeek(config) => {
                let ram = self.expert_ram;
                DeepSeek::load_following(&self.gguf, config, &gpus, reading, PASS, profile, ram)
                    .map(|model| Model::DeepSeek(Box::new(model)))
                    .map_err(|err| StartError::load(err, self.gguf.absent()))
            }
            Architecture::Qwen4(_) => {
                let next = self.own_drafts.is_some();
                qwen4::model::Model::load(&self.gguf, &gpus[0], next)
                    .map(|model| Model::Qwen4(Box::new(model)))
                    .map_err(StartError::Qwen4Load)
            }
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
                let holding = Holding {
                    context,
                    slots: self.slots,
                    saved: self.saved,
                };
                engine::serve(
                    queue,
                    &mut model,
                    &self.tokenizer,
                    holding,
                    self.learned,
                    self.log,
                    drafts,
                    self.own_drafts,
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

impl Drafts {
    /// The drafter for the backbone in `backbone` of `config`: on the GPU of `gpus` with the
    /// ordinal named, or on `own`, or on the first of `gpus`.
    fn load<'a>(
        &'a self,
        backbone: &Gguf,
        config: &Config,
        profile: Option<&Profile>,
        gpus: &'a [Gpu],
        own: Option<&'a Gpu>,
    ) -> Result<Drafter<'a>, DraftError> {
        let named = |gpu: &&Gpu| self.card.is_none_or(|ordinal| gpu.ordinal() == ordinal);
        let gpu = own.or_else(|| gpus.iter().find(named)).unwrap_or(&gpus[0]);
        let drafter = Drafter::load_on(&self.gguf, config, vocabulary(backbone), profile, gpu)?;
        tracing::info!("drafting on GPU {}", gpu.ordinal());
        Ok(drafter)
    }

    /// The breaker that rests `drafter`, when one is asked for and a test can score the drafter:
    /// a `DFly2` drafter hands a ring no rows.
    fn breaker(&self, drafter: &Drafter) -> Option<Breaker> {
        let breaker = self.breaker.clone()?;
        if drafter.settings().kind == Kind::DFly2 {
            tracing::warn!("--drafter-out leaves a DFly2 drafter drafting: a test cannot score it");
            return None;
        }
        Some(breaker)
    }
}

/// The rule Qwen4 reads its next-token layer's drafts by, when `cli` asks for them; a drafter's
/// file puts its layer in `gguf` in place of the model's.
fn own_drafts(
    cli: &Cli,
    gguf: &mut Gguf,
    architecture: &Architecture,
) -> Result<Option<Rule>, StartError> {
    let Architecture::Qwen4(config) = architecture else {
        return Ok(None);
    };
    if cli.draft_card().is_some() || cli.drafter_out().is_some() {
        tracing::warn!(
            "--draft-card and --drafter-out are for DeepSeek's drafters; this model ignores them"
        );
    }
    let rule = match cli.drafter() {
        Some(path) => {
            let layer = format!("blk.{}.", config.layers.len());
            gguf.replace(path, &layer).map_err(StartError::DraftFile)?;
            tracing::info!("drafting with the next-token layer of {}", path.display());
            Some(cli.drafts().unwrap_or(Rule::Tuned))
        }
        None => cli.own_drafts(),
    };
    if rule.is_some() && config.next.is_none() {
        tracing::warn!("the model has no next-token layer to draft with");
    }
    Ok(rule)
}

/// Opens the drafter at a path with the card, the rule and the breaker `cli` names; a breaker
/// needs a gated rule, which is then the default in place of the tuned one.
fn drafts(cli: &Cli) -> impl Fn(&Path) -> Result<Drafts, StartError> {
    let (card, out) = (cli.draft_card(), cli.drafter_out());
    let gated = || (Verify::DEFAULT.parse()).expect("the default rule is of the forms");
    let default = || out.map_or(Rule::Tuned, |_| Rule::Set(gated()));
    let rule = cli.drafts().unwrap_or_else(default);
    move |path| {
        let breaker = |limits| match rule {
            Rule::Set(verify) => Breaker::new(limits, verify).ok_or(StartError::Ungated),
            Rule::Tuned => Err(StartError::Ungated),
        };
        let breaker = out.map(breaker).transpose()?;
        let gguf = Gguf::open(path).map_err(StartError::DraftFile)?;
        Ok(Drafts {
            gguf,
            card,
            rule,
            breaker,
        })
    }
}

/// The memory of each of `gpus` as it stands, of those that tell it.
fn memory(gpus: &[Gpu]) -> Vec<GpuMemory> {
    let told = gpus.iter().map(GpuMemory::of);
    told.filter_map(Result::ok).collect()
}

/// Completes on Ctrl-C, or once the model of `loading` failed to load or its engine thread has
/// ended, which it tells `report`.
async fn stopped(loading: Option<oneshot::Receiver<Loaded>>, report: oneshot::Sender<StartError>) {
    let ended = async {
        match loading {
            Some(loading) => ended(loading).await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        () = ctrl_c() => {}
        error = ended => {
            let _ = report.send(error);
        }
    }
}

/// Why the model of `loading` cannot answer: its load failed, or its engine thread has ended.
async fn ended(loading: oneshot::Receiver<Loaded>) -> StartError {
    match loading.await {
        Ok(Ok(gone)) => {
            drop(gone.await);
            StartError::EngineStopped
        }
        Ok(Err(error)) => error,
        Err(_) => StartError::Stopped,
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
