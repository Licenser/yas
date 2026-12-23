#![deny(clippy::pedantic)]

use clap::Parser;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};
use std::{io, thread};
use tokio::sync::oneshot;
use tracing_subscriber::EnvFilter;
use yas::api::{self, Load};
use yas::calls::CallLog;
use yas::cli::{self, Chosen, ChosenError, Cli, Command, Manage, Serving};
use yas::console::Console;
use yas::engine::{self, Engine, Job, Learned, Queue, QueueDepth, Teller};
use yas::gui::{self, Files, NoPage};
use yas::installed::{Installed, InstalledError};
use yas::model::Drafting;
use yas::model::load::{LoadError, Loaded, Opened};
use yas::model_files::{Metadata, MetadataError};
use yas::openai::ModelId;
use yas::payoff::Chooser;
use yas::progress::{LoadProgress, Phase};
use yas::prompt::{Prompter, PrompterError};
use yas::sampler::Recommended;
use yas::server::{self, ServeError};
use yas::stats::Board;
use yas::stats::glados::Watch;
use yas::threads::{self, ThreadsError};
use yas::tokenizer::{Tokenizer, TokenizerError};
use yas::tokens::TokenCount;
use yas_plan::units::StepTokens;

/// How many jobs may wait while the engine answers another.
const WAITING: QueueDepth = QueueDepth(16);
/// How often the console's bars catch up with the load.
const TICK: Duration = Duration::from_millis(100);

fn main() -> ExitCode {
    let cli = Cli::parse();
    let console = Console::stderr();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(console.clone())
        .init();
    let done = match cli.command {
        Command::Run(serving) => run(&Arc::from(serving), &console),
        Command::Manage(asked) => manage(asked),
    };
    match done {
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
    #[error(transparent)]
    Chosen(#[from] ChosenError),
    #[error(transparent)]
    Installed(#[from] InstalledError),
    #[error("there is no home folder to keep the installed models in")]
    NoHome,
    #[error(transparent)]
    Model(#[from] LoadError),
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("cannot read the model's tokenizer: {0}")]
    Tokenizer(#[from] TokenizerError),
    #[error("cannot read the model's chat template: {0}")]
    Prompter(#[from] PrompterError),
    #[error("cannot open the call log {}: {source}", path.display())]
    Log { path: PathBuf, source: io::Error },
    #[error("cannot start a thread: {0}")]
    Spawn(#[source] io::Error),
    #[error("the engine thread stopped while loading the model")]
    Stopped,
    #[error("the engine thread stopped, so the server has stopped too")]
    EngineStopped,
}

/// Does what is `asked` with the installed models.
fn manage(asked: Manage) -> Result<(), StartError> {
    let installed = cli::installed().ok_or(StartError::NoHome)?;
    match asked {
        Manage::Add { name, model, parts } => {
            // Tells files that yas cannot run together before the model is started by its name.
            Opened::open(&model, parts.opening(), &Arc::default())?;
            let path = installed.add(&name, parts.entry(model))?;
            println!("installed {name} in {}", path.display());
        }
        Manage::Remove { name } => {
            installed.remove(&name)?;
            println!("forgot {name}; its files are where they were");
        }
        Manage::Models => list(&installed)?,
    }
    Ok(())
}

/// Prints each of the `installed` models with its file, and what is wrong with it, if anything.
fn list(installed: &Installed) -> Result<(), StartError> {
    let names = installed.names()?;
    if names.is_empty() {
        println!("no model is installed; `yas add <name> --model <file>` installs one");
    }
    let width = names.iter().map(|name| name.to_string().len()).max();
    for name in names {
        let told = match installed.find(&name) {
            Ok(Some(entry)) => {
                let missing = entry.missing().into_iter();
                let missing = missing.map(|file| format!("\n  missing: {}", file.display()));
                format!("{}{}", entry.model.display(), missing.collect::<String>())
            }
            Ok(None) => continue,
            Err(err) => err.to_string(),
        };
        println!(
            "{:width$}  {told}",
            name.to_string(),
            width = width.unwrap_or(0)
        );
    }
    Ok(())
}

/// Serves the API until Ctrl-C, while the model `serving` names loads and `console` shows how far, then
/// with that model.
fn run(serving: &Arc<Serving>, console: &Console) -> Result<(), StartError> {
    let files = Files::new(serving.gui())?;
    if let Files::Dir(dir) = &files {
        tracing::info!("serving the GUI from {}", dir.display());
    }
    let runtime = server::runtime()?;
    let listener = runtime.block_on(server::bind(serving.addr()))?;
    let (load, loading) = match serving.chosen()? {
        Some(chosen) => {
            threads::start()?;
            let load = Arc::new(Load::default());
            let loading = spawn_load(serving, chosen, console, &load)?;
            (Some(load), Some(loading))
        }
        None => (None, None),
    };
    tracing::info!("listening on {}", serving.addr());
    let routes = api::router(load, serving.api_key().cloned()).merge(gui::router(files));
    let (report, mut reported) = oneshot::channel();
    runtime.block_on(server::serve(listener, routes, stopped(loading, report)))?;
    match reported.try_recv() {
        Ok(Ended::Failed(error)) => Err(error),
        Ok(Ended::Asked(Some(gone))) => {
            // The engine thread writes what it learned and logged last; another Ctrl-C leaves without it.
            runtime.block_on(async {
                tokio::select! {
                    _ = gone => {}
                    () = ctrl_c() => {}
                }
            });
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Why serving ended.
enum Ended {
    Failed(StartError),
    /// On Ctrl-C, with the receiver that completes once the engine thread is done, where a model is loaded.
    Asked(Option<oneshot::Receiver<()>>),
}

/// How a model's load ended: with the receiver that completes once its engine thread has ended,
/// or with why it failed.
type Started = Result<oneshot::Receiver<()>, StartError>;

/// Loads the model `chosen` into `load` on a thread of its own; the receiver tells how that went.
fn spawn_load(
    serving: &Arc<Serving>,
    chosen: Chosen,
    console: &Console,
    load: &Arc<Load>,
) -> Result<oneshot::Receiver<Started>, StartError> {
    let (told, loaded) = oneshot::channel();
    let serving = Arc::clone(serving);
    let (console, load) = (console.clone(), Arc::clone(load));
    thread::Builder::new()
        .name("load".into())
        .spawn(move || {
            let started = start(&serving, &chosen, &console, &load);
            if started.is_err() {
                load.progress().enter(Phase::Failed);
            }
            // A send that fails finds the server gone, with no one left to tell.
            let _ = told.send(started);
        })
        .map_err(StartError::Spawn)?;
    Ok(loaded)
}

/// Loads the model `chosen` on a thread of its own that then answers its jobs, and hands its
/// engine to `load`; the receiver completes once that thread has ended.
fn start(
    serving: &Serving,
    chosen: &Chosen,
    console: &Console,
    load: &Load,
) -> Result<oneshot::Receiver<()>, StartError> {
    let started = Instant::now();
    tracing::info!("loading {}", chosen.path.display());
    let progress = load.begin();
    let (opened, learned) = Opened::open(&chosen.path, chosen.asked(), &progress)?;
    let metadata = opened.metadata();
    let tokenizer = Arc::new(Tokenizer::from_metadata(metadata)?);
    let log = (serving.log())
        .map(|path| {
            CallLog::open(path, Arc::clone(&tokenizer)).map_err(|source| StartError::Log {
                path: path.to_owned(),
                source,
            })
        })
        .transpose()?;
    let prompter = prompter(
        chosen.options.chat_template(),
        metadata,
        Arc::clone(&tokenizer),
        opened.context(),
    )?;
    let id = ModelId(match &chosen.name {
        Some(name) => name.to_string(),
        None => metadata.str("general.name")?.to_owned(),
    });
    let (mut engine, queue) =
        Engine::new(id, prompter, Recommended::from_metadata(metadata), WAITING);
    let loading = Loading {
        board: Arc::clone(engine.board()),
        watch: Arc::clone(engine.watch()),
        opened,
        learned,
        log,
        tokenizer,
    };
    let (loaded, outcome) = mpsc::sync_channel(1);
    let (alive, gone) = oneshot::channel::<()>();
    thread::Builder::new()
        .name("engine".into())
        .spawn(move || loading.run(queue, &loaded, alive))
        .map_err(StartError::Spawn)?;
    let context = wait(&outcome, &progress, console)?;
    engine.limit(context);
    engine.board().disk_reads(progress.reads());
    let seconds = started.elapsed().as_secs_f64();
    let (model, context) = (&engine.model().0, context.0);
    tracing::info!("loaded {model} in {seconds:.1} s, for up to {context} tokens a conversation");
    load.ready(engine);
    Ok(gone)
}

/// The prompter of the model whose metadata is `metadata`, with the chat `template` in place of the
/// model's, if one is given. Tells what of the model's answers yas cannot read.
fn prompter(
    template: Option<&Path>,
    metadata: &Metadata,
    tokenizer: Arc<Tokenizer>,
    context: TokenCount,
) -> Result<Prompter, StartError> {
    let prompter = Prompter::open(template, metadata, tokenizer, context)?;
    if prompter.form().calls().is_none() {
        tracing::warn!(
            "yas cannot read tool calls as the chat template writes them: requests with tools are \
             refused"
        );
    }
    if prompter.form().reasoning().is_none() {
        tracing::warn!("the model has no tokens that mark its reasoning: answers hold it as text");
    }
    Ok(prompter)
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

/// What the engine thread loads the model from, and reads its jobs with.
struct Loading {
    /// Where the engine thread tells what its answers came to.
    board: Arc<Board>,
    /// Where it tells a page that watches GLADOS's work what the passes come to.
    watch: Arc<Watch>,
    opened: Opened,
    learned: Option<Learned>,
    /// Where the engine thread logs each answered request.
    log: Option<CallLog>,
    tokenizer: Arc<Tokenizer>,
}

impl Loading {
    /// Opens the GPUs and loads the model on this thread, so their contexts are current here;
    /// tells `loaded` how that went, then answers the jobs of `queue` while it holds `alive`.
    fn run(
        mut self,
        queue: Queue<Job>,
        loaded: &SyncSender<Result<TokenCount, StartError>>,
        alive: oneshot::Sender<()>,
    ) {
        let cards = match self.opened.cards() {
            Ok(cards) => cards,
            Err(err) => {
                // A send that fails finds the server gone, with no one left to tell.
                let _ = loaded.send(Err(err.into()));
                return;
            }
        };
        let Loaded {
            mut model,
            drafter,
            holding,
        } = match self.opened.load(&cards) {
            Ok(ready) => ready,
            Err(err) => {
                let _ = loaded.send(Err(err.into()));
                return;
            }
        };
        // Dropped before the model, whose memory takes seconds to free, also in a panic.
        let _alive = alive;
        model.places().watch(self.watch);
        // Pinned once the load's threads have started, which then keep every CPU.
        threads::keep_engine_core();
        let chooser = Chooser::default();
        let drafts = Drafting::of(&model, drafter.as_ref(), chooser, holding.context);
        let most = if drafts.is_some() {
            model.sequence().back()
        } else {
            1
        };
        (model.places()).steps_of_up_to(StepTokens(u32::try_from(most).unwrap_or(u32::MAX)));
        let filling = Instant::now();
        match model.fill_unused() {
            Ok(count) => {
                let took = filling.elapsed().as_millis();
                tracing::info!(
                    "filled the cards' unused memory with {} experts in {took} ms",
                    count.0
                );
            }
            Err(err) => tracing::warn!("cannot fill the cards' unused memory with experts: {err}"),
        }
        // After the fill, as a card may run experts from lent memory alone.
        let first = self.tokenizer.bos().unwrap_or(self.tokenizer.eos());
        if let Err(err) = engine::trial::run(&model, first) {
            tracing::warn!("cannot time the model before its first answer: {err}");
        }
        let _ = loaded.send(Ok(holding.context));
        let teller = Teller::new(self.board, &cards.0);
        engine::serve(
            queue,
            &mut model,
            &self.tokenizer,
            holding,
            self.learned,
            self.log,
            drafts.as_ref(),
            teller,
            &cards.0,
        );
    }
}

/// Completes on Ctrl-C, or once the model of `loading` failed to load or its engine thread has
/// ended, and tells `report` which.
async fn stopped(loading: Option<oneshot::Receiver<Started>>, report: oneshot::Sender<Ended>) {
    let mut engine = None;
    let ended = tokio::select! {
        () = ctrl_c() => None,
        error = ended(loading, &mut engine) => Some(error),
    };
    let _ = report.send(ended.map_or(Ended::Asked(engine), Ended::Failed));
}

/// Why the model of `loading` cannot answer: its load failed, or its engine thread, whose receiver `engine`
/// holds once it runs, has ended. Never completes without a model.
async fn ended(
    loading: Option<oneshot::Receiver<Started>>,
    engine: &mut Option<oneshot::Receiver<()>>,
) -> StartError {
    let Some(loading) = loading else {
        return std::future::pending().await;
    };
    match loading.await {
        Ok(Ok(gone)) => {
            let _ = engine.insert(gone).await;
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
