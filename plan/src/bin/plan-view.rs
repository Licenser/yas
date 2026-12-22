//! Runs plans through the simulator and writes each trace as JSON, with a page that shows
//! it; or writes the page for a trace recorded elsewhere.

use clap::{Args, Parser, Subcommand, ValueEnum};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Duration;
use thiserror::Error;
use yas_plan::example::{self, ExampleError, Settings, Skew};
use yas_plan::executor::Holdings;
use yas_plan::heat::Heats;
use yas_plan::live::{self, Live, LiveError, Setup};
use yas_plan::page::page;
use yas_plan::plan::{Plan, Transition};
use yas_plan::planner::{Hottest, PlannerError};
use yas_plan::recording::{Recording, RecordingError};
use yas_plan::sim::{SimError, Start, Workload, drafting_experts, simulate_by};
use yas_plan::trace::Trace;
use yas_plan::units::{Layers, Seconds, StepTokens, Tokens};

#[derive(Parser)]
#[command(
    about = "Simulates plans for a model's experts and writes pages that show their traces",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    simulate: Simulate,
}

#[derive(Subcommand)]
enum Command {
    /// Simulates plans; what runs without a command.
    Simulate(Simulate),
    /// Writes the page for a trace JSON file, or without one a page that waits for one.
    Page {
        trace: Option<PathBuf>,
        #[arg(long, short)]
        out: PathBuf,
    },
}

#[derive(Args)]
struct Simulate {
    /// The example machines to run.
    #[arg(long, value_enum, default_values_t = [Example::OneCard, Example::TwoCards, Example::SlowDisk])]
    machine: Vec<Example>,
    /// A JSON file with a machine and a model to run instead, as the `.setup.json` files written.
    #[arg(long)]
    setup: Option<PathBuf>,
    /// The URL of a running yas, to run the machine and the model as it tells of them now.
    #[arg(long, conflicts_with = "setup")]
    yas: Option<String>,
    /// A file of picks that `tools/trace/picks.bt` recorded from the model of `--setup` or `--yas`, to
    /// play back instead of drawing them.
    #[arg(long)]
    picks: Option<PathBuf>,
    /// The tokens to decode; unless given, all that were recorded, or 32.
    #[arg(long)]
    tokens: Option<u32>,
    /// The most drafts each step reads, of those that `--picks` has.
    #[arg(long, default_value_t = 0, requires = "picks")]
    drafts: u32,
    /// Has each step choose how many of them it makes and reads, by what they save.
    #[arg(long)]
    chooses: bool,
    /// Seeds the picks, the jitter and the made-up chances.
    #[arg(long, default_value_t = 7)]
    seed: u64,
    /// The most random delay added to each copy, in milliseconds; none where zero.
    #[arg(long, default_value_t = 0.0)]
    jitter_ms: f64,
    /// How the made-up pick chances of the example model lean.
    #[arg(long, value_enum, default_value_t = Lean::Zipf)]
    skew: Lean,
    /// The Zipf exponent of the example model, where its chances lean so.
    #[arg(long, default_value_t = 1.0)]
    exponent: f64,
    /// What makes the plans.
    #[arg(long, value_enum, default_value_t = Plans::Hottest)]
    plans: Plans,
    /// The experts of each layer the example plan rotates onto a card.
    #[arg(long, default_value_t = 2)]
    rotate: u32,
    /// How many layers ahead a rotating expert's copy may start.
    #[arg(long, default_value_t = 1)]
    lookahead: u32,
    /// The directory to write to.
    #[arg(long, default_value = "plan/out")]
    out: PathBuf,
}

/// How long yas is given to tell its latest values once looked at.
const TOLD: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, ValueEnum)]
enum Example {
    OneCard,
    TwoCards,
    SlowDisk,
}

#[derive(Clone, Copy, ValueEnum)]
enum Plans {
    /// The planner that keeps the hottest experts on the cards, asked before every token.
    Hottest,
    /// One example plan, which rotates experts in every cycle.
    Example,
}

#[derive(Clone, Copy, ValueEnum)]
enum Lean {
    Even,
    Zipf,
}

#[derive(Debug, Error)]
enum ViewError {
    #[error("{path}: {error}")]
    Io { path: PathBuf, error: io::Error },
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Example(#[from] ExampleError),
    #[error(transparent)]
    Planner(#[from] PlannerError),
    #[error(transparent)]
    Recording(#[from] RecordingError),
    #[error(transparent)]
    Sim(#[from] SimError),
    #[error(transparent)]
    Live(#[from] LiveError),
    #[error("{url}: {error}")]
    Http {
        url: String,
        error: Box<ureq::Error>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let done = match cli.command {
        Some(Command::Page { trace, out }) => write_page(trace.as_deref(), &out),
        Some(Command::Simulate(simulate)) => run(&simulate),
        None => run(&cli.simulate),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("plan-view: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Simulate) -> Result<(), ViewError> {
    let skew = match args.skew {
        Lean::Even => Skew::Even,
        Lean::Zipf => Skew::Zipf {
            exponent: args.exponent,
        },
    };
    let setups = match (&args.setup, &args.yas) {
        (Some(path), _) => vec![serde_json::from_str(&read(path)?)?],
        (None, Some(url)) => vec![told(url)?],
        (None, None) => {
            let model = example::model(skew, args.seed);
            let machine = |example: &Example| match example {
                Example::OneCard => example::one_card(),
                Example::TwoCards => example::two_cards(),
                Example::SlowDisk => example::slow_disk(),
            };
            let setup = |machine| Setup {
                machine,
                model: model.clone(),
                lies: Vec::new(),
                drafting: None,
            };
            args.machine.iter().map(machine).map(setup).collect()
        }
    };
    let settings = Settings {
        rotate: args.rotate,
        lookahead: Layers(args.lookahead),
    };
    let picks = args.picks.as_deref().map(read).transpose()?;
    mkdir(&args.out)?;
    for setup in setups {
        let model = &setup.model;
        let recording = picks.as_deref().map(|picks| Recording::parse(picks, model));
        let recording = recording.transpose()?;
        let held = setup.held()?;
        let mut machine = setup.machine.clone();
        if let (Some(told), Some(held), Some(recording)) = (setup.drafting, &held, &recording) {
            let experts = drafting_experts(&machine, model, held, recording);
            machine.drafter = Some(told.without(experts));
        }
        let machine = &machine;
        let all = recording.as_ref().map_or(Tokens(32), Recording::tokens);
        let workload = Workload {
            tokens: args.tokens.map_or(all, Tokens),
            drafts: Tokens(args.drafts),
            chooses: args.chooses,
            seed: args.seed,
            jitter: Seconds::ms(args.jitter_ms),
        };
        // The smallest steps leave the copies the least time.
        let size = StepTokens(if args.chooses { 1 } else { args.drafts + 1 });
        let hottest = Hottest::new(machine, model)?.for_steps_of(size);
        let first = match (args.plans, held) {
            // Where the experts lie already, the first step runs with them there.
            (Plans::Hottest, Some(held)) => Start {
                held,
                transition: Transition::default(),
                plan: Plan::new(model.layers, Vec::new()),
            },
            (Plans::Hottest, None) => {
                Start::cold(machine, model, hottest.first(&Heats::steady(model)))
            }
            (Plans::Example, _) => {
                let first = example::example_plan(machine, model, settings)?;
                Start::cold(machine, model, first)
            }
        };
        let mut next = |_, base: &Holdings, heats: &Heats| match args.plans {
            Plans::Hottest => hottest.next(base, heats),
            Plans::Example => None,
        };
        let recording = recording.as_ref();
        let trace = simulate_by(machine, model, first, &mut next, &workload, recording)?;
        let name = &machine.name;
        write(
            &args.out.join(format!("{name}.setup.json")),
            &serde_json::to_string_pretty(&setup)?,
        )?;
        write(
            &args.out.join(format!("{name}.json")),
            &serde_json::to_string(&trace)?,
        )?;
        write(&args.out.join(format!("{name}.html")), &page(Some(&trace))?)?;
        report(name, &trace);
    }
    write(&args.out.join("viewer.html"), &page(None)?)?;
    println!("wrote to {}", args.out.display());
    Ok(())
}

/// The setup that the yas at `url` tells of now.
fn told(url: &str) -> Result<Setup, ViewError> {
    let get = |path: &str| {
        let url = format!("{}{path}", url.trim_end_matches('/'));
        let body = ureq::get(&url).call();
        let body = body.and_then(|mut said| said.body_mut().read_to_string());
        body.map_err(|error| ViewError::Http {
            url,
            error: Box::new(error),
        })
    };
    let both = || Ok::<_, ViewError>((get("/api/stats")?, get("/api/experts?heat=steps")?));
    // A look has yas tell its latest values between answers, for the next one to see.
    both()?;
    thread::sleep(TOLD);
    let (stats, experts) = both()?;
    let Live {
        setup,
        oldest: (name, age),
    } = live::setup(&stats, &experts)?;
    println!("the oldest value is of {name}, timed {:.0} s ago", age.0);
    Ok(setup)
}

/// Prints the numbers at a glance.
fn report(name: &str, trace: &Trace) {
    let summary = &trace.summary;
    let (counts, parts) = (summary.counts, summary.parts);
    let moves = trace
        .plans
        .iter()
        .map(|planned| planned.transition.moves.len());
    println!(
        "{name}: plans: {}, moves made once: {}, experts moved in every cycle at last: {}; {:.2} ms a token ({:.2} ms steady: begin {:.2}, layers {:.2}, head {:.2}, \
         sampling {:.2}, drafting {:.2}, waits {:.2}); {} steps, {} of {} drafts kept; {} copies; {} rows brought up to date; items waited {} times, {:.2} ms in all, for {} late \
         steps; {} of {} picks lay in two places, {} were read from the disk; {} broken limits",
        trace.plans.len(),
        moves.sum::<usize>(),
        trace.plans.last().map_or(0, |last| last.plan.entries.len()),
        summary.per_token.0 * 1e3,
        summary.steady_per_token.0 * 1e3,
        parts.begin.0 * 1e3,
        parts.layers.0 * 1e3,
        parts.head.0 * 1e3,
        parts.sampling.0 * 1e3,
        parts.drafting.0 * 1e3,
        parts.waited.0 * 1e3,
        summary.steps,
        summary.drafts_kept,
        summary.drafts_read,
        counts.copies,
        summary.rows.count,
        summary.waited.count,
        summary.waited.seconds.0 * 1e3,
        counts.would_expire,
        counts.two_places,
        counts.runs,
        summary.picks_read.count,
        summary.broken,
    );
}

fn write_page(trace: Option<&Path>, out: &Path) -> Result<(), ViewError> {
    let trace: Option<Trace> = match trace {
        Some(path) => Some(serde_json::from_str(&read(path)?)?),
        None => None,
    };
    if let Some(dir) = out.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        mkdir(dir)?;
    }
    write(out, &page(trace.as_ref())?)
}

fn read(path: &Path) -> Result<String, ViewError> {
    fs::read_to_string(path).map_err(|error| ViewError::Io {
        path: path.to_owned(),
        error,
    })
}

fn write(path: &Path, text: &str) -> Result<(), ViewError> {
    fs::write(path, text).map_err(|error| ViewError::Io {
        path: path.to_owned(),
        error,
    })
}

fn mkdir(path: &Path) -> Result<(), ViewError> {
    fs::create_dir_all(path).map_err(|error| ViewError::Io {
        path: path.to_owned(),
        error,
    })
}
