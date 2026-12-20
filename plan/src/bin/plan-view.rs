//! Runs example plans through the simulator and writes each trace as JSON, with a page that shows
//! it; or writes the page for a trace recorded elsewhere.

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use thiserror::Error;
use yas_plan::example::{self, ExampleError, Settings, Skew};
use yas_plan::machine::Machine;
use yas_plan::model::Model;
use yas_plan::page::page;
use yas_plan::sim::{SimError, Workload, simulate};
use yas_plan::trace::Trace;
use yas_plan::units::{Layers, Seconds, Tokens};

#[derive(Parser)]
#[command(
    about = "Simulates example expert plans and writes pages that show their traces",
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
    /// Simulates example plans; what runs without a command.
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
    /// The tokens to decode.
    #[arg(long, default_value_t = 32)]
    tokens: u32,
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

#[derive(Clone, Copy, ValueEnum)]
enum Example {
    OneCard,
    TwoCards,
    SlowDisk,
}

#[derive(Clone, Copy, ValueEnum)]
enum Lean {
    Even,
    Zipf,
}

/// A machine and a model to run.
#[derive(Serialize, Deserialize)]
struct Setup {
    machine: Machine,
    model: Model,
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
    Sim(#[from] SimError),
}

fn main() -> Result<(), ViewError> {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Page { trace, out }) => write_page(trace.as_deref(), &out),
        Some(Command::Simulate(simulate)) => run(&simulate),
        None => run(&cli.simulate),
    }
}

fn run(args: &Simulate) -> Result<(), ViewError> {
    let skew = match args.skew {
        Lean::Even => Skew::Even,
        Lean::Zipf => Skew::Zipf {
            exponent: args.exponent,
        },
    };
    let setups = match &args.setup {
        Some(path) => vec![serde_json::from_str(&read(path)?)?],
        None => {
            let model = example::model(skew, args.seed);
            let machine = |example: &Example| match example {
                Example::OneCard => example::one_card(),
                Example::TwoCards => example::two_cards(),
                Example::SlowDisk => example::slow_disk(),
            };
            let setup = |machine| Setup {
                machine,
                model: model.clone(),
            };
            args.machine.iter().map(machine).map(setup).collect()
        }
    };
    let settings = Settings {
        rotate: args.rotate,
        lookahead: Layers(args.lookahead),
    };
    let workload = Workload {
        tokens: Tokens(args.tokens),
        seed: args.seed,
        jitter: Seconds::ms(args.jitter_ms),
    };
    mkdir(&args.out)?;
    for setup in setups {
        let Setup { machine, model } = &setup;
        let plan = example::example_plan(machine, model, settings)?;
        let trace = simulate(machine, model, &plan, &workload)?;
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

/// Prints the numbers at a glance.
fn report(name: &str, trace: &Trace) {
    let summary = &trace.summary;
    let counts = summary.counts;
    println!(
        "{name}: {} entries; {:.2} ms a token ({:.2} ms steady); {} copies; layers waited {} times, \
         {:.2} ms in all, for {} late steps; {} of {} picks lay in two places; {} broken limits",
        trace.plan.entries.len(),
        summary.per_token.0 * 1e3,
        summary.steady_per_token.0 * 1e3,
        counts.copies,
        summary.layers_waited.count,
        summary.layers_waited.seconds.0 * 1e3,
        counts.would_expire,
        counts.two_places,
        counts.runs,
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
