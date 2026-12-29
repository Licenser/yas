//! Measures yas's own kernels for Blackwell on a card of that architecture, and writes a report of it with all times.
//! Each part runs in a process of its own, so that a kernel that breaks the card's work ends that part alone.
#![deny(clippy::pedantic)]

mod kernel_tests;
mod measured;
mod parts;
mod report;
#[cfg(test)]
mod tests;

use clap::{Args, Parser, Subcommand};
use parts::Folder;
use serde::Serialize;
use std::error::Error;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use tracing_subscriber::EnvFilter;
use yas::alone::{Alone, Build, Operation};
use yas::cli::{self, Profiling};
use yas::gpu::basics::Basics;
use yas::gpu::{Gpu, Ordinal};
use yas::profile::Profile;
use yas::profile::apart::{Bare, Speeds, text_of};

/// Measures what yas's own kernels for NVIDIA's Blackwell cards are worth on this machine's card, for some hours, and
/// writes a report.
///
/// All of it goes into one folder: `report.md` to read, and beside it every single time. The parts that tell the most
/// come first, and the report is written anew after each. The same command goes on where a run was stopped, and tries
/// again what failed. Nothing else should use the card meanwhile. The folder holds no paths, no names of files or users
/// and no serial numbers, and is sent nowhere; what the parts print goes into a file beside it, which can hold paths.
#[derive(Debug, Parser)]
#[command(version, args_conflicts_with_subcommands = true)]
struct Cli {
    #[command(subcommand)]
    step: Option<Step>,
    #[command(flatten)]
    asked: Measuring,
}

/// What to measure.
#[derive(Debug, Args)]
struct Measuring {
    /// The name of an installed model, or a model's file; given again for each further model, the most important first.
    /// Without one, the kernels are timed by themselves alone.
    #[arg(long = "model", value_name = "MODEL")]
    models: Vec<PathBuf>,

    /// The folder to write to.
    #[arg(long, value_name = "FOLDER", default_value = "blackwell-profile")]
    output: PathBuf,

    /// The card's ordinal; the first Blackwell card when none is given.
    #[arg(long)]
    gpu: Option<Ordinal>,

    /// The program of yas's tests, as `cargo test --release --lib --features blackwell-profile --no-run` builds it.
    /// When none is given, that is `blackwell-profile-tests` in this program's folder, if it is there.
    #[arg(long, value_name = "PROGRAM")]
    tests: Option<PathBuf>,

    /// Options for every run of a model, as `yas profile` takes them.
    #[arg(last = true)]
    options: Vec<OsString>,
}

/// A part that this program has a process of its own do.
#[derive(Debug, Subcommand)]
#[command(hide = true)]
enum Step {
    /// Tells what the card and the machine are.
    Card {
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        gpu: Option<Ordinal>,
    },
    /// Measures the card's basic speeds, a line each.
    Basics {
        #[arg(long)]
        output: PathBuf,
        gpu: Ordinal,
    },
    /// Times the operations from the one numbered `from` on, a line each.
    Operations {
        #[arg(long)]
        output: PathBuf,
        gpu: Ordinal,
        from: usize,
    },
    /// Profiles a model.
    Model(Profiling),
    /// Times a model's answer and reads alone.
    Speeds {
        #[command(flatten)]
        of: Box<Profiling>,
        /// The file of the ways of work that were timed before.
        #[arg(long)]
        ways: PathBuf,
    },
}

/// The most memory that the basic speeds are measured with.
const MOST: usize = 512 << 20;

impl Step {
    fn run(self) -> Result<(), Box<dyn Error>> {
        match self {
            Self::Card { output, gpu } => {
                let gpu = gpu.map_or_else(first_blackwell, Ok)?;
                Ok(parts::write_whole(&output, &text_of(&Bare::of(gpu)?)?)?)
            }
            Self::Basics { output, gpu } => {
                let gpu = Gpu::new(gpu)?;
                let free = gpu.free()?.0;
                let mut written = Ok(());
                Basics::new(&gpu)?.measure(MOST.min(free / 4), |speed| {
                    if written.is_ok() {
                        written = add_line(&output, &speed);
                    }
                })?;
                Ok(written?)
            }
            Self::Operations { output, gpu, from } => {
                let builds = Build::of(&Gpu::new(gpu)?);
                let alone = Alone::open(gpu, &builds)?;
                for operation in Operation::all().into_iter().skip(from) {
                    add_line(&output, &alone.time(operation)?)?;
                }
                Ok(())
            }
            Self::Model(of) => {
                let chosen = of.chosen(cli::installed().as_ref())?;
                let (asked, template) = (chosen.options.asked(), chosen.options.chat_template());
                let profile = Profile::take(&chosen.path, asked, template)?;
                Ok(parts::write_whole(of.output(), &text_of(&profile)?)?)
            }
            Self::Speeds { of, ways } => {
                let chosen = of.chosen(cli::installed().as_ref())?;
                let (asked, template) = (chosen.options.asked(), chosen.options.chat_template());
                let speeds = Speeds::take(&chosen.path, asked, template, ways)?;
                Ok(parts::write_whole(of.output(), &text_of(&speeds)?)?)
            }
        }
    }
}

/// The first card that runs Blackwell's kernels.
fn first_blackwell() -> Result<Ordinal, Box<dyn Error>> {
    for ordinal in Gpu::usable()? {
        if Gpu::new(ordinal)?.runs_blackwell() {
            return Ok(ordinal);
        }
    }
    Err("no card of this machine runs the kernels for Blackwell; --gpu names another to try the program on".into())
}

/// Adds `measured` to the file at `path`, as one line of JSON.
fn add_line(path: &Path, measured: &impl Serialize) -> io::Result<()> {
    let line = serde_json::to_string(measured)? + "\n";
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(line.as_bytes())
}

fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .init();
    let Cli { step, asked } = Cli::parse();
    let done = match step {
        Some(step) => step.run(),
        None => measure(&asked),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Measures all that is `asked`, and writes the report after each part.
fn measure(asked: &Measuring) -> Result<(), Box<dyn Error>> {
    let folder = Folder::at(&asked.output)?;
    let card = folder.card(asked.gpu)?;
    let parts = parts::all(asked, &card);
    let count = parts.len();
    for (n, part) in parts.iter().enumerate() {
        println!("part {} of {count}: {}", n + 1, part.about);
        if let Some(why) = folder.run(part)? {
            println!("  it failed, and the next one follows: {why}");
        }
        parts::write_whole(&folder.path("report.md"), &report::of(&folder, &parts)?)?;
        parts::write_whole(&folder.path("operations.csv"), &report::csv(&folder)?)?;
    }
    println!("wrote {}", folder.path("report.md").display());
    println!("  nothing was sent anywhere: look through the folder before you share all of it");
    Ok(())
}
