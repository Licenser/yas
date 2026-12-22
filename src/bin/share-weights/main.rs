//! Holds the memory in which runs of yas that follow one another keep a model's weights: it says where,
//! until it is stopped.
#![deny(clippy::pedantic)]

use clap::Parser;
use std::os::fd::AsRawFd;
use std::process::ExitCode;
use std::{io, process, thread};

/// Holds memory for the weights of the models that yas runs one after another, until it is stopped.
/// Prints the setting that has a yas use it.
#[derive(Debug, Parser)]
#[command(version)]
struct Cli {}

fn main() -> ExitCode {
    let Cli {} = Cli::parse();
    let memory = match yas::shared::share() {
        Ok(memory) => memory,
        Err(error) => {
            eprintln!("cannot take memory to share: {error}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "export YAS_SHARED_WEIGHTS=/proc/{}/fd/{}",
        process::id(),
        memory.as_raw_fd()
    );
    if let Err(error) = io::Write::flush(&mut io::stdout()) {
        eprintln!("cannot tell where the memory is: {error}");
        return ExitCode::FAILURE;
    }
    loop {
        thread::park();
    }
}
