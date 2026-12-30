//! Runs yas's tests of single kernels on the card, each of which compares a kernel's results with the CPU's.

#[cfg(test)]
mod tests;

use super::parts::{Folder, without_paths};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

/// The names of all tests that need a GPU.
const NAMES: &str = include_str!("../../../.github/needs-gpu.txt");

/// How long the tests may print nothing.
const QUIET: Duration = Duration::from_mins(10);

/// How many lines of what a failed test printed are kept.
const KEPT: usize = 12;

/// How a test went.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tested {
    pub name: String,
    pub outcome: Outcome,
    /// What it printed, where it failed.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub printed: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Passed,
    Failed,
    /// It ended the program, or printed nothing for long.
    Broke,
    /// The program has no such test.
    Missing,
}

/// Runs every test by `program`, a process again after each test that ends one.
pub fn run(folder: &Folder, program: &Path) -> io::Result<Vec<Tested>> {
    let program = program.canonicalize()?;
    let mut left: Vec<&str> = NAMES.lines().collect();
    let mut all = Vec::new();
    let output = folder.path("tests.txt");
    while !left.is_empty() {
        let mut command = Command::new(&program);
        command
            .args(["--exact", "--test-threads=1"])
            .args(&left)
            .current_dir(folder.path("."));
        let to = Some(File::create(&output)?);
        let ended = folder.watch(&mut command, to, Path::new("tests.txt"), QUIET)?;
        let text = String::from_utf8_lossy(&fs::read(&output)?).into_owned();
        let mut told = told(&text);
        let broke = told
            .last()
            .is_some_and(|last| last.outcome == Outcome::Broke);
        if let (Err(why), Some(last)) = (&ended, told.last_mut().filter(|_| broke)) {
            last.printed.clone_from(why);
        }
        left.retain(|name| told.iter().all(|test| test.name != *name));
        let none = told.is_empty();
        all.extend(told);
        if !broke || none {
            let printed = ended.err().filter(|_| none).unwrap_or_default();
            let missing = left.drain(..).map(|name| Tested {
                name: name.to_owned(),
                outcome: Outcome::Missing,
                printed: printed.clone(),
            });
            all.extend(missing);
        }
    }
    fs::remove_file(output)?;
    Ok(all)
}

/// How each test went that `text`, what the program printed, tells of: the last one broke where its result is missing.
fn told(text: &str) -> Vec<Tested> {
    let mut tests = Vec::new();
    for line in text.lines() {
        let Some((name, result)) = line
            .strip_prefix("test ")
            .and_then(|line| line.split_once(" ... "))
        else {
            continue;
        };
        let name = name.strip_suffix(" - should panic").unwrap_or(name);
        let outcome = match result.trim() {
            "ok" => Outcome::Passed,
            "ignored" => Outcome::Missing,
            result if result.starts_with("FAILED") => Outcome::Failed,
            _ => Outcome::Broke,
        };
        let printed = if outcome == Outcome::Failed {
            printed(text, name)
        } else {
            String::new()
        };
        tests.push(Tested {
            name: name.to_owned(),
            outcome,
            printed,
        });
    }
    tests
}

/// The first lines that the test called `name` printed, which the program repeats once all have run.
fn printed(text: &str, name: &str) -> String {
    let start = format!("---- {name} stdout ----");
    let lines = text.lines().skip_while(|line| *line != start).skip(1);
    let lines = lines.take_while(|line| !line.starts_with("---- ") && *line != "failures:");
    let lines = lines.filter(|line| !line.trim().is_empty()).take(KEPT);
    lines.map(without_paths).collect::<Vec<_>>().join("\n")
}
