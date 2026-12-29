//! The parts of a run, each done by a process of its own that is ended once it no longer tells anything.

#[cfg(test)]
mod tests;

use crate::Measuring;
use crate::kernel_tests;
use crate::measured::Card;
use serde_json::{Value, json};
use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use std::{env, thread};
use yas::alone::Operation;
use yas::gpu::Ordinal;

/// How long a part may tell nothing: those that write a line for each thing they time, and those that load a model.
const QUIET: Duration = Duration::from_mins(5);
const QUIET_WITH_A_MODEL: Duration = Duration::from_mins(90);

/// How many operations in a row may break the card's work before the rest is left out.
const MOST_BROKEN: usize = 5;

/// After how many values of settings yas's own are timed again.
const OWN_AGAIN: usize = 8;

/// How many of the last lines that a part printed tell why it failed.
const LAST_LINES: usize = 5;

/// Something to measure, and the file in the folder that it goes to.
#[derive(Debug, PartialEq)]
pub struct Part {
    /// What it is, for whoever waits for it.
    pub about: String,
    pub file: PathBuf,
    pub work: Work,
}

/// How a part is done.
#[derive(Debug, PartialEq)]
pub enum Work {
    /// The tests of single kernels, by the program given.
    Tests(PathBuf),
    /// By this program.
    Once(Step),
    /// The operations by themselves, each a line of the file.
    Operations(Ordinal),
}

/// A step of this program that writes a file of its own.
#[derive(Debug, PartialEq)]
pub struct Step {
    name: &'static str,
    model: Option<PathBuf>,
    /// The arguments beside the model and the file.
    options: Vec<OsString>,
    /// Whether it goes by the ways of work that a step before it timed.
    knows_ways: bool,
    quiet: Duration,
}

impl Step {
    /// Its arguments, where it writes to `file` and the ways of work that were timed are in the file `ways`.
    fn arguments(&self, file: PathBuf, ways: &Path) -> Vec<OsString> {
        let model = self.model.iter().map(OsString::from);
        let ways = self.knows_ways.then(|| ["--ways".into(), ways.into()]);
        let options = self.options.iter().cloned();
        let name = OsString::from(self.name);
        [name]
            .into_iter()
            .chain(model)
            .chain(["--output".into(), file.into()])
            .chain(ways.into_iter().flatten())
            .chain(options)
            .collect()
    }
}

/// What there is to measure as `asked` on `card`, what tells the most first.
pub fn all(asked: &Measuring, card: &Card) -> Vec<Part> {
    let gpu = card.ordinal();
    let mut parts = Vec::new();
    if let Some(program) = asked.tests.clone().or_else(tests_beside) {
        parts.push(Part {
            about: "yas's tests of single kernels".to_owned(),
            file: "tests.json".into(),
            work: Work::Tests(program),
        });
    }
    let of_model = |name, model: &Path, options: &[&str]| {
        let mut all: Vec<OsString> = vec!["--gpu".into(), gpu.to_string().into()];
        all.extend(options.iter().map(OsString::from));
        all.extend(asked.options.iter().cloned());
        Work::Once(Step {
            name,
            model: Some(model.to_owned()),
            options: all,
            knows_ways: name == "speeds",
            quiet: QUIET_WITH_A_MODEL,
        })
    };
    let runs = profiles(card);
    for (n, model) in (1..).zip(&asked.models) {
        parts.extend(runs.iter().map(|(name, option)| Part {
            about: format!("a profile of model {n}, `{name}`"),
            file: format!("model-{n}/{name}.json").into(),
            work: of_model("model", model, option.as_slice()),
        }));
    }
    parts.push(Part {
        about: "the card's basic speeds".to_owned(),
        file: "basics.jsonl".into(),
        work: Work::Once(Step {
            name: "basics",
            model: None,
            options: vec![gpu.to_string().into()],
            knows_ways: false,
            quiet: QUIET,
        }),
    });
    parts.push(Part {
        about: "the kernels by themselves".to_owned(),
        file: "operations.jsonl".into(),
        work: Work::Operations(gpu),
    });
    for (n, model) in (1..).zip(&asked.models) {
        let runs = with_own(&card.trials);
        parts.extend(runs.into_iter().enumerate().map(|(at, held)| {
            let name = held.unwrap_or("own");
            let options = held.map(|held| ["--hold-settings", held]);
            let options = options.as_ref().map_or(&[][..], |options| &options[..]);
            Part {
                about: format!("model {n} with the setting `{name}`"),
                file: format!("settings-{n}/{at:03}-{name}.json").into(),
                work: of_model("speeds", model, options),
            }
        }));
    }
    parts
}

/// The profiles of a model on `card`, each with its name and the option that it is taken with: first with the kernels that
/// it shares with the cards before it where it has its own, and by yas's own twice, to tell how far runs stray.
fn profiles(card: &Card) -> Vec<(&'static str, Option<&'static str>)> {
    let shared = match card.gpu.get("kernels").and_then(Value::as_str) {
        Some("Ada") => ("no-ada", Some("--no-ada")),
        Some("Blackwell") => ("no-blackwell", Some("--no-blackwell")),
        _ => return vec![("own", None), ("own-again", None)],
    };
    let in_fp8 = ("own-in-fp8", Some("--fp8-products"));
    vec![shared, ("own", None), in_fp8, ("own-again", None)]
}

/// The settings `held` one after another, none for yas's own at both ends and after every [`OWN_AGAIN`].
fn with_own(held: &[String]) -> Vec<Option<&str>> {
    let mut runs = vec![None];
    for some in held.chunks(OWN_AGAIN) {
        runs.extend(some.iter().map(|held| Some(held.as_str())));
        runs.push(None);
    }
    runs
}

/// The program of yas's tests in this program's folder, if it is there.
fn tests_beside() -> Option<PathBuf> {
    let program = env::current_exe()
        .ok()?
        .with_file_name("blackwell-profile-tests");
    program.is_file().then_some(program)
}

/// Writes `text` to the file at `path`, which has it whole or not at all.
pub fn write_whole(path: &Path, text: &str) -> io::Result<()> {
    let mut beside = path.as_os_str().to_owned();
    beside.push(".part");
    fs::write(&beside, text)?;
    fs::rename(beside, path)
}

/// Where a run writes to.
pub struct Folder {
    path: PathBuf,
    /// Where the parts print to, beside the folder.
    log: PathBuf,
    /// The ways of work that a run by yas's own settings timed, beside the folder too, as it names the models' files.
    ways: PathBuf,
}

impl Folder {
    /// The one at `path`, made where it is missing.
    pub fn at(path: &Path) -> io::Result<Self> {
        fs::create_dir_all(path)?;
        let path = path.canonicalize()?;
        let log = path.with_added_extension("log");
        let ways = path.with_added_extension("ways.toml");
        Ok(Self { path, log, ways })
    }

    /// The file called `name` in it.
    pub fn path(&self, name: impl AsRef<Path>) -> PathBuf {
        self.path.join(name)
    }

    /// The text of the file called `name`, none where it is missing.
    pub fn read(&self, name: impl AsRef<Path>) -> io::Result<Option<String>> {
        match fs::read_to_string(self.path(name)) {
            Ok(text) => Ok(Some(text)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Why `part` failed, if it did when it ran last.
    pub fn failure(&self, part: &Part) -> io::Result<Option<String>> {
        self.read(failed(&part.file))
    }

    /// What the card is, which is asked first: the GPU `asked` for, or else the first Blackwell card.
    pub fn card(&self, asked: Option<Ordinal>) -> Result<Card, Box<dyn Error>> {
        if self.read("card.json")?.is_none() {
            let gpu = asked.map(|gpu| ["--gpu".into(), gpu.to_string().into()]);
            let step = Step {
                name: "card",
                model: None,
                options: gpu.into_iter().flatten().collect(),
                knows_ways: false,
                quiet: QUIET,
            };
            self.do_step(&step, Path::new("card.json"))??;
        }
        let text = self.read("card.json")?.ok_or("the card told nothing")?;
        let card: Card = serde_json::from_str(&text)?;
        let of = card.ordinal();
        if let Some(asked) = asked.filter(|&asked| asked != of) {
            return Err(format!(
                "the folder is of GPU {of} and not of {asked}: --output names another"
            )
            .into());
        }
        Ok(card)
    }

    /// Does `part` unless it is done, and tells why it failed if it did.
    pub fn run(&self, part: &Part) -> io::Result<Option<String>> {
        let (file, note) = (self.path(&part.file), self.path(failed(&part.file)));
        let is_whole = !matches!(part.work, Work::Operations(_));
        if is_whole && file.exists() && !note.exists() {
            return Ok(None);
        }
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent)?;
        }
        if is_whole && file.exists() {
            fs::remove_file(&file)?;
        }
        let done = match &part.work {
            Work::Tests(program) => {
                let told = kernel_tests::run(self, program)?;
                write_whole(&file, &serde_json::to_string_pretty(&told)?)?;
                Ok(())
            }
            Work::Once(step) => self.do_step(step, &part.file)?,
            Work::Operations(gpu) => self.operations(*gpu, &part.file)?,
        };
        match done {
            Ok(()) => {
                if note.exists() {
                    fs::remove_file(note)?;
                }
                Ok(None)
            }
            Err(why) => {
                fs::write(note, &why)?;
                Ok(Some(why))
            }
        }
    }

    /// Has this program do `step`, which writes the file called `name`, and tells why it failed if it did.
    fn do_step(&self, step: &Step, name: &Path) -> io::Result<Result<(), String>> {
        let mut command = Command::new(env::current_exe()?);
        command.args(step.arguments(self.path(name), &self.ways));
        self.watch(&mut command, None, name, step.quiet)
    }

    /// Times every operation that the file called `name` lacks. One that breaks the card's work is told there as well,
    /// and a new process goes on after it.
    fn operations(&self, gpu: Ordinal, name: &Path) -> io::Result<Result<(), String>> {
        let (all, mut broken) = (Operation::all(), 0);
        loop {
            let text = self.read(name)?.unwrap_or_default();
            let whole = &text[..text.rfind('\n').map_or(0, |end| end + 1)];
            if whole.len() < text.len() {
                write_whole(&self.path(name), whole)?;
            }
            let from = whole.lines().count();
            if from >= all.len() {
                return Ok(Ok(()));
            }
            let step = Step {
                name: "operations",
                model: None,
                options: vec![gpu.to_string().into(), from.to_string().into()],
                knows_ways: false,
                quiet: QUIET,
            };
            let Err(why) = self.do_step(&step, name)? else {
                continue;
            };
            let text = self.read(name)?.unwrap_or_default();
            let done = text.matches('\n').count();
            broken = if done > from { 1 } else { broken + 1 };
            if broken > MOST_BROKEN {
                return Ok(Err(why));
            }
            // What the broken one had begun to write goes with its line.
            let whole = &text[..text.rfind('\n').map_or(0, |end| end + 1)];
            let mut told = serde_json::to_value(all[done])?;
            told["broke"] = json!(why);
            write_whole(&self.path(name), &format!("{whole}{told}\n"))?;
        }
    }

    /// Runs `command` until it ends, and tells why it failed if it did: it is ended once neither the file called `name`
    /// nor what it prints has grown for `quiet`. Its results go to `output`, or else to where it prints errors.
    pub fn watch(
        &self,
        command: &mut Command,
        output: Option<File>,
        name: &Path,
        quiet: Duration,
    ) -> io::Result<Result<(), String>> {
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log)?;
        let before = log.metadata()?.len();
        let output = output.map_or_else(|| log.try_clone(), Ok)?;
        command.stdin(Stdio::null()).stdout(output).stderr(log);
        let mut child = command.spawn()?;
        let sizes = || [self.path(name), self.log.clone()].map(|path| length(&path));
        let (mut seen, mut since) = (sizes(), Instant::now());
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break Some(status);
            }
            let now = sizes();
            if now != seen {
                (seen, since) = (now, Instant::now());
            }
            if since.elapsed() > quiet {
                child.kill()?;
                child.wait()?;
                break None;
            }
            thread::sleep(Duration::from_millis(100));
        };
        let how = match status {
            Some(status) if status.success() => return Ok(Ok(())),
            Some(status) => status.to_string(),
            None => format!("it told nothing for {} seconds", quiet.as_secs()),
        };
        let printed = fs::read(&self.log)?;
        let from = usize::try_from(before).map_or(0, |before| before.min(printed.len()));
        let printed = String::from_utf8_lossy(&printed[from..]).into_owned();
        Ok(Err(format!("{how}\n{}", last_lines(&printed))))
    }
}

/// Where it is told why the part that goes to `file` failed.
fn failed(file: &Path) -> PathBuf {
    file.with_added_extension("failed")
}

fn length(path: &Path) -> u64 {
    path.metadata().map_or(0, |file| file.len())
}

/// The last lines of `printed` without paths.
fn last_lines(printed: &str) -> String {
    let lines: Vec<&str> = printed
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let last = &lines[lines.len().saturating_sub(LAST_LINES)..];
    let last: Vec<String> = last.iter().map(|line| without_paths(line)).collect();
    last.join("\n")
}

/// `line` with `<path>` for each word that holds a path, but for those of yas's code.
pub fn without_paths(line: &str) -> String {
    let word = |word: &str| {
        let is_path =
            word.contains(['/', '\\']) || word.contains(".gguf") || word.contains(".basalt");
        if is_path && !word.starts_with("src/") {
            "<path>".to_owned()
        } else {
            word.to_owned()
        }
    };
    line.split(' ').map(word).collect::<Vec<_>>().join(" ")
}
