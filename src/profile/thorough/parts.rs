//! The parts of a run, each done by a process of its own that is ended once it no longer tells anything.

#[cfg(test)]
mod tests;

use super::measured::Card;
use super::{Measuring, ThoroughError, kernel_tests};
use crate::alone::Operation;
use crate::gpu::{Ordinal, OwnKernels};
use crate::model::asked::Asked;
use serde_json::json;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use std::{env, thread};

/// How long a part may tell nothing: those that write a line for each thing they time, and those that load a model.
const QUIET: Duration = Duration::from_mins(5);
const QUIET_WITH_A_MODEL: Duration = Duration::from_mins(90);

/// How many operations in a row may break the card's work before the rest is left out.
const MOST_BROKEN: usize = 5;

/// After how many values of settings yas's own are timed again.
const OWN_AGAIN: usize = 8;

/// How many of the last lines that a part printed tell why it failed.
const LAST_LINES: usize = 5;

/// The file that tells what the card is.
pub const CARD: &str = "card.json";

/// Something to measure, and the file in the folder that it goes to.
#[derive(Debug, PartialEq)]
pub struct Part {
    /// What it is, for whoever waits for it.
    pub about: String,
    pub file: PathBuf,
    pub work: Work,
}

/// What a part measures. Models go by their places among those asked for.
#[derive(Debug, PartialEq)]
pub enum Work {
    /// Whether single kernels give what the CPU does, by the program given of yas's tests.
    Tests(PathBuf),
    /// The card's basic speeds, a line each.
    Basics,
    /// The operations by themselves, a line each.
    Operations,
    /// All that a quick profile tells of a model.
    Profile { model: usize, with: With },
    /// How fast a model answers and reads, with a setting held as `--hold-settings` takes it, or by yas's own.
    Speeds { model: usize, held: Option<String> },
}

/// The kernels that a model is profiled with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum With {
    /// Those that yas runs.
    Own,
    /// Those that the card shares with the ones before it, by the architectures whose own kernels still run.
    Shared(OwnKernels),
    /// yas's with `--with-scissors=fp8`.
    OwnInFp8,
}

impl With {
    /// What is asked of a model that runs these, where `asked` is asked of it else.
    pub fn of(self, asked: Asked) -> Asked {
        match self {
            Self::Own => asked,
            Self::Shared(own_kernels) => Asked {
                own_kernels,
                ..asked
            },
            Self::OwnInFp8 => Asked {
                fp8_products: true,
                ..asked
            },
        }
    }
}

impl Work {
    /// The model that it needs, if any.
    pub const fn model(&self) -> Option<usize> {
        match *self {
            Self::Profile { model, .. } | Self::Speeds { model, .. } => Some(model),
            Self::Tests(_) | Self::Basics | Self::Operations => None,
        }
    }

    /// How long it may tell nothing.
    const fn quiet(&self) -> Duration {
        match self {
            Self::Tests(_) | Self::Basics | Self::Operations => QUIET,
            Self::Profile { .. } | Self::Speeds { .. } => QUIET_WITH_A_MODEL,
        }
    }
}

/// What there is to measure as `asked` on `card`, what tells the most first.
pub fn all(asked: &Measuring, card: &Card) -> Vec<Part> {
    let mut parts = Vec::new();
    if let Some(program) = asked.tests.clone().or_else(tests_beside) {
        parts.push(Part {
            about: "yas's tests of single kernels".to_owned(),
            file: "tests.json".into(),
            work: Work::Tests(program),
        });
    }
    let runs = profiles(card);
    for model in 0..asked.models.len() {
        let n = model + 1;
        parts.extend(runs.iter().map(|&(name, with)| Part {
            about: format!("a profile of model {n}, `{name}`"),
            file: format!("model-{n}/{name}.json").into(),
            work: Work::Profile { model, with },
        }));
    }
    parts.push(Part {
        about: "the card's basic speeds".to_owned(),
        file: "basics.jsonl".into(),
        work: Work::Basics,
    });
    parts.push(Part {
        about: "the kernels by themselves".to_owned(),
        file: "operations.jsonl".into(),
        work: Work::Operations,
    });
    for model in 0..asked.models.len() {
        let n = model + 1;
        let runs = with_own(&card.trials).into_iter().enumerate();
        parts.extend(runs.map(|(at, held)| {
            let name = held.unwrap_or("own");
            Part {
                about: format!("model {n} with the setting `{name}`"),
                file: format!("settings-{n}/{at:03}-{name}.json").into(),
                work: Work::Speeds {
                    model,
                    held: held.map(str::to_owned),
                },
            }
        }));
    }
    parts
}

/// What a run leaves out for how this program was built, and the commands that build one which measures it too.
#[derive(Debug)]
pub struct LeftOut {
    pub about: String,
    pub commands: String,
}

/// What a run of `parts` on `card` leaves out so, if anything.
pub fn left_out(parts: &[Part], card: &Card) -> Option<LeftOut> {
    let has_sizes = card.architecture() == "Blackwell";
    let tests = !parts.iter().any(|part| matches!(part.work, Work::Tests(_)));
    let sizes = has_sizes && cfg!(not(feature = "resized-kernels"));
    let what = [
        (
            tests,
            "the tests of single kernels, which tell whether each computes what the CPU does",
        ),
        (
            sizes,
            "the kernels built with other sizes, which tell whether those suit the card better",
        ),
    ];
    let what: Vec<_> = (what.iter())
        .filter_map(|(left_out, what)| left_out.then_some(*what))
        .collect();
    if what.is_empty() {
        return None;
    }
    let features = match (has_sizes, cfg!(feature = "cuda"), cfg!(feature = "amd")) {
        (true, _, false) => " --features resized-kernels",
        (true, _, true) => " --features resized-kernels,amd",
        (false, true, false) => "",
        (false, true, true) => " --features amd",
        (false, false, _) => " --no-default-features --features amd",
    };
    let version = env!("CARGO_PKG_VERSION");
    let tests = format!("cargo test --release --locked --lib --no-run{features}");
    Some(LeftOut {
        about: format!(
            "This build of yas leaves out {}. One built from its source by these commands measures all, and the README \
             tells what they need. The last one takes the models and options of this run too, but a new folder.",
            what.join(", and ")
        ),
        commands: format!(
            "git clone --branch v{version} https://github.com/Licenser/yas\n\
             cd yas\n\
             cargo build --release --locked --bin yas{features}\n\
             {tests}\n\
             cp \"$({tests} 2>&1 | sed -n 's/.*Executable.*(\\(.*\\))$/\\1/p')\" target/release/yas-tests\n\
             target/release/yas profile --thorough --output yas-profile-from-source\n"
        ),
    })
}

/// The profiles of a model on `card`, each with its name: first with the kernels that it shares with the cards before
/// it where it has its own, and by yas's own twice, to tell how far runs stray.
fn profiles(card: &Card) -> Vec<(&'static str, With)> {
    let mut shared = OwnKernels::default();
    let name = match card.architecture() {
        "Ada" => {
            shared.ada = false;
            "no-ada"
        }
        "Blackwell" => {
            shared.blackwell = false;
            "no-blackwell"
        }
        "Rdna4" => {
            shared.rdna4 = false;
            "no-rdna4"
        }
        _ => return vec![("own", With::Own), ("own-again", With::Own)],
    };
    vec![
        (name, With::Shared(shared)),
        ("own", With::Own),
        ("own-in-fp8", With::OwnInFp8),
        ("own-again", With::Own),
    ]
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
    let program = env::current_exe().ok()?.with_file_name("yas-tests");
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
    /// The arguments of `yas profile` that the process of a part takes too.
    arguments: Vec<OsString>,
}

impl Folder {
    /// The one at `path`, made where it is missing, for what `arguments` ask of `yas profile`.
    pub fn at(path: &Path, arguments: Vec<OsString>) -> io::Result<Self> {
        fs::create_dir_all(path)?;
        let path = path.canonicalize()?;
        let log = path.with_added_extension("log");
        let ways = path.with_added_extension("ways.toml");
        Ok(Self {
            path,
            log,
            ways,
            arguments,
        })
    }

    /// The file of the ways of work that were timed.
    pub fn ways(&self) -> &Path {
        &self.ways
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

    /// What the card is, which is asked first: the GPU `asked` for, or else the one that yas picks.
    pub fn card(&self, asked: Option<Ordinal>) -> Result<Card, ThoroughError> {
        let name = Path::new(CARD);
        if self.read(name)?.is_none() {
            let done = self.process(name, QUIET)?;
            done.map_err(ThoroughError::Card)?;
        }
        let card = self.told()?;
        let of = card.ordinal();
        match asked.filter(|&asked| asked != of) {
            Some(asked) => Err(ThoroughError::OtherCard { of, asked }),
            None => Ok(card),
        }
    }

    /// The card that the folder tells of.
    pub fn told(&self) -> Result<Card, ThoroughError> {
        let text = self.read(CARD)?;
        let text = text.ok_or_else(|| ThoroughError::Card("it told nothing".to_owned()))?;
        Ok(serde_json::from_str(&text)?)
    }

    /// Notes that `model` could not be loaded.
    pub fn note_unloaded(&self, model: usize) -> io::Result<()> {
        fs::write(self.path(unloaded(model)), "")
    }

    /// Has the parts of `model` run again, where it could not be loaded before.
    pub fn try_again(&self, model: usize) -> io::Result<()> {
        match fs::remove_file(self.path(unloaded(model))) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }

    /// Whether `model` could not be loaded and none of its `parts` is done.
    pub fn gave_up(&self, model: usize, parts: &[Part]) -> bool {
        let of_model = |part: &&Part| part.work.model() == Some(model);
        let mut parts = parts.iter().filter(of_model);
        self.path(unloaded(model)).exists() && !parts.any(|part| self.path(&part.file).exists())
    }

    /// Whether `part` needs no run any more, which the operations tell by their count.
    pub fn is_done(&self, part: &Part) -> bool {
        let (file, note) = (self.path(&part.file), self.path(failed(&part.file)));
        part.work != Work::Operations && file.exists() && !note.exists()
    }

    /// Does `part` unless it is done, and tells why it failed if it did.
    pub fn run(&self, part: &Part) -> io::Result<Option<String>> {
        if self.is_done(part) {
            return Ok(None);
        }
        let (file, note) = (self.path(&part.file), self.path(failed(&part.file)));
        let is_whole = part.work != Work::Operations;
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
            Work::Operations => self.operations(&part.file)?,
            work => self.process(&part.file, work.quiet())?,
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

    /// Has a process of this program do the part that writes the file called `name`, and tells why it failed if it did:
    /// one that tells nothing for `quiet` is ended.
    fn process(&self, name: &Path, quiet: Duration) -> io::Result<Result<(), String>> {
        let mut command = Command::new(env::current_exe()?);
        command.arg("profile").arg("--part").arg(name);
        command.args(&self.arguments).env("NO_COLOR", "1");
        if env::var_os("RUST_LOG").is_none() {
            command.env("RUST_LOG", "warn");
        }
        self.watch(&mut command, None, name, quiet)
    }

    /// Times every operation that the file called `name` lacks. One that breaks the card's work is told there as well,
    /// and a new process goes on after it.
    fn operations(&self, name: &Path) -> io::Result<Result<(), String>> {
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
            let Err(why) = self.process(name, Work::Operations.quiet())? else {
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

/// The file that is there once `model` could not be loaded.
fn unloaded(model: usize) -> PathBuf {
    format!("model-{}/unloaded", model + 1).into()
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
