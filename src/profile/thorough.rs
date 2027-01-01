//! What `yas profile --thorough` measures of a card, for some hours: the kernels by themselves, the card's basic speeds
//! and models, also with yas's settings at other values. It writes a report of it into a folder with all times. Each
//! part runs in a process of its own, so that a kernel that breaks the card's work ends that part alone.

mod kernel_tests;
mod measured;
mod parts;
mod report;
#[cfg(test)]
mod tests;

use super::apart::{Bare, Speeds, text_of};
use super::{Profile, ProfileError};
use crate::alone::{Alone, Build, Operation};
#[cfg(feature = "warps")]
use crate::gpu::basics::Basics;
use crate::gpu::{Gpu, GpuError, HeldError, Ordinal};
use crate::model::asked::{Asked, Named};
use parts::{CARD, Folder, LeftOut, Part, Work};
use serde::Serialize;
#[cfg(feature = "warps")]
use std::cmp::Reverse;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Why there is no thorough profile.
#[derive(Debug, thiserror::Error)]
pub enum ThoroughError {
    #[error("cannot read or write the profile's folder: {0}")]
    Io(#[from] io::Error),
    #[error("cannot read what a part of the profile wrote: {0}")]
    Unread(#[from] serde_json::Error),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Profile(Box<ProfileError>),
    #[error("the folder is of another version of yas, whose settings this one does not have: {0}")]
    Setting(#[from] HeldError),
    #[error(
        "a thorough profile is of an NVIDIA or AMD card, and yas has kernels for none of this machine"
    )]
    NoCard,
    #[error("the card cannot be asked: {0}")]
    Card(String),
    #[error("the folder is of GPU {of} and not of {asked}: --output names another")]
    OtherCard { of: Ordinal, asked: Ordinal },
    #[error("the profile has no part {}", .0.display())]
    NoPart(PathBuf),
}

impl From<ProfileError> for ThoroughError {
    fn from(error: ProfileError) -> Self {
        Self::Profile(Box::new(error))
    }
}

/// What to measure.
#[derive(Debug)]
pub struct Measuring {
    /// The most important first; without any, the kernels are timed by themselves alone.
    pub models: Vec<Model>,
    /// The folder to write to.
    pub output: PathBuf,
    /// The card, or else the roomiest.
    pub gpu: Option<Ordinal>,
    /// The program of yas's tests, or else `yas-tests` in this program's folder, if it is there.
    pub tests: Option<PathBuf>,
    /// The arguments of `yas profile` that asked for all of this, which the process of each part takes too.
    pub arguments: Vec<OsString>,
}

/// A model to measure.
#[derive(Debug)]
pub struct Model {
    pub path: PathBuf,
    /// Everything asked of it but the card.
    pub asked: Asked,
    /// What writes its prompts, or else its own chat template.
    pub template: Option<PathBuf>,
}

/// The most memory that the basic speeds are measured with.
#[cfg(feature = "warps")]
const MOST: usize = 512 << 20;

impl Measuring {
    /// Measures all parts that the folder lacks or that failed, tells each to `tell` and writes the report after it.
    ///
    /// # Errors
    ///
    /// [`ThoroughError`] when the card cannot be asked, or the folder cannot be written.
    pub fn all(&self, tell: impl Fn(&str)) -> Result<(), ThoroughError> {
        let folder = Folder::at(&self.output, self.arguments.clone())?;
        let card = folder.card(self.gpu)?;
        let parts = parts::all(self, &card);
        if let Some(LeftOut { about, commands }) = parts::left_out(&parts, &card) {
            tell(&format!("{about}\n\n{commands}"));
        }
        let count = parts.len();
        // What the last run for a setting took, and of which model.
        let mut last: Option<(usize, Duration)> = None;
        for model in 0..self.models.len() {
            folder.try_again(model)?;
        }
        for (n, part) in parts.iter().enumerate() {
            let model = part.work.model();
            if model.is_some_and(|model| folder.gave_up(model, &parts)) {
                continue;
            }
            let of_settings = |part: &Part| matches!(part.work, Work::Speeds { .. });
            let left = last.filter(|(of, _)| of_settings(part) && model == Some(*of));
            let left = left.map_or_else(String::new, |(of, took)| {
                let left = (parts[n..].iter()).filter(|part| {
                    of_settings(part) && part.work.model() == Some(of) && !folder.is_done(part)
                });
                let left = told_left(took, left.count());
                format!(", about {left} left for model {}", of + 1)
            });
            tell(&format!("part {} of {count}{left}: {}", n + 1, part.about));
            let (was_done, began) = (folder.is_done(part), Instant::now());
            let failed = folder.run(part)?;
            if of_settings(part) && failed.is_none() && !was_done {
                last = model.map(|model| (model, began.elapsed()));
            }
            if let Some(why) = failed {
                let next = if model.is_some_and(|model| folder.gave_up(model, &parts)) {
                    "it failed, and the model's other parts are left out, as it cannot be loaded"
                } else {
                    "it failed, and the next one follows"
                };
                tell(&format!("  {next}: {why}"));
            }
            parts::write_whole(&folder.path("report.md"), &report::of(&folder, &parts)?)?;
            parts::write_whole(&folder.path("operations.csv"), &report::csv(&folder)?)?;
        }
        tell(&format!("wrote {}", folder.path("report.md").display()));
        tell("  yas sent it nowhere: look through the folder before you share all of it");
        Ok(())
    }

    /// Does the part that writes the file `name` of the folder.
    ///
    /// # Errors
    ///
    /// [`ThoroughError`] when it cannot be done, or there is none.
    pub fn part(&self, name: &Path) -> Result<(), ThoroughError> {
        let folder = Folder::at(&self.output, self.arguments.clone())?;
        if name == Path::new(CARD) {
            let card = Bare::of(measured_card(self.gpu)?)?;
            return Ok(parts::write_whole(&folder.path(name), &text_of(&card)?)?);
        }
        let card = folder.told()?;
        let mut parts = parts::all(self, &card).into_iter();
        let part = parts.find(|part| part.file == name);
        let part = part.ok_or_else(|| ThoroughError::NoPart(name.to_owned()))?;
        let model = part.work.model();
        let done = self.measure(part, &folder, card.ordinal());
        let unloaded = matches!(&done, Err(ThoroughError::Profile(error)) if matches!(
            **error,
            ProfileError::Opening(_) | ProfileError::Model(_) | ProfileError::Metadata(_)
        ));
        if let Some(model) = model.filter(|_| unloaded) {
            folder.note_unloaded(model)?;
        }
        done
    }

    /// Measures `part` on the card `gpu`, and writes what comes of it into `folder`.
    fn measure(&self, part: Part, folder: &Folder, gpu: Ordinal) -> Result<(), ThoroughError> {
        let output = folder.path(&part.file);
        match part.work {
            Work::Tests(_) => return Err(ThoroughError::NoPart(part.file)),
            #[cfg(not(feature = "warps"))]
            Work::Basics => return Err(ThoroughError::NoCard),
            #[cfg(feature = "warps")]
            Work::Basics => {
                let gpu = Gpu::new(gpu)?;
                let free = gpu.free()?.0;
                let mut written = Ok(());
                Basics::new(&gpu)?.measure(MOST.min(free / 4), |speed| {
                    if written.is_ok() {
                        written = add_line(&output, &speed);
                    }
                })?;
                written?;
            }
            Work::Operations => {
                let done = folder.read(&part.file)?.unwrap_or_default().lines().count();
                let builds = Build::of(&Gpu::new(gpu)?);
                let alone = Alone::open(gpu, &builds)?;
                for operation in Operation::all().into_iter().skip(done) {
                    add_line(&output, &alone.time(operation)?)?;
                }
            }
            Work::Profile { model, with } => {
                let model = &self.models[model];
                let asked = with.of(model.on(gpu));
                let profile = Profile::take(&model.path, asked, model.template.as_deref())?;
                parts::write_whole(&output, &text_of(&profile)?)?;
            }
            Work::Speeds { model, held } => {
                let model = &self.models[model];
                let mut asked = model.on(gpu);
                if let Some(held) = held {
                    asked.held.push(held.parse()?);
                }
                let (template, ways) = (model.template.as_deref(), folder.ways().to_owned());
                let speeds = Speeds::take(&model.path, asked, template, ways)?;
                parts::write_whole(&output, &text_of(&speeds)?)?;
            }
        }
        Ok(())
    }
}

impl Model {
    /// What is asked of it on the card `gpu`.
    fn on(&self, gpu: Ordinal) -> Asked {
        Asked {
            cards: vec![Named::One(gpu)],
            ..self.asked.clone()
        }
    }
}

/// What `runs` that take `each` take together, as a person would say it.
fn told_left(each: Duration, runs: usize) -> String {
    let runs = u32::try_from(runs).unwrap_or(u32::MAX);
    let minutes = each.saturating_mul(runs).as_secs().div_ceil(60);
    match (minutes / 60, minutes % 60) {
        (0, minutes) => format!("{minutes} min"),
        (hours, minutes) => format!("{hours} h {minutes} min"),
    }
}

/// The card to measure: the one `asked` for, or else the roomiest of NVIDIA's and AMD's.
// TODO: measure Intel's cards too, once the basic speeds have kernels in OpenCL and there is a card to test them on.
#[cfg(feature = "warps")]
fn measured_card(asked: Option<Ordinal>) -> Result<Ordinal, ThoroughError> {
    if let Some(ordinal) = asked {
        Basics::new(&Gpu::new(ordinal)?)?;
        return Ok(ordinal);
    }
    let mut roomiest = None;
    for ordinal in Gpu::usable()? {
        let gpu = Gpu::new(ordinal)?;
        match Basics::new(&gpu) {
            Ok(_) => roomiest = roomiest.max(Some((gpu.memory()?.total.0, Reverse(ordinal)))),
            Err(GpuError::NotOnOpenCl(_)) => {}
            Err(err) => return Err(err.into()),
        }
    }
    let (_, Reverse(ordinal)) = roomiest.ok_or(ThoroughError::NoCard)?;
    Ok(ordinal)
}

/// None, as this build has kernels for Intel's cards alone.
#[cfg(not(feature = "warps"))]
fn measured_card(_: Option<Ordinal>) -> Result<Ordinal, ThoroughError> {
    Err(ThoroughError::NoCard)
}

/// Adds `measured` to the file at `path`, as one line of JSON.
fn add_line(path: &Path, measured: &impl Serialize) -> io::Result<()> {
    let line = serde_json::to_string(measured)? + "\n";
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(line.as_bytes())
}
