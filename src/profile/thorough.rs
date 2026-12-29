//! What `yas profile --thorough` measures of a card, for some hours: the kernels by themselves, the card's basic speeds
//! and models, also with yas's settings at other values. It writes a report of it into a folder with all times. Each
//! part runs in a process of its own, so that a kernel that breaks the card's work ends that part alone.

mod kernel_tests;
mod measured;
mod parts;
mod report;

use super::apart::{Bare, Speeds, text_of};
use super::{Profile, ProfileError};
use crate::alone::{Alone, Build, Operation};
use crate::gpu::basics::Basics;
use crate::gpu::{Gpu, GpuError, HeldError, Ordinal};
use crate::model::asked::{Asked, Named};
use parts::{CARD, Folder, Work};
use serde::Serialize;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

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
    Profile(#[from] ProfileError),
    #[error("the folder is of another version of yas, whose settings this one does not have: {0}")]
    Setting(#[from] HeldError),
    #[error(
        "a thorough profile is of an NVIDIA card, and yas has kernels for none of this machine"
    )]
    NoCard,
    #[error("the card cannot be asked: {0}")]
    Card(String),
    #[error("the folder is of GPU {of} and not of {asked}: --output names another")]
    OtherCard { of: Ordinal, asked: Ordinal },
    #[error("the profile has no part {}", .0.display())]
    NoPart(PathBuf),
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
        let count = parts.len();
        for (n, part) in parts.iter().enumerate() {
            tell(&format!("part {} of {count}: {}", n + 1, part.about));
            if let Some(why) = folder.run(part)? {
                tell(&format!("  it failed, and the next one follows: {why}"));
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
        let output = folder.path(name);
        if name == Path::new(CARD) {
            let card = Bare::of(measured_card(self.gpu)?)?;
            return Ok(parts::write_whole(&output, &text_of(&card)?)?);
        }
        let card = folder.told()?;
        let mut parts = parts::all(self, &card).into_iter();
        let part = parts.find(|part| part.file == name);
        let none = || ThoroughError::NoPart(name.to_owned());
        let gpu = card.ordinal();
        match part.ok_or_else(none)?.work {
            Work::Tests(_) => return Err(none()),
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
                let done = folder.read(name)?.unwrap_or_default().lines().count();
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

/// The card to measure: the one `asked` for, or else the roomiest of NVIDIA's.
// TODO: measure Intel's cards too, once the basic speeds have kernels in OpenCL and there is a card to test them on.
fn measured_card(asked: Option<Ordinal>) -> Result<Ordinal, ThoroughError> {
    if let Some(ordinal) = asked {
        Basics::new(&Gpu::new(ordinal)?)?;
        return Ok(ordinal);
    }
    for ordinal in Gpu::usable()? {
        match Basics::new(&Gpu::new(ordinal)?) {
            Ok(_) => return Ok(ordinal),
            Err(GpuError::CudaOnly(_)) => {}
            Err(err) => return Err(err.into()),
        }
    }
    Err(ThoroughError::NoCard)
}

/// Adds `measured` to the file at `path`, as one line of JSON.
fn add_line(path: &Path, measured: &impl Serialize) -> io::Result<()> {
    let line = serde_json::to_string(measured)? + "\n";
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(line.as_bytes())
}
