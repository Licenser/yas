//! Parts of a profile by themselves, for `blackwell-profile`: a card without a model, and a model's speeds alone.

use super::decoding::{Decoding, Question};
use super::machine::Machine;
use super::reading::{self, Reads};
use super::{Card, Options, Prepared, ProfileError, text};
use crate::gpu::{At, Connected, Gpu, GpuError, Held, Ordinal, Watch};
use crate::model::asked::Asked;
use crate::payoff::Chooser;
use crate::replay::ready::Opening;
use crate::stats::Milliseconds;
use serde::Serialize;
use std::io;
use std::path::Path;
use std::time::Instant;

/// A card and the machine it is in.
#[derive(Debug, Serialize)]
pub struct Bare {
    yas: &'static str,
    machine: Machine,
    gpu: Card,
    connected: Connected,
    /// The settings that its kernels go by and the values to time each at, as `--hold-settings` takes them.
    trials: Vec<String>,
}

impl Bare {
    /// The GPU `ordinal`, which runs its own kernels.
    ///
    /// # Errors
    ///
    /// [`GpuError`] when the GPU cannot be opened or asked.
    pub fn of(ordinal: Ordinal) -> Result<Self, GpuError> {
        let gpu = Gpu::new(ordinal)?;
        let limits = Watch::on(std::slice::from_ref(&gpu)).limits(ordinal);
        Ok(Self {
            yas: env!("CARGO_PKG_VERSION"),
            machine: Machine::here(),
            connected: gpu.connected(),
            trials: trials(&gpu).iter().map(Held::to_string).collect(),
            gpu: Card::of(&gpu, gpu.free()?, limits)?,
        })
    }
}

/// Each setting that `gpu` goes by at each value worth timing, first those that turn something off.
fn trials(gpu: &Gpu) -> Vec<Held> {
    let mut settings = Vec::new();
    for fixed in gpu.fixed_settings() {
        if !settings.contains(&fixed.setting) {
            settings.push(fixed.setting);
        }
    }
    let of = settings.into_iter().flat_map(|setting| {
        let worth = setting.trials().map_or(&[][..], |trials| trials.worth);
        worth.iter().map(move |&at| Held { setting, at })
    });
    let (mut all, counts): (Vec<_>, Vec<_>) = of.partition(|held| held.at == At::Off);
    all.extend(counts);
    all
}

/// How fast a model answers and reads, with none of its kernels timed by themselves.
#[derive(Debug, Serialize)]
pub struct Speeds {
    options: Options,
    took: Took,
    decoding: Vec<Decoding>,
    reading: Vec<Reads>,
}

/// What the time went to until the speeds were known.
#[derive(Debug, Serialize)]
struct Took {
    /// Opening the files and the cards, and the ways of work that needs no pass of the model.
    opening_milliseconds: Milliseconds,
    load_milliseconds: Milliseconds,
    /// The ways of work that is timed in passes of the model.
    ways_milliseconds: Milliseconds,
    /// The answer and the reads.
    speeds_milliseconds: Milliseconds,
}

impl Speeds {
    /// Those of the model at `path` with everything `asked` of it, whose prompts the chat template at `template`
    /// writes, or else its own.
    ///
    /// # Errors
    ///
    /// As [`Profile::take`](super::Profile::take).
    ///
    /// # Panics
    ///
    /// When a GPU cannot run a pass of the answer.
    pub fn take(path: &Path, asked: Asked, template: Option<&Path>) -> Result<Self, ProfileError> {
        let began = Instant::now();
        let opening = Opening::open(path, asked.clone(), template)?;
        let options = Options::of(&asked, opening.drafts());
        let prompt = Question::Prose.prompt(opening.prompter())?;
        let text = reading::text(opening.tokenizer())?;
        let Prepared { cards, .. } = Prepared::new(path, asked)?;
        let watch = Watch::on(&cards.0);
        let opened = Instant::now();
        let measured = opening.on(&cards, Chooser::default(), |ready| {
            let loaded = Instant::now();
            ready.time_ways()?;
            let timed = Instant::now();
            let told = Decoding::of(ready, &watch, Question::Prose, &prompt)?;
            let reading = Reads::of(ready, &watch, &text)?;
            let took = Took {
                opening_milliseconds: (opened - began).into(),
                load_milliseconds: (loaded - opened).into(),
                ways_milliseconds: (timed - loaded).into(),
                speeds_milliseconds: timed.elapsed().into(),
            };
            Ok::<_, GpuError>((took, told.decoding, reading))
        })?;
        let (took, decoding, reading) = measured?;
        Ok(Self {
            options,
            took,
            decoding: vec![decoding],
            reading,
        })
    }
}

/// `measured` as text that a person can read.
///
/// # Errors
///
/// When it holds a map with other keys than names.
pub fn text_of(measured: &impl Serialize) -> io::Result<String> {
    Ok(text::of(serde_json::to_value(measured)?))
}
