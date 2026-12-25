//! A model's load, drawn on the machine as the view of GLADOS's work has it: how much of the weights each memory has,
//! and how fast they come.

#[cfg(test)]
mod tests;

use super::words::rate;
use super::{Bar, Component, DOTS, Link, Linked, Names, Scene, Shade, What, drawing, undrawn};
use crate::flow::{Flows, Now};
use crate::live::{card_of, named, outline};
use crate::units::{Bytes, MoveCount, PoolId, Rate, Seconds};

/// Weights that have come of all that are to come, and how fast they came of late.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Coming {
    pub done: Bytes,
    pub total: Bytes,
    /// None while nothing comes, or that is not known yet.
    pub rate: Option<Rate>,
}

/// How far a model's load has come.
#[derive(Clone, Debug, PartialEq)]
pub struct Load {
    /// What it is doing, in words.
    pub step: String,
    /// The weights read from the disk.
    pub read: Coming,
    /// How long reading the rest takes, once that can be told.
    pub left: Option<Seconds>,
    /// Those that stay in host memory.
    pub memory: Coming,
    /// Those of each card, by its number, in the cards' order as places.
    pub cards: Vec<(u32, Coming)>,
}

/// What each dot on a link stands for.
const DOT_RATE: Rate = Rate(5e8);

impl Coming {
    /// The share that has come, where any is to.
    fn share(&self) -> Option<f64> {
        (self.total.0 > 0).then_some(self.done.0 as f64 / self.total.0 as f64)
    }

    /// What has come of what is to, in words.
    fn figure(&self) -> String {
        let (done, total) = (self.done.0 as f64, self.total.0 as f64);
        match total {
            total if total >= 1e10 => format!("{:.0} of {:.0} GB", done / 1e9, total / 1e9),
            total if total >= 1e9 => format!("{:.1} of {:.1} GB", done / 1e9, total / 1e9),
            total => format!("{:.0} of {:.0} MB", done / 1e6, total / 1e6),
        }
    }
}

/// The time `left`, in words.
fn left(Seconds(left): Seconds) -> String {
    match left.ceil() {
        seconds if seconds < 100.0 => format!("about {seconds:.0} s left"),
        seconds => format!("about {:.0} min left", seconds / 60.0),
    }
}

impl Load {
    /// What the weights in `pool` have come to; none for the disk, which has them all.
    fn coming(&self, pool: PoolId) -> Coming {
        card_of(pool).map_or(self.memory, |card| self.cards[card].1)
    }

    /// The step, what was read, how fast, and how long the rest takes.
    fn summary(&self) -> String {
        let any = self.read.total.0 > 0;
        let read = any.then(|| self.read.figure());
        let parts = [read, self.read.rate.map(rate), self.left.map(left)];
        let parts: Vec<String> = parts.into_iter().flatten().collect();
        [&[self.step.clone()][..], &parts].concat().join(" · ")
    }
}

/// The scene of `load`: bars show the share of the weights that has come, links how fast they come.
pub fn loading(load: &Load) -> Scene {
    let numbers: Vec<u32> = load.cards.iter().map(|(number, _)| *number).collect();
    let machine = outline(numbers.len());
    let names = named(&machine, &numbers);
    let nothing = Now {
        taken: Vec::new(),
        running: Vec::new(),
        reading: MoveCount(0),
    };
    let mut scene = undrawn(&machine, &names, &Flows::default(), &nothing);
    scene.about = "How much of the model's weights each memory has, and how fast they come";
    scene.summary = load.summary();
    scene.shades = &[];
    let parts = scene.components.iter_mut();
    let parts = parts.map(|part| tell_part(part, load)).collect();
    let links = scene.links.iter_mut();
    let links = links.map(|link| tell_link(link, load, &names)).collect();
    drawing::draw(&machine, &mut scene, &drawing::Words { parts, links });
    scene
}

/// Has `part` show what `load` brought to it, and gives the words of its label.
fn tell_part(part: &mut Component, load: &Load) -> [String; 2] {
    part.bar = None;
    let name = part.name.clone();
    let (label, hover) = match part.what {
        What::Memory { pool, .. } => {
            let coming = load.coming(pool);
            part.bar = coming.share().map(|share| Bar {
                share,
                shade: Shade::COMING,
            });
            // A card's number stands on its chip.
            let short = card_of(pool).map_or(name.clone(), |_| "VRAM".to_owned());
            match coming.share() {
                Some(_) => (
                    [short, coming.figure()],
                    format!("{name}: has {} of weights", coming.figure()),
                ),
                None => (
                    [short, String::new()],
                    format!("{name}: no weights to come"),
                ),
            }
        }
        What::Disk { .. } => {
            let read = match load.read.share() {
                Some(_) => format!("{} read", load.read.figure()),
                None => "nothing to read".to_owned(),
            };
            ([name.clone(), String::new()], format!("{name}: {read}"))
        }
        What::Device { .. } => (
            [name.clone(), String::new()],
            format!("{name}: at work once the model is ready"),
        ),
    };
    part.hover = vec![hover];
    label
}

/// Has `link` show how fast `load` brings weights over it, and gives the lines of its label.
fn tell_link(link: &mut Link, load: &Load, names: &Names) -> Vec<[String; 2]> {
    let Linked::Queue { ways, .. } = &link.what else {
        return Vec::new();
    };
    let name = |pool: PoolId| names.pools[usize::from(pool.0)].as_str();
    // The weights go the way the link is drawn.
    let [from, to] = [ways[0].from, ways[0].to].map(|id| PoolId(id.0 as u16));
    let coming = card_of(to).map_or(load.read, |_| load.coming(to));
    let came = coming.rate.filter(|rate| rate.0 > 0.0);
    let dots = came.map_or(0, |rate| (rate.0 / DOT_RATE.0).ceil() as usize);
    link.what = Linked::Weights {
        rate: came,
        dots: dots.min(DOTS),
    };
    let speed = came.map(rate);
    link.shade = speed.as_ref().map_or(link.shade, |_| Shade::COMING);
    let ends = format!("{} → {}", name(from), name(to));
    link.hover = match &speed {
        Some(speed) => vec![
            format!("{ends}: {speed}"),
            format!("a dot for each {}, up to {DOTS}", rate(DOT_RATE)),
        ],
        None => vec![format!("{ends}: nothing under way")],
    };
    speed
        .map(|speed| [String::new(), speed])
        .into_iter()
        .collect()
}
