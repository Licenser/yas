//! Where the page draws each part, link and label, in pixels, so that no two labels meet and the
//! page only draws.

#[cfg(test)]
mod tests;

use super::words::{busy, component_hover, link_hover, rate, state};
use super::{Component, Link, Linked, Scene, What};
use crate::machine::Machine;
use serde::Serialize;
use std::collections::HashMap;

/// The lettering of labels: a monospace font of `size`, each character `advance` wide, lines `line`
/// apart.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Lettering {
    pub size: f64,
    pub advance: f64,
    pub line: f64,
}

/// Monospace fonts set a character in at most 0.61 of their size, so 0.62 leaves room.
pub const LETTERING: Lettering = Lettering {
    size: 13.0,
    advance: 13.0 * 0.62,
    line: 13.0 * 1.4,
};

/// A point of the drawing, in pixels from its top left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// A rectangle of the drawing, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Frame {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Frame {
    pub fn right(&self) -> f64 {
        self.x + self.width
    }

    pub fn bottom(&self) -> f64 {
        self.y + self.height
    }

    /// Whether it and `other` share any area.
    pub fn meets(&self, other: &Self) -> bool {
        let across = self.x < other.right() && other.x < self.right();
        across && self.y < other.bottom() && other.y < self.bottom()
    }

    /// The least that holds it and `other`.
    fn with(&self, other: &Self) -> Self {
        let (x, y) = (self.x.min(other.x), self.y.min(other.y));
        Self {
            x,
            y,
            width: self.right().max(other.right()) - x,
            height: self.bottom().max(other.bottom()) - y,
        }
    }

    /// It with `edge` more on every side.
    fn within(&self, edge: f64) -> Self {
        Self {
            x: self.x - edge,
            y: self.y - edge,
            width: self.width + 2.0 * edge,
            height: self.height + 2.0 * edge,
        }
    }
}

/// Lines of text on a plate, set in [`LETTERING`].
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Label {
    pub frame: Frame,
    pub lines: Vec<String>,
}

/// How the page draws a component.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Look {
    /// A drive that holds every expert.
    #[default]
    Drive,
    /// Memory sticks: the memory the disk is read into.
    Dimms,
    /// Memory chips on a card.
    Chips,
    /// A processor package: a device that runs from the memory sticks.
    Package,
    /// The chip of a graphics card.
    Die,
}

/// A part's picture.
const PICTURE: Point = Point { x: 220.0, y: 92.0 };
/// The room left of a part's label, for the links to the devices under it.
const LANE: f64 = 30.0;
/// The space between columns, for the links and their labels.
const GUTTER: f64 = 250.0;
/// The space around the drawing.
const MARGIN: f64 = 24.0;
/// The space between a label and what it is near, and between labels.
const GAP: f64 = 6.0;
/// The space around a label's text.
const PAD: f64 = 4.0;
/// How far a graphics card reaches past what is on it.
const EDGE: f64 = 8.0;
/// How far apart links between the same two parts run.
const TRACK: f64 = 14.0;

/// The width of the dot a move is drawn as.
pub const DOT: f64 = 9.0;
/// The most moves a link shows at once: as many as lie a dot apart along the shortest link, which
/// spans at least the gutter or a cell's height.
pub const DOTS: usize = {
    let shortest = if GUTTER < cell() { GUTTER } else { cell() };
    (shortest / (2.0 * DOT)) as usize
};

/// The height of a label of `lines` lines.
fn tall(lines: usize) -> f64 {
    2.0 * PAD + lines as f64 * LETTERING.line
}

/// A cell's height: its picture, its label and the space under them.
const fn cell() -> f64 {
    PICTURE.y + GAP + 2.0 * PAD + LETTERING.line + MARGIN
}

/// The most characters of a line in `room` pixels.
fn most(room: f64) -> usize {
    ((room - 2.0 * PAD) / LETTERING.advance).floor().max(1.0) as usize
}

/// `text` cut to `most` characters, its end marked where cut.
fn fit(text: &str, most: usize) -> String {
    if text.chars().count() <= most {
        return text.to_owned();
    }
    let kept: String = text.chars().take(most.saturating_sub(1)).collect();
    format!("{kept}…")
}

/// `name` and `figure` on one line of at most `most` characters, the name cut first.
fn line(name: &str, figure: &str, most: usize) -> String {
    let room = most.saturating_sub(figure.chars().count() + 2);
    fit(&format!("{}  {figure}", fit(name, room)), most)
}

/// A label of `lines` with its top left at `at`.
fn label(lines: Vec<String>, at: Point) -> Label {
    let widest = lines
        .iter()
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0);
    let frame = Frame {
        x: at.x,
        y: at.y,
        width: 2.0 * PAD + widest as f64 * LETTERING.advance,
        height: tall(lines.len()),
    };
    Label { frame, lines }
}

/// How the page draws each pool and device: the memory a disk is read into as sticks, other memory
/// as chips, and the devices as what runs from those.
fn looks(machine: &Machine) -> (Vec<Look>, Vec<Look>) {
    let read =
        |pool| (machine.lanes.iter()).any(|lane| lane.to == pool && machine.is_disk(lane.from));
    let pools: Vec<Look> = (machine.pool_ids())
        .map(|(id, _)| match id {
            _ if machine.is_disk(id) => Look::Drive,
            _ if read(id) => Look::Dimms,
            _ => Look::Chips,
        })
        .collect();
    let devices =
        machine
            .devices
            .iter()
            .map(|device| match pools.get(usize::from(device.pool.0)) {
                Some(Look::Dimms) => Look::Package,
                _ => Look::Die,
            });
    (pools.clone(), devices.collect())
}

/// The graphics cards among `parts`, each around its memory and all that runs from it.
fn cards(parts: &[Component]) -> Vec<Frame> {
    let memories = parts.iter().filter(|part| part.look == Look::Chips);
    let cards = memories.filter_map(|memory| {
        let of = |part: &Component| match part.what {
            What::Disk { pool, .. } | What::Memory { pool, .. } | What::Device { pool, .. } => pool,
        };
        let its = parts.iter().filter(|part| of(part) == of(memory));
        let frames = its.flat_map(|part| [part.picture, part.label.frame]);
        let whole = frames.reduce(|one, other| one.with(&other))?;
        Some(whole.within(EDGE))
    });
    cards.collect()
}

/// A curve from `from` to `to` that leaves and arrives level, bowing out `bow` where both lie on one
/// side.
fn curve(from: Point, to: Point, bow: Option<f64>) -> [Point; 4] {
    let (one, other) = match bow {
        Some(bow) => (from.x + bow, to.x + bow),
        None => ((from.x + to.x) / 2.0, (from.x + to.x) / 2.0),
    };
    [
        from,
        Point { x: one, y: from.y },
        Point { x: other, y: to.y },
        to,
    ]
}

/// The point halfway along a curve.
fn middle([a, b, c, d]: &[Point; 4]) -> Point {
    Point {
        x: (a.x + 3.0 * b.x + 3.0 * c.x + d.x) / 8.0,
        y: (a.y + 3.0 * b.y + 3.0 * c.y + d.y) / 8.0,
    }
}

/// `wanted` moved up or down as little as there is room for, clear of `taken` and below the margin;
/// below all of `taken` where there is no room between.
fn clear(wanted: Frame, taken: &[Frame]) -> Frame {
    let free =
        |frame: &Frame| frame.y >= MARGIN / 2.0 && !taken.iter().any(|other| frame.meets(other));
    let step = wanted.height + GAP;
    let lowest = taken
        .iter()
        .map(Frame::bottom)
        .fold(wanted.bottom(), f64::max);
    let reach = (lowest / step).ceil() as i32 + 1;
    let shifts = (0..=reach).flat_map(|times| [times, -times]);
    let moved = shifts.map(|times| Frame {
        y: wanted.y + f64::from(times) * step,
        ..wanted
    });
    moved.into_iter().find(free).unwrap_or(Frame {
        y: lowest + GAP,
        ..wanted
    })
}

/// Places the parts, links and labels of `scene` on `machine`, and gives each its hover text.
pub(super) fn draw(machine: &Machine, scene: &mut Scene) {
    let (pool_looks, device_looks) = looks(machine);
    let looks = pool_looks.into_iter().chain(device_looks);
    let names: Vec<String> = scene
        .components
        .iter()
        .map(|part| part.name.clone())
        .collect();
    let timed = scene.steps_per_second.is_some();
    let part_most = most(PICTURE.x - LANE);
    for (part, look) in scene.components.iter_mut().zip(looks) {
        let at = Point {
            x: MARGIN + f64::from(part.cell.column.0) * (PICTURE.x + GUTTER),
            y: MARGIN + f64::from(part.cell.row.0) * cell(),
        };
        part.look = look;
        part.picture = Frame {
            x: at.x,
            y: at.y,
            width: PICTURE.x,
            height: PICTURE.y,
        };
        let below = Point {
            x: at.x + LANE,
            y: at.y + PICTURE.y + GAP,
        };
        part.label = label(
            vec![line(&part.name, &state(part, timed), part_most)],
            below,
        );
        part.hover = component_hover(part, &names, timed);
    }
    scene.cards = cards(&scene.components);

    let pair = |link: &Link| {
        let [one, other] = link.ends;
        (one.min(other), one.max(other))
    };
    let mut tracks: HashMap<_, u32> = HashMap::new();
    scene
        .links
        .iter()
        .for_each(|link| *tracks.entry(pair(link)).or_default() += 1);
    let parts = &scene.components;
    let mut under: HashMap<u32, u32> = HashMap::new();
    for link in &mut scene.links {
        let [one, other] = link.ends.map(|id| &parts[id.0 as usize]);
        let (from, to) = (one.picture, other.picture);
        link.curve = match link.what {
            // A device's link runs down from its pool, beside those of the devices before it.
            Linked::Runs => {
                let (device, pool) = (from, to);
                let beside = under.entry(link.ends[1].0).or_default();
                let x = pool.x + 10.0 + 7.0 * f64::from(*beside);
                *beside += 1;
                let top = Point {
                    x,
                    y: pool.bottom(),
                };
                if one.look == Look::Die {
                    // The die is in the middle of its picture, over the end of the link.
                    let end = Point {
                        x: device.x + device.width / 2.0,
                        y: device.y + device.height / 2.0,
                    };
                    let turn = Point { x, y: end.y };
                    [top, turn, turn, end]
                } else {
                    let low = Point { x, y: device.y };
                    [top, top, low, low]
                }
            }
            Linked::Queue { .. } => {
                let count = f64::from(tracks[&pair(link)]);
                let shift = (f64::from(link.track) - (count - 1.0) / 2.0) * TRACK;
                let level = |frame: &Frame| frame.y + frame.height / 2.0 + shift;
                if one.cell.column == other.cell.column {
                    let side = |frame: &Frame| Point {
                        x: frame.right(),
                        y: level(frame),
                    };
                    curve(side(&from), side(&to), Some(GUTTER * 0.4))
                } else {
                    let rightwards = from.x < to.x;
                    let leave = if rightwards { from.right() } else { from.x };
                    let arrive = if rightwards { to.x } else { to.right() };
                    let start = Point {
                        x: leave,
                        y: level(&from),
                    };
                    curve(
                        start,
                        Point {
                            x: arrive,
                            y: level(&to),
                        },
                        None,
                    )
                }
            }
        };
        link.hover = link_hover(link, &names, timed);
    }

    let mut taken: Vec<Frame> = parts
        .iter()
        .flat_map(|part| [part.picture, part.label.frame])
        .chain(scene.cards.iter().copied())
        .collect();
    let link_most = most(GUTTER - 2.0 * GAP);
    for link in &mut scene.links {
        let Linked::Queue { name, ways, .. } = &link.what else {
            continue;
        };
        let moved: Vec<_> = (ways.iter())
            .flat_map(|way| [way.plan, way.picks])
            .flatten()
            .collect();
        let flow = match moved.is_empty() {
            true => "no steps".to_owned(),
            false => rate(crate::units::Rate(
                moved.iter().map(|flow| flow.bytes.0).sum(),
            )),
        };
        let lines = vec![
            line(name, &busy(link.saturation, timed), link_most),
            fit(&flow, link_most),
        ];
        let mut placed = label(lines, Point::default());
        let centre = middle(&link.curve);
        placed.frame.x = centre.x - placed.frame.width / 2.0;
        placed.frame.y = centre.y - placed.frame.height / 2.0;
        placed.frame = clear(placed.frame, &taken);
        taken.push(placed.frame);
        link.label = Some(placed);
    }

    let reach = |point: &Point| (point.x, point.y);
    let points = scene
        .links
        .iter()
        .flat_map(|link| link.curve.iter().map(reach));
    let corners = taken.iter().map(|frame| (frame.right(), frame.bottom()));
    let (width, height) = points
        .chain(corners)
        .fold((0.0, 0.0), |(x, y), (right, low)| {
            (f64::max(x, right), f64::max(y, low))
        });
    scene.size = Point {
        x: width + MARGIN,
        y: height + MARGIN,
    };
    scene.lettering = LETTERING;
    scene.dot = DOT;
}
