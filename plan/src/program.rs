//! A step as text: what GLADOS decided for it, an instruction a line in the order of its parts, and beside each
//! what came of it where the step ran. The text before a line's `|` is the decision alone.

#[cfg(test)]
mod tests;

use crate::drafting::{Over, StepCosts};
use crate::executor::Left;
use crate::heat::Heats;
use crate::machine::Machine;
use crate::model::{LayerType, Model};
use crate::plan::{Edge, Event, Item, Moment, Target};
use crate::units::{
    Belief, Bytes, Cycle, DeviceId, ExpertId, LaneId, Layer, PoolId, Seconds, StepTokens, Time,
};
use std::fmt::{self, Write};

/// What a step is to do, by the machine whose pools, lanes and devices it names.
#[derive(Clone, Debug)]
pub struct Program {
    pub name: StepName,
    pub machine: Machine,
    /// The model's row of each layer.
    pub rows: Vec<usize>,
    pub cycle: Cycle,
    pub tokens: StepTokens,
    /// What steps are expected to take by their tokens.
    pub costs: Option<StepCosts>,
    pub draft: Option<Draft>,
    pub parts: Vec<Part>,
    /// The moves that are left at its start, in the planner's order.
    pub moves: Vec<Left>,
}

/// Which step of which answer, both counted from the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepName {
    pub answer: u32,
    pub step: u32,
}

/// The drafts that a step makes and reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Draft {
    /// The most it may read.
    pub most: u32,
    /// The rule it goes by.
    pub rule: String,
    /// The chance of each draft made that it and all before it hit.
    pub chances: Vec<Belief>,
    pub read: u32,
}

/// An item of a step and what is expected of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub item: Item,
    /// How many of its experts lie in each pool, one in several counted in each.
    pub lie: Vec<(PoolId, u32)>,
    pub forecast: Option<Forecast>,
}

/// What an item is expected to take in a step of some size.
#[derive(Clone, Debug, PartialEq)]
pub struct Forecast {
    /// Besides its experts.
    pub fixed: Seconds,
    /// The experts picked that each device runs, and what they take it, by `DeviceId`; none where the item has none.
    pub devices: Vec<(f64, Seconds)>,
    /// What reading experts from the disk takes first.
    pub read: Seconds,
}

/// What came of a program, each time counted from the step's start.
#[derive(Clone, Debug, Default)]
pub struct Ran {
    pub took: Seconds,
    /// The drafts that hit, where the step after told.
    pub kept: Option<u32>,
    /// Until the drafts were made, and the experts each device ran for them, by `DeviceId`.
    pub drafted: Option<(Time, Vec<u32>)>,
    /// Of each part.
    pub parts: Vec<PartRan>,
    /// Of each move.
    pub moves: Vec<MoveRan>,
    /// When each device ran, by `DeviceId`.
    pub devices: Vec<Busy>,
    /// When each lane copied and how many bytes it began to, by `LaneId`.
    pub lanes: Vec<(Busy, Bytes)>,
}

/// What came of a part.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartRan {
    /// From where the card was done with the part before to where it was with this.
    pub span: Option<Span>,
    /// How long the host waited for moves before it, and the first of them.
    pub waited: Option<(Span, Option<ExpertId>)>,
    /// How long it waited for experts read from the disk.
    pub read: Option<Span>,
    /// The picked experts that each device ran, by `DeviceId`.
    pub picked: Vec<u32>,
}

/// What came of a move: when its first copy began and its last ended, and when the host took it in.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoveRan {
    pub began: Option<Time>,
    pub ended: Option<Time>,
    pub taken: Option<Time>,
}

/// From one time to another.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Span {
    pub from: Time,
    pub to: Time,
}

impl Span {
    fn time(self) -> Seconds {
        Seconds((self.to.0 - self.from.0).max(0.0))
    }
}

/// The times something was at work: spans apart from one another, the first first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Busy(Vec<Span>);

impl Busy {
    /// The time that any of `spans` takes in.
    pub fn of(spans: impl IntoIterator<Item = Span>) -> Self {
        let mut spans: Vec<Span> = spans
            .into_iter()
            .filter(|span| span.from < span.to)
            .collect();
        spans.sort_by(|a, b| a.from.0.total_cmp(&b.from.0));
        let mut apart: Vec<Span> = Vec::with_capacity(spans.len());
        for span in spans {
            match apart.last_mut() {
                Some(last) if span.from <= last.to => last.to.0 = last.to.0.max(span.to.0),
                _ => apart.push(span),
            }
        }
        Self(apart)
    }

    /// The times of either.
    pub fn or(&self, other: &Self) -> Self {
        Self::of(self.0.iter().chain(&other.0).copied())
    }

    /// The times of both.
    pub fn and(&self, other: &Self) -> Self {
        let each = self.0.iter().flat_map(|one| {
            other.0.iter().map(|two| Span {
                from: Time(one.from.0.max(two.from.0)),
                to: Time(one.to.0.min(two.to.0)),
            })
        });
        Self::of(each)
    }

    /// The part of them in `span`.
    pub fn within(&self, span: Span) -> Self {
        self.and(&Self(vec![span]))
    }

    /// The rest of `span`.
    pub fn idle_in(&self, span: Span) -> Self {
        let mut idle = Vec::new();
        let mut from = span.from;
        for busy in &self.within(span).0 {
            idle.push(Span {
                from,
                to: busy.from,
            });
            from = busy.to;
        }
        idle.push(Span { from, to: span.to });
        Self::of(idle)
    }

    /// How long they are together.
    pub fn time(&self) -> Seconds {
        let all = self.0.iter().map(|span| span.time().0);
        Seconds(all.fold(0.0, |all, time| all + time))
    }
}

/// What the items of a step of `tokens` tokens are expected to take where it picks experts by `heats`, each run from
/// the fastest pool that `holds` it.
pub fn forecast(
    machine: &Machine,
    model: &Model,
    heats: &Heats,
    tokens: StepTokens,
    holds: impl Fn(PoolId, ExpertId) -> bool,
) -> Vec<(Item, Forecast)> {
    let mut over = Over::none(machine, tokens);
    let items = Item::cycle(model.layers).into_iter();
    let forecast = items.map(|item| {
        let mut forecast = Forecast {
            fixed: machine.fixed_in(item, tokens),
            devices: Vec::new(),
            read: Seconds(0.0),
        };
        if let Item::Layer(layer) = item
            && model.layer_type(layer) != LayerType::Looped
        {
            over.layer(machine, model, heats, layer, &holds);
            let takes = over.takes(machine, tokens);
            forecast.devices = picks(machine, model, heats, (layer, tokens), &holds)
                .into_iter()
                .zip(takes)
                .collect();
            forecast.read = over.read(tokens);
        }
        (item, forecast)
    });
    forecast.collect()
}

/// How many different experts of `layer` each device is expected to run for `tokens` tokens.
fn picks(
    machine: &Machine,
    model: &Model,
    heats: &Heats,
    (layer, tokens): (Layer, StepTokens),
    holds: impl Fn(PoolId, ExpertId) -> bool,
) -> Vec<f64> {
    let mut picks = vec![0.0; machine.devices.len()];
    let owner = model.owner(layer);
    let runs = model.runs(owner) as f64;
    for expert in (0..model.experts.0).map(|index| ExpertId::new(owner.0, index)) {
        if let Some(run) = machine.fastest(model.bytes(expert), |pool| holds(pool, expert)) {
            let unpicked = 1.0 - (heats.rate(expert) / runs).clamp(0.0, 1.0);
            let any = 1.0 - unpicked.powf(f64::from(tokens.0));
            picks[usize::from(run.device.0)] += any;
        }
    }
    picks
}

fn ms(seconds: Seconds) -> f64 {
    seconds.0 * 1e3
}

fn at(time: Time) -> f64 {
    time.0 * 1e3
}

/// How `time` stands to `of`, in percent.
fn percent(time: Seconds, of: Seconds) -> f64 {
    if of.0 > 0.0 {
        100.0 * time.0 / of.0
    } else {
        0.0
    }
}

impl Program {
    /// It as text, a line for each instruction, with what came of each where it `ran`.
    pub fn text(&self, ran: Option<&Ran>) -> String {
        let mut text = String::new();
        self.write(&mut text, ran)
            .expect("a string takes in any text");
        text
    }

    fn write(&self, out: &mut String, ran: Option<&Ran>) -> fmt::Result {
        let StepName { answer, step } = self.name;
        write!(
            out,
            "step {step} of answer {answer}: tokens={}",
            self.tokens.0
        )?;
        if let Some(ran) = ran {
            write!(out, " | took={:.3}", ms(ran.took))?;
        }
        writeln!(out)?;
        if let Some(costs) = &self.costs {
            write!(out, "foreseen ms by tokens:")?;
            for tokens in 1..=costs.sizes() {
                let cost = ms(costs.of(StepTokens(tokens)));
                write!(out, " {tokens}={cost:.2}")?;
            }
            writeln!(out)?;
        }
        self.write_draft(out, ran)?;
        let first = Event {
            cycle: self.cycle,
            moment: Moment::FIRST,
        };
        let moves: Vec<(usize, &Left)> = self.moves.iter().enumerate().collect();
        let gated = |event: Event| {
            let its = moves.iter().filter(move |(_, left)| left.gate == event);
            its.copied()
        };
        for (nth, left) in moves.iter().filter(|(_, left)| left.gate < first) {
            self.write_move(out, (*nth, left), ran)?;
        }
        for (nth, part) in self.parts.iter().enumerate() {
            for edge in [Edge::Start, Edge::End] {
                let moment = Moment {
                    item: part.item,
                    edge,
                };
                let event = Event {
                    cycle: self.cycle,
                    moment,
                };
                if edge == Edge::Start {
                    self.write_waits(out, event, ran.and_then(|ran| ran.parts.get(nth)))?;
                }
                if edge == Edge::End {
                    self.write_part(out, part, ran.map(|ran| (ran, nth)))?;
                }
                for left in gated(event) {
                    self.write_move(out, left, ran)?;
                }
            }
        }
        let later = moves
            .iter()
            .filter(|(_, left)| left.gate.cycle > self.cycle);
        let later = later.count();
        if later > 0 {
            writeln!(out, "moves gated by later steps: {later}")?;
        }
        ran.map_or(Ok(()), |ran| self.write_summary(out, ran))
    }

    fn write_draft(&self, out: &mut String, ran: Option<&Ran>) -> fmt::Result {
        let Some(draft) = &self.draft else {
            return writeln!(out, "draft none");
        };
        write!(out, "draft most={} rule={}", draft.most, draft.rule)?;
        write!(out, " made={} chances=", draft.chances.len())?;
        for (nth, chance) in draft.chances.iter().enumerate() {
            let comma = if nth > 0 { "," } else { "" };
            write!(out, "{comma}{:.2}", chance.0)?;
        }
        write!(out, " read={}", draft.read)?;
        if let Some(ran) = ran {
            write!(out, " |")?;
            if let Some((until, picked)) = &ran.drafted {
                write!(out, " until={:.3}", at(*until))?;
                let span = Span {
                    from: Time(0.0),
                    to: *until,
                };
                self.write_devices(out, ran, span, picked)?;
            }
            if let Some(kept) = ran.kept {
                write!(out, " kept={kept}")?;
            }
        }
        writeln!(out)
    }

    /// The moves that `event` waits for, and how long it did.
    fn write_waits(&self, out: &mut String, event: Event, ran: Option<&PartRan>) -> fmt::Result {
        let due: Vec<String> = (self.moves.iter())
            .filter(|left| left.due == event)
            .map(|left| self.expert(left.expert))
            .collect();
        let waited = ran.and_then(|ran| ran.waited.as_ref());
        if due.is_empty() && waited.is_none() {
            return Ok(());
        }
        let of = self.item(event.moment.item);
        let due = if due.is_empty() {
            "none".to_owned()
        } else {
            due.join(",")
        };
        write!(out, "wait {of} for={due}")?;
        if let Some((span, first)) = waited {
            write!(
                out,
                " | at={:.3} waited={:.3}",
                at(span.from),
                ms(span.time())
            )?;
            if let Some(first) = first {
                write!(out, " first={}", self.expert(*first))?;
            }
        } else if ran.is_some() {
            write!(out, " | waited=0")?;
        }
        writeln!(out)
    }

    fn write_part(&self, out: &mut String, part: &Part, ran: Option<(&Ran, usize)>) -> fmt::Result {
        write!(out, "{}", self.item(part.item))?;
        if !part.lie.is_empty() {
            write!(out, " lie")?;
            for (pool, count) in &part.lie {
                write!(out, " {}={count}", self.pool(*pool))?;
            }
        }
        if let Some(forecast) = &part.forecast {
            if !forecast.devices.is_empty() {
                write!(out, " picks")?;
                for (device, (picks, _)) in self.machine.devices.iter().zip(&forecast.devices) {
                    write!(out, " {}={picks:.1}", device.name)?;
                }
            }
            write!(out, " foreseen besides={:.2}", ms(forecast.fixed))?;
            for (device, (_, takes)) in self.machine.devices.iter().zip(&forecast.devices) {
                write!(out, " {}={:.2}", device.name, ms(*takes))?;
            }
            if forecast.read.0 > 0.0 {
                write!(out, " read={:.2}", ms(forecast.read))?;
            }
            let takes = forecast.devices.iter().map(|(_, takes)| *takes);
            if let Some(longest) = self.longest(takes) {
                write!(out, " longest={longest}")?;
            }
        }
        if let Some((ran, nth)) = ran {
            self.write_part_ran(out, ran, nth, part.forecast.as_ref())?;
        }
        writeln!(out)
    }

    fn write_part_ran(
        &self,
        out: &mut String,
        ran: &Ran,
        nth: usize,
        forecast: Option<&Forecast>,
    ) -> fmt::Result {
        let Some(part) = ran.parts.get(nth) else {
            return Ok(());
        };
        let Some(span) = part.span else {
            return Ok(());
        };
        write!(
            out,
            " | at={:.3} took={:.3}",
            at(span.from),
            ms(span.time())
        )?;
        if let Some(forecast) = forecast {
            let longest = forecast.devices.iter().map(|(_, takes)| takes.0);
            let all = forecast.fixed.0 + longest.fold(0.0, f64::max) + forecast.read.0;
            write!(out, " foreseen={:.3}", all * 1e3)?;
        }
        self.write_devices(out, ran, span, &part.picked)?;
        if let Some(read) = part.read {
            write!(out, " read={:.3}", ms(read.time()))?;
        }
        if !part.picked.is_empty() {
            let busy = ran.devices.iter().map(|busy| busy.within(span).time());
            if let Some(longest) = self.longest(busy) {
                write!(out, " longest={longest}")?;
            }
        }
        Ok(())
    }

    /// How long each device was at work in `span`, how long none was, and the experts `picked` that each ran.
    fn write_devices(
        &self,
        out: &mut String,
        ran: &Ran,
        span: Span,
        picked: &[u32],
    ) -> fmt::Result {
        for (nth, (device, busy)) in self.machine.devices.iter().zip(&ran.devices).enumerate() {
            write!(out, " {}={:.3}", device.name, ms(busy.within(span).time()))?;
            if let Some(picked) = picked.get(nth) {
                write!(out, "({picked})")?;
            }
        }
        write!(out, " none={:.3}", ms(ran.any().idle_in(span).time()))
    }

    fn write_move(
        &self,
        out: &mut String,
        (nth, left): (usize, &Left),
        ran: Option<&Ran>,
    ) -> fmt::Result {
        let way = match left.target {
            Target::Held { lane, .. } => {
                let lane = self.machine.lane(lane);
                format!("copy {}>{}", self.pool(lane.from), self.pool(lane.to))
            }
            Target::Brought { by, lane, .. } => {
                let (by, lane) = (self.machine.lane(by), self.machine.lane(lane));
                let [from, via, to] = [by.from, lane.from, lane.to].map(|pool| self.pool(pool));
                format!("copy {from}>{via}>{to}")
            }
            Target::Dropped { pool } => format!("drop {}", self.pool(pool)),
        };
        write!(out, "{way} {} {}", self.expert(left.expert), left.bytes)?;
        write!(out, " gate={}", self.event(left.gate))?;
        write!(out, " due={}", self.event(left.due))?;
        if left.copying {
            write!(out, " under-way")?;
        }
        if let Some((ran, came)) = ran.and_then(|ran| Some((ran, ran.moves.get(nth)?))) {
            let end = Time(ran.took.0);
            let named = [
                ("began", came.began),
                ("ended", came.ended),
                ("taken", came.taken),
            ];
            write!(out, " |")?;
            // A drop is done as it begins.
            let last = if came.began == came.ended {
                1
            } else {
                named.len()
            };
            for (name, time) in named.into_iter().take(last) {
                match time {
                    Some(time) if time <= end => write!(out, " {name}={:.3}", at(time))?,
                    _ => {
                        write!(out, " {name}=later")?;
                        break;
                    }
                }
            }
        }
        writeln!(out)
    }

    fn write_summary(&self, out: &mut String, ran: &Ran) -> fmt::Result {
        let all = Span {
            from: Time(0.0),
            to: Time(ran.took.0),
        };
        let share = |time: Seconds| percent(time, ran.took);
        for (device, busy) in self.machine.devices.iter().zip(&ran.devices) {
            let (busy, idle) = (busy.within(all).time(), busy.idle_in(all));
            write!(out, "sum {} busy={:.3}", device.name, ms(busy))?;
            write!(out, " ({:.0} %) idle={:.3}", share(busy), ms(idle.time()))?;
            let others = self.machine.devices.iter().zip(&ran.devices);
            for (other, busy) in others.filter(|(other, _)| other.pool != device.pool) {
                let beside = ms(idle.and(busy).time());
                write!(out, " while-{}={beside:.3}", other.name)?;
            }
            writeln!(out)?;
        }
        let none = ran.any().idle_in(all).time();
        writeln!(
            out,
            "sum no device busy={:.3} ({:.0} %)",
            ms(none),
            share(none)
        )?;
        let waits = ran.parts.iter().filter_map(|part| part.waited.as_ref());
        let waits = Busy::of(waits.map(|(span, _)| *span)).within(all).time();
        writeln!(
            out,
            "sum waited for moves={:.3} ({:.0} %)",
            ms(waits),
            share(waits)
        )?;
        for ((_, lane), (busy, bytes)) in self.machine.lane_ids().zip(&ran.lanes) {
            let (busy, idle) = (busy.within(all).time(), busy.idle_in(all).time());
            write!(out, "sum lane {} busy={:.3}", lane.name, ms(busy))?;
            write!(out, " ({:.0} %) idle={:.3}", share(busy), ms(idle))?;
            writeln!(out, " began={bytes}")?;
        }
        Ok(())
    }

    /// The device that takes the longest of `takes`, by `DeviceId`, where any takes some time.
    fn longest(&self, takes: impl Iterator<Item = Seconds>) -> Option<&str> {
        let takes = (0u16..).map(DeviceId).zip(takes);
        let longest = takes.max_by(|(_, a), (_, b)| a.0.total_cmp(&b.0));
        longest
            .filter(|(_, takes)| takes.0 > 0.0)
            .map(|(device, _)| self.machine.device(device).name.as_str())
    }

    fn pool(&self, pool: PoolId) -> &str {
        &self.machine.pool(pool).name
    }

    fn row(&self, layer: Layer) -> usize {
        self.rows[layer.0 as usize]
    }

    fn expert(&self, expert: ExpertId) -> String {
        format!("{}.{}", self.row(expert.layer), expert.index.0)
    }

    fn item(&self, item: Item) -> String {
        match item {
            Item::Begin => "begin".to_owned(),
            Item::Layer(layer) => format!("layer {}", self.row(layer)),
            Item::Head => "head".to_owned(),
            Item::Sampling => "sampling".to_owned(),
        }
    }

    /// `event` as this step sees it: open once past, and with how many steps later it comes.
    fn event(&self, event: Event) -> String {
        if event.cycle < self.cycle {
            return "past".to_owned();
        }
        let edge = match event.moment.edge {
            Edge::Start => "start",
            Edge::End => "end",
        };
        let item = self.item(event.moment.item).replace(' ', "");
        match event.cycle.0 - self.cycle.0 {
            0 => format!("{item}.{edge}"),
            later => format!("{item}.{edge}+{later}"),
        }
    }
}

impl Ran {
    /// When any device was at work.
    fn any(&self) -> Busy {
        let none = Busy::default();
        self.devices.iter().fold(none, |all, busy| all.or(busy))
    }

    /// The lanes and devices of `machine`, none of them at work.
    pub fn idle(machine: &Machine) -> Self {
        Self {
            devices: vec![Busy::default(); machine.devices.len()],
            lanes: vec![(Busy::default(), Bytes(0)); machine.lanes.len()],
            ..Self::default()
        }
    }
}

/// The lane of `machine` that copies between two pools.
pub fn lane_between(machine: &Machine, from: PoolId, to: PoolId) -> Option<LaneId> {
    let mut lanes = machine.lane_ids();
    let lane = lanes.find(|(_, lane)| (lane.from, lane.to) == (from, to));
    lane.map(|(id, _)| id)
}
