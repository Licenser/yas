//! Writes steps as programs of what GLADOS decided and what came of it, in a build with `glados-program`:
//! `YAS_GLADOS_PROGRAM=<file>,<first>-<last>` names the file and which steps of each answer to write, counted from
//! one. They are written once the last of them, or the answer, is done. Cards are timed by events on their queues.

#[cfg(test)]
mod tests;

use crate::experts::ExpertId;
use crate::gpu::{Gpu, GpuError, Ordinal, Reached};
use crate::payoff::Plan;
use std::cell::RefCell;
use std::fs::File;
use std::io::{self, Write};
use std::ops::RangeInclusive;
use std::path::PathBuf;
use std::rc::Rc;
use std::str::FromStr;
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::Instant;
use std::{env, mem};
use yas_plan::drafting::StepCosts;
use yas_plan::executor::{Executor, Instance};
use yas_plan::heat::Heats;
use yas_plan::live::HOST;
use yas_plan::machine::Machine;
use yas_plan::model::Model;
use yas_plan::plan::Item;
use yas_plan::program::{
    Busy, Draft, Forecast, MoveRan, Part, PartRan, Program, Ran, Span, StepName, forecast,
    lane_between,
};
use yas_plan::units::{self, Belief, Bytes, Layer, PoolId, Seconds, StepTokens, Time};

const VARIABLE: &str = "YAS_GLADOS_PROGRAM";

/// What to write and where.
#[derive(Clone, Debug, PartialEq)]
struct Settings {
    file: PathBuf,
    steps: RangeInclusive<u32>,
}

#[derive(Debug, PartialEq, thiserror::Error)]
#[error("{VARIABLE} is to be <file>,<first step>-<last step>")]
struct Unread;

impl FromStr for Settings {
    type Err = Unread;

    fn from_str(value: &str) -> Result<Self, Unread> {
        let (file, steps) = value.rsplit_once(',').ok_or(Unread)?;
        let (first, last) = steps.split_once('-').ok_or(Unread)?;
        let [first, last] = [first, last].map(|step| step.trim().parse::<u32>());
        let steps = first.map_err(|_| Unread)?..=last.map_err(|_| Unread)?;
        if file.is_empty() || steps.is_empty() {
            return Err(Unread);
        }
        let file = file.into();
        Ok(Self { file, steps })
    }
}

static SETTINGS: LazyLock<Option<Settings>> = LazyLock::new(|| {
    let value = env::var(VARIABLE).ok()?;
    let settings = value.parse();
    settings.map_err(|err| tracing::error!("{err}")).ok()
});

/// What the items of steps are expected to take, by the steps' tokens, from one on.
type Forecasts = Vec<Vec<(Item, Forecast)>>;

/// Those of the planner's latest answer, until the engine hears it.
static FORESEEN: Mutex<Forecasts> = Mutex::new(Vec::new());

thread_local! {
    static RECORDER: RefCell<Recorder> = RefCell::default();
}

/// The steps to write so far, and all that was at work meanwhile.
#[derive(Default)]
struct Recorder {
    answer: u32,
    /// How many steps of the answer began.
    steps: u32,
    forecasts: Forecasts,
    /// The step that runs, where it is to be written.
    now: Option<Step>,
    /// Whether the step that runs, written or not, has run its pass.
    passed: bool,
    done: Vec<Step>,
    /// Points of the cards' work whose time is known.
    anchors: Vec<Anchor>,
    copies: Vec<Copied>,
    /// When the host ran experts, and when each card had work queued.
    host: Vec<[Instant; 2]>,
    cards: Vec<(Ordinal, [Option<Point>; 2])>,
    out: Option<File>,
}

struct Anchor {
    gpu: Ordinal,
    reached: Reached,
    at: Instant,
}

/// A time of the host's, or a card's that an anchor tells.
#[derive(Clone)]
enum Point {
    Host(Instant),
    Card { anchor: usize, reached: Rc<Reached> },
}

/// A copy, a read or a drop that a step of the plan made.
struct Copied {
    instance: Instance,
    /// The pools it went between, none for a drop.
    way: Option<(PoolId, PoolId)>,
    bytes: Bytes,
    span: [Option<Point>; 2],
    taken: Option<Instant>,
}

struct Step {
    name: StepName,
    began: Instant,
    ended: Option<Instant>,
    /// The tokens of its latest pass.
    tokens: StepTokens,
    draft: Option<Draft>,
    drafted: Option<Instant>,
    kept: Option<u32>,
    /// The experts each device ran for the drafts, by `DeviceId`.
    draft_picked: Vec<u32>,
    program: Option<Program>,
    parts: Vec<PartNoted>,
    /// The part it is at.
    at: Option<usize>,
}

#[derive(Default)]
struct PartNoted {
    span: [Option<Point>; 2],
    waited: Option<([Instant; 2], Option<units::ExpertId>)>,
    read: Option<[Instant; 2]>,
    picked: Vec<u32>,
}

/// Has the recorder note something, where steps are to be written.
fn note(noted: impl FnOnce(&mut Recorder) -> Result<(), GpuError>) {
    if SETTINGS.is_some() {
        RECORDER.with_borrow_mut(|recorder| {
            if let Err(err) = noted(recorder) {
                tracing::warn!("a step's program is left out: {err}");
                recorder.now = None;
            }
        });
    }
}

/// As [`note`], within a step that is written.
fn note_step(noted: impl FnOnce(&mut Step)) {
    note(|recorder| {
        if let Some(step) = &mut recorder.now {
            noted(step);
        }
        Ok(())
    });
}

/// An answer comes next.
pub(crate) fn answers() {
    note(|recorder| {
        recorder.close();
        recorder.write();
        recorder.answer += 1;
        recorder.steps = 0;
        Ok(())
    });
}

/// A step that may draft begins.
pub(crate) fn opens() {
    note(|recorder| {
        recorder.open();
        Ok(())
    });
}

/// The step made drafts with `chances` by `plan`, `most` at most, and reads the first `read`.
pub(crate) fn drafts(most: usize, plan: &Plan, chances: &[f32], read: usize) {
    note_step(|step| {
        let chances = chances.iter().map(|chance| Belief(f64::from(*chance)));
        step.drafted = Some(Instant::now());
        step.draft = Some(Draft {
            most: counted(most),
            rule: rule(plan),
            chances: chances.collect(),
            read: counted(read),
        });
    });
}

/// The step reads `read` drafts copied from the text alone, `most` at most.
pub(crate) fn copied_drafts(most: usize, read: usize) {
    note_step(|step| {
        step.drafted = Some(Instant::now());
        step.draft = Some(Draft {
            most: counted(most),
            rule: "copied".into(),
            chances: Vec::new(),
            read: counted(read),
        });
    });
}

/// `kept` of the drafts the step read hit.
pub(crate) fn kept(kept: usize) {
    note_step(|step| step.kept = Some(counted(kept)));
}

/// A pass of `tokens` tokens begins on `gpu`, that of a step or one that makes its drafts.
pub(crate) fn passes(gpu: Option<&Gpu>, tokens: usize, of_step: bool) {
    note(|recorder| {
        if of_step {
            if recorder.passed || recorder.steps == 0 {
                recorder.open();
            }
            recorder.passed = true;
            if let Some(step) = &mut recorder.now {
                step.tokens = StepTokens(counted(tokens));
            }
        }
        Ok(())
    });
    if let Some(gpu) = gpu {
        queues(gpu);
    }
}

/// The pass of a step begins, whose moves `executor` tells and whose layers are those of `rows`: `lie` counts a
/// row's experts in each pool, `costs` are what steps are expected to take, and `cards` run it.
pub(crate) fn begins<'g>(
    executor: &Executor,
    rows: &[usize],
    lie: impl Fn(usize) -> Vec<(PoolId, u32)>,
    costs: Option<&StepCosts>,
    cards: impl Iterator<Item = &'g Gpu>,
) {
    note(|recorder| {
        if recorder.now.is_none() {
            return Ok(());
        }
        for gpu in cards {
            recorder.anchor(gpu)?;
        }
        let Recorder { forecasts, now, .. } = recorder;
        let step = now.as_mut().expect("a step to write");
        let its = forecasts.get(step.tokens.0 as usize - 1);
        let part = |&item: &Item| Part {
            item,
            lie: match item {
                Item::Layer(layer) => lie(rows[layer.0 as usize]),
                Item::Begin | Item::Head | Item::Sampling => Vec::new(),
            },
            forecast: its.and_then(|its| {
                let own = its.iter().find(|(of, _)| *of == item);
                own.map(|(_, forecast)| forecast.clone())
            }),
        };
        let parts: Vec<Part> = executor.plan().items.iter().map(part).collect();
        step.parts.resize_with(parts.len(), PartNoted::default);
        step.program = Some(Program {
            name: step.name,
            machine: executor.machine().clone(),
            rows: rows.to_vec(),
            cycle: executor.awaits().unwrap_or_default(),
            tokens: step.tokens,
            costs: costs.cloned(),
            draft: step.draft.take(),
            parts,
            moves: executor.left().collect(),
        });
        step.enter(Item::Begin, Point::Host(Instant::now()));
        Ok(())
    });
}

/// The step goes on to the layer of row `row`, or past the last, on `gpu`.
pub(crate) fn enters(gpu: &Gpu, row: Option<usize>) {
    note(|recorder| {
        let Some(item) = recorder.item(row) else {
            return Ok(());
        };
        let point = recorder.reached(gpu)?;
        if let Some(step) = &mut recorder.now {
            step.enter(item, point);
        }
        Ok(())
    });
}

/// The step's pass is queued whole on `gpu`.
pub(crate) fn ends(gpu: &Gpu) {
    note(|recorder| {
        if recorder.begun().is_none() {
            return Ok(());
        }
        let point = recorder.reached(gpu)?;
        if let Some(step) = &mut recorder.now {
            step.enter(Item::Sampling, point);
        }
        Ok(())
    });
}

/// `gpu` gets work from now on.
pub(crate) fn queues(gpu: &Gpu) {
    note(|recorder| {
        if recorder.now.is_none() || recorder.has_work(gpu).is_some() || gpu.is_capturing() {
            return Ok(());
        }
        let from = recorder.reached(gpu)?;
        recorder.cards.push((gpu.ordinal(), [Some(from), None]));
        Ok(())
    });
}

/// `gpu` has all the work that there is until something else is done.
pub(crate) fn queued(gpu: &Gpu) {
    note(|recorder| {
        let under_way = recorder.has_work(gpu).filter(|_| !gpu.is_capturing());
        if let Some(at) = under_way {
            let to = recorder.reached(gpu)?;
            recorder.cards[at].1[1] = Some(to);
        }
        Ok(())
    });
}

/// The host waited from `since` for moves due before `item`, first for one of `expert`.
pub(crate) fn waited(item: Item, since: Instant, expert: Option<units::ExpertId>) {
    note_step(|step| {
        if let Some(part) = step.part(item) {
            part.waited = Some(([since, Instant::now()], expert));
        }
    });
}

/// The host waited from `since` for experts of the layer it is at to come from the disk.
pub(crate) fn brought(since: Instant) {
    note_step(|step| {
        if let Some(part) = step.at.and_then(|at| step.parts.get_mut(at)) {
            part.read = Some([since, Instant::now()]);
        }
    });
}

/// The host ran experts from `since` on.
pub(crate) fn host_ran(since: Instant) {
    note(|recorder| {
        if recorder.now.is_some() {
            recorder.host.push([since, Instant::now()]);
        }
        Ok(())
    });
}

/// The layer of row `row` picked `experts`, each run by the card that `card` gives, or else by the host.
pub(crate) fn picked(
    row: usize,
    experts: impl IntoIterator<Item = ExpertId>,
    card: impl Fn(ExpertId) -> Option<usize>,
) {
    note(|recorder| {
        let item = recorder.item(Some(row));
        let Some(step) = &mut recorder.now else {
            return Ok(());
        };
        let picked = match item {
            Some(item) => step.part(item).map(|part| &mut part.picked),
            None => Some(&mut step.draft_picked),
        };
        let Some(picked) = picked else {
            return Ok(());
        };
        for id in experts {
            // The CPU is the first device and each card comes after it.
            let device = card(id).map_or(0, |card| card + 1);
            if picked.len() <= device {
                picked.resize(device + 1, 0);
            }
            picked[device] += 1;
        }
        Ok(())
    });
}

/// Queues with `queue` the copy that `instance` makes from pool `from` to pool `to`, timed on `gpu`.
pub(crate) fn copies<R>(
    gpu: &Gpu,
    instance: Instance,
    (from, to): (PoolId, PoolId),
    bytes: crate::gpu::Bytes,
    queue: impl FnOnce() -> R,
) -> R {
    let mut began = None;
    note(|recorder| {
        began = recorder.reached_copies(gpu)?;
        Ok(())
    });
    let done = queue();
    if began.is_some() {
        note(|recorder| {
            let ended = recorder.reached_copies(gpu)?;
            recorder.copies.push(Copied {
                instance,
                way: Some((from, to)),
                bytes: Bytes(bytes.0 as u64),
                span: [began, ended],
                taken: None,
            });
            Ok(())
        });
    }
    done
}

/// The expert of `instance` is read from disk from now on.
pub(crate) fn reads(instance: Instance, bytes: Bytes) {
    note(|recorder| {
        if recorder.now.is_some() {
            recorder.copies.push(Copied {
                instance,
                way: Some((yas_plan::live::DISK, HOST)),
                bytes,
                span: [Some(Point::Host(Instant::now())), None],
                taken: None,
            });
        }
        Ok(())
    });
}

/// The copy or the read of `instance` is taken in.
pub(crate) fn arrived(instance: Instance) {
    note(|recorder| {
        let mut copies = recorder.copies.iter_mut().rev();
        if let Some(copied) = copies.find(|copied| copied.instance == instance) {
            let now = Instant::now();
            copied.taken = Some(now);
            copied.span[1].get_or_insert(Point::Host(now));
        }
        Ok(())
    });
}

/// `instance` dropped an expert of `bytes`.
pub(crate) fn dropped(instance: Instance, bytes: Bytes) {
    note(|recorder| {
        if recorder.now.is_some() {
            let now = Instant::now();
            recorder.copies.push(Copied {
                instance,
                way: None,
                bytes,
                span: [Some(Point::Host(now)), Some(Point::Host(now))],
                taken: Some(now),
            });
        }
        Ok(())
    });
}

/// The planner works out what steps of up to `most` tokens take, as it tells the engine next.
pub(crate) fn foresees(
    machine: &Machine,
    model: &Model,
    heats: &Heats,
    most: StepTokens,
    holds: impl Fn(PoolId, units::ExpertId) -> bool,
) {
    if SETTINGS.is_some() {
        let sizes = (1..=most.0.max(1)).map(StepTokens);
        let forecasts = sizes.map(|tokens| forecast(machine, model, heats, tokens, &holds));
        *FORESEEN.lock().unwrap_or_else(PoisonError::into_inner) = forecasts.collect();
    }
}

/// The engine heard the planner's answer.
pub(crate) fn heard() {
    note(|recorder| {
        let mut foreseen = FORESEEN.lock().unwrap_or_else(PoisonError::into_inner);
        recorder.forecasts = mem::take(&mut *foreseen);
        Ok(())
    });
}

impl Recorder {
    /// Begins a step, which ends the one before.
    fn open(&mut self) {
        self.close();
        self.steps += 1;
        self.passed = false;
        let settings = SETTINGS.as_ref();
        if settings.is_some_and(|settings| settings.steps.contains(&self.steps)) {
            self.now = Some(Step {
                name: StepName {
                    answer: self.answer,
                    step: self.steps,
                },
                began: Instant::now(),
                ended: None,
                tokens: StepTokens::ONE,
                draft: None,
                drafted: None,
                kept: None,
                draft_picked: Vec::new(),
                program: None,
                parts: Vec::new(),
                at: None,
            });
        } else if !self.done.is_empty() {
            self.write();
        }
    }

    /// Ends the step that runs.
    fn close(&mut self) {
        if let Some(mut step) = self.now.take() {
            let now = Instant::now();
            step.ended = Some(now);
            if let Some(last) = step.at.and_then(|at| step.parts.get_mut(at)) {
                last.span[1] = Some(Point::Host(now));
            }
            self.done.push(step);
        }
    }

    /// The step that runs, once its pass began.
    fn begun(&self) -> Option<&Program> {
        self.now.as_ref()?.program.as_ref()
    }

    /// The item of the layer of row `row`, or the one past the last, of the pass that runs.
    fn item(&self, row: Option<usize>) -> Option<Item> {
        let program = self.begun()?;
        let Some(row) = row else {
            return Some(Item::Head);
        };
        let at = program.rows.binary_search(&row).ok()?;
        Some(Item::Layer(Layer(counted(at))))
    }

    /// Where the stretch of work that `gpu` has under way lies among those of the cards.
    fn has_work(&self, gpu: &Gpu) -> Option<usize> {
        let last = (self.cards.iter()).rposition(|(card, _)| *card == gpu.ordinal())?;
        self.cards[last].1[1].is_none().then_some(last)
    }

    /// The point after the work queued on `gpu` so far.
    fn reached(&mut self, gpu: &Gpu) -> Result<Point, GpuError> {
        let anchor = self.anchor(gpu)?;
        let reached = Rc::new(gpu.reached()?);
        Ok(Point::Card { anchor, reached })
    }

    /// The point after the copies queued on `gpu` so far, where a step is written.
    fn reached_copies(&mut self, gpu: &Gpu) -> Result<Option<Point>, GpuError> {
        if self.now.is_none() {
            return Ok(None);
        }
        let anchor = self.anchor(gpu)?;
        let reached = Rc::new(gpu.reached_copies()?);
        Ok(Some(Point::Card { anchor, reached }))
    }

    /// The anchor of `gpu` in the step that runs, set where it lacks one.
    fn anchor(&mut self, gpu: &Gpu) -> Result<usize, GpuError> {
        let began = self.now.as_ref().map(|step| step.began);
        let its = self.anchors.iter().rposition(|anchor| {
            anchor.gpu == gpu.ordinal() && began.is_none_or(|began| anchor.at >= began)
        });
        if let Some(its) = its {
            return Ok(its);
        }
        let reached = gpu.reached()?;
        reached.wait()?;
        self.anchors.push(Anchor {
            gpu: gpu.ordinal(),
            reached,
            at: Instant::now(),
        });
        Ok(self.anchors.len() - 1)
    }

    /// `point` counted from `start`, once it is reached.
    fn time(&self, point: Option<&Point>, start: Instant) -> Option<Time> {
        let since = |at: Instant| {
            let before = start.saturating_duration_since(at).as_secs_f64();
            at.saturating_duration_since(start).as_secs_f64() - before
        };
        match point? {
            Point::Host(at) => Some(Time(since(*at))),
            Point::Card { anchor, reached } => {
                let Anchor {
                    reached: from, at, ..
                } = &self.anchors[*anchor];
                let after = from.seconds_to(reached).ok()??;
                Some(Time(since(*at) + after))
            }
        }
    }

    /// `span` counted from `start`, to `end` where it is still to end.
    fn span(&self, [from, to]: &[Option<Point>; 2], start: Instant, end: Time) -> Option<Span> {
        let from = self.time(from.as_ref(), start)?;
        let to = self.time(to.as_ref(), start).unwrap_or(end);
        Some(Span { from, to })
    }

    /// Writes the steps done, and lets go of them.
    fn write(&mut self) {
        let done = mem::take(&mut self.done);
        if !done.is_empty() {
            let texts = done.iter().filter_map(|step| self.text(step));
            let text = texts.collect::<Vec<_>>().join("\n");
            match self.append(&text) {
                Ok(()) => tracing::info!("wrote {} steps' programs", done.len()),
                Err(err) => tracing::error!("steps' programs are not written: {err}"),
            }
        }
        self.copies.clear();
        self.host.clear();
        self.cards.clear();
        self.anchors.clear();
    }

    fn append(&mut self, text: &str) -> io::Result<()> {
        let Some(settings) = SETTINGS.as_ref() else {
            return Ok(());
        };
        if self.out.is_none() {
            self.out = Some(File::create(&settings.file)?);
        }
        let out = self.out.as_mut().expect("the file opened");
        writeln!(out, "{text}")?;
        out.flush()
    }

    /// `step` as text, where its pass went by a plan.
    fn text(&self, step: &Step) -> Option<String> {
        let program = step.program.as_ref()?;
        let start = step.began;
        let host = |at: Instant| Time(at.saturating_duration_since(start).as_secs_f64());
        let took = host(step.ended?);
        let spans = |[from, to]: [Instant; 2]| Span {
            from: host(from),
            to: host(to),
        };
        let mut ran = Ran::idle(&program.machine);
        ran.took = Seconds(took.0);
        ran.kept = step.kept;
        ran.drafted = step.drafted.map(|at| (host(at), step.draft_picked.clone()));
        let parts = step.parts.iter().map(|part| PartRan {
            span: self.span(&part.span, start, took),
            waited: part.waited.map(|(span, expert)| (spans(span), expert)),
            read: part.read.map(spans),
            picked: part.picked.clone(),
        });
        ran.parts = parts.collect();
        let moves = program.moves.iter().map(|left| {
            let its = |copied: &&Copied| copied.instance == left.instance;
            let its: Vec<&Copied> = self.copies.iter().filter(its).collect();
            let [first, last] = [its.first(), its.last()];
            let of =
                |copied: Option<&&Copied>, end: usize| self.time(copied?.span[end].as_ref(), start);
            let taken = last.and_then(|copied| copied.taken).map(Point::Host);
            MoveRan {
                began: of(first, 0),
                ended: of(last, 1),
                taken: self.time(taken.as_ref(), start),
            }
        });
        ran.moves = moves.collect();
        ran.devices[0] = Busy::of(self.host.iter().map(|span| spans(*span)));
        let cards = program.machine.devices.iter().zip(&mut ran.devices);
        for (device, busy) in cards.skip(1) {
            let named = |gpu: &Ordinal| format!("card{}", gpu.0) == device.name;
            let its = self.cards.iter().filter(|(gpu, _)| named(gpu));
            *busy = Busy::of(its.filter_map(|(_, span)| self.span(span, start, took)));
        }
        for ((id, _), (busy, bytes)) in program.machine.lane_ids().zip(&mut ran.lanes) {
            let its = |copied: &&Copied| {
                let way = copied.way;
                way.is_some_and(|(from, to)| lane_between(&program.machine, from, to) == Some(id))
            };
            let copied = self.copies.iter().filter(its);
            let copied = copied
                .filter_map(|copied| Some((self.span(&copied.span, start, took)?, copied.bytes)));
            let copied: Vec<(Span, Bytes)> = copied.collect();
            let within = |span: &Span| (0.0..took.0).contains(&span.from.0);
            let began = copied.iter().filter(|(span, _)| within(span));
            bytes.0 = began.map(|(_, bytes)| bytes.0).sum();
            *busy = Busy::of(copied.iter().map(|(span, _)| *span));
        }
        Some(program.text(Some(&ran)))
    }
}

impl Step {
    /// The part of `item`.
    fn part(&mut self, item: Item) -> Option<&mut PartNoted> {
        let parts = &self.program.as_ref()?.parts;
        let at = parts.iter().position(|part| part.item == item)?;
        self.parts.get_mut(at)
    }

    /// Has the part it is at end and that of `item` begin at `point`.
    fn enter(&mut self, item: Item, point: Point) {
        let parts = self.program.iter().flat_map(|program| &program.parts);
        let to = parts.enumerate().find(|(_, part)| part.item == item);
        let Some((to, _)) = to else {
            return;
        };
        if let Some(last) = self.at.replace(to).and_then(|at| self.parts.get_mut(at)) {
            last.span[1] = Some(point.clone());
        }
        self.parts[to].span[0] = Some(point);
    }
}

fn counted(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// `plan` as text.
fn rule(plan: &Plan) -> String {
    match plan {
        Plan::Count(drafts) => format!("count({drafts})"),
        Plan::Chances { read, make } => format!("chances(read={read:.2},make={make:.2})"),
        Plan::Chosen(choice) => choice.told(),
    }
}
