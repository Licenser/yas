//! A discrete-event simulator that feeds the executor events from a modelled machine, and records
//! what happened as a trace. It never decides what to copy: the one executor does.
//!
//! The executor goes round the plan's items, and each takes the time the machine tells. The token an
//! item reads is there once the one before sampled it, until as many are sampled as the run wants.
//!
//! A layer starts once the one before it has ended and every step due by its start is done, so it waits
//! for its copies. It runs its fixed part, then its picks
//! are drawn from the pick chances with a seeded random generator, or taken from a recording, and
//! each picked expert runs where it lies at that moment. The devices run their experts at once, each its share one after another,
//! and the layer ends when the slowest is done. An expert that lies only on the disk is read first,
//! for this run alone, and then run by the device the machine finds soonest for it.
//!
//! What it leaves out, or makes simpler:
//!
//! - Only decoding: no prefill, no conversation caches.
//! - Drafts are played from a recording alone. They are made between two cycles, while copies go on; the
//!   cycle then reads them with its token, and the next goes on after the last that hit. The drafter's experts
//!   run where they lie as drafting starts.
//! - The copies a lane runs at once share evenly the rate measured for so many of them. Lanes do not
//!   slow one another, though some share host memory or a bus in a real machine.
//! - Reading a picked expert from the disk shares the lane's rate like a copy, but starts at once,
//!   beside the copies in the lane's slots.
//! - The experts a device has at hand as a layer is routed run as one piece of work; one read from the
//!   disk for the layer runs apart.
//! - A layer's fixed part takes the same time in each step of as many tokens, and the devices do not slow one another.
//! - Copies and drops take effect at once at their end; drops take no time.
//! - Bringing a row up to date takes the time its device tells, beside all else, other rows among it.
//! - Jitter, where asked for, adds a random delay of up to its length to each copy after its bytes
//!   are moved, which holds the lane's slot but not its rate. It is off by default.
//! - The run starts from where the experts are said to lie, or cold: the disk holds every expert and the other
//!   pools none.
//! - After the last token, the copies already running or ready are left to finish.

#[cfg(test)]
mod tests;

use crate::drafting::{Drafting, StepCosts};
use crate::executor::{
    Computing, Executor, ExecutorError, Expired, Holdings, Input, Instance, List, Output, Updating,
    Wait, Waiting,
};
use crate::heat::Heats;
use crate::machine::{Drafter, Machine, Run};
use crate::model::{LayerType, Model};
use crate::plan::{Item, Plan, Transition};
use crate::recording::{self, Recording};
use crate::trace::{
    Broken, CopySpan, DropMark, ExpiryMark, ItemSpan, Parts, Planned, RunMark, Sample, Summary,
    Tally, TokenSpan, Trace, UpdateSpan, WaitSpan, Waits,
};
use crate::units::{
    Belief, Bytes, Cycle, Cycles, ExpertId, ExpertIndex, LaneId, Layer, Places, PoolId, Rank,
    Rates, Seconds, StepTokens, Time, Tokens,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::mem;
use thiserror::Error;

/// What to run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Workload {
    pub tokens: Tokens,
    /// The most drafts each step reads, of those that a recording has.
    #[serde(default)]
    pub drafts: Tokens,
    /// Whether each step chooses how many of them it makes and reads, by what they save.
    #[serde(default)]
    pub chooses: bool,
    /// Seeds the picks and the jitter.
    pub seed: u64,
    /// The most random delay added to each copy; none where zero.
    pub jitter: Seconds,
}

/// What a simulation starts from: where the experts lie, and the plan with the transition from there to it.
#[derive(Clone, Debug)]
pub struct Start {
    pub held: Holdings,
    pub transition: Transition,
    pub plan: Plan,
}

impl Start {
    /// That of `plan`, with `transition` to it, where only the disks of `machine` hold experts.
    pub fn cold(machine: &Machine, model: &Model, (transition, plan): (Transition, Plan)) -> Self {
        let held = Holdings::cold(machine, model);
        Self {
            held,
            transition,
            plan,
        }
    }
}

/// What stops a simulation.
#[derive(Debug, Error, PartialEq)]
pub enum SimError {
    #[error(transparent)]
    Executor(#[from] ExecutorError),
    #[error("{:?} of {} can never be done, and {:?} waits for it", .0.instance, .0.expert, .0.expiry)]
    Stuck(Expired),
    #[error("{} tokens were recorded, fewer than the {} to play", .got.0, .want.0)]
    Recorded { got: Tokens, want: Tokens },
    #[error("fixed times for {got} layers of a model of {want}")]
    Layers { got: usize, want: usize },
    #[error("drafts can be played from a recording alone")]
    Unrecorded,
    #[error("the machine tells no times of a drafter")]
    Drafter,
}

/// Makes the next plan before a cycle, with its transition, from where the experts lie before every cycle
/// of the plan so far and how hot the picks made them; none where that plan goes on.
pub type Planner<'p> = dyn FnMut(Cycle, &Holdings, &Heats) -> Option<(Transition, Plan)> + 'p;

/// The bytes left below which a copy counts as moved, against rounding.
const MOVED: f64 = 1.0;

/// Runs `plan`, with `transition` to it from a cold start, on `machine` for `model` as `workload` says,
/// and records what happened.
pub fn simulate(
    machine: &Machine,
    model: &Model,
    transition: &Transition,
    plan: &Plan,
    workload: &Workload,
) -> Result<Trace, SimError> {
    let first = Start::cold(machine, model, (transition.clone(), plan.clone()));
    let mut goes_on = |_, _: &Holdings, _: &Heats| None;
    simulate_by(machine, model, first, &mut goes_on, workload, None)
}

/// As [`simulate`], but the tokens pick what those of `recording`, one of `model`, picked.
pub fn play(
    machine: &Machine,
    model: &Model,
    transition: &Transition,
    plan: &Plan,
    workload: &Workload,
    recording: &Recording,
) -> Result<Trace, SimError> {
    let first = Start::cold(machine, model, (transition.clone(), plan.clone()));
    let mut goes_on = |_, _: &Holdings, _: &Heats| None;
    simulate_by(
        machine,
        model,
        first,
        &mut goes_on,
        workload,
        Some(recording),
    )
}

/// As [`play`] with a recording and as [`simulate`] without, but `planner` may change the plan before
/// every cycle after the `first`, as long as the change before is done. Planning takes no time here. The
/// experts are as hot at first as the chances of `model` say.
pub fn simulate_by(
    machine: &Machine,
    model: &Model,
    first: Start,
    planner: &mut Planner<'_>,
    workload: &Workload,
    recording: Option<&Recording>,
) -> Result<Trace, SimError> {
    let want = workload.tokens;
    if let Some(got) = recording.map(Recording::tokens).filter(|got| *got < want) {
        return Err(SimError::Recorded { got, want });
    }
    let (got, want) = (machine.layer_fixed.len(), model.layers.0 as usize);
    if got != want {
        return Err(SimError::Layers { got, want });
    }
    if workload.drafts > Tokens(0) {
        recording.ok_or(SimError::Unrecorded)?;
        machine.drafter.ok_or(SimError::Drafter)?;
    }
    let Start {
        held,
        transition,
        plan,
    } = first;
    let first = (transition.clone(), plan.clone());
    let executor = Executor::new(machine.clone(), model, transition, plan, held)?;
    let mut sim = Sim::new(machine, model, first, planner, workload, executor);
    sim.recording = recording;
    sim.run()?;
    Ok(sim.finish())
}

/// What the experts take in the drafter's runs of `recording` where they lie as `held` says, a typical step's:
/// until its first draft and for each one after it.
pub fn drafting_experts(
    machine: &Machine,
    model: &Model,
    held: &Holdings,
    recording: &Recording,
) -> Drafter {
    let took = |run: &recording::Run| {
        let picks = run.picks.iter().filter_map(|&(index, tokens)| {
            let layer = run.layer;
            let expert = ExpertId { layer, index };
            let bytes = model.bytes(expert);
            let run = machine.fastest(bytes, |pool| held.holds(pool, expert))?;
            Some((bytes, run, tokens))
        });
        drafted(machine, picks).0
    };
    let steps = (0..recording.tokens().0).filter_map(|token| recording.step(Cycle(token)));
    let (mut first, mut further) = ((0.0, 0), (0.0, 0));
    for step in steps.filter(|step| !step.drafts.is_empty()) {
        let runs = |drafts| step.runs_for(drafts).map(took).sum::<f64>();
        let (one, all) = (runs(1), runs(step.drafts.len()));
        first = (first.0 + one, first.1 + 1);
        further = (further.0 + all - one, further.1 + step.drafts.len() - 1);
    }
    let each = |(all, count): (f64, usize)| Seconds(all / count.max(1) as f64);
    Drafter {
        first: each(first),
        further: each(further),
    }
}

/// What a drafter's `picks` of experts take, each of so many bytes run as it says for so many tokens: the reads one
/// after another, then the slowest device.
fn drafted(machine: &Machine, picks: impl IntoIterator<Item = (Bytes, Run, Tokens)>) -> Seconds {
    let mut over = vec![Bytes(0); machine.devices.len()];
    let mut read = Seconds(0.0);
    for (bytes, run, tokens) in picks {
        if let Some(lane) = run.read {
            read += bytes.at(machine.lane(lane).rates.at(1));
        }
        over[usize::from(run.device.0)] += machine.device(run.device).over(bytes, tokens);
    }
    let ran = machine.devices.iter().zip(over);
    let ran = ran.filter(|(_, over)| over.0 > 0);
    let ran = ran.map(|(device, over)| device.goes(over).0);
    read + Seconds(ran.fold(0.0, f64::max))
}

/// Something due at a time.
#[derive(Clone, Copy, Debug)]
struct Due {
    at: Time,
    /// What goes first among things due at once: copies and rows, then the items.
    class: u8,
    seq: u64,
    what: Happening,
}

impl PartialEq for Due {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Due {}

impl PartialOrd for Due {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Due {
    fn cmp(&self, other: &Self) -> Ordering {
        let at = self.at.0.total_cmp(&other.at.0);
        at.then(self.class.cmp(&other.class))
            .then(self.seq.cmp(&other.seq))
    }
}

#[derive(Clone, Copy, Debug)]
enum Happening {
    /// The drafts that the cycle reads are made.
    Drafted(Cycle),
    /// A layer's fixed part is done and its experts are picked.
    Route(Cycle, Layer),
    /// An item is done.
    End(Computing),
    /// The lane's soonest copy or read may have moved its bytes, unless the lane changed since.
    Tick(LaneId, u64),
    /// A copy is done.
    Done(Instance),
    /// A row is up to date.
    Updated(Updating),
}

impl Happening {
    fn class(self) -> u8 {
        match self {
            Self::Tick(..) | Self::Done(_) | Self::Updated(_) => 0,
            Self::Drafted(_) | Self::Route(..) | Self::End(_) => 1,
        }
    }
}

/// The copies and reads a lane moves bytes for, sharing its rate for so many.
#[derive(Clone, Debug)]
struct Flows {
    rates: Rates,
    /// When `active` was last brought up to date.
    since: Time,
    /// Raised on each change, so that ticks planned before it are ignored.
    version: u64,
    active: Vec<Flow>,
}

#[derive(Clone, Copy, Debug)]
struct Flow {
    what: Moving,
    left: f64,
    /// The jitter it takes after its bytes are moved.
    delay: Seconds,
}

/// What a lane moves the bytes of.
#[derive(Clone, Copy, Debug)]
enum Moving {
    /// A step's copy.
    Copy(Instance),
    /// An expert that the layer being run picked, read from the disk.
    Pick(Pick),
}

/// A picked expert, where it is to run and what that takes.
#[derive(Clone, Copy, Debug)]
struct Pick {
    cycle: Cycle,
    expert: ExpertId,
    /// How many of the step's tokens picked it.
    tokens: Tokens,
    run: Run,
    places: Places,
}

/// What the running cycle computes of the answer.
#[derive(Clone, Copy, Debug, Default)]
struct Reads {
    /// The answer's token it begins with.
    token: Cycle,
    drafts: Tokens,
    /// The drafts of them that hit.
    hits: Tokens,
    /// What making them took.
    drafting: Seconds,
}

impl Reads {
    /// The tokens that the step reads.
    fn size(self) -> StepTokens {
        StepTokens(self.drafts.0 + 1)
    }

    /// How far it takes the answer.
    fn kept(self) -> Tokens {
        Tokens(self.hits.0 + 1)
    }
}

impl Flows {
    /// Moves the bytes of each on to `now`.
    fn progress(&mut self, now: Time) {
        if !self.active.is_empty() {
            let each = self.share() * (now - self.since).0;
            self.active.iter_mut().for_each(|flow| flow.left -= each);
        }
        self.since = now;
    }

    /// When the soonest will have moved its bytes, if any runs.
    fn soonest(&self) -> Option<Time> {
        let left = self.active.iter().map(|flow| flow.left);
        let least = left.min_by(f64::total_cmp)?;
        Some(self.since + Seconds(least.max(0.0) / self.share()))
    }

    /// The bytes that each of those running moves a second.
    fn share(&self) -> f64 {
        let count = self.active.len();
        self.rates.at(count as u64).0 / count as f64
    }
}

struct Sim<'a, 'p> {
    machine: &'a Machine,
    model: &'a Model,
    planner: &'a mut Planner<'p>,
    /// The plans so far, the one to take over next last.
    plans: Vec<Planned>,
    workload: &'a Workload,
    /// The picks to play back; drawn where none.
    recording: Option<&'a Recording>,
    reads: Reads,
    /// What drafting gave in answers and in thinking.
    drafting: [Drafting; 2],
    heats: Heats,
    executor: Executor,
    rng: StdRng,
    queue: BinaryHeap<Reverse<Due>>,
    seq: u64,
    now: Time,
    flows: Vec<Flows>,
    out: Vec<Output>,
    /// The copies running, by where they are in the trace.
    copying: HashMap<Instance, usize>,
    /// What each entry waits for, where it does, and since when.
    waiting: BTreeMap<(List, Rank), (Wait, Time, Instance, ExpertId)>,
    waits: Waits,
    /// The experts the layer runs, and the pools they run from, between its routing and its end.
    running: Vec<(ExpertId, PoolId)>,
    /// When each device is done with what it has to run in the layer so far.
    free: Vec<Time>,
    /// How many of the layer's picks are being read from the disk.
    reading: u32,
    picks_read: Tally,
    /// Scratch for what the layer's picks drew.
    keys: Vec<(f64, u32)>,
    token_start: Time,
    /// When the latest item ended.
    last_end: Time,
    waited: Tally,
    tokens: Vec<TokenSpan>,
    items: Vec<ItemSpan>,
    copies: Vec<CopySpan>,
    drops: Vec<DropMark>,
    updates: Vec<UpdateSpan>,
    spans: Vec<WaitSpan>,
    expiries: Vec<ExpiryMark>,
    runs: Vec<RunMark>,
    occupancy: Vec<Vec<Sample>>,
    broken: Vec<Broken>,
}

impl<'a, 'p> Sim<'a, 'p> {
    fn new(
        machine: &'a Machine,
        model: &'a Model,
        (transition, plan): (Transition, Plan),
        planner: &'a mut Planner<'p>,
        workload: &'a Workload,
        executor: Executor,
    ) -> Self {
        let flows = |lane: &crate::machine::Lane| Flows {
            rates: lane.rates.clone(),
            since: Time(0.0),
            version: 0,
            active: Vec::new(),
        };
        let occupancy = machine.pool_ids().map(|(id, _)| {
            let used = executor.used(id);
            vec![Sample {
                at: Time(0.0),
                used,
            }]
        });
        let first = Planned {
            from: Cycle(0),
            transition,
            plan,
        };
        Self {
            machine,
            model,
            planner,
            plans: vec![first],
            workload,
            recording: None,
            reads: Reads::default(),
            drafting: Default::default(),
            heats: Heats::steady(model),
            rng: StdRng::seed_from_u64(workload.seed),
            queue: BinaryHeap::new(),
            seq: 0,
            now: Time(0.0),
            flows: machine.lanes.iter().map(flows).collect(),
            out: Vec::new(),
            copying: HashMap::new(),
            waiting: BTreeMap::new(),
            waits: Waits::default(),
            running: Vec::new(),
            free: vec![Time(0.0); machine.devices.len()],
            reading: 0,
            picks_read: Tally::default(),
            keys: Vec::with_capacity(model.experts.0 as usize),
            token_start: Time(0.0),
            last_end: Time(0.0),
            waited: Tally::default(),
            tokens: Vec::new(),
            items: Vec::new(),
            copies: Vec::new(),
            drops: Vec::new(),
            updates: Vec::new(),
            spans: Vec::new(),
            expiries: Vec::new(),
            runs: Vec::new(),
            occupancy: occupancy.collect(),
            broken: Vec::new(),
            executor,
        }
    }

    fn push(&mut self, at: Time, what: Happening) {
        self.seq += 1;
        let class = what.class();
        let seq = self.seq;
        self.queue.push(Reverse(Due {
            at,
            class,
            seq,
            what,
        }));
    }

    fn run(&mut self) -> Result<(), SimError> {
        if self.workload.tokens.0 > 0 {
            self.step(Cycle(0), Cycle(0))?;
        }
        while let Some(Reverse(due)) = self.queue.pop() {
            self.now = due.at;
            match due.what {
                Happening::Drafted(cycle) => {
                    self.last_end = self.now;
                    self.feed(Input::Token(cycle))?;
                }
                Happening::Route(cycle, layer) => self.route(cycle, layer)?,
                Happening::End(computed) => self.end(computed)?,
                Happening::Tick(lane, version) => self.tick(lane, version),
                Happening::Done(instance) => self.done(instance)?,
                Happening::Updated(row) => self.feed(Input::Updated(row))?,
            }
        }
        // Nothing runs any more, so what is still missing stays so.
        match self.executor.missing() {
            Some(step) => Err(SimError::Stuck(step)),
            None => Ok(()),
        }
    }

    /// Has `cycle` compute the answer from `token` on, once the drafts it reads with that are made.
    fn step(&mut self, cycle: Cycle, token: Cycle) -> Result<(), SimError> {
        self.heats.token();
        self.reads = Reads {
            token,
            ..Reads::default()
        };
        let Some(recording) = self.recording else {
            return self.feed(Input::Token(cycle));
        };
        let recorded = recording.step(token);
        let left = self.workload.tokens.0 - token.0 - 1;
        let most = self.workload.drafts.0.min(left) as usize;
        let all = recorded.map_or(0, |step| most.min(recording.read(step)));
        let (made, drafts) = match (recorded, self.machine.drafter) {
            (Some(step), Some(drafter)) if self.workload.chooses => {
                self.choose(&step.drafts[..all], drafter, recording.thinking(token))
            }
            _ => (all, all),
        };
        let runs = recorded.into_iter().flat_map(|step| step.runs_for(made));
        let runs: Vec<&recording::Run> = runs.collect();
        for layer in self.model.layers.each() {
            let ran = runs.iter().any(|run| run.layer == layer);
            if self.model.layer_type(layer) == LayerType::Looped && !ran {
                self.heats.rests(layer);
            }
        }
        let (Some(step), Some(drafter), 1..) = (recorded, self.machine.drafter, made) else {
            return self.feed(Input::Token(cycle));
        };
        let hits = step.drafts.iter().take(drafts).filter(|draft| draft.hit);
        self.reads.hits = Tokens(hits.count() as u32);
        self.reads.drafts = Tokens(drafts as u32);
        let mut took = drafter.takes(Tokens(made as u32));
        for run in runs {
            took += self.drafts(run)?;
        }
        self.reads.drafting = took;
        self.push(self.now + took, Happening::Drafted(cycle));
        Ok(())
    }

    /// How many of `drafts` a step makes and reads where the experts lie now, and learns from them.
    fn choose(
        &mut self,
        drafts: &[recording::Draft],
        drafter: Drafter,
        thinking: bool,
    ) -> (usize, usize) {
        let most = StepTokens(self.workload.drafts.0 + 1);
        let base = self.executor.base();
        let holds = |pool, expert| base.holds(pool, expert);
        let costs = StepCosts::expected(self.machine, self.model, &self.heats, most, holds);
        let plain = costs.of(StepTokens(1));
        let drafting = &mut self.drafting[usize::from(thinking)];
        let choice = drafting
            .choose(costs, drafter)
            .filter(|_| !drafts.is_empty());
        let Some(choice) = choice else {
            drafting.rested(plain);
            return (0, 0);
        };
        let chances: Vec<Belief> = drafts.iter().map(|draft| draft.belief).collect();
        let goes_on = |made: &usize| choice.goes_on(*made, chances[made - 1]);
        let made = 1 + (1..chances.len()).take_while(goes_on).count();
        let read = choice.reads(chances[..made].iter().copied());
        let kept = drafts[..read].iter().filter(|draft| draft.hit).count();
        drafting.drafted(Some(&choice), &chances[..made], read, kept);
        (made, read)
    }

    /// What the experts take that a drafter's `run` picked, where they lie now.
    fn drafts(&mut self, run: &recording::Run) -> Result<Seconds, SimError> {
        let mut picks = Vec::with_capacity(run.picks.len());
        for &(index, tokens) in &run.picks {
            let expert = ExpertId {
                layer: run.layer,
                index,
            };
            let bytes = self.model.bytes(expert);
            self.heats.picked(expert);
            let (found, _) = self.executor.run(expert)?;
            if let Some(lane) = found.read {
                let took = bytes.at(self.machine.lane(lane).rates.at(1));
                self.picks_read.count += 1;
                self.picks_read.seconds += took;
            }
            picks.push((bytes, found, tokens));
        }
        Ok(drafted(self.machine, picks))
    }

    /// Tells the executor of `input` and carries out what it asks for.
    fn feed(&mut self, input: Input) -> Result<(), SimError> {
        self.ask(|executor, out| executor.handle(input, out))
    }

    /// Has the planner change the plan before `cycle`, where it may and wants to.
    fn change_plan(&mut self, cycle: Cycle) -> Result<(), SimError> {
        if !self.executor.settled() {
            return Ok(());
        }
        let made = (self.planner)(cycle, self.executor.base(), &self.heats);
        let Some((transition, plan)) = made else {
            return Ok(());
        };
        self.plans.push(Planned {
            from: cycle,
            transition: transition.clone(),
            plan: plan.clone(),
        });
        self.ask(|executor, out| executor.swap(transition, plan, out))
    }

    /// Has the executor do `what`, and carries out what it asks for.
    fn ask(
        &mut self,
        what: impl FnOnce(&mut Executor, &mut Vec<Output>) -> Result<(), ExecutorError>,
    ) -> Result<(), SimError> {
        let mut out = mem::take(&mut self.out);
        what(&mut self.executor, &mut out)?;
        for output in out.drain(..) {
            self.carry(output);
        }
        self.out = out;
        self.sample();
        Ok(())
    }

    /// Computes an item: a layer its fixed part first, and then the experts it picks.
    fn compute(&mut self, computing: Computing) {
        let Computing { cycle, item } = computing;
        if self.now > self.last_end {
            self.waited.count += 1;
            self.waited.seconds += self.now - self.last_end;
        }
        self.items.push(ItemSpan {
            cycle,
            item,
            start: self.now,
            routed: self.now,
            end: self.now,
        });
        let next = match item {
            Item::Layer(layer) => Happening::Route(cycle, layer),
            Item::Begin | Item::Head | Item::Sampling => Happening::End(computing),
        };
        let took = self.machine.fixed_in(item, self.reads.size());
        self.push(self.now + took, next);
    }

    fn route(&mut self, cycle: Cycle, layer: Layer) -> Result<(), SimError> {
        let picks = self.picks(layer);
        let owner = self.model.owner(layer);
        self.free.fill(self.now);
        if let Some(span) = self.items.last_mut() {
            span.routed = self.now;
        }
        let (mut ready, mut together) = (Vec::new(), vec![Bytes(0); self.free.len()]);
        for (index, tokens) in picks {
            let expert = ExpertId {
                layer: owner,
                index,
            };
            self.heats.picked(expert);
            let (run, places) = self.executor.run(expert)?;
            self.running.push((expert, run.from));
            let pick = Pick {
                cycle,
                expert,
                tokens,
                run,
                places,
            };
            match run.read {
                Some(lane) => {
                    self.reading += 1;
                    let bytes = self.model.bytes(expert);
                    self.flow(lane, Moving::Pick(pick), bytes, Seconds(0.0));
                }
                None => {
                    let device = self.machine.device(run.device);
                    let over = device.over(self.model.bytes(expert), tokens);
                    together[usize::from(run.device.0)] += over;
                    ready.push(pick);
                }
            }
        }
        for pick in ready {
            let bytes = together[usize::from(pick.run.device.0)];
            self.start(pick, Some(bytes));
        }
        self.end_once_read(cycle, layer);
        Ok(())
    }

    /// The experts that the tokens of the running cycle pick in `layer`, and how many of them pick each.
    fn picks(&mut self, layer: Layer) -> Vec<(ExpertIndex, Tokens)> {
        let Some(recording) = self.recording else {
            self.draw(layer);
            let drawn = self.keys.iter();
            return drawn
                .map(|&(_, index)| (ExpertIndex(index), Tokens(1)))
                .collect();
        };
        let Reads { token, drafts, .. } = self.reads;
        let step = recording.step(token).filter(|_| drafts > Tokens(0));
        let Some(step) = step else {
            let picks = recording.picks(token, layer).iter();
            return picks.map(|&index| (index, Tokens(1))).collect();
        };
        let mut picks: Vec<(ExpertIndex, Tokens)> = Vec::new();
        let each = recording.picks_of(step, layer).take(drafts.0 as usize + 1);
        for &index in each.flatten() {
            match picks.iter_mut().find(|(picked, _)| *picked == index) {
                Some((_, tokens)) => tokens.0 += 1,
                None => picks.push((index, Tokens(1))),
            }
        }
        picks
    }

    /// Has the device of `pick` run it, after what it has to run so far: alone, or for its share of
    /// what going over `together` bytes in all takes.
    fn start(&mut self, pick: Pick, together: Option<Bytes>) {
        let Pick {
            cycle,
            expert,
            tokens,
            run,
            places,
        } = pick;
        let device = self.machine.device(run.device);
        let own = device.over(self.model.bytes(expert), tokens);
        let all = together.unwrap_or(own);
        let cost = Seconds(device.goes(all).0 * (own.0 as f64 / all.0 as f64));
        let free = &mut self.free[usize::from(run.device.0)];
        let start = if self.now > *free { self.now } else { *free };
        *free = start + cost;
        self.runs.push(RunMark {
            cycle,
            layer: self.running_layer(pick),
            expert,
            device: run.device,
            from: run.from,
            start,
            cost,
            places,
        });
    }

    /// The layer computed, which runs `pick`.
    fn running_layer(&self, pick: Pick) -> Layer {
        match self.items.last().map(|span| span.item) {
            Some(Item::Layer(layer)) => layer,
            _ => pick.expert.layer,
        }
    }

    /// Plans the layer's end for when its slowest device is done, unless picks are still read.
    fn end_once_read(&mut self, cycle: Cycle, layer: Layer) {
        if self.reading == 0 {
            let ends = self.free.iter().map(|free| free.0);
            let end = Time(ends.fold(self.now.0, f64::max));
            let item = Item::Layer(layer);
            self.push(end, Happening::End(Computing { cycle, item }));
        }
    }

    /// Has `lane` move `bytes` of `what`.
    fn flow(&mut self, lane: LaneId, what: Moving, bytes: Bytes, delay: Seconds) {
        let flows = &mut self.flows[usize::from(lane.0)];
        flows.progress(self.now);
        flows.active.push(Flow {
            what,
            left: bytes.0 as f64,
            delay,
        });
        self.replan(lane);
    }

    /// Draws the experts a token picks in `layer` into `keys`, each at most once and each as
    /// likely as its chance says.
    fn draw(&mut self, layer: Layer) {
        self.keys.clear();
        for (index, chance) in (0u32..).zip(self.model.chances(self.model.owner(layer))) {
            if chance.0 > 0.0 {
                let ticket: f64 = self.rng.random();
                self.keys.push((ticket.ln() / chance.0, index));
            }
        }
        let picks = (self.model.picks.0 as usize).min(self.keys.len());
        if picks > 0 && picks < self.keys.len() {
            let higher = |a: &(f64, u32), b: &(f64, u32)| b.0.total_cmp(&a.0);
            self.keys.select_nth_unstable_by(picks - 1, higher);
        }
        self.keys.truncate(picks);
    }

    /// Takes in that the item being computed is done; the next step begins with the one that samples its
    /// token, while the run wants more.
    fn end(&mut self, computed: Computing) -> Result<(), SimError> {
        let Computing { cycle, item } = computed;
        self.running.clear();
        if let Some(span) = self.items.last_mut() {
            span.end = self.now;
            if !matches!(item, Item::Layer(_)) {
                span.routed = self.now;
            }
        }
        self.last_end = self.now;
        if item != Item::Sampling {
            return self.feed(Input::Computed(computed));
        }
        self.tokens.push(TokenSpan {
            cycle,
            start: self.token_start,
            end: self.now,
            kept: self.reads.kept(),
            drafts: self.reads.drafts,
            drafting: self.reads.drafting,
        });
        self.token_start = self.now;
        self.feed(Input::Computed(computed))?;
        let next = cycle + Cycles(1);
        let token = self.reads.token + Cycles(self.reads.kept().0);
        if token.0 < self.workload.tokens.0 {
            self.change_plan(next)?;
            self.step(next, token)?;
        }
        Ok(())
    }

    fn tick(&mut self, lane: LaneId, version: u64) {
        let now = self.now;
        let flows = &mut self.flows[usize::from(lane.0)];
        if flows.version != version {
            return;
        }
        flows.progress(now);
        let flowing = mem::take(&mut flows.active).into_iter();
        let (moved, active): (Vec<Flow>, _) = flowing.partition(|flow| flow.left < MOVED);
        flows.active = active;
        self.replan(lane);
        for flow in moved {
            match flow.what {
                Moving::Copy(instance) => self.push(now + flow.delay, Happening::Done(instance)),
                Moving::Pick(pick) => {
                    self.reading -= 1;
                    self.picks_read.count += 1;
                    let routed = self.items.last().map_or(now, |span| span.routed);
                    self.picks_read.seconds += now - routed;
                    self.start(pick, None);
                    self.end_once_read(pick.cycle, self.running_layer(pick));
                }
            }
        }
    }

    /// Plans the lane's next tick, after a change.
    fn replan(&mut self, lane: LaneId) {
        let flows = &mut self.flows[usize::from(lane.0)];
        flows.version += 1;
        let version = flows.version;
        if let Some(at) = flows.soonest() {
            self.push(at, Happening::Tick(lane, version));
        }
    }

    fn done(&mut self, instance: Instance) -> Result<(), SimError> {
        if let Some(at) = self.copying.remove(&instance) {
            self.copies[at].end = self.now;
        }
        self.feed(Input::Copied(instance))
    }

    /// Carries out or records one thing the executor said.
    fn carry(&mut self, output: Output) {
        let now = self.now;
        match output {
            Output::Compute(computing) => self.compute(computing),
            Output::Copy(copy) => {
                let delay = if self.workload.jitter.0 > 0.0 {
                    Seconds(self.rng.random::<f64>() * self.workload.jitter.0)
                } else {
                    Seconds(0.0)
                };
                self.flow(copy.lane, Moving::Copy(copy.instance), copy.bytes, delay);
                self.copying.insert(copy.instance, self.copies.len());
                self.copies.push(CopySpan {
                    instance: copy.instance,
                    expert: copy.expert,
                    lane: copy.lane,
                    slot: copy.slot,
                    from: copy.from,
                    to: copy.to,
                    bytes: copy.bytes,
                    start: now,
                    end: now,
                });
            }
            Output::Drop(drop) => {
                if self.running.contains(&(drop.expert, drop.pool)) {
                    self.broken.push(Broken::DroppedWhileRunning {
                        expert: drop.expert,
                        pool: drop.pool,
                        at: now,
                    });
                }
                self.drops.push(DropMark {
                    instance: drop.instance,
                    expert: drop.expert,
                    pool: drop.pool,
                    at: now,
                });
            }
            Output::Update(row) => {
                let took = self.machine.row(row.pool).unwrap_or_default();
                let (start, end) = (now, now + took);
                self.updates.push(UpdateSpan { row, start, end });
                self.push(end, Happening::Updated(row));
            }
            Output::Wait(waiting) => {
                let Waiting {
                    instance,
                    expert,
                    wait,
                } = waiting;
                let entry = (instance.list, instance.rank);
                let before = match wait {
                    Some(wait) => self.waiting.insert(entry, (wait, now, instance, expert)),
                    None => self.waiting.remove(&entry),
                };
                before
                    .into_iter()
                    .for_each(|before| self.waited_for(before));
            }
            Output::WouldExpire(expired) => self.expiries.push(ExpiryMark {
                instance: expired.instance,
                expert: expired.expert,
                expiry: expired.expiry,
                at: now,
            }),
            Output::Swapped(cycle) => {
                if let Some(last) = self.plans.last_mut() {
                    last.from = cycle;
                }
            }
        }
    }

    /// Records a wait that ends now.
    fn waited_for(&mut self, (wait, start, instance, expert): (Wait, Time, Instance, ExpertId)) {
        let end = self.now;
        self.waits.add(wait, end - start);
        if wait != Wait::Gate {
            self.spans.push(WaitSpan {
                instance,
                expert,
                wait,
                start,
                end,
            });
        }
    }

    /// Records each pool's bytes where they changed, and anything over a limit.
    fn sample(&mut self) {
        let now = self.now;
        for (id, _) in self.machine.pool_ids() {
            let used = self.executor.used(id);
            let samples = &mut self.occupancy[usize::from(id.0)];
            match samples.last_mut() {
                Some(last) if last.used == used => {}
                Some(last) if last.at == now => last.used = used,
                _ => samples.push(Sample { at: now, used }),
            }
            let taken = self.executor.taken(id);
            for (places, taken) in taken.filter(|(places, taken)| *taken > places.count) {
                self.broken.push(Broken::PoolOver {
                    pool: id,
                    places,
                    taken,
                    at: now,
                });
            }
        }
        for (id, lane) in self.machine.lane_ids() {
            let running = self.executor.running(id);
            if running > lane.slots.0 {
                self.broken.push(Broken::LaneOver {
                    lane: id,
                    running,
                    slots: lane.slots,
                    at: now,
                });
            }
        }
    }

    /// What the tokens of the run's second half spent their time on, in the mean.
    fn parts(&self) -> Parts {
        let half = &self.tokens[self.tokens.len() / 2..];
        let Some(first) = half.first() else {
            return Parts::default();
        };
        let tokens = f64::from(kept(half).0);
        let each = |took: Seconds| Seconds(took.0 / tokens);
        let (mut parts, mut before) = (Parts::default(), first.start);
        for span in self.items.iter().filter(|span| span.cycle >= first.cycle) {
            let part = match span.item {
                Item::Begin => &mut parts.begin,
                Item::Layer(_) => &mut parts.layers,
                Item::Head => &mut parts.head,
                Item::Sampling => &mut parts.sampling,
            };
            *part += each(span.end - span.start);
            parts.waited += each(span.start - before);
            before = span.end;
        }
        // Drafts are made before a step's first item.
        parts.drafting = each(Seconds(half.iter().map(|step| step.drafting.0).sum()));
        parts.waited = Seconds((parts.waited.0 - parts.drafting.0).max(0.0));
        parts
    }

    fn finish(mut self) -> Trace {
        for open in mem::take(&mut self.waiting).into_values() {
            self.waited_for(open);
        }
        let mut copied = vec![Bytes(0); self.machine.lanes.len()];
        for copy in &self.copies {
            copied[usize::from(copy.lane.0)] += copy.bytes;
        }
        let summary = Summary {
            tokens: kept(&self.tokens),
            steps: self.tokens.len() as u64,
            drafts_read: self
                .tokens
                .iter()
                .map(|step| u64::from(step.drafts.0))
                .sum(),
            drafts_kept: u64::from(kept(&self.tokens).0) - self.tokens.len() as u64,
            seconds: self.last_end - Time(0.0),
            per_token: mean(&self.tokens),
            steady_per_token: mean(&self.tokens[self.tokens.len() / 2..]),
            parts: self.parts(),
            waited: self.waited,
            rows: Tally {
                count: self.updates.len() as u64,
                seconds: Seconds(self.updates.iter().map(|row| (row.end - row.start).0).sum()),
            },
            counts: self.executor.counts(),
            picks_read: self.picks_read,
            waits: self.waits,
            copied,
            broken: self.broken.len() as u64,
        };
        Trace {
            format: crate::trace::FORMAT,
            source: "simulator".to_owned(),
            machine: self.machine.clone(),
            model: self.model.clone(),
            plans: self.plans,
            workload: Some(*self.workload),
            tokens: self.tokens,
            items: self.items,
            copies: self.copies,
            drops: self.drops,
            updates: self.updates,
            waits: self.spans,
            expiries: self.expiries,
            runs: self.runs,
            occupancy: self.occupancy,
            broken: self.broken,
            summary,
        }
    }
}

/// The tokens that `steps` kept.
fn kept(steps: &[TokenSpan]) -> Tokens {
    Tokens(steps.iter().map(|step| step.kept.0).sum())
}

/// The mean time of a token of `steps`; zero for none.
fn mean(steps: &[TokenSpan]) -> Seconds {
    if steps.is_empty() {
        return Seconds(0.0);
    }
    let total: f64 = steps.iter().map(|step| (step.end - step.start).0).sum();
    Seconds(total / f64::from(kept(steps).0))
}
