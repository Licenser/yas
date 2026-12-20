//! A discrete-event simulator that feeds the executor events from a modelled machine, and records
//! what happened as a trace. It never decides what to copy: the one executor does.
//!
//! Each token runs the layers in order. A layer starts once the one before it has ended and every
//! step due by its start is done, so it waits for its copies. It runs its fixed part, then its picks
//! are drawn from the pick chances with a seeded random generator, or taken from a recording, and
//! each picked expert runs where it lies at that moment. The devices run their experts at once, each its share one after another,
//! and the layer ends when the slowest is done. An expert that lies only on the disk is read first,
//! for this run alone, and then run by the device the machine finds soonest for it.
//!
//! What it leaves out, or makes simpler:
//!
//! - Only decoding: one token a cycle. No prefill, no drafting, no conversation caches.
//! - The copies a lane runs at once share evenly the rate measured for so many of them. Lanes do not
//!   slow one another, though some share host memory or a bus in a real machine.
//! - Reading a picked expert from the disk shares the lane's rate like a copy, but starts at once,
//!   beside the copies in the lane's slots.
//! - The experts a device has at hand as a layer is routed run as one piece of work; one read from the
//!   disk for the layer runs apart.
//! - A layer's fixed part takes the same time for each token, and the devices do not slow one another.
//! - Copies and drops take effect at once at their end; drops take no time.
//! - Jitter, where asked for, adds a random delay of up to its length to each copy after its bytes
//!   are moved, which holds the lane's slot but not its rate. It is off by default.
//! - The run starts cold: the disk holds every expert and the other pools none.
//! - After the last token, the copies already running or ready are left to finish.

#[cfg(test)]
mod tests;

use crate::executor::{Executor, ExecutorError, Expired, Holdings, Input, Instance, Output, Wait};
use crate::machine::{Capacity, Machine, Run};
use crate::model::Model;
use crate::plan::{Edge, Event, Moment, Plan};
use crate::recording::Recording;
use crate::trace::{
    Broken, CopySpan, DropMark, ExpiryMark, LayerSpan, RunMark, Sample, Summary, Tally, TokenSpan,
    Trace, WaitSpan, Waits,
};
use crate::units::{
    Bytes, Cycle, ExpertId, LaneId, Layer, Places, PoolId, Rates, Seconds, Time, Tokens,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::mem;
use thiserror::Error;

/// What to run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Workload {
    pub tokens: Tokens,
    /// Seeds the picks and the jitter.
    pub seed: u64,
    /// The most random delay added to each copy; none where zero.
    pub jitter: Seconds,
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
}

/// The bytes left below which a copy counts as moved, against rounding.
const MOVED: f64 = 1.0;

/// Runs `plan` on `machine` for `model` as `workload` says, and records what happened.
pub fn simulate(
    machine: &Machine,
    model: &Model,
    plan: &Plan,
    workload: &Workload,
) -> Result<Trace, SimError> {
    run(machine, model, plan, workload, None)
}

/// As [`simulate`], but the tokens pick what those of `recording`, one of `model`, picked.
pub fn play(
    machine: &Machine,
    model: &Model,
    plan: &Plan,
    workload: &Workload,
    recording: &Recording,
) -> Result<Trace, SimError> {
    let (got, want) = (recording.tokens(), workload.tokens);
    if got < want {
        return Err(SimError::Recorded { got, want });
    }
    run(machine, model, plan, workload, Some(recording))
}

fn run(
    machine: &Machine,
    model: &Model,
    plan: &Plan,
    workload: &Workload,
    recording: Option<&Recording>,
) -> Result<Trace, SimError> {
    let (got, want) = (machine.layer_fixed.len(), model.layers.0 as usize);
    if got != want {
        return Err(SimError::Layers { got, want });
    }
    let held = Holdings::cold(machine, model);
    let executor = Executor::new(machine.clone(), model, plan.clone(), held)?;
    let mut sim = Sim::new(machine, model, plan, workload, executor);
    sim.recording = recording;
    sim.run()?;
    Ok(sim.finish())
}

/// Something due at a time.
#[derive(Clone, Copy, Debug)]
struct Due {
    at: Time,
    /// What goes first among things due at once: copies, then the layers' events.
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
    /// A layer is due, as the one before it has ended.
    Due(Cycle, Layer),
    /// A layer's fixed part is done and its experts are picked.
    Route(Cycle, Layer),
    /// A layer ends.
    End(Cycle, Layer),
    /// The lane's soonest copy or read may have moved its bytes, unless the lane changed since.
    Tick(LaneId, u64),
    /// A copy is done.
    Done(Instance),
}

impl Happening {
    fn class(self) -> u8 {
        match self {
            Self::Tick(..) | Self::Done(_) => 0,
            Self::Due(..) | Self::Route(..) | Self::End(..) => 1,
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
    run: Run,
    places: Places,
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

struct Sim<'a> {
    machine: &'a Machine,
    model: &'a Model,
    plan: &'a Plan,
    workload: &'a Workload,
    /// The picks to play back; drawn where none.
    recording: Option<&'a Recording>,
    executor: Executor,
    rng: StdRng,
    queue: BinaryHeap<Reverse<Due>>,
    seq: u64,
    now: Time,
    flows: Vec<Flows>,
    out: Vec<Output>,
    /// The copies running, by where they are in the trace.
    copying: HashMap<Instance, usize>,
    /// Each entry's wait, by rank: what for, since when, and for which step.
    waiting: Vec<Option<(Wait, Time, Instance)>>,
    waits: Waits,
    /// The experts the layer runs, and the pools they run from, between its routing and its end.
    running: Vec<(ExpertId, PoolId)>,
    /// When each device is done with what it has to run in the layer so far.
    free: Vec<Time>,
    /// How many of the layer's picks are being read from the disk.
    reading: u32,
    picks_read: Tally,
    /// Scratch for the layer's picks and what they drew.
    keys: Vec<(f64, u32)>,
    token_start: Time,
    /// When the latest layer ended.
    last_end: Time,
    layers_waited: Tally,
    tokens: Vec<TokenSpan>,
    layers: Vec<LayerSpan>,
    copies: Vec<CopySpan>,
    drops: Vec<DropMark>,
    spans: Vec<WaitSpan>,
    expiries: Vec<ExpiryMark>,
    runs: Vec<RunMark>,
    occupancy: Vec<Vec<Sample>>,
    broken: Vec<Broken>,
}

impl<'a> Sim<'a> {
    fn new(
        machine: &'a Machine,
        model: &'a Model,
        plan: &'a Plan,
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
        Self {
            machine,
            model,
            plan,
            workload,
            recording: None,
            rng: StdRng::seed_from_u64(workload.seed),
            queue: BinaryHeap::new(),
            seq: 0,
            now: Time(0.0),
            flows: machine.lanes.iter().map(flows).collect(),
            out: Vec::new(),
            copying: HashMap::new(),
            waiting: vec![None; plan.entries.len()],
            waits: Waits::default(),
            running: Vec::new(),
            free: vec![Time(0.0); machine.devices.len()],
            reading: 0,
            picks_read: Tally::default(),
            keys: Vec::with_capacity(model.experts.0 as usize),
            token_start: Time(0.0),
            last_end: Time(0.0),
            layers_waited: Tally::default(),
            tokens: Vec::new(),
            layers: Vec::new(),
            copies: Vec::new(),
            drops: Vec::new(),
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
            self.push(Time(0.0), Happening::Due(Cycle(0), Layer(0)));
        }
        while let Some(Reverse(due)) = self.queue.pop() {
            self.now = due.at;
            match due.what {
                Happening::Due(cycle, layer) => {
                    let moment = Moment::start(layer);
                    self.feed(Input::Event(Event { cycle, moment }))?;
                }
                Happening::Route(cycle, layer) => self.route(cycle, layer)?,
                Happening::End(cycle, layer) => self.end(cycle, layer)?,
                Happening::Tick(lane, version) => self.tick(lane, version),
                Happening::Done(instance) => self.done(instance)?,
            }
        }
        // Nothing runs any more, so what is still missing stays so.
        match self.executor.missing() {
            Some(step) => Err(SimError::Stuck(step)),
            None => Ok(()),
        }
    }

    /// Tells the executor of `input` and carries out what it asks for.
    fn feed(&mut self, input: Input) -> Result<(), SimError> {
        let mut out = mem::take(&mut self.out);
        self.executor.handle(input, &mut out)?;
        for output in out.drain(..) {
            self.carry(output);
        }
        self.out = out;
        self.sample();
        Ok(())
    }

    /// Goes on from `event`: a layer that starts runs its fixed part, and one that ends makes the
    /// next one due.
    fn happens(&mut self, event: Event) {
        let Event { cycle, moment } = event;
        let next = Layer(moment.layer.0 + 1);
        match moment.edge {
            Edge::Start => {
                if self.now > self.last_end {
                    self.layers_waited.count += 1;
                    self.layers_waited.seconds += self.now - self.last_end;
                }
                self.layers.push(LayerSpan {
                    cycle,
                    layer: moment.layer,
                    start: self.now,
                    routed: self.now,
                    end: self.now,
                });
                let routed = self.now + self.machine.layer_fixed[moment.layer.0 as usize];
                self.push(routed, Happening::Route(cycle, moment.layer));
            }
            Edge::End if next.0 < self.model.layers.0 => {
                self.push(self.now, Happening::Due(cycle, next));
            }
            Edge::End if cycle.0 + 1 < self.workload.tokens.0 => {
                self.push(self.now, Happening::Due(Cycle(cycle.0 + 1), Layer(0)));
            }
            Edge::End => {}
        }
    }

    fn route(&mut self, cycle: Cycle, layer: Layer) -> Result<(), SimError> {
        match self.recording {
            Some(recording) => {
                let picks = recording.picks(cycle, layer).iter();
                self.keys.clear();
                self.keys.extend(picks.map(|index| (0.0, index.0)));
            }
            None => self.draw(layer),
        }
        self.free.fill(self.now);
        if let Some(span) = self.layers.last_mut() {
            span.routed = self.now;
        }
        let picks = mem::take(&mut self.keys);
        let (mut ready, mut together) = (Vec::new(), vec![Bytes(0); self.free.len()]);
        for &(_, index) in &picks {
            let expert = ExpertId {
                layer,
                index: crate::units::ExpertIndex(index),
            };
            let (run, places) = self.executor.run(expert)?;
            self.running.push((expert, run.from));
            let pick = Pick {
                cycle,
                expert,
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
                    together[usize::from(run.device.0)] += self.model.bytes(expert);
                    ready.push(pick);
                }
            }
        }
        for pick in ready {
            let bytes = together[usize::from(pick.run.device.0)];
            self.start(pick, Some(bytes));
        }
        self.keys = picks;
        self.end_once_read(cycle, layer);
        Ok(())
    }

    /// Has the device of `pick` run it, after what it has to run so far: alone, or for its share of
    /// what experts of `together` bytes in all take.
    fn start(&mut self, pick: Pick, together: Option<Bytes>) {
        let Pick {
            cycle,
            expert,
            run,
            places,
        } = pick;
        let (own, all) = (self.model.bytes(expert), together.unwrap_or(Bytes(0)));
        let cost = if all > own {
            let share = own.0 as f64 / all.0 as f64;
            Seconds(self.machine.device(run.device).takes(all).0 * share)
        } else {
            run.cost
        };
        let free = &mut self.free[usize::from(run.device.0)];
        let start = if self.now > *free { self.now } else { *free };
        *free = start + cost;
        self.runs.push(RunMark {
            cycle,
            layer: expert.layer,
            expert,
            device: run.device,
            from: run.from,
            start,
            cost,
            places,
        });
    }

    /// Plans the layer's end for when its slowest device is done, unless picks are still read.
    fn end_once_read(&mut self, cycle: Cycle, layer: Layer) {
        if self.reading == 0 {
            let ends = self.free.iter().map(|free| free.0);
            let end = Time(ends.fold(self.now.0, f64::max));
            self.push(end, Happening::End(cycle, layer));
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
        for (index, chance) in (0u32..).zip(self.model.chances(layer)) {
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

    fn end(&mut self, cycle: Cycle, layer: Layer) -> Result<(), SimError> {
        self.running.clear();
        if let Some(span) = self.layers.last_mut() {
            span.end = self.now;
        }
        self.last_end = self.now;
        if layer.0 + 1 == self.model.layers.0 {
            self.tokens.push(TokenSpan {
                cycle,
                start: self.token_start,
                end: self.now,
            });
            self.token_start = self.now;
        }
        let moment = Moment::end(layer);
        self.feed(Input::Event(Event { cycle, moment }))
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
                    let routed = self.layers.last().map_or(now, |span| span.routed);
                    self.picks_read.seconds += now - routed;
                    self.start(pick, None);
                    self.end_once_read(pick.cycle, pick.expert.layer);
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
            Output::Happens(event) => self.happens(event),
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
            Output::Wait(waiting) => {
                let rank = waiting.instance.rank.0 as usize;
                if let Some((wait, since, instance)) = self.waiting[rank].take() {
                    self.waits.add(wait, now - since);
                    if wait != Wait::Gate {
                        self.spans.push(WaitSpan {
                            instance,
                            expert: waiting.expert,
                            wait,
                            start: since,
                            end: now,
                        });
                    }
                }
                self.waiting[rank] = waiting.wait.map(|wait| (wait, now, waiting.instance));
            }
            Output::WouldExpire(expired) => self.expiries.push(ExpiryMark {
                instance: expired.instance,
                expert: expired.expert,
                expiry: expired.expiry,
                at: now,
            }),
        }
    }

    /// Records each pool's bytes where they changed, and anything over a limit.
    fn sample(&mut self) {
        let now = self.now;
        for (id, pool) in self.machine.pool_ids() {
            let used = self.executor.used(id);
            let samples = &mut self.occupancy[usize::from(id.0)];
            match samples.last_mut() {
                Some(last) if last.used == used => {}
                Some(last) if last.at == now => last.used = used,
                _ => samples.push(Sample { at: now, used }),
            }
            if let Capacity::Bytes(capacity) = pool.capacity
                && used > capacity
            {
                let pool = id;
                self.broken.push(Broken::PoolOver {
                    pool,
                    used,
                    capacity,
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

    fn finish(mut self) -> Trace {
        let now = self.now;
        for (rank, open) in self.waiting.iter_mut().enumerate() {
            let Some((wait, since, instance)) = open.take() else {
                continue;
            };
            self.waits.add(wait, now - since);
            if wait != Wait::Gate {
                let expert = self.plan.entries[rank].expert;
                self.spans.push(WaitSpan {
                    instance,
                    expert,
                    wait,
                    start: since,
                    end: now,
                });
            }
        }
        let mut copied = vec![Bytes(0); self.machine.lanes.len()];
        for copy in &self.copies {
            copied[usize::from(copy.lane.0)] += copy.bytes;
        }
        let summary = Summary {
            tokens: Tokens(self.tokens.len() as u32),
            seconds: self.last_end - Time(0.0),
            per_token: mean(&self.tokens),
            steady_per_token: mean(&self.tokens[self.tokens.len() / 2..]),
            layers_waited: self.layers_waited,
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
            plan: self.plan.clone(),
            workload: Some(*self.workload),
            tokens: self.tokens,
            layers: self.layers,
            copies: self.copies,
            drops: self.drops,
            waits: self.spans,
            expiries: self.expiries,
            runs: self.runs,
            occupancy: self.occupancy,
            broken: self.broken,
            summary,
        }
    }
}

/// The mean time of `tokens`; zero for none.
fn mean(tokens: &[TokenSpan]) -> Seconds {
    if tokens.is_empty() {
        return Seconds(0.0);
    }
    let total: f64 = tokens.iter().map(|token| (token.end - token.start).0).sum();
    Seconds(total / tokens.len() as f64)
}
