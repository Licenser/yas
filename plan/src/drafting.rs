//! Whether the next step drafts and how far: by what a step of each size takes with the experts where they
//! lie, and by what the drafter's chances and the drafts copied from the text turned out to be worth.

#[cfg(test)]
mod tests;

use crate::heat::Heats;
use crate::machine::{Drafter, Machine};
use crate::model::{LayerType, Model};
use crate::plan::Item;
use crate::units::{Belief, ExpertId, Layer, PoolId, Seconds, StepTokens, Tokens};

/// The spans of chances whose worth is learned apart: a drafter may overstate some the most.
const SPANS: usize = 10;

/// Drafts of each span that hit as often as the drafter said, taken for seen before the first.
const TRUSTED: f64 = 4.0;

/// The weight a draft loses with each later one, in what chances are worth and further drafts gain.
const TRUST_FADES: f64 = 1.0 / 64.0;

/// Drafts that hit as often as believed, taken for seen before the first.
const BELIEVED: f64 = 16.0;

/// The weight a drafted step loses with each later one, in what drafted steps give.
const FADES: f64 = 1.0 / 16.0;

/// Of so many drafted steps one makes further drafts wherever a certain one would pay.
const TRIES: u32 = 64;

/// The share of the time that test drafts may take.
const SPENT: f64 = 0.01;

/// The spans of match lengths whose copied drafts are judged apart: the fewest tokens of each, and how often a draft
/// after one hits, taken for seen before the first.
const MATCHES: [(u32, f64); 4] = [(4, 0.65), (8, 0.78), (16, 0.9), (32, 0.95)];

/// What a token by the drafter takes where the text repeats, as a share of what it takes on average.
const REPEATING: f64 = 0.7;

/// What steps are expected to take, by their tokens, from one on.
#[derive(Clone, Debug, PartialEq)]
pub struct StepCosts(Vec<Seconds>);

impl StepCosts {
    /// Those of steps of up to `most` tokens that pick experts by `heats`, each run from the fastest pool that
    /// `holds` it.
    pub fn expected(
        machine: &Machine,
        model: &Model,
        heats: &Heats,
        most: StepTokens,
        holds: impl Fn(PoolId, ExpertId) -> bool,
    ) -> Self {
        let mut all: Vec<Seconds> = (1..=most.0.max(1))
            .map(|tokens| {
                let mut fixed = Seconds(0.0);
                let items = Item::cycle(model.layers);
                for item in items.into_iter().filter(|item| *item != Item::Sampling) {
                    fixed += machine.fixed_in(item, StepTokens(tokens));
                }
                fixed
            })
            .collect();
        let mut over = Over::none(machine, most);
        let once = |layer: &_| model.layer_type(*layer) != LayerType::Looped;
        for layer in model.layers.each().filter(once) {
            over.layer(machine, model, heats, layer, &holds);
            for (tokens, all) in (1..).map(StepTokens).zip(&mut all) {
                let ran = over.takes(machine, tokens);
                *all += ran.fold(Seconds(0.0), Seconds::max) + over.read(tokens);
            }
        }
        Self(all)
    }

    /// Those of steps that take `plain` without drafts and `each` more for each of up to `most` drafts read.
    pub fn line(plain: Seconds, each: Seconds, most: usize) -> Self {
        let with = |drafts| Seconds(plain.0 + each.0 * drafts as f64);
        Self((0..=most).map(with).collect())
    }

    /// The same, but for steps of so many drafts that `timed` knows better.
    pub fn but(mut self, timed: impl Fn(usize) -> Option<Seconds>) -> Self {
        for (drafts, seconds) in self.0.iter_mut().enumerate() {
            *seconds = timed(drafts).unwrap_or(*seconds);
        }
        self
    }

    /// Those of steps that read up to `most` drafts.
    pub fn up_to(&self, most: usize) -> Self {
        Self(self.0.iter().copied().take(most + 1).collect())
    }

    /// That of a step of `tokens`, or of the largest.
    pub fn of(&self, tokens: StepTokens) -> Seconds {
        self.0[(tokens.0 as usize).clamp(1, self.0.len()) - 1]
    }

    /// The tokens of the largest.
    #[cfg(feature = "program")]
    pub fn sizes(&self) -> u32 {
        self.0.len() as u32
    }

    /// The seconds of a step that reads `drafts` drafts.
    fn with(&self, drafts: usize) -> f64 {
        self.0[drafts.min(self.most())].0
    }

    /// The most drafts that a step reads.
    fn most(&self) -> usize {
        self.0.len() - 1
    }

    /// What a draft read adds on average.
    fn each(&self) -> f64 {
        (self.with(self.most()) - self.with(0)) / self.most().max(1) as f64
    }
}

/// What running a layer's experts is expected to come to in steps, by their tokens, from one on.
pub(crate) struct Over {
    /// The bytes each device goes over.
    devices: Vec<Vec<f64>>,
    /// The seconds that reads from the disk take.
    reads: Vec<f64>,
}

impl Over {
    /// That of steps of up to `most` tokens on `machine`, of no layer yet.
    pub(crate) fn none(machine: &Machine, most: StepTokens) -> Self {
        let sizes = most.0.max(1) as usize;
        Self {
            devices: vec![vec![0.0; machine.devices.len()]; sizes],
            reads: vec![0.0; sizes],
        }
    }

    /// Takes in `layer` in place of the one before, the experts it runs picked by `heats`, as often in each of their
    /// layers, and each run from the fastest pool that `holds` it.
    pub(crate) fn layer(
        &mut self,
        machine: &Machine,
        model: &Model,
        heats: &Heats,
        layer: Layer,
        holds: impl Fn(PoolId, ExpertId) -> bool,
    ) {
        self.devices
            .iter_mut()
            .for_each(|devices| devices.fill(0.0));
        self.reads.fill(0.0);
        let owner = model.owner(layer);
        let runs = model.runs(owner) as f64;
        for index in 0..model.experts.0 {
            let expert = ExpertId::new(owner.0, index);
            let bytes = model.bytes(expert);
            let Some(run) = machine.fastest(bytes, |pool| holds(pool, expert)) else {
                continue;
            };
            let device = usize::from(run.device.0);
            let again = f64::from(machine.device(run.device).times) - 1.0;
            let read = run
                .read
                .map_or(0.0, |lane| bytes.at(machine.lane(lane).rates.at(1)).0);
            // TODO: take a token's chance from the share of steps that pick it.
            let picked = (heats.rate(expert) / runs).clamp(0.0, 1.0);
            let (mut unpicked, mut tokens) = (1.0, 0.0);
            for (over, reads) in self.devices.iter_mut().zip(&mut self.reads) {
                unpicked *= 1.0 - picked;
                tokens += picked;
                let any = 1.0 - unpicked;
                over[device] += bytes.0 as f64 * (again * any + tokens);
                *reads += read * any;
            }
        }
    }

    /// What each device takes in a step of `tokens`.
    pub(crate) fn takes(
        &self,
        machine: &Machine,
        tokens: StepTokens,
    ) -> impl Iterator<Item = Seconds> {
        let over = &self.devices[tokens.0 as usize - 1];
        machine.devices.iter().zip(over).map(|(device, &over)| {
            let over = crate::units::Bytes(over as u64);
            if over.0 == 0 {
                Seconds(0.0)
            } else {
                device.goes(over)
            }
        })
    }

    /// What reads from the disk take in a step of `tokens`.
    pub(crate) fn read(&self, tokens: StepTokens) -> Seconds {
        Seconds(self.reads[tokens.0 as usize - 1])
    }
}

/// Tokens copied from the text so far, which a step may read as drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copies {
    /// How many tokens before them stood before the place they are copied from too.
    pub matched: Tokens,
    pub drafts: usize,
}

/// How often a copied draft hits where all before it did, by the span of its match.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hits([f64; MATCHES.len()]);

impl Hits {
    /// The chance of each of the drafts `copied` that it and all before it hit.
    fn chances(self, copied: Copies) -> impl Iterator<Item = f64> {
        (0..copied.drafts as u32).scan(1.0, move |all, hit| {
            *all *= self.0[matches(Tokens(copied.matched.0 + hit))];
            Some(*all)
        })
    }
}

/// What drafting gave so far, in answers or in thinking.
#[derive(Clone, Debug, Default)]
pub struct Drafting {
    /// How often copied drafts hit where all before them did, by the span of their match.
    copied: [Average; MATCHES.len()],
    /// The hits of each span of chances, and those the drafter said.
    // TODO: keep first and later drafts apart where that foretells better: +2.4% tok/s on Qwen4-35B, others -0.1 to -5.2% (replay).
    trust: [Average; SPANS],
    /// The seconds that further drafts saved beyond their reading, by the span of the chance before.
    gains: [Average; SPANS],
    /// The weight of the latest drafted steps by the drafts they read.
    sizes: Vec<f64>,
    /// The drafts they made after the first, and how many of those they read were believed to hit.
    further: f64,
    believed: f64,
    /// The drafts that hit of late, and those believed to.
    kept: Average,
    drafted: u32,
    /// The time since a step drafted.
    since: f64,
}

/// A sum and what it is over, the later the more weight.
#[derive(Clone, Copy, Debug, Default)]
struct Average {
    sum: f64,
    over: f64,
}

impl Average {
    fn push(&mut self, sum: f64, over: f64) {
        self.sum = self.sum * (1.0 - TRUST_FADES) + sum;
        self.over = self.over * (1.0 - TRUST_FADES) + over;
    }

    /// It, with `sum` over `over` taken for seen before the first.
    fn with(self, sum: f64, over: f64) -> f64 {
        (self.sum + sum) / (self.over + over)
    }
}

/// How far a step drafts.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    costs: StepCosts,
    /// What a token takes, which each one kept saves.
    token: f64,
    /// What each chance is worth, by its span.
    worth: [f64; SPANS],
    /// Whether a further draft is made after one of each span.
    makes: [bool; SPANS],
    hits: Hits,
}

impl Choice {
    /// How many of the drafts it reads that hit, with all before them, with `chances`: as many as save the most.
    pub fn reads(&self, chances: impl IntoIterator<Item = Belief>) -> usize {
        let (mut best, mut saved) = ((0, 0.0), 0.0);
        for (read, chance) in (1..=self.costs.most()).zip(chances) {
            saved += chance.0 * self.worth[span(chance)] * self.token;
            let net = saved - (self.costs.with(read) - self.costs.with(0));
            if net > best.1 {
                best = (read, net);
            }
        }
        best.0
    }

    /// How many of the drafts `copied` it reads after the `read` it reads of those with `chances`: as many as save
    /// the most.
    pub fn reads_on(&self, read: usize, chances: &[Belief], copied: Copies) -> usize {
        let Some(last) = read.checked_sub(1).map(|last| chances[last]) else {
            return 0;
        };
        let all = last.0 * self.worth[span(last)];
        let (mut best, mut saved) = ((0, 0.0), 0.0);
        let more = 1..=self.costs.most().saturating_sub(read);
        for (more, chance) in more.zip(self.hits.chances(copied)) {
            saved += all * chance * self.token;
            let net = saved - (self.costs.with(read + more) - self.costs.with(read));
            if net > best.1 {
                best = (more, net);
            }
        }
        best.0
    }

    /// It as text: what a token takes and the least chance after which it makes a further draft.
    #[cfg(feature = "program")]
    pub fn told(&self) -> String {
        let token = self.token * 1e3;
        let makes = (0..SPANS).find(|span| self.makes[*span]);
        let after = makes.map_or("never".to_owned(), |span| {
            format!("{:.1}", span as f64 / SPANS as f64)
        });
        format!("chosen(token={token:.2},further-from={after})")
    }

    /// Whether it makes another draft after `made` of them, the last with `chance`.
    pub fn goes_on(&self, made: usize, chance: Belief) -> bool {
        made < self.costs.most() && self.makes[span(chance)]
    }
}

impl Drafting {
    /// How far the next step drafts where steps take `costs` and the drafter `drafter`; none where it does not.
    pub fn choose(&self, costs: StepCosts, drafter: Drafter) -> Option<Choice> {
        if costs.most() == 0 {
            return None;
        }
        let plain = costs.with(0);
        let drafted = self.token(&costs, drafter).map(|token| token.0);
        if let Some(drafted) = drafted {
            let lost = (drafted - plain) * self.tokens() / self.steps();
            if lost > self.since * SPENT {
                return None;
            }
        }
        let token = drafted.map_or(plain, |drafted| drafted.min(plain));
        let worth = std::array::from_fn(|span| self.worth(span));
        let tries = self.drafted.is_multiple_of(TRIES);
        let makes = std::array::from_fn(|span| {
            let certain = (middle(span) * worth[span] * token - costs.each()).max(0.0);
            let gain = if tries {
                certain
            } else {
                self.gains[span].with(TRUSTED * certain, TRUSTED)
            };
            gain >= drafter.further.0
        });
        Some(Choice {
            costs,
            token,
            worth,
            makes,
            hits: self.hits(),
        })
    }

    /// How many of the drafts `copied` the next step reads without the drafter, where steps take `costs` and the
    /// drafter `drafter`: as many as make its tokens the quickest, none where other steps' tokens are quicker.
    pub fn alone(&self, costs: &StepCosts, drafter: Drafter, copied: Copies) -> usize {
        let plain = costs.with(0);
        let drafted = self.token(costs, drafter);
        let token = drafted.map_or(plain, |token| plain.min(REPEATING * token.0));
        let (mut best, mut tokens) = ((0, token), 1.0);
        for (read, chance) in (1..=costs.most()).zip(self.hits().chances(copied)) {
            tokens += chance;
            let token = costs.with(read) / tokens;
            if token < best.1 {
                best = (read, token);
            }
        }
        best.0
    }

    /// Learns from a match of `matched` tokens of which a step read `read` drafts and `kept` hit. What was learned
    /// fades where it read none, so that a match that once misled is tried again.
    pub fn copied(&mut self, matched: Tokens, read: usize, kept: usize) {
        if read == 0 {
            self.copied[matches(matched)].push(0.0, 0.0);
        }
        for at in 0..read.min(kept + 1) {
            let of = matches(Tokens(matched.0 + at as u32));
            self.copied[of].push(f64::from(u8::from(at < kept)), 1.0);
        }
    }

    /// The most drafts that a step read.
    pub fn most_read(&self) -> usize {
        self.sizes.len().saturating_sub(1)
    }

    /// Learns from a step without drafts, which took `took`.
    pub fn rested(&mut self, took: Seconds) {
        self.since += took.0;
    }

    /// Learns from a step that made drafts with `chances` and read `read`, of which `kept` hit, by `choice` or
    /// to measure what steps take.
    pub fn drafted(
        &mut self,
        choice: Option<&Choice>,
        chances: &[Belief],
        read: usize,
        kept: usize,
    ) {
        let chosen = choice.into_iter();
        for (choice, pair) in
            chosen.flat_map(|choice| chances.windows(2).map(move |pair| (choice, pair)))
        {
            let saves = pair[1].0 * choice.worth[span(pair[1])] * choice.token;
            let gain = (saves - choice.costs.each()).max(0.0);
            self.gains[span(pair[0])].push(gain, 1.0);
        }
        let chances_read = &chances[..read];
        let worth = |chance: &Belief| chance.0 * self.worth(span(*chance));
        let believed: f64 = chances_read.iter().map(worth).sum();
        self.kept.push(kept as f64, believed);
        for (at, chance) in chances_read.iter().enumerate() {
            let hit = f64::from(u8::from(at < kept));
            self.trust[span(*chance)].push(hit, chance.0);
        }
        self.sizes
            .iter_mut()
            .for_each(|weight| *weight *= 1.0 - FADES);
        if self.sizes.len() <= read {
            self.sizes.resize(read + 1, 0.0);
        }
        self.sizes[read] += 1.0;
        let further = chances.len().saturating_sub(1) as f64;
        self.further = self.further * (1.0 - FADES) + further;
        self.believed = self.believed * (1.0 - FADES) + believed;
        self.drafted += u32::from(choice.is_some());
        self.since = 0.0;
    }

    /// What a token of the latest drafted steps takes, once there is one.
    pub fn token(&self, costs: &StepCosts, drafter: Drafter) -> Option<Seconds> {
        let first = drafter.takes(Tokens(1)).0;
        let steps = (0..).zip(&self.sizes);
        let steps: f64 = steps
            .map(|(drafts, weight)| weight * (costs.with(drafts) + first))
            .sum();
        let all = steps + self.further * drafter.further.0;
        (!self.sizes.is_empty()).then(|| Seconds(all / self.tokens()))
    }

    /// The weight of all the latest drafted steps.
    fn steps(&self) -> f64 {
        self.sizes.iter().sum()
    }

    /// The tokens they gave: one each, and the drafts believed to hit by the share of such that did of late.
    fn tokens(&self) -> f64 {
        self.steps() + self.believed * self.kept.with(BELIEVED, BELIEVED)
    }

    /// How often copied drafts are taken to hit.
    fn hits(&self) -> Hits {
        Hits(std::array::from_fn(|of| {
            self.copied[of].with(TRUSTED * MATCHES[of].1, TRUSTED)
        }))
    }

    /// How often a draft of `span` hits for each time the drafter says it does.
    fn worth(&self, span: usize) -> f64 {
        let seen = TRUSTED * middle(span);
        self.trust[span].with(seen, seen)
    }
}

/// The chance in the middle of `span`.
fn middle(span: usize) -> f64 {
    (span as f64 + 0.5) / SPANS as f64
}

/// The span of chances that holds `chance`.
fn span(chance: Belief) -> usize {
    ((chance.0 * SPANS as f64) as usize).min(SPANS - 1)
}

/// The span of matches that holds one of `matched` tokens; the first holds shorter ones too.
fn matches(matched: Tokens) -> usize {
    let longer = |(least, _): &(u32, f64)| matched.0 >= *least;
    MATCHES.iter().rposition(longer).unwrap_or(0)
}
