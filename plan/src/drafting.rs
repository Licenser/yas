//! Whether the next step drafts and how far: by what a step of each size takes with the experts where they
//! lie, and by what the drafter's chances turned out to be worth.

#[cfg(test)]
mod tests;

use crate::heat::Heats;
use crate::machine::{Drafter, Machine};
use crate::model::{LayerType, Model};
use crate::plan::Item;
use crate::units::{Belief, ExpertId, PoolId, Seconds, StepTokens, Tokens};

/// The spans of chances whose worth is learned apart: a drafter may overstate some the most.
const SPANS: usize = 10;

/// Drafts of each span that hit as often as the drafter said, taken for seen before the first.
const TRUSTED: f64 = 4.0;

/// The weight a draft loses with each later one, in what chances are worth and further drafts gain.
const TRUST_FADES: f64 = 1.0 / 64.0;

/// The weight a drafted step loses with each later one, in what drafted steps give.
const FADES: f64 = 1.0 / 16.0;

/// Of so many drafted steps one makes further drafts wherever a certain one would pay.
const TRIES: u32 = 64;

/// The share of the time that test drafts may take.
const SPENT: f64 = 0.01;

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
        let sizes = most.0.max(1) as usize;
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
        // The bytes each device goes over in a layer, and the time its reads from the disk take, by the size.
        let mut over = vec![vec![0.0; machine.devices.len()]; sizes];
        let mut reads = vec![0.0; sizes];
        let once = |layer: &_| model.layer_type(*layer) == LayerType::Once;
        for layer in model.layers.each().filter(once) {
            over.iter_mut().for_each(|devices| devices.fill(0.0));
            reads.fill(0.0);
            let bytes = model.expert_bytes[layer.0 as usize];
            for index in 0..model.experts.0 {
                let expert = ExpertId::new(layer.0, index);
                let Some(run) = machine.fastest(bytes, |pool| holds(pool, expert)) else {
                    continue;
                };
                let device = usize::from(run.device.0);
                let again = f64::from(machine.device(run.device).times) - 1.0;
                let read = run
                    .read
                    .map_or(0.0, |lane| bytes.at(machine.lane(lane).rates.at(1)).0);
                let picked = heats.rate(expert).clamp(0.0, 1.0);
                let (mut unpicked, mut tokens) = (1.0, 0.0);
                for (over, reads) in over.iter_mut().zip(&mut reads) {
                    unpicked *= 1.0 - picked;
                    tokens += picked;
                    let any = 1.0 - unpicked;
                    over[device] += bytes.0 as f64 * (again * any + tokens);
                    *reads += read * any;
                }
            }
            for ((all, over), read) in all.iter_mut().zip(&over).zip(&reads) {
                let ran = machine.devices.iter().zip(over).map(|(device, &over)| {
                    let over = crate::units::Bytes(over as u64);
                    if over.0 == 0 {
                        Seconds(0.0)
                    } else {
                        device.goes(over)
                    }
                });
                *all += ran.fold(Seconds(0.0), Seconds::max) + Seconds(*read);
            }
        }
        Self(all)
    }

    /// Those of steps that take `plain` without drafts and `each` more for each of up to `most` drafts read.
    pub fn line(plain: Seconds, each: Seconds, most: usize) -> Self {
        let with = |drafts| Seconds(plain.0 + each.0 * drafts as f64);
        Self((0..=most).map(with).collect())
    }

    /// Those of steps that read up to `most` drafts.
    pub fn up_to(&self, most: usize) -> Self {
        Self(self.0.iter().copied().take(most + 1).collect())
    }

    /// That of a step of `tokens`, or of the largest.
    pub fn of(&self, tokens: StepTokens) -> Seconds {
        self.0[(tokens.0 as usize).clamp(1, self.0.len()) - 1]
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

/// What drafting gave so far, in answers or in thinking.
#[derive(Clone, Debug, Default)]
pub struct Drafting {
    /// The hits of each span of chances, and those the drafter said.
    trust: [Average; SPANS],
    /// The seconds that further drafts saved beyond their reading, by the span of the chance before.
    gains: [Average; SPANS],
    /// The weight of the latest drafted steps by the drafts they read.
    sizes: Vec<f64>,
    /// The drafts they made after the first, and the tokens they are worth.
    further: f64,
    tokens: f64,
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
            let steps: f64 = self.sizes.iter().sum();
            let lost = (drafted - plain) * self.tokens / steps;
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
        })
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
        let tokens = 1.0 + chances_read.iter().map(worth).sum::<f64>();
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
        self.tokens = self.tokens * (1.0 - FADES) + tokens;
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
        (self.tokens > 0.0).then(|| Seconds(all / self.tokens))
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
