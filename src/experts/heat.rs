//! How hot each expert is: the picks it got lately, over the layers of every network.

#[cfg(test)]
mod tests;

use crate::experts::limits::{HALVED_OVER, PICKS_HALVED};
use crate::experts::{ExpertId, Owner, Picks};
use crate::stats::ExpertCount;
use crate::threads::crew;
use crate::timings::count;
use crate::tokens::TokenCount;
use std::cmp::{Ordering, Reverse};
use std::iter;
use std::ops::Range;
use yas_plan::heat::HalvedOver;
use yas_plan::model::LayerType;
use yas_plan::units::{Experts, StepTokens};

/// The weight of an expert's picks, the later ones weighing more: its logarithm to base 2, as if
/// weighed before the first token, so heats noted at different times compare.
#[derive(Clone, Copy, Debug)]
pub(super) struct Heat(f64);

impl Ord for Heat {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Heat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Heat {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Heat {}

impl Heat {
    /// That of an expert never picked, colder than any other.
    pub(super) const NONE: Self = Self(f64::MIN);

    /// That of a copy whose expert runs on a card before too, colder than any expert.
    pub(super) const MOVED: Self = Self(f64::NEG_INFINITY);

    /// That of an expert that got `picks` of every token before the first.
    pub(super) fn steady(picks: f64) -> Self {
        Self((picks * spread(f64::INFINITY, HALVED_OVER)).log2()).max(Self::NONE)
    }
}

/// The weight of a pick of each of `tokens` tokens in turn, the last of them weighing one, where a pick's
/// weight halves over `halved_over` tokens.
fn spread(tokens: f64, halved_over: f64) -> f64 {
    (1.0 - (-tokens / halved_over).exp2()) / (1.0 - (-1.0 / halved_over).exp2())
}

/// The steps over which the weight of a pick halves in a layer of `experts` experts, of which a token picks
/// `picks`: those in which an expert of average heat gets [`PICKS_HALVED`] picks.
pub(super) fn halved_over(experts: usize, picks: usize) -> f64 {
    PICKS_HALVED * float(experts) / float(picks.max(1))
}

/// What a pick by one of the tokens of a pass weighs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Weight(f64);

impl Weight {
    /// That of one of the last `tokens` tokens of a pass, as if a layer's picks were spread evenly
    /// over them.
    pub(super) fn of(tokens: usize) -> Self {
        let tokens = float(tokens.max(1));
        Self(spread(tokens, HALVED_OVER) / tokens)
    }
}

/// The heat of every expert, by its layer's row. A heat only grows: the later picks weigh more.
#[derive(Debug, Default)]
pub(super) struct Heats {
    /// Tokens run so far, those of a pass through some of the layers as the layers' share.
    tokens: f64,
    /// How many layers there are.
    layers: usize,
    experts: Vec<Vec<Heat>>,
}

/// `count` as a float.
fn float(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

impl Heats {
    /// Takes in the layer of row `row`, whose experts are as hot as `heats`.
    pub(super) fn join(&mut self, row: usize, heats: Vec<Heat>) {
        if self.experts.len() <= row {
            self.experts.resize_with(row + 1, Vec::new);
        }
        self.experts[row] = heats;
        self.layers = self
            .experts
            .iter()
            .filter(|layer| !layer.is_empty())
            .count();
    }

    /// How hot `expert` is.
    pub(super) fn of(&self, (row, id): Owner) -> Heat {
        self.experts[row][id.0]
    }

    /// The picks that `expert` got of each token of late.
    pub(super) fn rate(&self, expert: Owner) -> f64 {
        (self.of(expert).0 - self.tokens / HALVED_OVER).exp2() / spread(f64::INFINITY, HALVED_OVER)
    }

    /// How hot `experts` are together: as hot as one that got all their picks.
    pub(super) fn of_all(&self, experts: impl Iterator<Item = Owner>) -> Heat {
        let heats: Vec<f64> = experts.map(|expert| self.of(expert).0).collect();
        let hottest = heats.iter().copied().fold(Heat::NONE.0, f64::max);
        let weights: f64 = heats.iter().map(|heat| (heat - hottest).exp2()).sum();
        Heat(hottest + weights.max(1.0).log2())
    }

    /// Notes that a pass of `tokens` tokens runs through `layers` of the layers.
    pub(super) fn pass(&mut self, tokens: usize, layers: usize) {
        self.tokens += float(tokens * layers) / float(self.layers.max(1));
    }

    /// Notes `picks` of `expert` by tokens of the running pass, each of `weight`.
    pub(super) fn picked(&mut self, expert: Owner, picks: Picks, weight: Weight) {
        self.add(
            expert,
            f64::from(picks.0) * weight.0,
            self.tokens / HALVED_OVER,
        );
    }

    /// Notes the picks of `used` experts of row `row` by each of `tokens` tokens that leave them out, shared by their heats.
    pub(super) fn left_out(&mut self, row: usize, tokens: TokenCount, used: ExpertCount) {
        let experts = &self.experts[row];
        let hottest = experts.iter().max().map_or(Heat::NONE.0, |heat| heat.0);
        let shares: Vec<f64> = experts
            .iter()
            .map(|heat| (heat.0 - hottest).exp2())
            .collect();
        let picks =
            float(used.0) * spread(f64::from(tokens.0), HALVED_OVER) / shares.iter().sum::<f64>();
        let now = self.tokens / HALVED_OVER;
        for (id, share) in shares
            .into_iter()
            .enumerate()
            .filter(|(_, share)| *share > 0.0)
        {
            self.add((row, ExpertId(id)), picks * share, now);
        }
    }

    /// Adds `weight` to the heat of `expert` once the weight of its picks halved `halvings` times.
    fn add(&mut self, (row, id): Owner, weight: f64, halvings: f64) {
        let heat = &mut self.experts[row][id.0];
        let now = (heat.0 - halvings).exp2() + weight;
        *heat = Heat(now.log2() + halvings);
    }

    /// Those of the layers of `rows`, of `experts` experts each, as a planner takes them.
    pub(super) fn told(&self, rows: &[usize], experts: Experts) -> yas_plan::heat::Heats {
        let heats = rows.iter().map(|&row| (&self.experts[row][..], 0.0));
        yas_plan::heat::Heats::noted(self.tokens, experts, planned(heats, experts))
    }

    /// Every expert, the hottest first; of equally hot ones one of each layer in turn, so that slots cut for the
    /// first fit experts of every size.
    pub(super) fn hottest(&self) -> Vec<Owner> {
        let most = self.experts.iter().map(Vec::len).max().unwrap_or(0);
        let mut all: Vec<Owner> = (0..most)
            .rev()
            .flat_map(|id| {
                let rows = self.experts.iter().enumerate().rev();
                rows.filter(move |(_, heats)| id < heats.len())
                    .map(move |(row, _)| (row, ExpertId(id)))
            })
            .collect();
        all.sort_by_key(|&expert| Reverse(self.of(expert)));
        all
    }
}

/// The heats of `layers` as a planner takes them, each layer's lowered by the halvings beside them; one with fewer
/// than `experts` has cold ones for the rest.
fn planned<'h>(
    layers: impl ExactSizeIterator<Item = (&'h [Heat], f64)>,
    experts: Experts,
) -> Vec<yas_plan::heat::Heat> {
    let each = experts.0 as usize;
    let mut all = vec![yas_plan::heat::Heat::of(Heat::NONE.0); layers.len() * each];
    let rows = all.chunks_mut(each.max(1)).zip(layers);
    crew().for_each(rows.collect(), |(all, (heats, halvings))| {
        for (one, heat) in all.iter_mut().zip(heats) {
            *one = yas_plan::heat::Heat::of(heat.0 - halvings);
        }
    });
    all
}

/// How hot each expert is in the steps its layer runs in, a step that picks it counting once however many of
/// its tokens do, and how many tokens steps ran of late.
#[derive(Debug, Default)]
pub(super) struct Steps {
    /// Each expert's heat against its layer's clock.
    heats: Heats,
    clocks: Vec<Clock>,
    /// The layers that run once a step.
    once: usize,
    /// The steps and their tokens of late, each step by its share of the layers that run once, halved over as
    /// many steps as a pick's weight.
    run: f64,
    tokens: f64,
}

/// The steps a layer ran in, a looped one counting once until the next step begins.
#[derive(Clone, Copy, Debug, Default)]
struct Clock {
    steps: f64,
    /// The steps over which the weight of a pick of the layer's halves.
    halved_over: f64,
    joined: bool,
    looped: bool,
    /// Whether the looped layer ran since the step began.
    counted: bool,
}

impl Clock {
    /// How far its heats are ahead of the rates they tell on the tokens' clock: its halvings so far, and how much
    /// more steady picks weigh on it.
    fn ahead(self) -> f64 {
        if !self.joined {
            return 0.0;
        }
        self.steps / self.halved_over + shift(self.halved_over)
    }
}

/// How much more, as a logarithm to base 2, steady picks weigh where a pick's weight halves over `halved_over`
/// steps than over [`HALVED_OVER`] tokens.
fn shift(halved_over: f64) -> f64 {
    (spread(f64::INFINITY, halved_over) / spread(f64::INFINITY, HALVED_OVER)).log2()
}

impl Steps {
    /// Takes in the layer of row `row`, whose experts are as hot as `heats` on the tokens' clock, which steps run
    /// as `runs` says, and whose picks weigh half after `halved_over` of its steps.
    pub(super) fn join(&mut self, row: usize, heats: Vec<Heat>, runs: LayerType, halved_over: f64) {
        let shift = shift(halved_over);
        self.heats.join(
            row,
            heats.into_iter().map(|heat| Heat(heat.0 + shift)).collect(),
        );
        if self.clocks.len() <= row {
            self.clocks.resize(row + 1, Clock::default());
        }
        let looped = runs == LayerType::Looped;
        self.clocks[row] = Clock {
            halved_over,
            joined: true,
            looped,
            ..Clock::default()
        };
        self.once = self
            .clocks
            .iter()
            .filter(|clock| clock.joined && !clock.looped)
            .count();
    }

    /// Takes in the run of row `row`, of the experts of a layer before it.
    pub(super) fn repeat(&mut self, row: usize) {
        self.heats.join(row, Vec::new());
        let rows = self.clocks.len().max(row + 1);
        self.clocks.resize(rows, Clock::default());
    }

    /// Notes that a pass of `tokens` tokens runs through the layers of `rows`: a step where it runs any that
    /// run once a step.
    pub(super) fn pass(&mut self, tokens: usize, rows: Range<usize>) {
        let clocks = self.clocks.get(rows.clone()).unwrap_or_default();
        let once = clocks
            .iter()
            .filter(|clock| clock.joined && !clock.looped)
            .count();
        if once > 0 {
            for clock in &mut self.clocks {
                clock.counted = false;
            }
            let share = float(once) / float(self.once.max(1));
            let kept = (-share / HALVED_OVER).exp2();
            self.run = self.run * kept + share;
            self.tokens = self.tokens * kept + float(tokens) * share;
        }
        let clocks = self.clocks.get_mut(rows).unwrap_or_default();
        for clock in clocks
            .iter_mut()
            .filter(|clock| clock.joined && !clock.counted)
        {
            clock.steps += 1.0;
            clock.counted = clock.looped;
        }
    }

    /// Notes that the running step picked `expert`.
    pub(super) fn picked(&mut self, expert: Owner) {
        let clock = self.clocks[expert.0];
        self.heats.add(expert, 1.0, clock.steps / clock.halved_over);
    }

    /// Those of the layers of `rows`, of `experts` experts each, as a planner takes them: the share of steps that pick
    /// an expert, as rates on the tokens' clock, so that layers whose picks halve over different steps compare.
    pub(super) fn told(&self, rows: &[usize], experts: Experts) -> yas_plan::heat::Heats {
        let heats = rows
            .iter()
            .map(|&row| (&self.heats.experts[row][..], self.clocks[row].ahead()));
        let fades = rows
            .iter()
            .map(|&row| HalvedOver(self.clocks[row].halved_over));
        yas_plan::heat::Heats::noted(0.0, experts, planned(heats, experts)).fading(fades.collect())
    }

    /// How hot the experts are, a step as a token, as rates on the tokens' clock.
    pub(super) fn heats(&self) -> Heats {
        let clocks = self.clocks.iter().map(|clock| clock.ahead());
        let rows = self
            .heats
            .experts
            .iter()
            .zip(clocks.chain(std::iter::repeat(0.0)));
        let at_once = rows
            .map(|(heats, halvings)| heats.iter().map(|heat| Heat(heat.0 - halvings)).collect());
        Heats {
            tokens: 0.0,
            layers: self.heats.layers,
            experts: at_once.collect(),
        }
    }

    /// The tokens of a step of late, to the nearest whole one.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a mean of steps of `usize` tokens each, one at least"
    )]
    pub(super) fn tokens(&self) -> StepTokens {
        if self.run <= 0.0 {
            return StepTokens::ONE;
        }
        let mean = (self.tokens / self.run).round().max(1.0);
        StepTokens(mean.min(f64::from(u32::MAX)) as u32)
    }
}

/// How hot each expert is in reads, the passes that are no steps: all their picks, and a prior from the profile that
/// counts as the picks of some tokens.
#[derive(Debug, Default)]
pub(super) struct ReadHeats {
    /// Each expert's picks of a token by the profile, by row.
    prior: Vec<Vec<f64>>,
    /// Each expert's picks in reads, by row.
    picks: Vec<Vec<f64>>,
    /// The picks of all reads so far that the read heats would have held with each weight of the ladder.
    held: Vec<u64>,
}

impl ReadHeats {
    /// The prior's weights it learns among, the lightest first: each doubling of tokens that a count holds.
    pub(super) fn ladder() -> impl Iterator<Item = TokenCount> {
        (0..u32::BITS).map(|doubling| TokenCount(1 << doubling))
    }

    /// Takes in the layer of row `row`, whose experts the profile expects a token to pick `prior` times.
    pub(super) fn join(&mut self, row: usize, prior: Vec<f64>) {
        if self.prior.len() <= row {
            self.prior.resize_with(row + 1, Vec::new);
            self.picks.resize_with(row + 1, Vec::new);
        }
        self.picks[row] = vec![0.0; prior.len()];
        self.prior[row] = prior;
    }

    /// Notes `picks` of `expert` by a read.
    pub(super) fn picked(&mut self, (row, id): Owner, picks: Picks) {
        self.picks[row][id.0] += f64::from(picks.0);
    }

    /// The prior's weight with which the read heats held the most picks of all reads so far, the heaviest of equals.
    pub(super) fn weight(&self) -> TokenCount {
        let held = self.held.iter().copied().chain(std::iter::repeat(0));
        let ladder = Self::ladder().zip(held);
        let best = ladder.fold((TokenCount(1), 0), |best, (weight, held)| {
            if held >= best.1 { (weight, held) } else { best }
        });
        best.0
    }

    /// Adds what the read heats held of a read with each weight of the ladder, `held` the lightest's first.
    pub(super) fn learn(&mut self, held: &[u64]) {
        if self.held.len() < held.len() {
            self.held.resize(held.len(), 0);
        }
        self.held
            .iter_mut()
            .zip(held)
            .for_each(|(all, held)| *all += held);
    }

    /// How hot `expert` is with the prior weighing `weight`: its picks in reads and those the prior expects of as
    /// many tokens.
    pub(super) fn rate(&self, (row, id): Owner, weight: TokenCount) -> f64 {
        self.picks[row][id.0] + f64::from(weight.0) * self.prior[row][id.0]
    }

    /// The chance of each expert of the layer of row `row`, of which a token picks `used`, to be picked by any of `tokens`
    /// tokens, the prior weighing `weight`, and a token that picks all alike counting beside them.
    pub(super) fn chances(
        &self,
        row: usize,
        weight: TokenCount,
        used: ExpertCount,
        tokens: usize,
    ) -> Vec<f64> {
        let rates: Vec<f64> = (0..self.picks[row].len())
            .map(|id| self.rate((row, ExpertId(id)), weight))
            .collect();
        let used = count(used.0);
        let (alike, all) = (used / count(rates.len()), rates.iter().sum::<f64>());
        let each = |rate: f64| ((rate + alike) / (all / used + 1.0)).min(1.0);
        let missed = |rate: f64| (1.0 - each(rate)).powf(count(tokens));
        rates.into_iter().map(|rate| 1.0 - missed(rate)).collect()
    }

    /// Those of the layers of `rows`, of `experts` experts each, the prior weighing `weight` tokens, as a planner
    /// takes them: each layer's as picks of a token, of which a token of row `row` makes `picks(row)`.
    pub(super) fn told(
        &self,
        rows: &[usize],
        experts: Experts,
        weight: TokenCount,
        picks: impl Fn(usize) -> usize,
    ) -> yas_plan::heat::Heats {
        let rates = rows.iter().flat_map(|&row| {
            let rates: Vec<f64> = (0..self.picks[row].len())
                .map(|id| self.rate((row, ExpertId(id)), weight))
                .collect();
            let all: f64 = rates.iter().sum();
            #[expect(
                clippy::cast_precision_loss,
                reason = "picks of a token, far below 2^52"
            )]
            let each = if all > 0.0 {
                picks(row) as f64 / all
            } else {
                0.0
            };
            let rates = rates.into_iter().chain(iter::repeat(0.0));
            let rates = rates.take(experts.0 as usize);
            rates.map(move |rate| rate * each)
        });
        yas_plan::heat::Heats::at_rates(experts, rates)
    }
}
