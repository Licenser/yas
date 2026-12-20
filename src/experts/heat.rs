//! How hot each expert is: the picks it got lately, over the layers of every network.

#[cfg(test)]
mod tests;

use crate::experts::limits::HALVED_OVER;
use crate::experts::{ExpertId, Owner, Picks};
use std::cmp::{Ordering, Reverse};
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
        Self((picks * spread(f64::INFINITY)).log2()).max(Self::NONE)
    }
}

/// The weight of a pick of each of `tokens` tokens in turn, the last of them weighing one.
fn spread(tokens: f64) -> f64 {
    (1.0 - (-tokens / HALVED_OVER).exp2()) / (1.0 - (-1.0 / HALVED_OVER).exp2())
}

/// What a pick by one of the tokens of a pass weighs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Weight(f64);

impl Weight {
    /// That of one of the last `tokens` tokens of a pass, as if a layer's picks were spread evenly
    /// over them.
    pub(super) fn of(tokens: usize) -> Self {
        let tokens = float(tokens.max(1));
        Self(spread(tokens) / tokens)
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
        (self.of(expert).0 - self.tokens / HALVED_OVER).exp2() / spread(f64::INFINITY)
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
    pub(super) fn picked(&mut self, (row, id): Owner, picks: Picks, weight: Weight) {
        let halvings = self.tokens / HALVED_OVER;
        let heat = &mut self.experts[row][id.0];
        let now = (heat.0 - halvings).exp2() + f64::from(picks.0) * weight.0;
        *heat = Heat(now.log2() + halvings);
    }

    /// Those of the layers of `rows`, of `experts` experts each, as a planner takes them.
    pub(super) fn told(&self, rows: &[usize], experts: Experts) -> yas_plan::heat::Heats {
        let heats = rows.iter().flat_map(|&row| &self.experts[row]);
        let heats = heats.map(|heat| yas_plan::heat::Heat::of(heat.0));
        yas_plan::heat::Heats::noted(self.tokens, experts, heats.collect())
    }

    /// Every expert, the hottest first; of equally hot ones the last layer's last first.
    pub(super) fn hottest(&self) -> Vec<Owner> {
        let rows = self.experts.iter().enumerate().rev();
        let mut all: Vec<Owner> = rows
            .flat_map(|(row, heats)| (0..heats.len()).rev().map(move |id| (row, ExpertId(id))))
            .collect();
        all.sort_by_key(|&expert| Reverse(self.of(expert)));
        all
    }
}

/// How hot each expert is in steps, a step that picks it counting once however many of its tokens do, and
/// how many tokens steps ran of late.
#[derive(Debug, Default)]
pub(super) struct Steps {
    heats: Heats,
    /// The steps and their tokens of late, each step by its share of the layers, halved over as many steps
    /// as a pick's weight.
    run: f64,
    tokens: f64,
}

impl Steps {
    /// Takes in the layer of row `row`, whose experts are as hot as `heats`.
    pub(super) fn join(&mut self, row: usize, heats: Vec<Heat>) {
        self.heats.join(row, heats);
    }

    /// Notes that a step of `tokens` tokens runs through `layers` of the layers.
    pub(super) fn pass(&mut self, tokens: usize, layers: usize) {
        let share = float(layers) / float(self.heats.layers.max(1));
        let kept = (-share / HALVED_OVER).exp2();
        self.run = self.run * kept + share;
        self.tokens = self.tokens * kept + float(tokens) * share;
        self.heats.pass(1, layers);
    }

    /// Notes that the running step picked `expert`.
    pub(super) fn picked(&mut self, expert: Owner) {
        self.heats.picked(expert, Picks(1), Weight::of(1));
    }

    /// How hot the experts are, a step as a token.
    pub(super) fn heats(&self) -> &Heats {
        &self.heats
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
