//! How hot each expert is: the picks it got of late, for a planner to go by.

#[cfg(test)]
mod tests;

use crate::model::Model;
use crate::units::{ExpertId, Experts, Layer};
use std::cmp::Ordering;

/// Tokens over which the weight of a pick halves.
pub const HALVED_OVER: f64 = 32.0;

/// The weight of an expert's picks, the later ones weighing more: its logarithm to base 2, as if
/// weighed before the first token, so heats noted at different times compare.
#[derive(Clone, Copy, Debug)]
pub struct Heat(f64);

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
    const NONE: Self = Self(f64::MIN);

    /// That of picks whose weight has the logarithm `log`.
    pub fn of(log: f64) -> Self {
        Self(log)
    }

    /// A number that orders as heats do.
    pub(crate) fn rank(self) -> u64 {
        let bits = self.0.to_bits();
        // Negative ones order backwards by their bits, and below all others.
        if self.0.is_sign_negative() {
            !bits
        } else {
            bits | 1 << 63
        }
    }

    /// That of an expert that got `picks` of every token before the first.
    fn steady(picks: f64) -> Self {
        Self((picks * steady()).log2()).max(Self::NONE)
    }
}

/// The weight of a pick of each token so far, after many, the last of them weighing one.
fn steady() -> f64 {
    1.0 / (1.0 - (-1.0 / HALVED_OVER).exp2())
}

/// The tokens over which the weight of a pick halves.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct HalvedOver(pub f64);

/// The heat of every expert. A heat only grows: the later picks weigh more.
#[derive(Clone, Debug)]
pub struct Heats {
    /// The tokens so far, one that ran through some of the layers as their share.
    tokens: f64,
    /// The experts of each layer.
    experts: Experts,
    /// The heat of each expert, by `ExpertId::flat`.
    heats: Vec<Heat>,
    /// How fast the picks of each layer that `heats` are of lost their weight, where told.
    fades: Vec<HalvedOver>,
}

impl Heats {
    /// Those of `model` after many tokens that picked as its chances say.
    pub fn steady(model: &Model) -> Self {
        let rates = model.layers.each().flat_map(|layer| {
            let chances = model.chances(layer);
            let all: f64 = chances.iter().map(|chance| chance.0).sum();
            let each = if all > 0.0 {
                f64::from(model.own(layer).picks.0) * model.runs(layer) as f64 / all
            } else {
                0.0
            };
            chances.iter().map(move |own| own.0 * each)
        });
        Self::at_rates(model.experts, rates)
    }

    /// Those of layers of `experts` experts each after many tokens, each expert picked as often of every token as
    /// `rates` tells, by `ExpertId::flat`.
    pub fn at_rates(experts: Experts, rates: impl IntoIterator<Item = f64>) -> Self {
        Self {
            tokens: 0.0,
            experts,
            heats: rates.into_iter().map(Heat::steady).collect(),
            fades: Vec::new(),
        }
    }

    /// Those noted over `tokens` tokens of layers of `experts` experts each, one after another.
    pub fn noted(tokens: f64, experts: Experts, heats: Vec<Heat>) -> Self {
        Self {
            tokens,
            experts,
            heats,
            fades: Vec::new(),
        }
    }

    /// The same, noted from picks whose weight halved over `fades`, layer by layer.
    pub fn fading(self, fades: Vec<HalvedOver>) -> Self {
        Self { fades, ..self }
    }

    /// The tokens over which the picks of `layer` lost half their weight.
    pub fn fades(&self, layer: Layer) -> HalvedOver {
        let told = self.fades.get(layer.0 as usize);
        told.copied().unwrap_or(HalvedOver(HALVED_OVER))
    }

    /// How hot `expert` is.
    pub fn of(&self, expert: ExpertId) -> Heat {
        self.heats[expert.flat(self.experts)]
    }

    /// The picks that `expert` got of each token of late.
    pub fn rate(&self, expert: ExpertId) -> f64 {
        (self.of(expert).0 - self.halvings()).exp2() / steady()
    }

    /// Notes that another token runs through the layers.
    pub fn token(&mut self) {
        self.tokens += 1.0;
    }

    /// Notes that the running token leaves `layer` out, whose experts stay as hot as they are.
    pub fn rests(&mut self, layer: Layer) {
        let each = self.experts.0 as usize;
        let its = self
            .heats
            .iter_mut()
            .skip(layer.0 as usize * each)
            .take(each);
        its.for_each(|Heat(heat)| *heat += 1.0 / HALVED_OVER);
    }

    /// Notes that the running token picked `expert`.
    pub fn picked(&mut self, expert: ExpertId) {
        let halvings = self.halvings();
        let Heat(heat) = &mut self.heats[expert.flat(self.experts)];
        *heat = ((*heat - halvings).exp2() + 1.0).log2() + halvings;
    }

    /// How often the weight of a pick before the first token has halved.
    fn halvings(&self) -> f64 {
        self.tokens / HALVED_OVER
    }
}
