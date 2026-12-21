//! How many of a read's picks each map of the experts would have run from the places the cards hold for good.

#[cfg(test)]
mod tests;

use crate::experts::{ExpertId, Owner, Picks};
use crate::gpu::Bytes;
use crate::tokens::TokenCount;
use std::fmt;

/// A map of the experts that reads are scored on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Map {
    /// The experts the cards hold for good as the read begins.
    Held,
    /// The hottest in steps.
    Steps,
    /// The hottest in passes of any length.
    Passes,
    /// The hottest in reads, the profile's prior weighing as many tokens.
    Reads(TokenCount),
}

impl fmt::Display for Map {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Held => f.write_str("held"),
            Self::Steps => f.write_str("steps' heats"),
            Self::Passes => f.write_str("all passes' heats"),
            Self::Reads(weight) => write!(f, "reads' heats with a prior of {} tokens", weight.0),
        }
    }
}

/// A share of a read's picks.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(super) struct Share(pub(super) f64);

impl fmt::Display for Share {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.1}%", self.0 * 100.0)
    }
}

/// A read under way: its picks, and the experts each map has in the places the cards hold for good.
#[derive(Debug)]
pub(super) struct Read {
    /// Each expert's size, by row; a row without a layer is empty.
    sizes: Vec<Vec<Bytes>>,
    /// How many places of each size the cards hold for good.
    own: Vec<(Bytes, usize)>,
    /// The experts each map puts in them, by row.
    maps: Vec<(Map, Vec<Vec<bool>>)>,
    /// Each expert's picks so far, by row.
    picks: Vec<Vec<u64>>,
    /// The tokens of its passes, each times the layers it ran through.
    passed: usize,
}

impl Read {
    /// One of experts of `sizes`, the cards holding those of `held` for good.
    pub(super) fn new(sizes: Vec<Vec<Bytes>>, held: Vec<Vec<bool>>) -> Self {
        let mut own = Vec::new();
        for (sizes, held) in sizes.iter().zip(&held) {
            let kept = sizes.iter().zip(held).filter(|(_, held)| **held);
            kept.for_each(|(&size, _)| *of_size(&mut own, size) += 1);
        }
        let picks = sizes.iter().map(|row| vec![0; row.len()]).collect();
        Self {
            sizes,
            own,
            maps: vec![(Map::Held, held)],
            picks,
            passed: 0,
        }
    }

    /// Adds `map`, in which an expert is as hot as `rate` tells.
    pub(super) fn map(&mut self, map: Map, rate: impl Fn(Owner) -> f64) {
        let placed = self.hottest(rate);
        self.maps.push((map, placed));
    }

    /// Notes a pass of `tokens` tokens through `layers` of the layers.
    pub(super) fn pass(&mut self, tokens: usize, layers: usize) {
        self.passed += tokens * layers;
    }

    /// Notes `picks` of `expert`.
    pub(super) fn picked(&mut self, (row, id): Owner, picks: Picks) {
        self.picks[row][id.0] += u64::from(picks.0);
    }

    /// The share of its picks that each map had in the places, the read's own hottest too; none if it picked none.
    pub(super) fn shares(&self) -> Option<Shares> {
        if self.all() == 0 {
            return None;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "picks of one expert in a read, far below 2^52"
        )]
        let best = self.hottest(|(row, id)| self.picks[row][id.0] as f64);
        let layers = self.sizes.iter().filter(|row| !row.is_empty()).count();
        Some(Shares {
            tokens: self.passed / layers.max(1),
            best: self.share_of(self.held(&best)),
            maps: (self.maps.iter())
                .map(|(map, placed)| (*map, self.share_of(self.held(placed))))
                .collect(),
        })
    }

    /// The share `held` is of the read's picks.
    #[expect(
        clippy::cast_precision_loss,
        reason = "picks of a read, far below 2^52"
    )]
    pub(super) fn share_of(&self, held: u64) -> Share {
        Share(held as f64 / self.all().max(1) as f64)
    }

    /// The read's picks.
    fn all(&self) -> u64 {
        self.picks.iter().flatten().sum()
    }

    /// The read's picks of the experts `placed`.
    fn held(&self, placed: &[Vec<bool>]) -> u64 {
        let rows = placed.iter().zip(&self.picks);
        let experts = rows.flat_map(|(placed, picks)| placed.iter().zip(picks));
        experts
            .filter(|(placed, _)| **placed)
            .map(|(_, picks)| picks)
            .sum()
    }

    /// The hottest experts by `rate` that the places of each size hold, by row.
    fn hottest(&self, rate: impl Fn(Owner) -> f64) -> Vec<Vec<bool>> {
        let rows = self.sizes.iter().enumerate();
        let experts =
            rows.flat_map(|(row, sizes)| (0..sizes.len()).map(move |id| (row, ExpertId(id))));
        let mut by_size: Vec<(Bytes, Vec<(f64, Owner)>)> = Vec::new();
        for (row, id) in experts {
            let rated = (rate((row, id)), (row, id));
            of_size(&mut by_size, self.sizes[row][id.0]).push(rated);
        }
        let mut placed: Vec<Vec<bool>> = self
            .sizes
            .iter()
            .map(|row| vec![false; row.len()])
            .collect();
        for (size, mut all) in by_size {
            let own = self.own.iter().find(|(of, _)| *of == size);
            let own = own.map_or(0, |&(_, own)| own.min(all.len()));
            if own > 0 && own < all.len() {
                all.select_nth_unstable_by(own - 1, |a, b| b.0.total_cmp(&a.0));
            }
            for &(_, (row, id)) in &all[..own] {
                placed[row][id.0] = true;
            }
        }
        placed
    }
}

/// A read that ended, scored with each weight of the read heats' prior in turn, one placement a step.
#[derive(Debug)]
pub(super) struct Scoring {
    read: Read,
    /// The prior's weights to score, the lightest first.
    ladder: Vec<TokenCount>,
    /// The weight of the prior through the read.
    in_use: TokenCount,
    /// The places the heaviest weight fills, once placed.
    heaviest: Option<Vec<Vec<bool>>>,
    /// The read's picks that each weight scored so far held.
    held: Vec<u64>,
}

#[cfg(test)]
impl Scoring {
    /// The tokens of the read's passes, each times the layers it ran through.
    pub(super) fn passed(&self) -> usize {
        self.read.passed
    }
}

impl Scoring {
    /// One of `read`, with each of `ladder`'s weights, the lightest first, the prior weighing `in_use` through it.
    pub(super) fn new(read: Read, ladder: Vec<TokenCount>, in_use: TokenCount) -> Self {
        Self {
            read,
            ladder,
            in_use,
            heaviest: None,
            held: Vec::new(),
        }
    }

    /// Places the read by the next weight of the read heats as they were at its start, which `heats` tells now with
    /// the read's own picks among them; gives whether a weight is left.
    pub(super) fn step(&mut self, heats: impl Fn(Owner, TokenCount) -> f64) -> bool {
        let (read, heats) = (&self.read, &heats);
        #[expect(
            clippy::cast_precision_loss,
            reason = "picks of one expert in a read, far below 2^52"
        )]
        let before = |weight| {
            move |(row, id): Owner| heats((row, id), weight) - read.picks[row][id.0] as f64
        };
        let Some(&heaviest) = self.ladder.last() else {
            return false;
        };
        let Some(placed_heaviest) = &self.heaviest else {
            self.heaviest = Some(read.hottest(before(heaviest)));
            return true;
        };
        let Some(&weight) = self.ladder.get(self.held.len()) else {
            return false;
        };
        let placed = read.hottest(before(weight));
        // A heavier prior only raises the experts the profile ranks higher, so it places these too.
        if placed == *placed_heaviest {
            self.held
                .resize(self.ladder.len(), read.held(placed_heaviest));
        } else {
            self.held.push(read.held(&placed));
        }
        self.held.len() < self.ladder.len()
    }

    /// The read's shares, that of the weight in use through it among them, and the picks each weight held; once no
    /// weight is left.
    pub(super) fn scored(self) -> (Option<Shares>, Vec<u64>) {
        let at = self.ladder.iter().position(|&weight| weight == self.in_use);
        let shares = self.read.shares().map(|mut shares| {
            if let Some(&held) = at.and_then(|at| self.held.get(at)) {
                shares.add(Map::Reads(self.in_use), self.read.share_of(held));
            }
            shares
        });
        (shares, self.held)
    }
}

/// The one of `all` for `size`, a new one where there is none; a model's experts come in few sizes.
fn of_size<T: Default>(all: &mut Vec<(Bytes, T)>, size: Bytes) -> &mut T {
    let at = all
        .iter()
        .position(|(of, _)| *of == size)
        .unwrap_or_else(|| {
            all.push((size, T::default()));
            all.len() - 1
        });
    &mut all[at].1
}

/// The share of a read's picks each map had in the places the cards hold for good.
#[derive(Debug, PartialEq)]
pub(super) struct Shares {
    /// Its tokens.
    tokens: usize,
    /// That of the read's own hottest, which no map beats.
    best: Share,
    maps: Vec<(Map, Share)>,
}

impl Shares {
    /// Adds the share `map` had.
    fn add(&mut self, map: Map, share: Share) {
        self.maps.push((map, share));
    }
}

impl fmt::Display for Shares {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (tokens, best) = (self.tokens, self.best);
        write!(
            f,
            "a read of {tokens} tokens, its picks in places for good by: its own hottest {best}"
        )?;
        self.maps
            .iter()
            .try_for_each(|(map, share)| write!(f, ", {map} {share}"))
    }
}
