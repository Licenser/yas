//! How many of a read's picks each map of the experts would have run from the places the cards hold for good.

#[cfg(test)]
mod tests;

use crate::experts::{ExpertId, Owner, Picks};
use crate::gpu::Bytes;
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
}

impl fmt::Display for Map {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Held => "held",
            Self::Steps => "steps' heats",
            Self::Passes => "all passes' heats",
        })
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
        let all: u64 = self.picks.iter().flatten().sum();
        if all == 0 {
            return None;
        }
        let picks = |(row, id): Owner| self.picks[row][id.0];
        #[expect(
            clippy::cast_precision_loss,
            reason = "picks of a read, far below 2^52"
        )]
        let share = |placed: &[Vec<bool>]| {
            let rows = placed.iter().enumerate();
            let ids = rows.flat_map(|(row, ids)| ids.iter().enumerate().map(move |id| (row, id)));
            let ran = ids.filter(|(_, (_, placed))| **placed);
            let ran: u64 = ran.map(|(row, (id, _))| picks((row, ExpertId(id)))).sum();
            Share(ran as f64 / all as f64)
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "picks of one expert in a read, far below 2^52"
        )]
        let best = share(&self.hottest(|expert| picks(expert) as f64));
        let layers = self.sizes.iter().filter(|row| !row.is_empty()).count();
        Some(Shares {
            tokens: self.passed / layers.max(1),
            best,
            maps: (self.maps.iter())
                .map(|(map, placed)| (*map, share(placed)))
                .collect(),
        })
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
