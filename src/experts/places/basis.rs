//! What a planner makes plans of: the places as they stand, the speeds of late and how hot the experts are.

#[cfg(test)]
pub(super) mod tests;

use super::disk::{Disk, READERS};
use super::{Places, State, Streaming};
use crate::experts::card::Backed;
use crate::experts::costs::told::{self, counted, sized};
use crate::experts::{ExpertId, Owner};
use crate::gpu::{Bytes, Slot};
use crate::matrix::Space;
use std::collections::BTreeMap;
use std::ops::Range;
use yas_plan::executor::Holdings;
use yas_plan::heat::Heats;
use yas_plan::live::{HOST, LayerExperts, LiveError, Setup, Told, Took, pool_of, setup_of};
use yas_plan::machine::Alike;
use yas_plan::units::{self, Chance, PlaceCount};

/// What a planner makes plans of.
#[derive(Clone, Debug)]
pub struct Basis {
    pub setup: Setup,
    /// Where the experts lie.
    pub held: Holdings,
    /// How hot they are.
    pub heats: Heats,
    pub(super) sizes: Sizes,
}

/// Why there is none.
#[derive(Debug, thiserror::Error)]
pub enum BasisError {
    #[error(transparent)]
    Told(#[from] LiveError),
    #[error("experts are still on their way")]
    Moving,
    #[error("the experts of the layer of row {row} are not all of one size")]
    Mixed { row: usize },
}

impl Places<'_> {
    /// What a planner makes plans of for steps through the layers of `rows`: the places for good that hold
    /// their experts, or none, with what was timed of late.
    ///
    /// # Errors
    ///
    /// [`BasisError::Moving`] while experts move, and [`BasisError::Told`] while something is still to be
    /// timed or picked.
    pub fn basis(&self, rows: Range<usize>) -> Result<Basis, BasisError> {
        self.state().basis(rows)
    }
}

/// The sizes of the experts planned. A place is told by the largest of them it holds, so that two places
/// are alike where they hold the same experts, though a card lays an expert out in more bytes.
#[derive(Clone, Debug, Default)]
pub(super) struct Sizes(Vec<Fits>);

/// What an expert, and each smaller one, takes of a place in memory and of one on a card.
#[derive(Clone, Copy, Debug)]
struct Fits {
    memory: Bytes,
    card: Bytes,
}

impl Sizes {
    /// Those of experts that take so much each, in memory and on a card.
    fn of(each: impl IntoIterator<Item = Fits>) -> Self {
        let mut sizes: Vec<Fits> = each.into_iter().collect();
        sizes.sort_unstable_by_key(|fits| (fits.memory, fits.card));
        let mut most = Bytes(0);
        for fits in &mut sizes {
            most = most.max(fits.card);
            fits.card = most;
        }
        // Of experts of one size in memory the last takes the most of a card.
        sizes.reverse();
        sizes.dedup_by_key(|fits| fits.memory);
        Self(sizes)
    }

    /// The largest expert whose bytes `of` it fit into `room`.
    fn largest(&self, room: Bytes, of: impl Fn(&Fits) -> Bytes) -> Option<units::Bytes> {
        let largest = self.0.iter().find(|fits| of(fits) <= room)?;
        Some(sized(largest.memory))
    }

    /// The size of a place in memory of `room` bytes.
    pub(super) fn in_memory(&self, room: Bytes) -> Option<units::Bytes> {
        self.largest(room, |fits| fits.memory)
    }

    /// The size of a slot of a card of `room` bytes.
    pub(super) fn on_card(&self, room: Bytes) -> Option<units::Bytes> {
        self.largest(room, |fits| fits.card)
    }
}

/// Places by their size.
#[derive(Debug, Default)]
struct Count(BTreeMap<units::Bytes, u32>);

impl Count {
    fn add(&mut self, size: units::Bytes) {
        *self.0.entry(size).or_default() += 1;
    }

    fn alike(self) -> Vec<Alike> {
        let alike = self.0.into_iter().map(|(bytes, count)| Alike {
            bytes,
            count: PlaceCount(count),
        });
        alike.collect()
    }
}

impl State<'_> {
    /// The rows of `rows` that have a layer.
    pub(super) fn joined(&self, rows: Range<usize>) -> Vec<usize> {
        rows.filter(|&row| matches!(self.layers.get(row), Some(Some(_))))
            .collect()
    }

    pub(super) fn basis(&self, rows: Range<usize>) -> Result<Basis, BasisError> {
        if self.moving() {
            return Err(BasisError::Moving);
        }
        let rows = self.joined(rows);
        let each = rows.iter().map(|&row| self.fits(row));
        let sizes = Sizes::of(each.collect::<Result<Vec<_>, _>>()?);
        let mut held = Vec::new();
        let mut memory = Count::default();
        let mut cards: Vec<Count> = self.cards.iter().map(|_| Count::default()).collect();
        for (layer, &row) in (0..).zip(&rows) {
            for (index, id) in (0..self.layer(row).routed.count())
                .map(ExpertId)
                .enumerate()
            {
                let expert = units::ExpertId::new(layer, counted(index));
                for (c, count) in cards.iter_mut().enumerate() {
                    if let Some(size) = self.slot(c, (row, id)).and_then(|size| sizes.on_card(size))
                    {
                        count.add(size);
                        held.push((pool_of(c), expert, size));
                    }
                }
                if let Some(size) = self.home((row, id)).and_then(|size| sizes.in_memory(size)) {
                    memory.add(size);
                    held.push((HOST, expert, size));
                }
            }
        }
        for size in self.free().filter_map(|size| sizes.in_memory(size)) {
            memory.add(size);
        }
        for (count, slots) in cards.iter_mut().zip(&self.vacant.slots) {
            let sizes = slots.iter().filter_map(|slot| sizes.on_card(slot.size()));
            sizes.for_each(|size| count.add(size));
        }
        let setup = self.setup(&rows, memory, cards)?;
        let Setup { machine, model } = &setup;
        let mut holdings = Holdings::cold(machine, model);
        for (pool, expert, size) in held {
            holdings.put(pool, expert, size);
        }
        Ok(Basis {
            heats: self.heats.told(&rows, model.experts),
            held: holdings,
            setup,
            sizes,
        })
    }

    /// Whether experts are on their way to a place, or are still to fill memory lent to them.
    pub(super) fn moving(&self) -> bool {
        let fills = |streaming: &Streaming| streaming.filling.is_some();
        self.cards.iter().any(|card| card.arriving() > 0)
            || self.streaming.as_ref().is_some_and(fills)
            || !self.returning.is_empty()
            || !self.trades.0.is_empty()
            || self.disk.as_ref().is_some_and(Disk::reads_ahead)
    }

    /// What an expert of the layer of row `row` takes of a place.
    fn fits(&self, row: usize) -> Result<Fits, BasisError> {
        let routed = &self.layer(row).routed;
        let mut sizes = (0..routed.count()).map(|id| routed.sizes(ExpertId(id)));
        let first = sizes.next().unwrap_or_default();
        if !sizes.all(|sizes| sizes == first) {
            return Err(BasisError::Mixed { row });
        }
        Ok(Fits {
            memory: Bytes(first.iter().map(|size| size.0).sum()),
            card: Slot::span(first),
        })
    }

    /// The bytes of the slot of card `c` for good that runs `expert`, if one does.
    fn slot(&self, c: usize, expert: Owner) -> Option<Bytes> {
        let card = &self.cards[c];
        card.size_of(expert).filter(|_| card.runs_for_good(expert))
    }

    /// The bytes of the place in memory that holds `expert`, if one does.
    fn home(&self, (row, id): Owner) -> Option<Bytes> {
        let space = self.layer(row).routed.space(id);
        let held = space.filter(|_| self.backed((row, id)) == Backed::Yes);
        held.map(Space::size)
    }

    /// The bytes of the places in memory that hold no expert.
    fn free(&self) -> impl Iterator<Item = Bytes> {
        let routed = self
            .layers
            .iter()
            .flatten()
            .next()
            .map(|layer| &layer.routed);
        let free = self.disk.iter().flat_map(|disk| &disk.free);
        let free = free.chain(&self.vacant.homes);
        free.filter_map(move |home| Some(routed?.at(home).size()))
    }

    /// The machine with the places `memory` and those of `cards`, and the model of the layers of `rows`, by
    /// what was timed and picked of late.
    fn setup(&self, rows: &[usize], memory: Count, cards: Vec<Count>) -> Result<Setup, LiveError> {
        let cards = cards.into_iter().map(Count::alike).collect();
        let told = self.told(rows, memory.alike(), cards);
        let experts = rows.iter().flat_map(|&row| {
            let ids = (0..self.layer(row).routed.count()).map(ExpertId);
            ids.map(move |id| (row, id))
        });
        let chances = experts.map(|expert| Chance(self.heats.rate(expert)));
        Ok(setup_of(&told, self.sampled(), chances.collect())?.setup)
    }

    /// What was timed of late, of steps through the layers of `rows` and of memory and the cards with the
    /// places `memory` and those of `cards`.
    pub(super) fn told(&self, rows: &[usize], memory: Vec<Alike>, cards: Vec<Vec<Alike>>) -> Told {
        let experts = rows.iter().map(|&row| {
            let layer = self.layer(row);
            LayerExperts {
                row,
                experts: counted(layer.routed.count()),
                bytes: sized(layer.needs(ExpertId(0))).0,
                picks: counted(layer.used),
            }
        });
        let cards = self.cards.iter().zip(cards);
        Told {
            cards: cards.map(|(card, places)| card.told(places)).collect(),
            host: told::host(memory, (&self.reads, READERS), &self.steps),
            begins: self.besides.begins().into_iter().map(Into::into).collect(),
            layers: self.besides.layers().into_iter().map(Into::into).collect(),
            heads: self.besides.heads().into_iter().map(Into::into).collect(),
            experts: experts.collect(),
        }
    }

    /// What sampling a token took of late.
    pub(super) fn sampled(&self) -> Option<Took> {
        self.sampling.took().map(Into::into)
    }
}
