//! What a planner makes plans of: the places as they stand, the speeds of late and how hot the experts are.

#[cfg(test)]
pub(super) mod tests;

use super::disk::{Disk, NEAR, READERS};
use super::{Places, State};
use crate::experts::besides::Elsewhere;
use crate::experts::card::{Backed, Place};
use crate::experts::costs;
use crate::experts::costs::told::{self, counted, sized};
use crate::experts::heat::Heats;
use crate::experts::{ExpertId, Owner};
use crate::gpu::{Bytes, Slot};
use crate::matrix::Space;
use crate::stats::ExpertCount;
use std::collections::BTreeMap;
use std::ops::Range;
use yas_plan::executor::Holdings;
use yas_plan::live::{HOST, LayerExperts, LiveError, Setup, Told, Took, pool_of, setup_of};
use yas_plan::machine::Alike;
use yas_plan::model::LayerType;
use yas_plan::units::{self, Chance, PlaceCount};

/// What a planner makes plans of.
#[derive(Clone, Debug)]
pub struct Basis {
    pub setup: Setup,
    /// Where the experts lie.
    pub held: Holdings,
    /// How hot they are.
    pub heats: yas_plan::heat::Heats,
    pub(super) sizes: Sizes,
}

/// Why there is none.
#[derive(Debug, thiserror::Error)]
pub enum BasisError {
    #[error(transparent)]
    Told(#[from] LiveError),
    #[error("experts are still on their way")]
    Moving,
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

/// What `State` tells of the places for a basis.
struct Facts {
    layers: Vec<Shape>,
    /// Each expert in a place for good.
    lies: Vec<Lies>,
    /// The bytes of the places in memory and of each card's slots that hold no expert.
    free: Vec<Bytes>,
    vacant: Vec<Vec<Bytes>>,
}

/// A layer planned: its row, and what each of its experts takes of a place.
#[derive(Clone, Debug)]
struct Shape {
    row: usize,
    experts: Vec<Fits>,
}

/// An expert in a place for good of `room` bytes, on card `card` or in memory where none.
#[derive(Clone, Copy, Debug)]
struct Lies {
    row: usize,
    id: ExpertId,
    card: Option<usize>,
    room: Bytes,
}

impl Basis {
    /// The basis of `facts`, with what was `told` and `sampled` of late and the experts' `heats`.
    fn of(
        facts: Facts,
        mut told: Told,
        sampled: Option<Took>,
        heats: &Heats,
    ) -> Result<Self, BasisError> {
        let sizes = Sizes::of(
            facts
                .layers
                .iter()
                .flat_map(|shape| shape.experts.iter().copied()),
        );
        let rows: Vec<usize> = facts.layers.iter().map(|shape| shape.row).collect();
        let (mut memory, mut cards) = (Count::default(), Vec::new());
        cards.resize_with(facts.vacant.len(), Count::default);
        let mut held = Vec::new();
        for Lies {
            row,
            id,
            card,
            room,
        } in facts.lies
        {
            let layer = rows.iter().position(|&planned| planned == row);
            let expert =
                units::ExpertId::new(counted(layer.expect("a layer planned")), counted(id.0));
            let (count, pool, size) = match card {
                Some(c) => (&mut cards[c], pool_of(c), sizes.on_card(room)),
                None => (&mut memory, HOST, sizes.in_memory(room)),
            };
            if let Some(size) = size {
                count.add(size);
                held.push((pool, expert, size));
            }
        }
        let free = facts
            .free
            .into_iter()
            .filter_map(|room| sizes.in_memory(room));
        free.for_each(|size| memory.add(size));
        for (count, slots) in cards.iter_mut().zip(facts.vacant) {
            let sizes = slots.into_iter().filter_map(|room| sizes.on_card(room));
            sizes.for_each(|size| count.add(size));
        }
        told.host.places = memory.alike();
        for (card, count) in told.cards.iter_mut().zip(cards) {
            card.places = count.alike();
        }
        // A layer with fewer experts has room for as many as the others.
        let most = facts.layers.iter().map(|shape| shape.experts.len()).max();
        let chances = facts.layers.iter().flat_map(|shape| {
            let ids = (0..most.unwrap_or(0)).map(ExpertId);
            ids.map(|id| {
                let own = (id.0 < shape.experts.len()).then(|| heats.rate((shape.row, id)));
                Chance(own.unwrap_or(0.0))
            })
        });
        let setup = setup_of(&told, sampled, chances.collect())?.setup;
        let mut holdings = Holdings::cold(&setup.machine, &setup.model);
        for (pool, expert, size) in held {
            holdings.put(pool, expert, size);
        }
        Ok(Self {
            heats: heats.told(&rows, setup.model.experts),
            held: holdings,
            setup,
            sizes,
        })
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

    /// The row of the layer whose experts the run of row `row` runs.
    pub(super) fn owner(&self, row: usize) -> usize {
        self.again.get(&row).copied().unwrap_or(row)
    }

    /// The rows of `rows` that have a layer or run one of these once more.
    pub(super) fn runs_in(&self, rows: Range<usize>) -> Vec<usize> {
        let mut runs = self.joined(rows.clone());
        let again = self.again.range(rows.clone());
        runs.extend(
            again
                .filter(|(_, owner)| rows.contains(owner))
                .map(|(&row, _)| row),
        );
        runs.sort_unstable();
        runs
    }

    pub(super) fn basis(&self, rows: Range<usize>) -> Result<Basis, BasisError> {
        if self.moving() {
            return Err(BasisError::Moving);
        }
        let rows = self.runs_in(rows);
        let shape = |&row: &usize| Shape {
            row,
            experts: self.fits(row),
        };
        let layers: Vec<Shape> = rows.iter().map(shape).collect();
        let mut lies = Vec::new();
        for shape in &layers {
            for expert in (0..shape.experts.len()).map(|id| (shape.row, ExpertId(id))) {
                let cards = (0..self.cards.len()).map(Some);
                for card in cards.chain([None]) {
                    let room = card.map_or_else(|| self.home(expert), |c| self.slot(c, expert));
                    lies.extend(room.map(|room| Lies {
                        row: expert.0,
                        id: expert.1,
                        card,
                        room,
                    }));
                }
            }
        }
        let vacant = (0..self.cards.len()).map(|c| {
            let slots = self.vacant.slots.get(c).into_iter().flatten();
            slots.map(Place::size).collect()
        });
        let facts = Facts {
            layers,
            lies,
            free: self.free().collect(),
            vacant: vacant.collect(),
        };
        let told = self.told(&rows, Vec::new(), vec![Vec::new(); self.cards.len()]);
        Basis::of(facts, told, self.sampled(), &self.step_heats.heats())
    }

    /// Whether experts are on their way to a place, or are still to fill memory lent to them.
    pub(super) fn moving(&self) -> bool {
        self.cards.iter().any(|card| card.arriving() > 0)
            || self.loans.iter().any(|loan| loan.lent.fills())
            || !self.returning.is_empty()
            || !self.trades.0.is_empty()
            || self.disk.as_ref().is_some_and(Disk::reads_ahead)
    }

    /// What each expert of the layer of row `row` takes of a place, none where it is one more run of another.
    fn fits(&self, row: usize) -> Vec<Fits> {
        let Some(layer) = &self.layers[row] else {
            return Vec::new();
        };
        let fits = |id| Fits {
            memory: layer.needs(id),
            card: Slot::span(layer.routed.sizes(id).each()),
        };
        (0..layer.routed.count()).map(ExpertId).map(fits).collect()
    }

    /// The bytes of the slot of card `c` that runs `expert`, if one does, lent to it or its own.
    fn slot(&self, c: usize, expert: Owner) -> Option<Bytes> {
        let card = &self.cards[c];
        card.size_of(expert).filter(|_| card.runs(expert))
    }

    /// The bytes of the place in memory that holds `expert`, if one does.
    fn home(&self, (row, id): Owner) -> Option<Bytes> {
        let space = self.layer(row).routed.space(id);
        let held =
            space.filter(|_| self.backed((row, id)) == Backed::Yes && !self.pooled((row, id)));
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

    /// What was timed of late, of steps through the layers of `rows` and of memory and the cards with the
    /// places `memory` and those of `cards`.
    pub(super) fn told(&self, rows: &[usize], memory: Vec<Alike>, cards: Vec<Vec<Alike>>) -> Told {
        let experts = self
            .layer_experts(rows)
            .into_iter()
            .map(|layer| LayerExperts {
                row: layer.row,
                experts: counted(layer.experts.0),
                bytes: sized(layer.bytes).0,
                sizes: layer.sizes.into_iter().map(|size| sized(size).0).collect(),
                picks: counted(layer.picks.0),
                layer_type: layer.layer_type,
            });
        let cards = self.cards.iter().zip(cards).enumerate();
        Told {
            cards: cards
                .map(|(c, (card, places))| card.told(places, self.trip(Elsewhere::Card(c))))
                .collect(),
            host: told::host(
                memory,
                (&self.reads, READERS),
                &self.steps,
                self.trip(Elsewhere::Host),
            ),
            begins: self.besides.begins().into_iter().map(Into::into).collect(),
            layers: self.layer_times().into_iter().map(Into::into).collect(),
            heads: self.besides.heads().into_iter().map(Into::into).collect(),
            mib_copied_adds: self.added.copied().map(Into::into),
            mib_on_host_adds: self.added.on_host().map(Into::into),
            experts: experts.collect(),
            step: self.step_heats.tokens(),
            near: NEAR,
        }
    }

    /// The experts that each run of `rows` has and picks among: one more run of a layer has none, and names that one
    /// by its place in `rows`.
    pub(super) fn layer_experts(&self, rows: &[usize]) -> Vec<costs::LayerExperts> {
        let experts = |&row: &usize| {
            let owner = self.owner(row);
            let layer = self.layer(owner);
            let (bytes, sizes) = layer.sizes();
            let again = (owner != row).then(|| {
                let at = rows.binary_search(&owner).expect("a layer run before");
                LayerType::Repeats(units::Layer(counted(at)))
            });
            let own = |count| if again.is_some() { 0 } else { count };
            costs::LayerExperts {
                row,
                experts: ExpertCount(own(layer.routed.count())),
                bytes,
                sizes: if again.is_some() { Vec::new() } else { sizes },
                picks: ExpertCount(layer.used),
                layer_type: again.unwrap_or(layer.runs.steps),
            }
        };
        rows.iter().map(experts).collect()
    }

    /// What followed the heads of steps of late until the next began.
    pub(super) fn sampled(&self) -> Option<Took> {
        self.sampling.took().map(Into::into)
    }
}
