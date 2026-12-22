//! Which experts that wait in memory a card takes, and which of its own make way, decided on plain numbers:
//! bytes, and heats by their rank.

#[cfg(test)]
mod tests;

use super::first;
use std::cmp::Reverse;

/// An expert in memory that the card does not hold.
#[derive(Clone, Copy, Debug)]
pub(super) struct Waiting {
    pub(super) bytes: u64,
    pub(super) heat: u64,
}

/// An expert on the card; one that a card before holds too has no heat and is the first to leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Held<E> {
    pub(super) heat: Option<u64>,
    pub(super) expert: E,
}

/// The card's places by their size, the smallest first, and the experts in them, the coldest last.
#[derive(Debug)]
pub(super) struct Places<E> {
    pub(super) bytes: Vec<u64>,
    /// How many hold no expert.
    pub(super) free: Vec<u32>,
    /// The experts that memory holds too, or a card before.
    pub(super) twice: Vec<Vec<Held<E>>>,
    /// Those that have to come back to memory before they leave.
    pub(super) alone: Vec<Vec<Held<E>>>,
}

/// A place of the size of that number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    Free {
        size: usize,
    },
    /// That of an expert in [`Places::twice`], by its number there.
    Swap {
        size: usize,
        at: usize,
    },
    /// That of one in [`Places::alone`].
    Wait {
        size: usize,
        at: usize,
    },
}

/// A place for the waiting expert of that number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Move {
    pub(super) waiting: usize,
    pub(super) place: Place,
}

impl Move {
    /// Whether it goes there at once.
    pub(super) fn goes(&self) -> bool {
        !matches!(self.place, Place::Wait { .. })
    }
}

/// How many places of each size were not given yet.
struct Left {
    free: Vec<u32>,
    twice: Vec<usize>,
    alone: Vec<usize>,
}

impl Left {
    /// All of them.
    fn of<E>(places: &Places<E>) -> Self {
        Self {
            free: places.free.clone(),
            twice: places.twice.iter().map(Vec::len).collect(),
            alone: places.alone.iter().map(Vec::len).collect(),
        }
    }
}

/// Of the places left that hold experts of `bytes`: the size of a free one, and the size and number of the
/// coldest expert of either kind.
struct Found {
    bytes: u64,
    free: Option<usize>,
    twice: Option<(usize, usize)>,
    alone: Option<(usize, usize)>,
}

impl Found {
    fn of<E: Copy + Ord>(places: &Places<E>, left: &Left, bytes: u64) -> Self {
        let mut fits = (0..places.bytes.len()).filter(|&size| places.bytes[size] >= bytes);
        Self {
            bytes,
            twice: coldest(&places.twice, &left.twice, fits.clone()),
            alone: coldest(&places.alone, &left.alone, fits.clone()),
            free: fits.find(|&size| left.free[size] > 0),
        }
    }

    /// The place that `one` gets of these, if any is worth it.
    fn place<E: Copy>(
        &self,
        places: &Places<E>,
        one: &Waiting,
        pays: impl Fn(Option<E>) -> bool,
    ) -> Option<Place> {
        if let Some(size) = self.free {
            return pays(None).then_some(Place::Free { size });
        }
        let colder = |held: &[Vec<Held<E>>], found: Option<(usize, usize)>| {
            found.filter(|&(size, at)| held[size][at].heat < Some(one.heat))
        };
        let now = colder(&places.twice, self.twice);
        let later = colder(&places.alone, self.alone);
        if now.or(later).is_none() || !pays(None) {
            return None;
        }
        let worth = |held: &[Vec<Held<E>>], found: Option<(usize, usize)>| {
            found.filter(|&(size, at)| pays(Some(held[size][at].expert)))
        };
        let now = worth(&places.twice, now).map(|(size, at)| Place::Swap { size, at });
        now.or_else(|| {
            let later = worth(&places.alone, later);
            later.map(|(size, at)| Place::Wait { size, at })
        })
    }
}

/// The size and number of the coldest expert `left` in `held` in places of `sizes`.
fn coldest<E: Copy + Ord>(
    held: &[Vec<Held<E>>],
    left: &[usize],
    sizes: impl Iterator<Item = usize>,
) -> Option<(usize, usize)> {
    let last = sizes.filter_map(|size| Some((size, left[size].checked_sub(1)?)));
    last.min_by_key(|&(size, at)| held[size][at])
}

/// Gives the hottest of `waiting` a free place each, that of a colder expert that memory holds too, or that of
/// a colder one that has to come back first; those without a use for a place count for nothing, and of those
/// that go at once and those that wait it takes at most `most` each. `pays` tells whether a move is worth its
/// copies, to a free place or to that of the expert told, and `time` whether the moves so far leave the time
/// for another.
pub(super) fn fill<E: Copy + Ord>(
    places: &Places<E>,
    waiting: &[Waiting],
    most: usize,
    pays: impl Fn(usize, Option<E>) -> bool,
    time: impl Fn(&[Move], usize) -> bool,
) -> Vec<Move> {
    let mut left = Left::of(places);
    let (mut now, mut later) = (Vec::new(), Vec::new());
    // Experts of a layer are alike and come one after another.
    let mut found = Found::of(places, &left, 0);
    for (one, expert) in waiting.iter().enumerate() {
        if expert.bytes != found.bytes {
            found = Found::of(places, &left, expert.bytes);
        }
        match found.place(places, expert, |over| pays(one, over)) {
            Some(Place::Free { .. } | Place::Swap { .. }) => now.push(one),
            Some(Place::Wait { .. }) => later.push(one),
            None => {}
        }
    }
    let mut order = hottest(now, waiting, most);
    order.extend(hottest(later, waiting, most));
    let mut moves = Vec::new();
    for one in hottest(order, waiting, 2 * most) {
        if !time(&moves, one) {
            break;
        }
        let expert = &waiting[one];
        let found = Found::of(places, &left, expert.bytes);
        if let Some(place) = found.place(places, expert, |over| pays(one, over)) {
            match place {
                Place::Free { size } => left.free[size] -= 1,
                Place::Swap { size, at } => left.twice[size] = at,
                Place::Wait { size, at } => left.alone[size] = at,
            }
            moves.push(Move {
                waiting: one,
                place,
            });
        }
    }
    moves
}

/// The `most` hottest of those that `of` numbers, the hottest first and of equal ones the later.
fn hottest(of: Vec<usize>, waiting: &[Waiting], most: usize) -> Vec<usize> {
    let ranked = of.into_iter().map(|one| Reverse((waiting[one].heat, one)));
    let hottest = first(ranked.collect(), most);
    hottest.into_iter().map(|Reverse((_, one))| one).collect()
}
