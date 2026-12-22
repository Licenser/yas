//! Which experts that wait in memory a card takes, and which of its own make way, decided on plain numbers:
//! bytes, and heats by their rank.

#[cfg(test)]
mod tests;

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

/// Gives each of `waiting` in turn a free place, that of a colder expert that memory holds too, or that of a
/// colder one that has to come back first. `pays` tells whether it is worth the copies, in a free place or in
/// that of the expert told, and `time` whether the moves so far leave the time for another.
pub(super) fn fill<E: Copy + Ord>(
    places: &Places<E>,
    waiting: &[Waiting],
    pays: impl Fn(usize, Option<E>) -> bool,
    time: impl Fn(&[Move], usize) -> bool,
) -> Vec<Move> {
    let mut left = Left {
        free: places.free.clone(),
        twice: places.twice.iter().map(Vec::len).collect(),
        alone: places.alone.iter().map(Vec::len).collect(),
    };
    let mut moves = Vec::new();
    for (one, expert) in waiting.iter().enumerate() {
        if !time(&moves, one) {
            break;
        }
        if let Some(place) = place_for(places, &left, expert, |over| pays(one, over)) {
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

/// The place that `one` gets of those `left`, if any is worth it.
fn place_for<E: Copy + Ord>(
    places: &Places<E>,
    left: &Left,
    one: &Waiting,
    pays: impl Fn(Option<E>) -> bool,
) -> Option<Place> {
    if !pays(None) {
        return None;
    }
    let mut sizes = 0..places.bytes.len();
    if let Some(size) = sizes.find(|&s| places.bytes[s] >= one.bytes && left.free[s] > 0) {
        return Some(Place::Free { size });
    }
    let swap = |held: &[Vec<Held<E>>], left: &[usize]| {
        let (size, at) = coldest(&places.bytes, held, left, one.bytes)?;
        let Held { heat, expert } = held[size][at];
        (heat < Some(one.heat) && pays(Some(expert))).then_some((size, at))
    };
    let now = swap(&places.twice, &left.twice).map(|(size, at)| Place::Swap { size, at });
    now.or_else(|| {
        let later = swap(&places.alone, &left.alone);
        later.map(|(size, at)| Place::Wait { size, at })
    })
}

/// The size and number of the coldest expert `left` in `held`, whose places are of `bytes`, that lies in one of
/// `least` or more.
fn coldest<E: Copy + Ord>(
    bytes: &[u64],
    held: &[Vec<Held<E>>],
    left: &[usize],
    least: u64,
) -> Option<(usize, usize)> {
    let fits = (0..bytes.len()).filter(|&size| bytes[size] >= least);
    let last = fits.filter_map(|size| Some((size, left[size].checked_sub(1)?)));
    last.min_by_key(|&(size, at)| held[size][at])
}
