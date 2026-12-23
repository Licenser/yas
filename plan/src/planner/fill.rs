//! Which experts that wait in memory a card takes, and which of its own make way, decided on plain numbers:
//! bytes, heats by their rank, and experts by their number in the model.
//!
//! Verus proves of [`fill`], for any input: each move takes an expert to a place that holds it and that is free
//! or a colder one's, and pays; no expert moves and no place is given twice; and where no expert goes at once
//! though the lane has the time, none that waits has a use for a place it could take at once. [`rests`] says
//! what that means: no free place and no swap with an expert that memory holds too would pay, as long as
//! the lists are in order and a swap pays the more the colder the expert that leaves. [`rests_alone`] says the same
//! of those that would have to come back to memory first.
//! `priced` shows that prices as the planner reckons them meet what both ask for.
//! It takes as given what `pays` and `time` say, and [`hottest`].
// Verus checks this file as a crate of its own, whose modules it looks for beside it.
#[cfg(verus_only)]
#[path = "fill/priced.rs"]
mod priced;
#[cfg(test)]
mod tests;

use vstd::prelude::*;

verus! {

/// An expert in memory that the card does not hold. `heat` orders as the experts' heats do.
#[derive(Clone, Copy)]
pub struct Waiting {
    pub bytes: u64,
    pub heat: u64,
}

/// An expert on the card; one that a card before holds too has no heat and is the first to leave.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Held {
    pub heat: Option<u64>,
    pub expert: u32,
}

/// The card's places, by their size, the smallest first, and the experts in them, the coldest last.
pub struct Places {
    pub bytes: Vec<u64>,
    /// How many hold no expert.
    pub free: Vec<u32>,
    /// The experts that memory holds too, or a card before.
    pub twice: Vec<Vec<Held>>,
    /// Those that have to come back to memory before they leave, apart by the size of their place and their own.
    pub alone: Vec<Vec<Held>>,
    /// The size of the places of each of these.
    pub alone_bytes: Vec<u64>,
}

/// How many places of each size were not given yet.
pub struct Left {
    pub free: Vec<u32>,
    pub twice: Vec<usize>,
    pub alone: Vec<usize>,
}

/// A place of the size of that number for a waiting expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Free { size: usize },
    /// That of an expert in `twice` , by its number there.
    Swap { size: usize, at: usize },
    /// That of one in `alone` , where `size` numbers the sizes there.
    Wait { size: usize, at: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub waiting: usize,
    pub place: Place,
}

pub type Pays = spec_fn(usize, Option<u32>) -> bool;

pub open spec fn colder(heat: Option<u64>, than: u64) -> bool {
    match heat {
        Some(heat) => heat < than,
        None => true,
    }
}

/// Whether `a` makes way before `b` or is as `b`.
pub open spec fn before(a: Held, b: Held) -> bool {
    match (a.heat, b.heat) {
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (Some(x), Some(y)) if x != y => x < y,
        _ => a.expert <= b.expert,
    }
}

pub open spec fn top(held: Seq<Vec<Held>>, left: Seq<usize>, s: int) -> Held {
    held[s]@[left[s] - 1]
}

pub open spec fn has(bytes: Seq<u64>, left: Seq<usize>, own: u64, s: int) -> bool {
    0 <= s < bytes.len() && bytes[s] >= own && left[s] > 0
}

/// Of the places that hold `own` bytes, one of size `s` has the expert that makes way first.
pub open spec fn coldest_at(
    bytes: Seq<u64>,
    held: Seq<Vec<Held>>,
    left: Seq<usize>,
    own: u64,
    s: int,
) -> bool {
    has(bytes, left, own, s) && forall|t: int| #[trigger]
        has(bytes, left, own, t) ==> before(top(held, left, s), top(held, left, t))
}

pub open spec fn swaps(
    bytes: Seq<u64>,
    held: Seq<Vec<Held>>,
    left: Seq<usize>,
    w: int,
    one: Waiting,
    p: Pays,
    s: int,
) -> bool {
    &&& coldest_at(bytes, held, left, one.bytes, s)
    &&& colder(top(held, left, s).heat, one.heat)
    &&& p(w as usize, Some(top(held, left, s).expert))
}

pub open spec fn frees(bytes: Seq<u64>, free: Seq<u32>, own: u64, s: int) -> bool {
    0 <= s < bytes.len() && bytes[s] >= own && free[s] > 0
}

/// Whether a waiting expert has a use for a place that is free or that it can take at once.
pub open spec fn goes(all: Places, left: Left, w: int, one: Waiting, p: Pays) -> bool {
    p(w as usize, None) && ((exists|s: int| #[trigger] frees(all.bytes@, left.free@, one.bytes, s))
        || exists|s: int| #[trigger] swaps(all.bytes@, all.twice@, left.twice@, w, one, p, s))
}

/// Whether it pays to take the place of the coldest expert of `s` , which holds it.
pub open spec fn would(
    bytes: Seq<u64>,
    held: Seq<Vec<Held>>,
    left: Seq<usize>,
    w: int,
    one: Waiting,
    p: Pays,
    s: int,
) -> bool {
    &&& has(bytes, left, one.bytes, s)
    &&& colder(top(held, left, s).heat, one.heat)
    &&& p(w as usize, Some(top(held, left, s).expert))
}

/// Whether it has a use for one whose expert has to come back to memory first.
pub open spec fn waits(all: Places, left: Left, w: int, one: Waiting, p: Pays) -> bool {
    p(w as usize, None) && exists|s: int| #[trigger]
        would(all.alone_bytes@, all.alone@, left.alone@, w, one, p, s)
}

pub open spec fn within(all: Places, left: Left) -> bool {
    let n = all.bytes.len();
    let m = all.alone_bytes.len();
    &&& all.free.len() == n && all.twice.len() == n && all.alone.len() == m
    &&& left.free.len() == n && left.twice.len() == n && left.alone.len() == m
    &&& forall|s: int| 0 <= s < n ==> #[trigger] left.free[s] <= all.free[s]
    &&& forall|s: int| 0 <= s < n ==> #[trigger] left.twice[s] <= all.twice[s].len()
    &&& forall|s: int| 0 <= s < m ==> #[trigger] left.alone[s] <= all.alone[s].len()
}

pub open spec fn untouched(all: Places, left: Left) -> bool {
    &&& left.free@ == all.free@
    &&& forall|s: int| 0 <= s < all.bytes.len() ==> #[trigger] left.twice[s] == all.twice[s].len()
}

pub open spec fn untouched_alone(all: Places, left: Left) -> bool {
    forall|s: int| 0 <= s < all.alone_bytes.len() ==> #[trigger] left.alone[s] == all.alone[s].len()
}

fn is_before(a: &Held, b: &Held) -> (yes: bool)
    ensures
        yes == before(*a, *b),
{
    match (a.heat, b.heat) {
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (Some(x), Some(y)) if x != y => x < y,
        _ => a.expert <= b.expert,
    }
}

/// The size whose coldest expert makes way first of those in places that hold `own` bytes.
fn coldest(bytes: &[u64], held: &[Vec<Held>], left: &[usize], own: u64) -> (found: Option<usize>)
    requires
        held.len() == bytes.len(),
        left.len() == bytes.len(),
        forall|s: int| 0 <= s < bytes.len() ==> #[trigger] left[s] <= held[s].len(),
    ensures
        match found {
            Some(s) => coldest_at(bytes@, held@, left@, own, s as int),
            None => forall|t: int| !#[trigger] has(bytes@, left@, own, t),
        },
{
    let mut best: Option<usize> = None;
    let mut s: usize = 0;
    while s < bytes.len()
        invariant
            s <= bytes.len(),
            held.len() == bytes.len(),
            left.len() == bytes.len(),
            forall|s: int| 0 <= s < bytes.len() ==> #[trigger] left[s] <= held[s].len(),
            match best {
                Some(b) => b < s && has(bytes@, left@, own, b as int) && forall|t: int|
                    t < s && #[trigger] has(bytes@, left@, own, t) ==> before(
                        top(held@, left@, b as int),
                        top(held@, left@, t),
                    ),
                None => forall|t: int| t < s ==> !#[trigger] has(bytes@, left@, own, t),
            },
        decreases bytes.len() - s,
    {
        if bytes[s] >= own && left[s] > 0 {
            assert(has(bytes@, left@, own, s as int));
            let better = match best {
                Some(b) => {
                    assert(left[b as int] <= held[b as int].len());
                    !is_before(&held[b][left[b] - 1], &held[s][left[s] - 1])
                },
                None => true,
            };
            if better {
                best = Some(s);
            }
        }
        s += 1;
    }
    best
}

/// Of the places `left` that hold experts of `own` bytes: the size of a free one, and those with the experts that make way first.
struct Found {
    own: u64,
    free: Option<usize>,
    twice: Option<usize>,
    alone: Option<usize>,
}

spec fn finds(all: Places, left: Left, found: Found) -> bool {
    &&& match found.free {
        Some(s) => frees(all.bytes@, left.free@, found.own, s as int),
        None => forall|t: int| !#[trigger] frees(all.bytes@, left.free@, found.own, t),
    }
    &&& match found.twice {
        Some(s) => coldest_at(all.bytes@, all.twice@, left.twice@, found.own, s as int),
        None => forall|t: int| !#[trigger] has(all.bytes@, left.twice@, found.own, t),
    }
    &&& match found.alone {
        Some(s) => coldest_at(all.alone_bytes@, all.alone@, left.alone@, found.own, s as int),
        None => forall|t: int| !#[trigger] has(all.alone_bytes@, left.alone@, found.own, t),
    }
}

fn find(all: &Places, left: &Left, own: u64) -> (found: Found)
    requires
        within(*all, *left),
    ensures
        finds(*all, *left, found),
        found.own == own,
{
    let mut free: Option<usize> = None;
    let mut s: usize = 0;
    while s < all.bytes.len() && free.is_none()
        invariant
            s <= all.bytes.len(),
            within(*all, *left),
            match free {
                Some(f) => frees(all.bytes@, left.free@, own, f as int),
                None => forall|t: int| t < s ==> !#[trigger] frees(all.bytes@, left.free@, own, t),
            },
        decreases all.bytes.len() - s,
    {
        if all.bytes[s] >= own && left.free[s] > 0 {
            assert(frees(all.bytes@, left.free@, own, s as int));
            free = Some(s);
        }
        s += 1;
    }
    let twice = coldest(all.bytes.as_slice(), all.twice.as_slice(), left.twice.as_slice(), own);
    let alone = coldest(
        all.alone_bytes.as_slice(),
        all.alone.as_slice(),
        left.alone.as_slice(),
        own,
    );
    Found { own, free, twice, alone }
}

fn is_colder(held: &Held, than: &Waiting) -> (yes: bool)
    ensures
        yes == colder(held.heat, than.heat),
{
    match held.heat {
        Some(heat) => heat < than.heat,
        None => true,
    }
}

/// Whether the expert that makes way first in places of that `size` , if any, is colder than the waiting one.
fn any_colder(
    Ghost(bytes): Ghost<Seq<u64>>,
    held: &[Vec<Held>],
    left: &[usize],
    size: Option<usize>,
    one: &Waiting,
) -> (yes: bool)
    requires
        held.len() == bytes.len() && left.len() == bytes.len(),
        forall|s: int| 0 <= s < bytes.len() ==> #[trigger] left[s] <= held[s].len(),
        match size {
            Some(s) => coldest_at(bytes, held@, left@, one.bytes, s as int),
            None => forall|t: int| !#[trigger] has(bytes, left@, one.bytes, t),
        },
    ensures
        !yes ==> forall|t: int| #[trigger]
            has(bytes, left@, one.bytes, t) ==> !colder(top(held@, left@, t).heat, one.heat),
{
    match size {
        Some(s) => {
            assert(left[s as int] <= held[s as int].len());
            let over = held[s][left[s] - 1];
            is_colder(&over, one)
        },
        None => false,
    }
}

/// The expert that makes way first in places of that `size` , by its number there, if it is colder than the waiting one and it pays.
#[allow(clippy::too_many_arguments)]  // Two are for the proof alone.
fn swap<P: Fn(usize, Option<u32>) -> bool>(
    Ghost(bytes): Ghost<Seq<u64>>,
    held: &[Vec<Held>],
    left: &[usize],
    size: usize,
    w: usize,
    one: &Waiting,
    pays: &P,
    Ghost(p): Ghost<Pays>,
) -> (at: Option<usize>)
    requires
        held.len() == bytes.len() && left.len() == bytes.len() && size < bytes.len(),
        left[size as int] <= held[size as int].len(),
        coldest_at(bytes, held@, left@, one.bytes, size as int),
        p(w, None),
        forall|w: usize, over: Option<u32>| #[trigger] pays.requires((w, over)),
        forall|w: usize, over: Option<u32>, yes: bool| #[trigger]
            pays.ensures((w, over), yes) ==> yes == p(w, over),
    ensures
        match at {
            Some(at) => swaps(bytes, held@, left@, w as int, *one, p, size as int) && at
                == left[size as int] - 1,
            None => forall|t: int| !#[trigger] swaps(bytes, held@, left@, w as int, *one, p, t),
        },
{
    let at = left[size] - 1;
    let over = held[size][at];
    if is_colder(&over, one) && pays(w, Some(over.expert)) {
        assert(swaps(bytes, held@, left@, w as int, *one, p, size as int));
        return Some(at);
    }
    assert forall|t: int| !#[trigger] swaps(bytes, held@, left@, w as int, *one, p, t) by {
        if coldest_at(bytes, held@, left@, one.bytes, t) {
            assert(top(held@, left@, t) == over);
        }
    }
    None
}

/// The size and number of the coldest expert that is colder than the waiting one and that it pays to swap with, of the coldest of each
/// size in `held` .
fn any_swap<P: Fn(usize, Option<u32>) -> bool>(
    bytes: &[u64],
    held: &[Vec<Held>],
    left: &[usize],
    w: usize,
    one: &Waiting,
    pays: &P,
    Ghost(p): Ghost<Pays>,
) -> (found: Option<(usize, usize)>)
    requires
        held.len() == bytes.len(),
        left.len() == bytes.len(),
        forall|s: int| 0 <= s < bytes.len() ==> #[trigger] left[s] <= held[s].len(),
        forall|w: usize, over: Option<u32>| #[trigger] pays.requires((w, over)),
        forall|w: usize, over: Option<u32>, yes: bool| #[trigger]
            pays.ensures((w, over), yes) ==> yes == p(w, over),
    ensures
        match found {
            Some((s, at)) => would(bytes@, held@, left@, w as int, *one, p, s as int) && at
                == left[s as int] - 1,
            None => forall|t: int| !#[trigger] would(bytes@, held@, left@, w as int, *one, p, t),
        },
{
    let mut best: Option<(usize, usize)> = None;
    let mut s: usize = 0;
    while s < bytes.len()
        invariant
            s <= bytes.len(),
            held.len() == bytes.len(),
            left.len() == bytes.len(),
            forall|s: int| 0 <= s < bytes.len() ==> #[trigger] left[s] <= held[s].len(),
            forall|w: usize, over: Option<u32>| #[trigger] pays.requires((w, over)),
            forall|w: usize, over: Option<u32>, yes: bool| #[trigger]
                pays.ensures((w, over), yes) ==> yes == p(w, over),
            match best {
                Some((b, at)) => would(bytes@, held@, left@, w as int, *one, p, b as int) && at
                    == left[b as int] - 1,
                None => forall|t: int|
                    t < s ==> !#[trigger] would(bytes@, held@, left@, w as int, *one, p, t),
            },
        decreases bytes.len() - s,
    {
        if bytes[s] >= one.bytes && left[s] > 0 {
            assert(has(bytes@, left@, one.bytes, s as int));
            assert(left[s as int] <= held[s as int].len());
            let at = left[s] - 1;
            let over = held[s][at];
            let better = match best {
                Some((b, last)) => {
                    assert(left[b as int] <= held[b as int].len());
                    !is_before(&held[b][last], &over)
                },
                None => true,
            };
            if better && is_colder(&over, one) && pays(w, Some(over.expert)) {
                assert(would(bytes@, held@, left@, w as int, *one, p, s as int));
                best = Some((s, at));
            }
        }
        s += 1;
    }
    best
}

/// A place for the waiting expert of number `w` of those `found` for its bytes, if it has a use for one.
fn place_for<P: Fn(usize, Option<u32>) -> bool>(
    all: &Places,
    left: &Left,
    found: &Found,
    w: usize,
    one: &Waiting,
    pays: &P,
    Ghost(p): Ghost<Pays>,
) -> (place: Option<Place>)
    requires
        within(*all, *left),
        finds(*all, *left, *found) && found.own == one.bytes,
        forall|w: usize, over: Option<u32>| #[trigger] pays.requires((w, over)),
        forall|w: usize, over: Option<u32>, yes: bool| #[trigger]
            pays.ensures((w, over), yes) ==> yes == p(w, over),
    ensures
        match place {
            Some(Place::Free { size }) => p(w, None) && frees(
                all.bytes@,
                left.free@,
                one.bytes,
                size as int,
            ),
            Some(Place::Swap { size, at }) => p(w, None) && swaps(
                all.bytes@,
                all.twice@,
                left.twice@,
                w as int,
                *one,
                p,
                size as int,
            ) && at == left.twice[size as int] - 1,
            Some(Place::Wait { size, at }) => {
                &&& !goes(*all, *left, w as int, *one, p)
                &&& p(w, None) && would(
                    all.alone_bytes@,
                    all.alone@,
                    left.alone@,
                    w as int,
                    *one,
                    p,
                    size as int,
                ) && at == left.alone[size as int] - 1
            },
            None => !goes(*all, *left, w as int, *one, p) && !waits(*all, *left, w as int, *one, p),
        },
{
    if let Some(size) = found.free {
        return if pays(w, None) {
            Some(Place::Free { size })
        } else {
            None
        };
    }
    let any = any_colder(
        Ghost(all.bytes@),
        all.twice.as_slice(),
        left.twice.as_slice(),
        found.twice,
        one,
    ) || any_colder(
        Ghost(all.alone_bytes@),
        all.alone.as_slice(),
        left.alone.as_slice(),
        found.alone,
        one,
    );
    if !any || !pays(w, None) {
        return None;
    }
    if let Some(size) = found.twice {
        assert(left.twice[size as int] <= all.twice[size as int].len());
        if let Some(at) = swap(
            Ghost(all.bytes@),
            all.twice.as_slice(),
            left.twice.as_slice(),
            size,
            w,
            one,
            pays,
            Ghost(p),
        ) {
            return Some(Place::Swap { size, at });
        }
    }
    assert(!goes(*all, *left, w as int, *one, p));
    if let Some((size, at)) = any_swap(
        all.alone_bytes.as_slice(),
        all.alone.as_slice(),
        left.alone.as_slice(),
        w,
        one,
        pays,
        Ghost(p),
    ) {
        return Some(Place::Wait { size, at });
    }
    None
}

/// The `most` hottest of those that `of` numbers, the hottest first and of equal ones the later.
#[verifier::external_body]
fn hottest(mut of: Vec<usize>, waiting: &[Waiting], most: usize) -> (first: Vec<usize>)
    ensures
        forall|k: int| 0 <= k < first.len() ==> of@.contains(#[trigger] first[k]),
        first.len() == if of.len() < most {
            of.len()
        } else {
            most
        },
        of@.no_duplicates() ==> first@.no_duplicates(),
{
    let key = |w: &usize| std::cmp::Reverse((waiting[*w].heat, *w));
    if most < of.len() {
        of.select_nth_unstable_by_key(most, key);
        of.truncate(most);
    }
    of.sort_unstable_by_key(key);
    of
}

pub open spec fn size_of(place: Place) -> int {
    match place {
        Place::Free { size } => size as int,
        Place::Swap { size, .. } => size as int,
        Place::Wait { size, .. } => size as int,
    }
}

/// The expert that makes way for a move, if any.
pub open spec fn over(all: Places, place: Place) -> Option<Held> {
    match place {
        Place::Free { .. } => None,
        Place::Swap { size, at } => Some(all.twice[size as int][at as int]),
        Place::Wait { size, at } => Some(all.alone[size as int][at as int]),
    }
}

/// The sizes that a move's `size` numbers.
pub open spec fn sizes_of(all: Places, place: Place) -> Seq<u64> {
    if place is Wait {
        all.alone_bytes@
    } else {
        all.bytes@
    }
}

/// A move takes an expert to a place that holds it, and from there only a colder one than it, and it pays.
pub open spec fn sound(all: Places, waiting: Seq<Waiting>, p: Pays, one: Move) -> bool {
    let w = waiting[one.waiting as int];
    &&& one.waiting < waiting.len() && 0 <= size_of(one.place) < sizes_of(all, one.place).len()
        && sizes_of(all, one.place)[size_of(one.place)] >= w.bytes
    &&& match one.place {
        Place::Free { size } => all.free[size as int] > 0,
        Place::Swap { size, at } => at < all.twice[size as int].len(),
        Place::Wait { size, at } => at < all.alone[size as int].len(),
    }
    &&& match over(all, one.place) {
        Some(it) => colder(it.heat, w.heat) && p(one.waiting, Some(it.expert)),
        None => p(one.waiting, None),
    }
}

/// How many of `moves` go to free places of size `s` .
pub open spec fn to_free(moves: Seq<Move>, s: int) -> nat
    decreases moves.len(),
{
    if moves.len() == 0 {
        0
    } else {
        to_free(moves.drop_last(), s) + if moves.last().place == (Place::Free {
            size: s as usize,
        }) {
            1nat
        } else {
            0nat
        }
    }
}

/// The places given are other ones each time, and those of free ones no more than there are; what is `left` was not given.
pub open spec fn apart(all: Places, left: Left, moves: Seq<Move>) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < j < moves.len() && !((#[trigger] moves[i]).place is Free) ==> moves[i].place != (
        #[trigger] moves[j]).place
    &&& forall|i: int|
        0 <= i < moves.len() ==> match (#[trigger] moves[i]).place {
            Place::Free { .. } => true,
            Place::Swap { size, at } => at >= left.twice[size as int],
            Place::Wait { size, at } => at >= left.alone[size as int],
        }
    &&& forall|s: int|
        0 <= s < all.bytes.len() ==> #[trigger] to_free(moves, s) + left.free[s] == all.free[s]
}

/// Whether none of `moves` goes at once.
pub open spec fn none_go(moves: Seq<Move>) -> bool {
    forall|i: int| 0 <= i < moves.len() ==> (#[trigger] moves[i]).place is Wait
}

fn full(held: &[Vec<Held>]) -> (all: Vec<usize>)
    ensures
        all.len() == held.len(),
        forall|s: int| 0 <= s < held.len() ==> #[trigger] all[s] == held[s].len(),
{
    let mut all: Vec<usize> = Vec::new();
    let mut s: usize = 0;
    while s < held.len()
        invariant
            s <= held.len(),
            all.len() == s,
            forall|t: int| 0 <= t < s ==> #[trigger] all[t] == held[t].len(),
        decreases held.len() - s,
    {
        all.push(held[s].len());
        s += 1;
    }
    all
}

/// The moves to a card of the hottest of `waiting` that have a use for one of its places, at most `most` that go at once and as many that wait.
/// `time` tells whether the lane still has the time for an expert beside the moves so far.
pub fn fill<P: Fn(usize, Option<u32>) -> bool, T: Fn(&Vec<Move>, usize) -> bool>(
    all: &Places,
    waiting: &[Waiting],
    most: usize,
    pays: P,
    time: T,
    Ghost(p): Ghost<Pays>,
) -> (out: (Vec<Move>, Ghost<Left>, Ghost<bool>))
    requires
        most > 0,
        all.free.len() == all.bytes.len() && all.twice.len() == all.bytes.len() && all.alone.len()
            == all.alone_bytes.len(),
        forall|w: usize, over: Option<u32>| #[trigger] pays.requires((w, over)),
        forall|w: usize, over: Option<u32>, yes: bool| #[trigger]
            pays.ensures((w, over), yes) ==> yes == p(w, over),
        forall|moves: &Vec<Move>, w: usize| #[trigger] time.requires((moves, w)),
    ensures
// Each move is sound, of another expert and to another place.

        forall|i: int| 0 <= i < out.0.len() ==> sound(*all, waiting@, p, #[trigger] out.0[i]),
        forall|i: int, j: int|
            0 <= i < j < out.0.len() ==> (#[trigger] out.0[i]).waiting != (
            #[trigger] out.0[j]).waiting,
        apart(*all, out.1@, out.0@),
        // Unless `time` refused a copy while none was made, none go only where none has a use for a place that it could take at once, and
        // there are no moves at all only where none has a use for a place either way.
        out.2@ ==> exists|moves: Vec<Move>, w: usize|
            none_go(moves@) && #[trigger] time.ensures((&moves, w), false),
        !out.2@ && none_go(out.0@) ==> forall|w: int, start: Left|
            0 <= w < waiting.len() && within(*all, start) && untouched(*all, start)
                ==> !#[trigger] goes(*all, start, w, waiting[w], p),
        !out.2@ && out.0.len() == 0 ==> forall|w: int, start: Left|
            0 <= w < waiting.len() && within(*all, start) && untouched_alone(*all, start)
                ==> !#[trigger] waits(*all, start, w, waiting[w], p),
{
    let mut left = Left {
        free: all.free.clone(),
        twice: full(all.twice.as_slice()),
        alone: full(all.alone.as_slice()),
    };
    assert(left.free@ =~= all.free@);
    let ghost start = left;
    let mut now: Vec<usize> = Vec::new();
    let mut later: Vec<usize> = Vec::new();
    // Experts of a layer are alike and come one after another.
    let mut found = find(all, &left, 0);
    let mut w: usize = 0;
    while w < waiting.len()
        invariant
            w <= waiting.len(),
            finds(*all, left, found),
            left == start,
            within(*all, start),
            forall|w: usize, over: Option<u32>| #[trigger] pays.requires((w, over)),
            forall|w: usize, over: Option<u32>, yes: bool| #[trigger]
                pays.ensures((w, over), yes) ==> yes == p(w, over),
            forall|k: int|
                0 <= k < now.len() ==> #[trigger] now[k] < w && goes(
                    *all,
                    start,
                    now[k] as int,
                    waiting[now[k] as int],
                    p,
                ),
            forall|k: int|
                0 <= k < later.len() ==> #[trigger] later[k] < w && !goes(
                    *all,
                    start,
                    later[k] as int,
                    waiting[later[k] as int],
                    p,
                ) && waits(*all, start, later[k] as int, waiting[later[k] as int], p),
            now@.no_duplicates(),
            later@.no_duplicates(),
            now.len() == 0 ==> forall|v: int|
                0 <= v < w ==> !#[trigger] goes(*all, start, v, waiting[v], p),
            now.len() == 0 && later.len() == 0 ==> forall|v: int|
                0 <= v < w ==> !#[trigger] waits(*all, start, v, waiting[v], p),
        decreases waiting.len() - w,
    {
        if waiting[w].bytes != found.own {
            found = find(all, &left, waiting[w].bytes);
        }
        let place = place_for(all, &left, &found, w, &waiting[w], &pays, Ghost(p));
        proof {
            let one = waiting[w as int];
            match place {
                Some(Place::Free { size }) => assert(frees(
                    all.bytes@,
                    start.free@,
                    one.bytes,
                    size as int,
                )),
                Some(Place::Swap { size, .. }) => assert(swaps(
                    all.bytes@,
                    all.twice@,
                    start.twice@,
                    w as int,
                    one,
                    p,
                    size as int,
                )),
                Some(Place::Wait { size, .. }) => assert(would(
                    all.alone_bytes@,
                    all.alone@,
                    start.alone@,
                    w as int,
                    one,
                    p,
                    size as int,
                )),
                None => {},
            }
        }
        match place {
            Some(Place::Free { .. }) | Some(Place::Swap { .. }) => now.push(w),
            Some(Place::Wait { .. }) => later.push(w),
            None => {},
        }
        w += 1;
    }
    let ghost (all_now, all_later) = (now@, later@);
    let mut order = hottest(now, waiting, most);
    let mut others = hottest(later, waiting, most);
    let ghost (some_now, some_later) = (order@, others@);
    order.append(&mut others);
    let ghost both = order@;
    proof {
        assert(both =~= some_now + some_later);
        assert forall|i: int, j: int| 0 <= i < j < both.len() implies both[i] != both[j] by {
            if i < some_now.len() && j >= some_now.len() {
                assert(both[i] == some_now[i] && both[j] == some_later[j - some_now.len()]);
                let a = choose|a: int| 0 <= a < all_now.len() && all_now[a] == some_now[i];
                let b = choose|b: int|
                    0 <= b < all_later.len() && all_later[b] == some_later[j - some_now.len()];
                assert(goes(*all, start, all_now[a] as int, waiting[all_now[a] as int], p));
                assert(!goes(*all, start, all_later[b] as int, waiting[all_later[b] as int], p));
            } else if j < some_now.len() {
                assert(both[i] == some_now[i] && both[j] == some_now[j]);
            } else {
                assert(both[i] == some_later[i - some_now.len()] && both[j] == some_later[j
                    - some_now.len()]);
            }
        }
    }
    let count = order.len();
    let order = hottest(order, waiting, count);
    proof {
        assert forall|k: int| 0 <= k < order.len() implies #[trigger] order[k] < waiting.len() && (
        goes(*all, start, order[k] as int, waiting[order[k] as int], p) || waits(
            *all,
            start,
            order[k] as int,
            waiting[order[k] as int],
            p,
        )) && (all_now.len() == 0 ==> !goes(
            *all,
            start,
            order[k] as int,
            waiting[order[k] as int],
            p,
        )) by {
            let i = choose|i: int| 0 <= i < both.len() && both[i] == order[k];
            if i < some_now.len() {
                assert(all_now.contains(some_now[i]));
            } else {
                assert(all_later.contains(some_later[i - some_now.len()]));
            }
        }
    }
    // Where some go, one of them is among `order` , as many as were taken over.
    let ghost lead: int = if all_now.len() > 0 {
        assert(some_now.len() > 0);
        assert(both[0] == some_now[0]);
        all_in(both, order@);
        assert(order@.contains(both[0]));
        assert(all_now.contains(some_now[0]));
        choose|k: int| 0 <= k < order.len() && order[k] == both[0]
    } else {
        0
    };
    let mut moves: Vec<Move> = Vec::new();
    let mut k: usize = 0;
    let mut late = false;
    while k < order.len() && !late
        invariant
            k <= order.len(),
            order@.no_duplicates(),
            within(*all, left),
            within(*all, start),
            untouched(*all, start),
            untouched_alone(*all, start),
            forall|w: usize, over: Option<u32>| #[trigger] pays.requires((w, over)),
            forall|w: usize, over: Option<u32>, yes: bool| #[trigger]
                pays.ensures((w, over), yes) ==> yes == p(w, over),
            forall|moves: &Vec<Move>, w: usize| #[trigger] time.requires((moves, w)),
            forall|k: int|
                0 <= k < order.len() ==> #[trigger] order[k] < waiting.len() && (goes(
                    *all,
                    start,
                    order[k] as int,
                    waiting[order[k] as int],
                    p,
                ) || waits(*all, start, order[k] as int, waiting[order[k] as int], p)),
            all_now.len() > 0 ==> 0 <= lead < order.len() && goes(
                *all,
                start,
                order[lead] as int,
                waiting[order[lead] as int],
                p,
            ),
            all_now.len() == 0 ==> forall|k: int|
                0 <= k < order.len() ==> !goes(
                    *all,
                    start,
                    #[trigger] order[k] as int,
                    waiting[order[k] as int],
                    p,
                ),
            forall|i: int| 0 <= i < moves.len() ==> sound(*all, waiting@, p, #[trigger] moves[i]),
            forall|i: int|
                0 <= i < moves.len() ==> exists|j: int|
                    0 <= j < k && order[j] == (#[trigger] moves[i]).waiting,
            forall|i: int, j: int|
                0 <= i < j < moves.len() ==> (#[trigger] moves[i]).waiting != (
                #[trigger] moves[j]).waiting,
            apart(*all, left, moves@),
            none_go(moves@) ==> left.free@ == start.free@ && left.twice@ == start.twice@,
            none_go(moves@) && all_now.len() > 0 && !late ==> k <= lead,
            moves.len() == 0 ==> left.alone@ == start.alone@,
            moves.len() == 0 && !late ==> k == 0,
            late && none_go(moves@) ==> exists|m: Vec<Move>, w: usize|
                none_go(m@) && #[trigger] time.ensures((&m, w), false),
        decreases
                order.len() - k,
                if late {
                    0int
                } else {
                    1int
                },
    {
        let w = order[k];
        if !time(&moves, w) {
            late = true;
        } else {
            let one = waiting[w];
            let found = find(all, &left, one.bytes);
            let place = place_for(all, &left, &found, w, &one, &pays, Ghost(p));
            let ghost (had, was) = (moves@, left);
            proof {
                if none_go(had) {
                    same_goes(*all, start, left, w as int, one, p);
                }
                if had.len() == 0 {
                    same_waits(*all, start, left, w as int, one, p);
                }
            }
            if let Some(place) = place {
                match place {
                    Place::Free { size } => {
                        let n = left.free[size];
                        left.free.set(size, n - 1);
                    },
                    Place::Swap { size, at } => {
                        assert(left.twice[size as int] <= all.twice[size as int].len());
                        left.twice.set(size, at);
                    },
                    Place::Wait { size, at } => {
                        assert(left.alone[size as int] <= all.alone[size as int].len());
                        left.alone.set(size, at);
                    },
                }
                let next = Move { waiting: w, place };
                moves.push(next);
                proof {
                    assert(moves@.drop_last() =~= had);
                    assert(moves@.last() == next);
                    if place is Free {
                        assert(was.free[size_of(place)] <= all.free[size_of(place)]);
                    }
                    assert(sound(*all, waiting@, p, next));
                    assert forall|i: int| 0 <= i < moves.len() implies exists|j: int|
                        0 <= j < k + 1 && order[j] == (#[trigger] moves[i]).waiting by {
                        if i == had.len() {
                            assert(order[k as int] == moves[i].waiting);
                        } else {
                            assert(moves[i] == had[i]);
                        }
                    }
                    assert forall|i: int, j: int| 0 <= i < j < moves.len() implies (
                    #[trigger] moves[i]).waiting != (#[trigger] moves[j]).waiting by {
                        assert(moves[i] == had[i]);
                        if j < had.len() {
                            assert(moves[j] == had[j]);
                        }
                    }
                    assert forall|s: int| 0 <= s < all.bytes.len() implies #[trigger] to_free(
                        moves@,
                        s,
                    ) + left.free[s] == all.free[s] by {
                        assert(to_free(had, s) + was.free[s] == all.free[s]);
                    }
                    assert forall|i: int| 0 <= i < moves.len() implies match (
                    #[trigger] moves[i]).place {
                        Place::Free { .. } => true,
                        Place::Swap { size, at } => at >= left.twice[size as int],
                        Place::Wait { size, at } => at >= left.alone[size as int],
                    } by {
                        assert(sound(*all, waiting@, p, moves[i]));
                        if i < had.len() {
                            assert(moves[i] == had[i]);
                        }
                    }
                    assert forall|i: int, j: int|
                        0 <= i < j < moves.len() && !((
                        #[trigger] moves[i]).place is Free) implies moves[i].place != (
                    #[trigger] moves[j]).place by {
                        assert(moves[i] == had[i]);
                        assert(sound(*all, waiting@, p, had[i]));
                        if j < had.len() {
                            assert(moves[j] == had[j]);
                        }
                    }
                    if none_go(moves@) {
                        assert(moves@[had.len() as int].place is Wait);
                        assert forall|i: int| 0 <= i < had.len() implies (
                        #[trigger] had[i]).place is Wait by {
                            assert(moves[i] == had[i]);
                        }
                    }
                }
            }
            k += 1;
        }
    }
    let ghost refused = late && none_go(moves@);
    proof {
        if !refused {
            if none_go(moves@) {
                assert(all_now.len() == 0);
                assert forall|w: int, other: Left|
                    0 <= w < waiting.len() && within(*all, other) && untouched(
                        *all,
                        other,
                    ) implies !#[trigger] goes(*all, other, w, waiting[w], p) by {
                    assert(other.twice@ =~= start.twice@);
                    same_goes(*all, start, other, w, waiting[w], p);
                }
            }
            if moves.len() == 0 {
                assert(order.len() == 0);
                assert(some_later.len() == 0);
                assert forall|w: int, other: Left|
                    0 <= w < waiting.len() && within(*all, other) && untouched_alone(
                        *all,
                        other,
                    ) implies !#[trigger] waits(*all, other, w, waiting[w], p) by {
                    assert(other.alone@ =~= start.alone@);
                    same_waits(*all, start, other, w, waiting[w], p);
                }
            }
        }
    }
    (moves, Ghost(left), Ghost(refused))
}

/// A list of as many of another's as it has, each once, has all of them.
proof fn all_in(of: Seq<usize>, some: Seq<usize>)
    requires
        of.no_duplicates(),
        some.no_duplicates(),
        some.len() == of.len(),
        forall|k: int| 0 <= k < some.len() ==> of.contains(#[trigger] some[k]),
    ensures
        forall|k: int| 0 <= k < of.len() ==> some.contains(#[trigger] of[k]),
{
    of.unique_seq_to_set();
    some.unique_seq_to_set();
    assert(some.to_set().subset_of(of.to_set()));
    vstd::set_lib::lemma_subset_equality(some.to_set(), of.to_set());
    assert forall|k: int| 0 <= k < of.len() implies some.contains(#[trigger] of[k]) by {
        assert(of.to_set().contains(of[k]));
    }
}

proof fn same_goes(all: Places, a: Left, b: Left, w: int, one: Waiting, p: Pays)
    requires
        a.free@ == b.free@,
        a.twice@ == b.twice@,
    ensures
        goes(all, a, w, one, p) == goes(all, b, w, one, p),
{
}

proof fn same_waits(all: Places, a: Left, b: Left, w: int, one: Waiting, p: Pays)
    requires
        a.alone@ == b.alone@,
    ensures
        waits(all, a, w, one, p) == waits(all, b, w, one, p),
{
}

/// **At rest no move to the card pays.** Where the experts of each size are in order and it pays the more to take the place of one in `twice` the colder
/// that is, as it does where the copies cost the same, a waiting expert that [`goes`] says no to gains from no free place and from no swap with any expert in
/// `twice` .
pub proof fn rests(all: Places, start: Left, w: int, one: Waiting, p: Pays)
    requires
        within(all, start) && untouched(all, start),
        !goes(all, start, w, one, p),
        forall|s: int, i: int, j: int|
            0 <= s < all.bytes.len() && 0 <= i < j < all.twice[s].len() ==> before(
                #[trigger] all.twice[s][j],
                #[trigger] all.twice[s][i],
            ),
        forall|s: int, i: int, t: int, j: int|
            0 <= s < all.bytes.len() && 0 <= i < all.twice[s].len() && 0 <= t < all.bytes.len() && 0
                <= j < all.twice[t].len() && before(
                #[trigger] all.twice[s][i],
                #[trigger] all.twice[t][j],
            ) && colder(all.twice[t][j].heat, one.heat) && p(
                w as usize,
                Some(all.twice[t][j].expert),
            ) ==> p(w as usize, Some(all.twice[s][i].expert)),
        forall|s: int, i: int|
            0 <= s < all.bytes.len() && 0 <= i < all.twice[s].len() && colder(
                (#[trigger] all.twice[s][i]).heat,
                one.heat,
            ) && p(w as usize, Some(all.twice[s][i].expert)) ==> p(w as usize, None),
    ensures
        forall|s: int|
            0 <= s < all.bytes.len() && all.bytes[s] >= one.bytes && #[trigger] all.free[s] > 0
                ==> !p(w as usize, None),
        forall|s: int, i: int|
            0 <= s < all.bytes.len() && all.bytes[s] >= one.bytes && 0 <= i < all.twice[s].len()
                && colder((#[trigger] all.twice[s][i]).heat, one.heat) ==> !p(
                w as usize,
                Some(all.twice[s][i].expert),
            ),
{
    let (bytes, held, left) = (all.bytes@, all.twice@, start.twice@);
    assert forall|s: int|
        0 <= s < all.bytes.len() && all.bytes[s] >= one.bytes && #[trigger] all.free[s]
            > 0 implies !p(w as usize, None) by {
        assert(frees(bytes, start.free@, one.bytes, s));
    }
    assert forall|s: int, i: int|
        0 <= s < all.bytes.len() && all.bytes[s] >= one.bytes && 0 <= i < all.twice[s].len()
            && colder((#[trigger] all.twice[s][i]).heat, one.heat) implies !p(
        w as usize,
        Some(all.twice[s][i].expert),
    ) by {
        assert(start.twice[s] == all.twice[s].len());
        assert(has(bytes, left, one.bytes, s));
        let c = first_of(bytes, held, left, one.bytes, bytes.len() as int, s);
        let (it, cold) = (all.twice[s][i], top(held, left, c));
        assert(before(top(held, left, s), it));
        assert(before(cold, it));
        if p(w as usize, Some(it.expert)) {
            assert(swaps(bytes, held, left, w, one, p, c));
        }
    }
}

/// What [`rests`] asks for can be met by a card whose experts are not all worth the same: two of one size, where the waiting one pays only
/// for an expert that is not on the card.
proof fn rests_applies(all: Places, start: Left, one: Waiting)
    requires
        within(all, start) && untouched(all, start),
        all.bytes@ == seq![8u64],
        all.free@ == seq![0u32],
        all.twice[0]@ == seq![Held { heat: Some(5), expert: 1 }, Held { heat: Some(3), expert: 2 }],
        one == (Waiting { bytes: 8, heat: 6 }),
{
    let p: Pays = |w: usize, over: Option<u32>| over is None || over == Some(7u32);
    assert(all.twice[0][0] == Held { heat: Some(5), expert: 1 });
    assert(all.twice[0][1] == Held { heat: Some(3), expert: 2 });
    rests(all, start, 0, one, p);
    assert(!p(0, Some(all.twice[0][0].expert)));
}

/// **And none that would have to come back first does**, where the experts of each size in `alone` are in order and it pays the more to swap
/// with one of these the colder it is, as it does where they are of one size themselves.
pub proof fn rests_alone(all: Places, start: Left, w: int, one: Waiting, p: Pays)
    requires
        within(all, start) && untouched_alone(all, start),
        !waits(all, start, w, one, p),
        forall|s: int, i: int, j: int|
            0 <= s < all.alone_bytes.len() && 0 <= i < j < all.alone[s].len() ==> before(
                #[trigger] all.alone[s][j],
                #[trigger] all.alone[s][i],
            ),
        forall|s: int, i: int, j: int|
            0 <= s < all.alone_bytes.len() && 0 <= i < all.alone[s].len() && 0 <= j
                < all.alone[s].len() && before(
                #[trigger] all.alone[s][j],
                #[trigger] all.alone[s][i],
            ) && colder(all.alone[s][i].heat, one.heat) && p(
                w as usize,
                Some(all.alone[s][i].expert),
            ) ==> p(w as usize, Some(all.alone[s][j].expert)),
        forall|s: int, i: int|
            0 <= s < all.alone_bytes.len() && 0 <= i < all.alone[s].len() && colder(
                (#[trigger] all.alone[s][i]).heat,
                one.heat,
            ) && p(w as usize, Some(all.alone[s][i].expert)) ==> p(w as usize, None),
    ensures
        forall|s: int, i: int|
            0 <= s < all.alone_bytes.len() && all.alone_bytes[s] >= one.bytes && 0 <= i
                < all.alone[s].len() && colder((#[trigger] all.alone[s][i]).heat, one.heat) ==> !p(
                w as usize,
                Some(all.alone[s][i].expert),
            ),
{
    let (bytes, held, left) = (all.alone_bytes@, all.alone@, start.alone@);
    assert forall|s: int, i: int|
        0 <= s < all.alone_bytes.len() && all.alone_bytes[s] >= one.bytes && 0 <= i
            < all.alone[s].len() && colder((#[trigger] all.alone[s][i]).heat, one.heat) implies !p(
        w as usize,
        Some(all.alone[s][i].expert),
    ) by {
        assert(start.alone[s] == all.alone[s].len());
        assert(has(bytes, left, one.bytes, s));
        let cold = all.alone[s][all.alone[s].len() - 1];
        assert(cold == top(held, left, s));
        assert(before(cold, all.alone[s][i]));
        if p(w as usize, Some(all.alone[s][i].expert)) {
            assert(would(bytes, held, left, w, one, p, s));
        }
    }

}

/// What [`rests_alone`] asks for can be met by a card whose experts are not all worth the same: two that have
/// to come back first, where the waiting one pays only for an expert that is not on the card.
proof fn rests_alone_applies(all: Places, start: Left, one: Waiting)
    requires
        within(all, start) && untouched_alone(all, start),
        all.alone_bytes@ == seq![8u64],
        all.alone[0]@ == seq![Held { heat: Some(5), expert: 1 }, Held { heat: Some(3), expert: 2 }],
        one == (Waiting { bytes: 8, heat: 6 }),
{
    let p: Pays = |w: usize, over: Option<u32>| over is None || over == Some(7u32);
    assert(all.alone[0][0] == Held { heat: Some(5), expert: 1 });
    assert(all.alone[0][1] == Held { heat: Some(3), expert: 2 });
    rests_alone(all, start, 0, one, p);
    assert(!p(0, Some(all.alone[0][0].expert)));
}

/// Some size has the coldest expert, where one of the first `n` holds `own` bytes.
proof fn first_of(
    bytes: Seq<u64>,
    held: Seq<Vec<Held>>,
    left: Seq<usize>,
    own: u64,
    n: int,
    some: int,
) -> (c: int)
    requires
        0 <= some < n <= bytes.len(),
        has(bytes, left, own, some),
    ensures
        0 <= c < n,
        has(bytes, left, own, c),
        forall|t: int|
            t < n && #[trigger] has(bytes, left, own, t) ==> before(
                top(held, left, c),
                top(held, left, t),
            ),
    decreases n,
{
    let last = n - 1;
    if exists|t: int| t < last && #[trigger] has(bytes, left, own, t) {
        let t = choose|t: int| t < last && #[trigger] has(bytes, left, own, t);
        let c = first_of(bytes, held, left, own, last, t);
        if has(bytes, left, own, last) && !before(top(held, left, c), top(held, left, last)) {
            last
        } else {
            c
        }
    } else {
        some
    }
}

} // verus!
/// The moves that [`fill`] proves.
pub fn moves(
    places: &Places,
    waiting: &[Waiting],
    most: usize,
    pays: impl Fn(usize, Option<u32>) -> bool,
    time: impl Fn(&Vec<Move>, usize) -> bool,
) -> Vec<Move> {
    fill(places, waiting, most, pays, time, Ghost::assume_new()).0
}

impl Move {
    /// Whether it goes there at once.
    pub fn goes(&self) -> bool {
        !matches!(self.place, Place::Wait { .. })
    }
}
