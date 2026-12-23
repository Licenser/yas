//! Whether memory keeps the places that a prompt's read needs, layer by layer, decided on plain numbers: layers,
//! experts and sizes of places by their number.
//!
//! A read brings the experts of a layer that only the disk holds into places that are free or that layers not
//! near it hold. Verus proves, for any input: [`Reads::keeps`] tells whether a change fits with those taken before;
//! [`Reads::kept_by`] , that where each one taken did, no layer is shorter of places than before them all, or than
//! none too few, wherever the plan ends; and [`kept`] , the same over any number of plans. It takes as given that the
//! planner tells where each expert lies and which surely leave first, takes only what `keeps` allows, names each expert
//! in one change at most, and [`Layout::sound`] .
#[cfg(test)]
mod tests;

use vstd::prelude::*;

verus! {

/// The most layers, and sizes of places, that the sums are proven for.
pub open spec fn most() -> int {
    16_384
}

/// Where an expert lies, as far as a read goes.
#[derive(Clone, Copy, Debug)]
pub enum Lies {
    /// In memory, in a place of the size of that number, whether a card holds it too or not.
    Memory(u16),
    /// On a card alone.
    Card,
    /// On the disk alone.
    Disk,
}

/// The places of memory, and which experts stay there while a read brings its own.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The bytes of the places of each size, and how many there are.
    pub places: Vec<(u64, u32)>,
    /// The bytes of the largest expert of each layer.
    pub bytes: Vec<u64>,
    /// For each layer, those whose experts stay in memory while a read brings its own.
    pub near: Vec<Vec<usize>>,
}

/// Where the experts of each layer lie, and how many lie where.
struct Counts {
    lies: Vec<Vec<Lies>>,
    /// The experts of each layer on the disk alone.
    alone: Vec<u32>,
    /// The places of each size that the experts of each layer hold.
    held: Vec<Vec<u32>>,
}

/// Where the experts of each layer lie before a plan, and what its changes so far may cost a read.
pub struct Reads {
    lies: Vec<Vec<Lies>>,
    /// How many more experts a read of each layer brings than it finds places for.
    short: Vec<i64>,
    /// How much shorter each layer is at most, whichever of the changes were made.
    spent: Vec<i64>,
    /// The changes.
    taken: Ghost<Seq<Change>>,
}

/// An expert, by its layer and its number there, and where it goes.
#[derive(Clone, Copy, Debug)]
pub struct Goes {
    pub layer: usize,
    pub index: usize,
    pub to: Lies,
}

/// An expert that comes to memory, and the one that leaves its place to it, if any does.
#[derive(Clone, Copy, Debug)]
pub struct Change {
    pub came: Goes,
    pub went: Option<Goes>,
    /// Whether that one has left before any expert comes. Otherwise the other may come first, as the executor hands out
    /// places of a size to whichever copy is next.
    pub first: bool,
}

impl Layout {
    /// A layer is near itself and near those that are near it, each named once.
    pub open spec fn sound(self) -> bool {
        &&& self.places.len() <= most() && self.bytes.len() <= most()
        &&& self.near.len() == self.bytes.len()
        &&& forall|l: int, i: int|
            0 <= l < self.near.len() && 0 <= i < self.near[l].len() ==> (#[trigger] self.near[l][i])
                < self.near.len()
        &&& forall|l: int|
            0 <= l < self.near.len() ==> (#[trigger] self.near[l])@.no_duplicates()
                && self.near[l].len() <= most()
        &&& forall|l: int| 0 <= l < self.near.len() ==> #[trigger] self.by(l, l)
        &&& forall|l: int, m: int|
            0 <= l < self.near.len() && 0 <= m < self.near.len() ==> #[trigger] self.by(l, m)
                == self.by(m, l)
    }

    /// Whether `m` is near `l` .
    pub open spec fn by(self, l: int, m: int) -> bool {
        self.near[l]@.contains(m as usize)
    }

    pub open spec fn fits(self, l: int, size: int) -> bool {
        self.places[size].0 >= self.bytes[l]
    }

    /// Whether an expert that lies there takes a place that would hold one of `l` .
    pub open spec fn takes(self, l: int, lies: Lies) -> bool {
        match lies {
            Lies::Memory(size) => self.fits(l, size as int),
            _ => false,
        }
    }

    /// Whether `goes` names an expert of those and a place that there is.
    pub open spec fn names(self, at: Seq<Seq<Lies>>, goes: Goes) -> bool {
        &&& goes.layer < at.len() && goes.index < at[goes.layer as int].len()
        &&& known(self, goes.to)
    }
}

pub open spec fn known(layout: Layout, lies: Lies) -> bool {
    match lies {
        Lies::Memory(size) => (size as int) < layout.places.len(),
        _ => true,
    }
}

/// How many of `lies` are `what` .
pub open spec fn num(lies: Seq<Lies>, what: Lies) -> int
    decreases lies.len(),
{
    if lies.len() == 0 {
        0
    } else {
        num(lies.drop_last(), what) + one(lies.last() == what)
    }
}

pub open spec fn one(yes: bool) -> int {
    if yes {
        1
    } else {
        0
    }
}

/// The places of `size` that the first `n` of `near` hold.
pub open spec fn held_by(at: Seq<Seq<Lies>>, near: Seq<usize>, n: int, size: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        held_by(at, near, n - 1, size) + num(at[near[n - 1] as int], Lies::Memory(size as u16))
    }
}

/// The places of the first `n` sizes that a read of `l` may take.
pub open spec fn free_for(layout: Layout, at: Seq<Seq<Lies>>, l: int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        free_for(layout, at, l, n - 1) + if layout.fits(l, n - 1) {
            layout.places[n - 1].1 - held_by(
                at,
                layout.near[l]@,
                layout.near[l].len() as int,
                n - 1,
            )
        } else {
            0
        }
    }
}

/// How many more experts a read of `l` brings than it finds places for.
pub open spec fn short(layout: Layout, at: Seq<Seq<Lies>>, l: int) -> int {
    num(at[l], Lies::Disk) - free_for(layout, at, l, layout.places.len() as int)
}

/// Where the experts lie once one of them went.
pub open spec fn after(at: Seq<Seq<Lies>>, goes: Goes) -> Seq<Seq<Lies>> {
    at.update(goes.layer as int, at[goes.layer as int].update(goes.index as int, goes.to))
}

/// Where they lie once a change is made.
pub open spec fn made(at: Seq<Seq<Lies>>, change: Change) -> Seq<Seq<Lies>> {
    match change.went {
        Some(went) => after(after(at, went), change.came),
        None => after(at, change.came),
    }
}

/// Whether they may lie as in `to` once a plan that made `changes` from `at` on ends anywhere: each was made, or not, or
/// one of its two experts went where it was to and the other did not, the leaving one surely where it goes first.
pub open spec fn may_be(at: Seq<Seq<Lies>>, changes: Seq<Change>, to: Seq<Seq<Lies>>) -> bool {
    exists|by: Seq<Seq<Seq<Lies>>>| #[trigger] leads(at, changes, by) && by.last() == to
}

/// Whether `by` tells where they lie before the first of `changes` and after each.
pub open spec fn leads(at: Seq<Seq<Lies>>, changes: Seq<Change>, by: Seq<Seq<Seq<Lies>>>) -> bool {
    &&& by.len() == changes.len() + 1 && by[0] == at
    &&& forall|i: int| 0 <= i < changes.len() ==> ended(#[trigger] by[i], changes[i], by[i + 1])
}

/// Whether one change ended in `to` .
pub open spec fn ended(by: Seq<Seq<Lies>>, change: Change, to: Seq<Seq<Lies>>) -> bool {
    ||| to == by
    ||| to == made(by, change)
    ||| change.went is Some && to == after(by, change.went->0)
    ||| !change.first && to == after(by, change.came)
}

/// How much shorter a read of `l` is for an expert of layer `of` going from one to the other.
pub open spec fn costs(layout: Layout, l: int, of: int, from: Lies, to: Lies) -> int {
    one(l == of) * (one(to is Disk) - one(from is Disk)) + one(layout.by(l, of)) * (one(
        layout.takes(l, to),
    ) - one(layout.takes(l, from)))
}

/// How much shorter a read of `l` is for `change` at most, wherever that ends, where the experts lie as in `at` before.
pub open spec fn cost_of(layout: Layout, at: Seq<Seq<Lies>>, change: Change, l: int) -> int {
    let came = most_of(goes_for(layout, at, change.came, l));
    match change.went {
        Some(went) if change.first => goes_for(layout, at, went, l) + came,
        Some(went) => most_of(goes_for(layout, at, went, l)) + came,
        None => came,
    }
}

/// What a move costs at most that is made or not.
pub open spec fn most_of(cost: int) -> int {
    if cost > 0 {
        cost
    } else {
        0
    }
}

pub open spec fn goes_for(layout: Layout, at: Seq<Seq<Lies>>, goes: Goes, l: int) -> int {
    costs(layout, l, goes.layer as int, at[goes.layer as int][goes.index as int], goes.to)
}

/// How much shorter a read of `l` is at most, whichever of `changes` were made.
pub open spec fn spent(layout: Layout, at: Seq<Seq<Lies>>, changes: Seq<Change>, l: int) -> int
    decreases changes.len(),
{
    if changes.len() == 0 {
        0
    } else {
        let cost = cost_of(layout, at, changes.last(), l);
        spent(layout, at, changes.drop_last(), l) + most_of(cost)
    }
}

/// Whether every layer finds its places in `to` , or lacks no more than in `at` .
pub open spec fn no_shorter(layout: Layout, at: Seq<Seq<Lies>>, to: Seq<Seq<Lies>>) -> bool {
    forall|l: int|
        0 <= l < layout.near.len() ==> #[trigger] short(layout, to, l) <= short(layout, at, l)
            || short(layout, to, l) <= 0
}

/// Whether `change` names experts of those, one that leaves memory and another that comes.
pub open spec fn sane(layout: Layout, at: Seq<Seq<Lies>>, change: Change) -> bool {
    &&& layout.names(at, change.came)
    &&& change.went is Some ==> {
        let went = change.went->0;
        &&& layout.names(at, went) && !(went.to is Memory)
        &&& !same(went, change.came)
    }
}

pub open spec fn same(one: Goes, other: Goes) -> bool {
    one.layer == other.layer && one.index == other.index
}

/// Whether `change` moves the expert that `goes` does.
pub open spec fn moves(change: Change, goes: Goes) -> bool {
    same(change.came, goes) || change.went is Some && same(change.went->0, goes)
}

/// Whether none of `changes` moves an expert that `change` does.
pub open spec fn apart(changes: Seq<Change>, change: Change) -> bool {
    forall|i: int|
        0 <= i < changes.len() ==> !moves(#[trigger] changes[i], change.came) && (
        change.went is Some ==> !moves(changes[i], change.went->0))
}

/// Whether each of `changes` is sane and moves experts of its own.
pub open spec fn all_apart(layout: Layout, at: Seq<Seq<Lies>>, changes: Seq<Change>) -> bool
    decreases changes.len(),
{
    changes.len() == 0 || all_apart(layout, at, changes.drop_last()) && sane(
        layout,
        at,
        changes.last(),
    ) && apart(changes.drop_last(), changes.last())
}

proof fn num_of(lies: Seq<Lies>, i: int, to: Lies, what: Lies)
    requires
        0 <= i < lies.len(),
    ensures
        num(lies.update(i, to), what) == num(lies, what) - one(lies[i] == what) + one(to == what),
    decreases lies.len(),
{
    let less = lies.drop_last();
    if i == lies.len() - 1 {
        assert(lies.update(i, to).drop_last() =~= less);
    } else {
        assert(lies.update(i, to).drop_last() =~= less.update(i, to));
        num_of(less, i, to, what);
    }
}

proof fn costs_nothing(layout: Layout, l: int, of: int, from: Lies, to: Lies)
    requires
        l != of && !layout.by(l, of),
    ensures
        costs(layout, l, of, from, to) == 0,
{
    assert(one(l == of) == 0 && one(layout.by(l, of)) == 0);
}

proof fn num_within(lies: Seq<Lies>, what: Lies)
    ensures
        0 <= num(lies, what) <= lies.len(),
    decreases lies.len(),
{
    if lies.len() > 0 {
        num_within(lies.drop_last(), what);
    }
}

proof fn held_by_of(at: Seq<Seq<Lies>>, near: Seq<usize>, n: int, size: int, goes: Goes)
    requires
        0 <= n <= near.len(),
        near.no_duplicates(),
        0 <= size <= u16::MAX,
        goes.layer < at.len() && goes.index < at[goes.layer as int].len(),
        forall|i: int| 0 <= i < near.len() ==> #[trigger] near[i] < at.len(),
    ensures
        ({
            let from = at[goes.layer as int][goes.index as int];
            let what = Lies::Memory(size as u16);
            held_by(after(at, goes), near, n, size) == held_by(at, near, n, size) + one(
                near.take(n).contains(goes.layer),
            ) * (one(goes.to == what) - one(from == what))
        }),
    decreases n,
{
    if n > 0 {
        held_by_of(at, near, n - 1, size, goes);
        let (last, l) = (near[n - 1], goes.layer);
        let (all, less) = (near.take(n), near.take(n - 1));
        assert(all =~= less.push(last));
        if last == l {
            num_of(at[l as int], goes.index as int, goes.to, Lies::Memory(size as u16));
            assert(all[n - 1] == l);
            assert(!less.contains(l)) by {
                if less.contains(l) {
                    let i = choose|i: int| 0 <= i < less.len() && less[i] == l;
                    assert(near[i] == near[n - 1]);
                }
            }
        } else {
            if all.contains(l) {
                let i = choose|i: int| 0 <= i < all.len() && all[i] == l;
                assert(less[i] == l);
            }
            if less.contains(l) {
                let i = choose|i: int| 0 <= i < less.len() && less[i] == l;
                assert(all[i] == l);
            }
        }
    }
}

proof fn free_for_of(layout: Layout, at: Seq<Seq<Lies>>, l: int, n: int, goes: Goes)
    requires
        layout.sound() && at.len() == layout.near.len() && 0 <= l < at.len(),
        0 <= n <= layout.places.len(),
        goes.layer < at.len() && goes.index < at[goes.layer as int].len(),
    ensures
        ({
            let from = at[goes.layer as int][goes.index as int];
            let below = |lies: Lies| lies is Memory && lies->Memory_0 < n && layout.takes(l, lies);
            free_for(layout, after(at, goes), l, n) == free_for(layout, at, l, n) - one(
                layout.by(l, goes.layer as int),
            ) * (one(below(goes.to)) - one(below(from)))
        }),
    decreases n,
{
    if n > 0 {
        free_for_of(layout, at, l, n - 1, goes);
        let near = layout.near[l]@;
        held_by_of(at, near, near.len() as int, n - 1, goes);
        assert(near.take(near.len() as int) =~= near);
        let from = at[goes.layer as int][goes.index as int];
        let at_n = |lies: Lies| lies == Lies::Memory((n - 1) as u16) && layout.fits(l, n - 1);
        let below = |lies: Lies, n: int|
            lies is Memory && lies->Memory_0 < n && layout.takes(l, lies);
        assert forall|lies: Lies| true implies #[trigger] one(below(lies, n)) == one(
            below(lies, n - 1),
        ) + one(at_n(lies)) by {}
        assert(one(below(goes.to, n)) == one(below(goes.to, n - 1)) + one(at_n(goes.to)));
        assert(one(below(from, n)) == one(below(from, n - 1)) + one(at_n(from)));
        if near.contains(goes.layer) {
            assert(layout.by(l, goes.layer as int));
        } else {
            assert(!layout.by(l, goes.layer as int));
        }
    }
}

/// **What a change costs a layer is what it is shorter by afterwards.**
proof fn short_of(layout: Layout, at: Seq<Seq<Lies>>, l: int, goes: Goes)
    requires
        layout.sound() && at.len() == layout.near.len() && 0 <= l < at.len(),
        goes.layer < at.len() && goes.index < at[goes.layer as int].len(),
        known(layout, goes.to) && known(layout, at[goes.layer as int][goes.index as int]),
    ensures
        short(layout, after(at, goes), l) == short(layout, at, l) + costs(
            layout,
            l,
            goes.layer as int,
            at[goes.layer as int][goes.index as int],
            goes.to,
        ),
{
    free_for_of(layout, at, l, layout.places.len() as int, goes);
    if l == goes.layer {
        num_of(at[l], goes.index as int, goes.to, Lies::Disk);
    }
}

/// **After any number of plans each layer finds its places, or lacks no more than before the first**, where none of
/// them alone leaves one shorter.
pub proof fn kept(layout: Layout, all: Seq<Seq<Seq<Lies>>>)
    requires
        all.len() > 0,
        forall|i: int| 0 <= i < all.len() - 1 ==> no_shorter(layout, #[trigger] all[i], all[i + 1]),
    ensures
        no_shorter(layout, all[0], all.last()),
    decreases all.len(),
{
    if all.len() > 1 {
        let less = all.drop_last();
        assert forall|i: int| 0 <= i < less.len() - 1 implies no_shorter(
            layout,
            #[trigger] less[i],
            less[i + 1],
        ) by {
            assert(less[i] == all[i] && less[i + 1] == all[i + 1]);
        }
        kept(layout, less);
        let i = all.len() - 2;
        assert(no_shorter(layout, all[i], all[i + 1]));
        assert forall|l: int| 0 <= l < layout.near.len() implies #[trigger] short(
            layout,
            all.last(),
            l,
        ) <= short(layout, all[0], l) || short(layout, all.last(), l) <= 0 by {
            assert(short(layout, all[i], l) <= short(layout, all[0], l) || short(layout, all[i], l)
                <= 0);
        }
    }
}

/// An expert that leaves memory leaves no layer shorter but its own, whose larger ones its place may not hold.
proof fn leaves_others(layout: Layout, at: Seq<Seq<Lies>>, went: Goes, l: int)
    requires
        layout.sound() && at.len() == layout.near.len() && 0 <= l < at.len(),
        layout.names(at, went) && !(went.to is Memory) && l != went.layer,
    ensures
        goes_for(layout, at, went, l) <= 0,
{
}

/// **Wherever a plan ends, no layer is shorter by more than its changes may cost**, and what none of them moves lies
/// where it did.
proof fn within(layout: Layout, at: Seq<Seq<Lies>>, changes: Seq<Change>, by: Seq<Seq<Seq<Lies>>>)
    requires
        layout.sound() && at.len() == layout.near.len(),
        forall|l: int, i: int|
            0 <= l < at.len() && 0 <= i < at[l].len() ==> known(layout, #[trigger] at[l][i]),
        all_apart(layout, at, changes),
        leads(at, changes, by),
    ensures
        by.last().len() == at.len(),
        forall|l: int| 0 <= l < at.len() ==> (#[trigger] by.last()[l]).len() == at[l].len(),
        forall|goes: Goes|
            goes.layer < at.len() && goes.index < at[goes.layer as int].len() && (forall|i: int|
                0 <= i < changes.len() ==> !moves(#[trigger] changes[i], goes))
                ==> #[trigger] by.last()[goes.layer as int][goes.index as int]
                == at[goes.layer as int][goes.index as int],
        forall|l: int|
            0 <= l < at.len() ==> #[trigger] short(layout, by.last(), l) <= short(layout, at, l)
                + spent(layout, at, changes, l),
    decreases changes.len(),
{
    if changes.len() > 0 {
        let (less, change) = (changes.drop_last(), changes.last());
        let (to, before) = (by.last(), by.drop_last());
        assert forall|i: int| 0 <= i < less.len() implies ended(
            #[trigger] before[i],
            less[i],
            before[i + 1],
        ) by {
            assert(ended(by[i], changes[i], by[i + 1]));
        }
        within(layout, at, less, before);
        assert(ended(by[less.len() as int], change, to));
        let by = before.last();
        let came = change.came;
        assert(by[came.layer as int][came.index as int]
            == at[came.layer as int][came.index as int]);
        if let Some(went) = change.went {
            assert(by[went.layer as int][went.index as int]
                == at[went.layer as int][went.index as int]);
        }
        assert forall|goes: Goes|
            goes.layer < at.len() && goes.index < at[goes.layer as int].len() && (forall|i: int|
                0 <= i < changes.len() ==> !moves(
                    #[trigger] changes[i],
                    goes,
                )) implies #[trigger] to[goes.layer as int][goes.index as int]
            == at[goes.layer as int][goes.index as int] by {
            assert(!moves(changes[changes.len() - 1], goes));
            assert forall|i: int| 0 <= i < less.len() implies !moves(#[trigger] less[i], goes) by {
                assert(less[i] == changes[i]);
            }
            assert(by[goes.layer as int][goes.index as int]
                == at[goes.layer as int][goes.index as int]);
            assert(!same(came, goes));
            assert(change.went is Some ==> !same(change.went->0, goes));
        }
        assert forall|l: int| 0 <= l < at.len() implies #[trigger] short(layout, to, l) <= short(
            layout,
            at,
            l,
        ) + spent(layout, at, changes, l) by {
            assert(short(layout, by, l) <= short(layout, at, l) + spent(layout, at, less, l));
            match change.went {
                Some(went) => {
                    short_of(layout, by, l, came);
                    short_of(layout, by, l, went);
                    short_of(layout, after(by, went), l, came);
                },
                None => short_of(layout, by, l, came),
            }
        }
    }
}

/// Whether `near` names `layer` .
fn names(near: &[usize], layer: usize) -> (yes: bool)
    ensures
        yes == near@.contains(layer),
{
    let mut i: usize = 0;
    while i < near.len()
        invariant
            i <= near.len(),
            forall|j: int| 0 <= j < i ==> near[j] != layer,
        decreases near.len() - i,
    {
        if near[i] == layer {
            assert(near@[i as int] == layer);
            return true;
        }
        i += 1;
    }
    false
}

impl Layout {
    fn takes_there(&self, layer: usize, lies: Lies) -> (yes: bool)
        requires
            layer < self.bytes.len() && known(*self, lies),
        ensures
            yes == self.takes(layer as int, lies),
    {
        match lies {
            Lies::Memory(size) => self.places[size as usize].0 >= self.bytes[layer],
            _ => false,
        }
    }

    /// How much shorter a read of `layer` is for `goes` , which came from `from` .
    fn cost(&self, layer: usize, from: Lies, goes: Goes) -> (cost: i64)
        requires
            self.sound() && layer < self.near.len(),
            known(*self, from) && known(*self, goes.to),
        ensures
            cost == costs(*self, layer as int, goes.layer as int, from, goes.to),
            -2 <= cost <= 2,
    {
        let mut cost: i64 = 0;
        if layer == goes.layer {
            if matches!(goes.to, Lies::Disk) {
                cost += 1;
            }
            if matches!(from, Lies::Disk) {
                cost -= 1;
            }
        }
        let (to, was) = (self.takes_there(layer, goes.to), self.takes_there(layer, from));
        if to != was && names(&self.near[layer], goes.layer) {
            if to {
                cost += 1;
            } else {
                cost -= 1;
            }
        }
        cost
    }

    /// The same for a whole change, where the experts lie as `lies` tells before.
    fn cost_of(&self, lies: &[Vec<Lies>], layer: usize, change: Change) -> (cost: i64)
        requires
            self.sound() && lies.len() == self.near.len() && layer < self.near.len(),
            sane(*self, seen(lies@), change),
            forall|l: int, i: int|
                0 <= l < lies.len() && 0 <= i < lies[l].len() ==> known(
                    *self,
                    #[trigger] lies[l][i],
                ),
        ensures
            cost == cost_of(*self, seen(lies@), change, layer as int),
            -4 <= cost <= 4,
    {
        let came = change.came;
        assert(seen(lies@)[came.layer as int] == lies[came.layer as int]@);
        let came = self.cost(layer, lies[came.layer][came.index], came).max(0);
        match change.went {
            Some(went) => {
                assert(seen(lies@)[went.layer as int] == lies[went.layer as int]@);
                let went = self.cost(layer, lies[went.layer][went.index], went);
                if change.first {
                    went + came
                } else {
                    went.max(0) + came
                }
            },
            None => came,
        }
    }
}

/// `lies` by layer and number.
pub open spec fn seen(lies: Seq<Vec<Lies>>) -> Seq<Seq<Lies>> {
    lies.map_values(|its: Vec<Lies>| its@)
}

impl Counts {
    spec fn at(self) -> Seq<Seq<Lies>> {
        seen(self.lies@)
    }

    /// The counts are of where the experts lie.
    spec fn sound(self, layout: Layout) -> bool {
        let layers = layout.near.len();
        &&& self.lies.len() == layers && self.alone.len() == layers && self.held.len() == layers
        &&& forall|l: int|
            0 <= l < layers ==> (#[trigger] self.lies[l]).len() <= u32::MAX && self.held[l].len()
                == layout.places.len()
        &&& forall|l: int, i: int|
            0 <= l < layers && 0 <= i < self.lies[l].len() ==> known(
                layout,
                #[trigger] self.lies[l][i],
            )
        &&& forall|l: int|
            0 <= l < layers ==> #[trigger] self.alone[l] == num(self.lies[l]@, Lies::Disk)
        &&& forall|l: int, s: int|
            0 <= l < layers && 0 <= s < layout.places.len() ==> #[trigger] self.held[l][s] == num(
                self.lies[l]@,
                Lies::Memory(s as u16),
            )
    }

    /// Of the experts of each layer that lie as `lies` tells.
    fn of(lies: Vec<Vec<Lies>>, Ghost(layout): Ghost<Layout>, sizes: usize) -> (counts: Self)
        requires
            layout.sound() && lies.len() == layout.near.len() && sizes == layout.places.len(),
            forall|l: int| 0 <= l < lies.len() ==> (#[trigger] lies[l]).len() <= u32::MAX,
            forall|l: int, i: int|
                0 <= l < lies.len() && 0 <= i < lies[l].len() ==> known(
                    layout,
                    #[trigger] lies[l][i],
                ),
        ensures
            counts.sound(layout),
            counts.lies == lies,
    {
        let mut alone: Vec<u32> = Vec::new();
        let mut held: Vec<Vec<u32>> = Vec::new();
        while alone.len() < lies.len()
            invariant
                alone.len() <= lies.len() && held.len() == alone.len(),
                sizes == layout.places.len() && layout.places.len() <= most(),
                forall|l: int| 0 <= l < lies.len() ==> (#[trigger] lies[l]).len() <= u32::MAX,
                forall|l: int, i: int|
                    0 <= l < lies.len() && 0 <= i < lies[l].len() ==> known(
                        layout,
                        #[trigger] lies[l][i],
                    ),
                forall|l: int|
                    0 <= l < alone.len() ==> #[trigger] alone[l] == num(lies[l]@, Lies::Disk),
                forall|l: int| 0 <= l < held.len() ==> (#[trigger] held[l]).len() == sizes,
                forall|l: int, s: int|
                    0 <= l < held.len() && 0 <= s < sizes ==> #[trigger] held[l][s] == num(
                        lies[l]@,
                        Lies::Memory(s as u16),
                    ),
            decreases lies.len() - alone.len(),
        {
            let its = &lies[alone.len()];
            let (row, disk) = counts(its.as_slice(), sizes);
            alone.push(disk);
            held.push(row);
        }
        Self { lies, alone, held }
    }

    /// How many more experts a read of `layer` brings than it finds places for.
    fn short(&self, layout: &Layout, layer: usize) -> (is: i64)
        requires
            layout.sound() && self.sound(*layout) && layer < layout.near.len(),
        ensures
            is == short(*layout, self.at(), layer as int),
            -0x4000_0000_0000_0000 < is < 0x4000_0000_0000_0000,
    {
        let (near, bytes) = (&layout.near[layer], layout.bytes[layer]);
        let mut free: i64 = 0;
        let mut size: usize = 0;
        proof {
            num_within(self.lies[layer as int]@, Lies::Disk);
        }
        while size < layout.places.len()
            invariant
                size <= layout.places.len() <= most(),
                near.len() <= most(),
                layout.sound() && self.sound(*layout) && layer < layout.near.len(),
                near == layout.near[layer as int] && bytes == layout.bytes[layer as int],
                free == free_for(*layout, self.at(), layer as int, size as int),
                -(size * 0x4000_0000_0000) <= free <= size * 0x1_0000_0000,
            decreases layout.places.len() - size,
        {
            if layout.places[size].0 >= bytes {
                let mut held: i64 = 0;
                let mut n: usize = 0;
                while n < near.len()
                    invariant
                        n <= near.len() <= most(),
                        size < layout.places.len(),
                        layout.sound() && self.sound(*layout) && layer < layout.near.len(),
                        near == layout.near[layer as int],
                        held == held_by(self.at(), near@, n as int, size as int),
                        0 <= held <= n * 0x1_0000_0000,
                    decreases near.len() - n,
                {
                    assert(layout.near[layer as int][n as int] < layout.near.len());
                    assert(self.held[near[n as int] as int][size as int] == num(
                        self.lies[near[n as int] as int]@,
                        Lies::Memory(size as u16),
                    ));
                    held += self.held[near[n]][size] as i64;
                    n += 1;
                }
                free += layout.places[size].1 as i64 - held;
            }
            size += 1;
        }
        self.alone[layer] as i64 - free
    }
}

impl Reads {
    /// Where the experts lie before the plan.
    pub closed spec fn at(self) -> Seq<Seq<Lies>> {
        seen(self.lies@)
    }

    pub closed spec fn changes(self) -> Seq<Change> {
        self.taken@
    }

    /// Each layer finds its places whichever of the changes were made, or none of them costs it any.
    pub closed spec fn sound(self, layout: Layout) -> bool {
        let layers = layout.near.len();
        &&& self.lies.len() == layers && self.short.len() == layers && self.spent.len() == layers
        &&& forall|l: int, i: int|
            0 <= l < layers && 0 <= i < self.lies[l].len() ==> known(
                layout,
                #[trigger] self.lies[l][i],
            )
        &&& all_apart(layout, self.at(), self.changes())
        &&& forall|l: int|
            0 <= l < layers ==> #[trigger] self.short[l] == short(layout, self.at(), l)
                && -0x4000_0000_0000_0000 < self.short[l] < 0x4000_0000_0000_0000
        &&& forall|l: int|
            0 <= l < layers ==> #[trigger] self.spent[l] == spent(
                layout,
                self.at(),
                self.changes(),
                l,
            ) && self.spent[l] >= 0 && (self.spent[l] == 0 || self.short[l] + self.spent[l] <= 0)
    }

    /// Whether a read of `l` finds its places whichever changes were made, `change` among them, or it costs none.
    pub closed spec fn fits(self, layout: Layout, change: Change, l: int) -> bool {
        let cost = cost_of(layout, self.at(), change, l);
        cost <= 0 || self.short[l] + self.spent[l] + cost <= 0
    }

    /// Before the first change, of the experts of each layer that lie as `lies` tells.
    fn of(layout: &Layout, lies: Vec<Vec<Lies>>) -> (reads: Self)
        requires
            layout.sound() && lies.len() == layout.near.len(),
            forall|l: int| 0 <= l < lies.len() ==> (#[trigger] lies[l]).len() <= u32::MAX,
            forall|l: int, i: int|
                0 <= l < lies.len() && 0 <= i < lies[l].len() ==> known(
                    *layout,
                    #[trigger] lies[l][i],
                ),
        ensures
            reads.sound(*layout),
            reads.at() == seen(lies@),
            reads.changes() == Seq::<Change>::empty(),
    {
        let ghost of = *layout;
        let counts = Counts::of(lies, Ghost(of), layout.places.len());
        let mut short: Vec<i64> = Vec::new();
        let mut spent: Vec<i64> = Vec::new();
        while short.len() < layout.near.len()
            invariant
                short.len() <= layout.near.len() && spent.len() == short.len(),
                layout.sound() && counts.sound(*layout),
                forall|l: int|
                    0 <= l < short.len() ==> #[trigger] short[l] == self::short(
                        *layout,
                        counts.at(),
                        l,
                    ) && -0x4000_0000_0000_0000 < short[l] < 0x4000_0000_0000_0000,
                forall|l: int| 0 <= l < spent.len() ==> #[trigger] spent[l] == 0,
            decreases layout.near.len() - short.len(),
        {
            let is = counts.short(layout, short.len());
            short.push(is);
            spent.push(0);
        }
        Self { lies: counts.lies, short, spent, taken: Ghost(Seq::empty()) }
    }

    /// As [`Reads::keeps`] , for `layer` alone.
    fn keeps_for(&self, layout: &Layout, change: Change, layer: usize) -> (yes: bool)
        requires
            layout.sound() && self.sound(*layout) && sane(*layout, self.at(), change),
            layer < layout.near.len(),
        ensures
            yes == self.fits(*layout, change, layer as int),
    {
        let cost = layout.cost_of(self.lies.as_slice(), layer, change);
        assert(self.spent[layer as int] == spent(*layout, self.at(), self.changes(), layer as int));
        cost <= 0 || self.short[layer] + self.spent[layer] + cost <= 0
    }

    /// Whether every read finds its places, or lacks no more than before the plan, wherever that ends, with `change`
    /// made too. Only layers near the one that comes, and that of the one that leaves, can be shorter for it.
    pub fn keeps(&self, layout: &Layout, change: Change) -> (yes: bool)
        requires
            layout.sound() && self.sound(*layout) && sane(*layout, self.at(), change),
        ensures
            yes == forall|l: int|
                0 <= l < layout.near.len() ==> #[trigger] self.fits(*layout, change, l),
    {
        let came = change.came;
        let near = &layout.near[came.layer];
        let mut i: usize = 0;
        while i < near.len()
            invariant
                i <= near.len(),
                layout.sound() && self.sound(*layout) && sane(*layout, self.at(), change),
                near == layout.near[came.layer as int] && came == change.came,
                forall|j: int| 0 <= j < i ==> self.fits(*layout, change, #[trigger] near[j] as int),
            decreases near.len() - i,
        {
            assert(layout.near[came.layer as int][i as int] < layout.near.len());
            if !self.keeps_for(layout, change, near[i]) {
                return false;
            }
            i += 1;
        }
        let yes = match change.went {
            Some(went) => self.keeps_for(layout, change, went.layer),
            None => true,
        };
        assert forall|l: int| 0 <= l < layout.near.len() && yes implies #[trigger] self.fits(
            *layout,
            change,
            l,
        ) by {
            if layout.by(came.layer as int, l) {
                let j = choose|j: int| 0 <= j < near.len() && near[j] == l as usize;
                assert(self.fits(*layout, change, near[j] as int));
            } else {
                assert(layout.by(l, l));
                assert(layout.by(l, came.layer as int) == layout.by(came.layer as int, l));
                let from = self.at()[came.layer as int][came.index as int];
                costs_nothing(*layout, l, came.layer as int, from, came.to);
                if let Some(went) = change.went {
                    if l != went.layer {
                        leaves_others(*layout, self.at(), went, l);
                    }
                }
            }
        }
        yes
    }

    /// Takes in that the plan makes `change` , which fits.
    fn add(&mut self, layout: &Layout, change: Change)
        requires
            layout.sound() && old(self).sound(*layout) && sane(*layout, old(self).at(), change),
            apart(old(self).changes(), change),
            forall|l: int|
                0 <= l < layout.near.len() ==> #[trigger] old(self).fits(*layout, change, l),
        ensures
            final(self).sound(*layout),
            final(self).at() == old(self).at(),
            final(self).changes() == old(self).changes().push(change),
    {
        let ghost was = *self;
        let mut layer: usize = 0;
        while layer < self.spent.len()
            invariant
                layer <= self.spent.len() && self.spent.len() == layout.near.len(),
                layout.sound() && was.sound(*layout) && sane(*layout, was.at(), change),
                self.lies == was.lies && self.short == was.short && self.taken == was.taken,
                forall|l: int|
                    0 <= l < layout.near.len() ==> #[trigger] was.fits(*layout, change, l),
                forall|l: int|
                    layer <= l < layout.near.len() ==> #[trigger] self.spent[l] == was.spent[l],
                forall|l: int|
                    0 <= l < layer ==> #[trigger] self.spent[l] == spent(
                        *layout,
                        was.at(),
                        was.changes().push(change),
                        l,
                    ) && self.spent[l] >= 0 && (self.spent[l] == 0 || self.short[l] + self.spent[l]
                        <= 0),
            decreases self.spent.len() - layer,
        {
            let cost = layout.cost_of(self.lies.as_slice(), layer, change);
            assert(was.fits(*layout, change, layer as int));
            assert(was.spent[layer as int] == spent(
                *layout,
                was.at(),
                was.changes(),
                layer as int,
            ));
            assert(was.short[layer as int] == short(*layout, was.at(), layer as int));
            assert(was.changes().push(change).drop_last() =~= was.changes());
            if cost > 0 {
                let spent = self.spent[layer];
                self.spent[layer] = spent + cost;
            }
            layer += 1;
        }
        self.taken = Ghost(self.taken@.push(change));
        proof {
            assert(was.changes().push(change).drop_last() =~= was.changes());
        }
    }

    /// **Wherever the plan ends, no layer is shorter than before it, or than none too few.**
    pub proof fn kept_by(self, layout: Layout, to: Seq<Seq<Lies>>)
        requires
            layout.sound() && self.sound(layout),
            may_be(self.at(), self.changes(), to),
        ensures
            no_shorter(layout, self.at(), to),
    {
        let at = self.at();
        assert forall|l: int, i: int| 0 <= l < at.len() && 0 <= i < at[l].len() implies known(
            layout,
            #[trigger] at[l][i],
        ) by {
            assert(known(layout, self.lies[l][i]));
        }
        let by = choose|by: Seq<Seq<Seq<Lies>>>| #[trigger]
            leads(at, self.changes(), by) && by.last() == to;
        within(layout, at, self.changes(), by);
        assert forall|l: int| 0 <= l < layout.near.len() implies #[trigger] short(layout, to, l)
            <= short(layout, at, l) || short(layout, to, l) <= 0 by {
            assert(self.short[l] == short(layout, at, l));
            assert(self.spent[l] == spent(layout, at, self.changes(), l));
        }
    }
}

/// How many of `lies` are in places of each size, and how many on the disk alone.
fn counts(lies: &[Lies], sizes: usize) -> (counts: (Vec<u32>, u32))
    requires
        lies.len() <= u32::MAX && sizes <= most(),
        forall|i: int|
            0 <= i < lies.len() ==> ((#[trigger] lies[i]) is Memory ==> lies[i]->Memory_0 < sizes),
    ensures
        counts.0.len() == sizes,
        counts.1 == num(lies@, Lies::Disk),
        forall|s: int|
            0 <= s < sizes ==> #[trigger] counts.0[s] == num(lies@, Lies::Memory(s as u16)),
{
    let mut held: Vec<u32> = Vec::with_capacity(sizes);
    while held.len() < sizes
        invariant
            held.len() <= sizes,
            forall|s: int| 0 <= s < held.len() ==> #[trigger] held[s] == 0,
        decreases sizes - held.len(),
    {
        held.push(0);
    }
    let mut disk: u32 = 0;
    let mut i: usize = 0;
    while i < lies.len()
        invariant
            i <= lies.len() <= u32::MAX,
            sizes <= most() && held.len() == sizes,
            forall|i: int|
                0 <= i < lies.len() ==> ((#[trigger] lies[i]) is Memory ==> lies[i]->Memory_0
                    < sizes),
            disk == num(lies@.take(i as int), Lies::Disk),
            forall|s: int|
                0 <= s < sizes ==> #[trigger] held[s] == num(
                    lies@.take(i as int),
                    Lies::Memory(s as u16),
                ),
        decreases lies.len() - i,
    {
        let ghost was = lies@.take(i as int);
        let ghost now = lies@.take(i + 1);
        proof {
            assert(now.drop_last() =~= was && now.last() == lies[i as int]);
            num_within(was, lies[i as int]);
        }
        match lies[i] {
            Lies::Memory(size) => {
                let n = held[size as usize];
                held[size as usize] = n + 1;
            },
            Lies::Disk => disk += 1,
            Lies::Card => {},
        }
        i += 1;
    }
    assert(lies@.take(i as int) =~= lies@);
    (held, disk)
}

} // verus!
impl Reads {
    /// Of the experts of each layer that lie as `lies` tells, as [`Reads::of`] proves it.
    pub fn new(layout: &Layout, lies: Vec<Vec<Lies>>) -> Self {
        Self::of(layout, lies)
    }

    /// Takes in that the plan makes `change` , which [`Reads::keeps`] allows, as [`Reads::add`] proves it.
    pub fn take(&mut self, layout: &Layout, change: Change) {
        debug_assert!(
            self.keeps(layout, change),
            "{change:?} takes places that a read needs"
        );
        self.add(layout, change);
    }
}
