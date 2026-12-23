//! Whether memory keeps the places that a prompt's read needs, layer by layer, decided on plain numbers: layers,
//! experts and sizes of places by their number.
//!
//! A read brings the experts of a layer that only the disk holds into places that are free or that layers not
//! near it hold. Verus proves, for any input: [`Reads::keeps`] tells of a change whether it leaves any layer of
//! all shorter of places than before, or than none too few; and [`kept`] , that after any number of changes that
//! it allows, or that take no place, or whose copy to memory is skipped, each layer is as well off as before the first.
//! It takes as given that the planner tells [`Reads::new`] and [`Reads::note`] where each expert lies, and [`Layout::sound`] .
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
pub struct Reads {
    lies: Vec<Vec<Lies>>,
    /// The experts of each layer on the disk alone.
    alone: Vec<u32>,
    /// The places of each size that the experts of each layer hold.
    held: Vec<Vec<u32>>,
}

/// An expert, by its layer and its number there, and where it goes.
#[derive(Clone, Copy, Debug)]
pub struct Goes {
    pub layer: usize,
    pub index: usize,
    pub to: Lies,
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

pub open spec fn after_both(at: Seq<Seq<Lies>>, came: Goes, went: Option<Goes>) -> Seq<Seq<Lies>> {
    match went {
        Some(went) => after(after(at, came), went),
        None => after(at, came),
    }
}

/// How much shorter a read of `l` is for an expert of layer `of` going from one to the other.
pub open spec fn costs(layout: Layout, l: int, of: int, from: Lies, to: Lies) -> int {
    one(l == of) * (one(to is Disk) - one(from is Disk)) + one(layout.by(l, of)) * (one(
        layout.takes(l, to),
    ) - one(layout.takes(l, from)))
}

/// Whether every layer finds its places in `to` , or lacks no more than in `at` .
pub open spec fn no_shorter(layout: Layout, at: Seq<Seq<Lies>>, to: Seq<Seq<Lies>>) -> bool {
    forall|l: int|
        0 <= l < layout.near.len() ==> #[trigger] short(layout, to, l) <= short(layout, at, l)
            || short(layout, to, l) <= 0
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

proof fn num_has(lies: Seq<Lies>, i: int)
    requires
        0 <= i < lies.len(),
    ensures
        num(lies, lies[i]) >= 1,
    decreases lies.len(),
{
    let less = lies.drop_last();
    if i < lies.len() - 1 {
        assert(less[i] == lies[i]);
        num_has(less, i);
    } else {
        num_within(less, lies[i]);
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

/// **After any number of changes each layer finds its places, or lacks no more than before the first**, where none of them alone
/// leaves one shorter.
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

/// An expert that comes to a card, or that stays where it was for reads, leaves no layer shorter.
pub proof fn takes_no_place(layout: Layout, at: Seq<Seq<Lies>>, goes: Goes)
    requires
        layout.sound() && at.len() == layout.near.len(),
        goes.layer < at.len() && goes.index < at[goes.layer as int].len(),
        known(layout, at[goes.layer as int][goes.index as int]),
        goes.to is Card || goes.to == at[goes.layer as int][goes.index as int],
    ensures
        no_shorter(layout, at, after(at, goes)),
{
    assert forall|l: int| 0 <= l < layout.near.len() implies #[trigger] short(
        layout,
        after(at, goes),
        l,
    ) <= short(layout, at, l) by {
        short_of(layout, at, l, goes);
        let from = at[goes.layer as int][goes.index as int];
        assert(costs(layout, l, goes.layer as int, from, goes.to) <= 0);
    }
}

/// One that leaves memory for the disk leaves no layer shorter, as its place would hold it: so none is where the copy that was to take
/// the place is skipped.
pub proof fn leaves_its_place(layout: Layout, at: Seq<Seq<Lies>>, goes: Goes)
    requires
        layout.sound() && at.len() == layout.near.len(),
        goes.layer < at.len() && goes.index < at[goes.layer as int].len(),
        known(layout, at[goes.layer as int][goes.index as int]),
        layout.takes(goes.layer as int, at[goes.layer as int][goes.index as int]),
        goes.to is Disk,
    ensures
        no_shorter(layout, at, after(at, goes)),
{
    assert forall|l: int| 0 <= l < layout.near.len() implies #[trigger] short(
        layout,
        after(at, goes),
        l,
    ) <= short(layout, at, l) by {
        short_of(layout, at, l, goes);
        assert(layout.by(l, l));
        let from = at[goes.layer as int][goes.index as int];
        assert(costs(layout, l, goes.layer as int, from, goes.to) <= 0);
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
}

impl Reads {
    pub closed spec fn at(self) -> Seq<Seq<Lies>> {
        self.lies@.map_values(|lies: Vec<Lies>| lies@)
    }

    /// The counts are of where the experts lie.
    pub closed spec fn sound(self, layout: Layout) -> bool {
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
    fn of(lies: Vec<Vec<Lies>>, Ghost(layout): Ghost<Layout>, sizes: usize) -> (reads: Self)
        requires
            layout.sound() && lies.len() == layout.near.len() && sizes == layout.places.len(),
            forall|l: int| 0 <= l < lies.len() ==> (#[trigger] lies[l]).len() <= u32::MAX,
            forall|l: int, i: int|
                0 <= l < lies.len() && 0 <= i < lies[l].len() ==> known(
                    layout,
                    #[trigger] lies[l][i],
                ),
        ensures
            reads.sound(layout),
            reads.at() =~= lies@.map_values(|its: Vec<Lies>| its@),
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

    /// Notes where an expert lies now.
    fn set(&mut self, goes: Goes, Ghost(layout): Ghost<Layout>)
        requires
            layout.sound() && old(self).sound(layout) && layout.names(old(self).at(), goes),
        ensures
            final(self).sound(layout),
            final(self).at() =~= after(old(self).at(), goes),
    {
        let (layer, index, to) = (goes.layer, goes.index, goes.to);
        let from = self.lies[layer][index];
        let ghost was = self.lies[layer as int]@;
        proof {
            assert forall|what: Lies| true implies #[trigger] num(
                was.update(index as int, to),
                what,
            ) == num(was, what) - one(from == what) + one(to == what) && 0 <= num(
                was.update(index as int, to),
                what,
            ) <= was.len() && 0 <= num(was, what) <= was.len() by {
                num_of(was, index as int, to, what);
                num_within(was, what);
                num_within(was.update(index as int, to), what);
            }
        }
        proof {
            num_has(was, index as int);
            assert(num(was.update(index as int, to), to) <= u32::MAX);
        }
        match from {
            Lies::Memory(size) => {
                let n = self.held[layer][size as usize];
                self.held[layer][size as usize] = n - 1;
            },
            Lies::Disk => {
                let n = self.alone[layer];
                self.alone[layer] = n - 1;
            },
            Lies::Card => {},
        }
        match to {
            Lies::Memory(size) => {
                let n = self.held[layer][size as usize];
                self.held[layer][size as usize] = n + 1;
            },
            Lies::Disk => {
                let n = self.alone[layer];
                self.alone[layer] = n + 1;
            },
            Lies::Card => {},
        }
        self.lies[layer][index] = to;
        proof {
            let (before, layers) = (old(self), layout.near.len());
            assert(self.lies[layer as int]@ =~= was.update(index as int, to));
            assert forall|l: int| 0 <= l < layers && l != layer implies (#[trigger] self.lies[l])
                == before.lies[l] && self.held[l] == before.held[l] by {}
            assert forall|l: int| 0 <= l < layers implies (#[trigger] self.lies[l]).len()
                <= u32::MAX && self.held[l].len() == layout.places.len() by {
                assert(before.lies[l].len() <= u32::MAX && before.held[l].len()
                    == layout.places.len());
            }
            assert forall|l: int, i: int|
                0 <= l < layers && 0 <= i < self.lies[l].len() implies known(
                layout,
                #[trigger] self.lies[l][i],
            ) by {
                assert(known(layout, before.lies[l][i]));
            }
            assert forall|l: int| 0 <= l < layers implies #[trigger] self.alone[l] == num(
                self.lies[l]@,
                Lies::Disk,
            ) by {
                assert(before.alone[l] == num(before.lies[l]@, Lies::Disk));
                let _ = num(was.update(index as int, to), Lies::Disk);
            }
            assert forall|l: int, s: int|
                0 <= l < layers && 0 <= s < layout.places.len() implies #[trigger] self.held[l][s]
                == num(self.lies[l]@, Lies::Memory(s as u16)) by {
                assert(before.held[l][s] == num(before.lies[l]@, Lies::Memory(s as u16)));
                let _ = num(was.update(index as int, to), Lies::Memory(s as u16));
            }
        }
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

    /// Whether a read of `layer` finds its places once `came` and `went` are where they go, or lacks no more than before.
    fn stands(&self, layout: &Layout, layer: usize, came: Goes, went: Option<Goes>) -> (yes: bool)
        requires
            layout.sound() && self.sound(*layout) && layer < layout.near.len(),
            both(*layout, self.at(), came, went),
        ensures
            yes == as_well(*layout, self.at(), after_both(self.at(), came, went), layer as int),
    {
        let mut cost = layout.cost(layer, self.lies[came.layer][came.index], came);
        proof {
            short_of(*layout, self.at(), layer as int, came);
        }
        if let Some(went) = went {
            cost += layout.cost(layer, self.lies[went.layer][went.index], went);
            proof {
                short_of(*layout, after(self.at(), came), layer as int, went);
            }
        }
        cost <= 0 || self.short(layout, layer) + cost <= 0
    }

    /// As [`Reads::stands`] , for each of the layers near `of` .
    fn near_stand(&self, layout: &Layout, of: usize, came: Goes, went: Option<Goes>) -> (yes: bool)
        requires
            layout.sound() && self.sound(*layout) && of < layout.near.len(),
            both(*layout, self.at(), came, went),
        ensures
            yes == forall|l: int|
                0 <= l < layout.near.len() && #[trigger] layout.by(of as int, l) ==> as_well(
                    *layout,
                    self.at(),
                    after_both(self.at(), came, went),
                    l,
                ),
    {
        let near = &layout.near[of];
        let ghost to = after_both(self.at(), came, went);
        let mut i: usize = 0;
        while i < near.len()
            invariant
                i <= near.len(),
                layout.sound() && self.sound(*layout) && of < layout.near.len(),
                both(*layout, self.at(), came, went),
                near == layout.near[of as int] && to == after_both(self.at(), came, went),
                forall|j: int|
                    0 <= j < i ==> as_well(*layout, self.at(), to, #[trigger] near[j] as int),
            decreases near.len() - i,
        {
            assert(layout.near[of as int][i as int] < layout.near.len());
            if !self.stands(layout, near[i], came, went) {
                assert(layout.by(of as int, near[i as int] as int));
                return false;
            }
            i += 1;
        }
        assert forall|l: int|
            0 <= l < layout.near.len() && #[trigger] layout.by(of as int, l) implies as_well(
            *layout,
            self.at(),
            to,
            l,
        ) by {
            let j = choose|j: int| 0 <= j < near.len() && near[j] == l as usize;
            assert(as_well(*layout, self.at(), to, near[j] as int));
        }
        true
    }

    /// Whether every read finds its places once `came` and `went` are where they go, or lacks no more than before.
    pub fn keeps(&self, layout: &Layout, came: Goes, went: Option<Goes>) -> (yes: bool)
        requires
            layout.sound() && self.sound(*layout) && both(*layout, self.at(), came, went),
        ensures
            yes == no_shorter(*layout, self.at(), after_both(self.at(), came, went)),
    {
        let ghost (at, to) = (self.at(), after_both(self.at(), came, went));
        proof {
            // A layer near neither is as it was.
            assert forall|l: int|
                0 <= l < layout.near.len() && !layout.by(came.layer as int, l) && (went is Some
                    ==> !layout.by(went->0.layer as int, l)) implies #[trigger] as_well(
                *layout,
                at,
                to,
                l,
            ) by {
                assert(layout.by(l, came.layer as int) == layout.by(came.layer as int, l));
                assert(layout.by(l, l));
                short_of(*layout, at, l, came);
                assert(came.layer != l);
                costs_nothing(
                    *layout,
                    l,
                    came.layer as int,
                    at[came.layer as int][came.index as int],
                    came.to,
                );
                if let Some(went) = went {
                    assert(layout.by(l, went.layer as int) == layout.by(went.layer as int, l));
                    short_of(*layout, after(at, came), l, went);
                    assert(went.layer != l);
                    let from = after(at, came)[went.layer as int][went.index as int];
                    costs_nothing(*layout, l, went.layer as int, from, went.to);
                }
            }
        }
        let yes = self.near_stand(layout, came.layer, came, went) && match went {
            Some(goes) => self.near_stand(layout, goes.layer, came, went),
            None => true,
        };
        proof {
            if yes {
                assert forall|l: int| 0 <= l < layout.near.len() implies #[trigger] short(
                    *layout,
                    to,
                    l,
                ) <= short(*layout, at, l) || short(*layout, to, l) <= 0 by {
                    assert(as_well(*layout, at, to, l));
                }
            } else {
                let l = choose|l: int| 0 <= l < layout.near.len() && !as_well(*layout, at, to, l);
                assert(short(*layout, to, l) > short(*layout, at, l));
            }
        }
        yes
    }
}

/// Whether `l` finds its places in `to` , or lacks no more than in `at` .
pub open spec fn as_well(layout: Layout, at: Seq<Seq<Lies>>, to: Seq<Seq<Lies>>, l: int) -> bool {
    short(layout, to, l) <= short(layout, at, l) || short(layout, to, l) <= 0
}

/// Whether the two are experts of those, and not the same.
pub open spec fn both(layout: Layout, at: Seq<Seq<Lies>>, came: Goes, went: Option<Goes>) -> bool {
    &&& layout.names(at, came)
    &&& went is Some ==> layout.names(at, went->0) && (went->0.layer != came.layer || went->0.index
        != came.index)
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
        Self::of(lies, Ghost::assume_new(), layout.places.len())
    }

    /// Notes where an expert lies now, as [`Reads::set`] proves it.
    pub fn note(&mut self, goes: Goes) {
        self.set(goes, Ghost::assume_new());
    }
}
