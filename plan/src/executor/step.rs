//! What a step of a plan does next, how many places of each pool are taken, and which late steps a layer goes on
//! without, decided on plain numbers: pools and the sizes of their places by their number.
//!
//! Verus proves, for any input: an expert is dropped only while its layer does not run, and copied only from where it lies
//! ( [`next`] ); no more places of a pool are taken than it has, a copy starts only with its places taken and never
//! takes one that a copy before it waits for ( [`Rooms::take`] ); and an event goes on without a late step only where
//! a device can run its expert from where that lies, and then waits for none of the expert's steps ( [`put_off`] ).
//! It takes as given that what it is told is so, that the two places of a copy are of different pools, and that each
//! place given back was taken.
use vstd::prelude::*;

verus! {

/// The places of one size that a pool has.
#[derive(Clone, Copy, Debug)]
struct Room {
    count: u32,
    /// Those that hold an expert or have one copied into them.
    taken: u32,
    /// Those that the walk so far set aside for copies that wait only for a lane.
    claimed: u32,
    /// Whether a copy earlier in the walk waits for one.
    awaited: bool,
}

/// The places of each pool by their size; the disks have none.
#[derive(Clone, Debug)]
pub struct Rooms {
    pools: Vec<Vec<Room>>,
}

/// The places of one size in a pool, by the numbers of both.
#[derive(Clone, Copy, Debug)]
pub struct At {
    pub pool: usize,
    pub size: usize,
}

/// What a step is to do, and what is so already.
#[derive(Clone, Copy, Debug)]
pub enum Asks {
    /// Copy the expert to a pool that holds it already where `there`, from one that holds it where `source`.
    Copy { there: bool, source: bool },
    /// Drop it from a pool that holds it where `there`, while its layer `runs` or not.
    Drop { there: bool, runs: bool },
}

/// What a step does next.
#[derive(Clone, Copy, Debug)]
pub enum Next {
    /// It waits for its gate.
    Gate,
    /// Nothing is left to do.
    Done,
    /// Its copy waits for its source.
    Source,
    /// Its copy starts once [`Rooms::take`] has the places for it.
    Copy,
    /// Its drop waits for the end of the run of the expert's layer.
    Running,
    Drop,
}

/// What came of a copy that asked for places.
#[derive(Clone, Copy, Debug)]
pub enum Took {
    /// It has them and starts.
    Places,
    /// It waits for one of these.
    Space(At),
    /// It waits for its lane alone.
    Lane,
}

/// When a step is due.
#[derive(Clone, Copy, Debug)]
pub struct Due {
    pub cycle: u32,
    /// Whether its moment in the cycle comes no later than that of the event that may wait for it.
    pub by: bool,
}

/// What a step that `asks` for this does next, its gate being `open` or not.
pub fn next(open: bool, asks: Asks) -> (next: Next)
    ensures
        next is Drop <==> open && asks matches Asks::Drop { there: true, runs: false },
        next is Copy <==> open && asks matches Asks::Copy { there: false, source: true },
        next is Done <==> open && match asks {
            Asks::Copy { there, .. } => there,
            Asks::Drop { there, .. } => !there,
        },
        next is Gate <==> !open,
{
    if !open {
        return Next::Gate;
    }
    match asks {
        Asks::Copy { there: true, .. } | Asks::Drop { there: false, .. } => Next::Done,
        Asks::Copy { source: false, .. } => Next::Source,
        Asks::Copy { .. } => Next::Copy,
        Asks::Drop { runs: true, .. } => Next::Running,
        Asks::Drop { .. } => Next::Drop,
    }
}

impl Due {
    /// Whether an event in `cycle` waits for the step where it falls due `later` cycles later than planned.
    pub open spec fn holds_up(self, later: int, cycle: u32) -> bool {
        self.cycle + later < cycle || self.cycle + later == cycle && self.by
    }
}

/// How many cycles later than planned the steps of an expert, those `left` to do, fall due from an event in `cycle` on, which
/// were `later` before; none where the event waits for them: only a device that `runs` the expert from where it lies can
/// do without, and the plan has to find the expert there where it moves one `planned` .
pub fn put_off(left: &[Due], later: u32, cycle: u32, runs: bool, planned: bool) -> (put: Option<
    u32,
>)
    requires
        cycle < u32::MAX,
    ensures
        put is Some <==> runs && !planned,
        put matches Some(put) ==> {
            &&& later <= put
            &&& forall|i: int|
                0 <= i < left.len() ==> !(#[trigger] left[i]).holds_up(
                    put as int,
                    cycle,
                )
                // No later than it has to be.
            &&& put == later || exists|i: int|
                0 <= i < left.len() && (#[trigger] left[i]).holds_up(put - 1, cycle)
        },
{
    if !runs || planned {
        return None;
    }
    let mut put = later;
    let mut i: usize = 0;
    while i < left.len()
        invariant
            i <= left.len(),
            cycle < u32::MAX,
            later <= put,
            forall|j: int| 0 <= j < i ==> !(#[trigger] left[j]).holds_up(put as int, cycle),
            put == later || exists|j: int|
                0 <= j < i && (#[trigger] left[j]).holds_up(put - 1, cycle),
        decreases left.len() - i,
    {
        let due = left[i];
        if due.cycle <= cycle {
            let needs = cycle - due.cycle + if due.by {
                1
            } else {
                0
            };
            if needs > put {
                assert(left[i as int].holds_up(needs - 1, cycle));
                put = needs;
            }
        }
        i += 1;
    }
    Some(put)
}

impl Room {
    spec fn sound(self) -> bool {
        self.taken + self.claimed <= self.count
    }

    spec fn is_free(self) -> bool {
        !self.awaited && self.taken + self.claimed < self.count
    }

    /// Whether one of its places is for the copy the walk is at.
    fn free(&self) -> (free: bool)
        requires
            self.sound(),
        ensures
            free == self.is_free(),
    {
        !self.awaited && self.taken + self.claimed < self.count
    }
}

impl Rooms {
    /// **No more places are taken than there are.**
    pub closed spec fn sound(self) -> bool {
        forall|pool: int, size: int|
            0 <= pool < self.pools.len() && 0 <= size < self.pools[pool].len() ==> (
            #[trigger] self.pools[pool][size]).sound()
    }

    pub closed spec fn has(self, at: At) -> bool {
        at.pool < self.pools.len() && at.size < self.pools[at.pool as int].len()
    }

    closed spec fn at(self, at: At) -> Room {
        self.pools[at.pool as int][at.size as int]
    }

    pub closed spec fn count(self, at: At) -> int {
        self.at(at).count as int
    }

    pub closed spec fn takes(self, at: At) -> int {
        self.at(at).taken as int
    }

    /// Whether one of the places is for the copy the walk is at.
    pub closed spec fn free(self, at: At) -> bool {
        self.at(at).is_free()
    }

    /// Whether a copy earlier in the walk waits for one.
    pub closed spec fn awaited(self, at: At) -> bool {
        self.at(at).awaited
    }

    /// Whether these have the places that `other` has.
    pub open spec fn same(self, other: Self) -> bool {
        forall|at: At| #[trigger]
            self.has(at) == other.has(at) && (self.has(at) ==> self.count(at) == other.count(at))
    }

    pub proof fn never_more_than_there_are(self, at: At)
        requires
            self.sound() && self.has(at),
        ensures
            0 <= self.takes(at) <= self.count(at),
    {
        assert(self.pools[at.pool as int][at.size as int].sound());
    }

    /// Those of pools with `counts` places of each size, of which `held` of each hold an expert; the number of a pool
    /// that they do not fit otherwise.
    pub fn new(counts: &[Vec<u32>], held: &[Vec<u32>]) -> (rooms: Result<Self, usize>)
        requires
            counts.len() == held.len(),
            forall|pool: int|
                0 <= pool < counts.len() ==> (#[trigger] counts[pool]).len() == held[pool].len(),
        ensures
            rooms matches Ok(rooms) ==> rooms.sound() && forall|at: At| #[trigger]
                rooms.has(at) ==> rooms.count(at) == counts[at.pool as int][at.size as int]
                    && rooms.takes(at) == held[at.pool as int][at.size as int],
    {
        let mut pools: Vec<Vec<Room>> = Vec::with_capacity(counts.len());
        while pools.len() < counts.len()
            invariant
                pools.len() <= counts.len() == held.len(),
                forall|pool: int|
                    0 <= pool < counts.len() ==> (#[trigger] counts[pool]).len()
                        == held[pool].len(),
                forall|pool: int|
                    0 <= pool < pools.len() ==> (#[trigger] pools[pool]).len()
                        == counts[pool].len(),
                forall|pool: int, size: int|
                    0 <= pool < pools.len() && 0 <= size < pools[pool].len() ==> {
                        let room = #[trigger] pools[pool][size];
                        room.sound() && room.count == counts[pool][size] && room.taken
                            == held[pool][size]
                    },
            decreases counts.len() - pools.len(),
        {
            let pool = pools.len();
            let (all, taken) = (&counts[pool], &held[pool]);
            assert(counts[pool as int].len() == held[pool as int].len());
            let mut rooms: Vec<Room> = Vec::with_capacity(all.len());
            while rooms.len() < all.len()
                invariant
                    rooms.len() <= all.len() == taken.len(),
                    forall|size: int|
                        0 <= size < rooms.len() ==> {
                            let room = #[trigger] rooms[size];
                            room.sound() && room.count == all[size] && room.taken == taken[size]
                        },
                decreases all.len() - rooms.len(),
            {
                let size = rooms.len();
                let (count, taken) = (all[size], taken[size]);
                if taken > count {
                    return Err(pool);
                }
                rooms.push(Room { count, taken, claimed: 0, awaited: false });
            }
            pools.push(rooms);
        }
        Ok(Self { pools })
    }

    /// Begins a walk, before which no copy claims a place or waits for one.
    pub fn begin(&mut self)
        requires
            old(self).sound(),
        ensures
            final(self).sound() && final(self).same(*old(self)),
            forall|at: At| #[trigger]
                final(self).has(at) ==> final(self).takes(at) == old(self).takes(at)
                    && !final(self).awaited(at),
    {
        let ghost was = *self;
        let mut pool: usize = 0;
        while pool < self.pools.len()
            invariant
                pool <= self.pools.len() == was.pools.len(),
                was.sound(),
                forall|p: int|
                    0 <= p < was.pools.len() ==> (#[trigger] self.pools[p]).len()
                        == was.pools[p].len(),
                forall|p: int, s: int|
                    0 <= p < was.pools.len() && 0 <= s < was.pools[p].len() ==> {
                        let room = #[trigger] self.pools[p][s];
                        room.sound() && room.count == was.pools[p][s].count && room.taken
                            == was.pools[p][s].taken && (p < pool ==> !room.awaited)
                    },
            decreases self.pools.len() - pool,
        {
            let mut size: usize = 0;
            while size < self.pools[pool].len()
                invariant
                    pool < self.pools.len() == was.pools.len(),
                    size <= self.pools[pool as int].len(),
                    was.sound(),
                    forall|p: int|
                        0 <= p < was.pools.len() ==> (#[trigger] self.pools[p]).len()
                            == was.pools[p].len(),
                    forall|p: int, s: int|
                        0 <= p < was.pools.len() && 0 <= s < was.pools[p].len() ==> {
                            let room = #[trigger] self.pools[p][s];
                            room.sound() && room.count == was.pools[p][s].count && room.taken
                                == was.pools[p][s].taken && (p < pool || p == pool && s < size
                                ==> !room.awaited)
                        },
                decreases self.pools[pool as int].len() - size,
            {
                let room = self.pools[pool][size];
                self.pools[pool][size] = Room { claimed: 0, awaited: false, ..room };
                size += 1;
            }
            pool += 1;
        }
    }

    /// Takes the places a copy `needs` at once, where all are free and its lane `runs` it. Otherwise it claims those
    /// that are free, and is the next to get the first that is not.
    pub fn take(&mut self, needs: [Option<At>; 2], runs: bool) -> (took: Took)
        requires
            old(self).sound(),
            forall|i: int|
                0 <= i < 2 && (#[trigger] needs[i]) is Some ==> old(self).has(needs[i]->0),
            needs[0] is Some && needs[1] is Some ==> needs[0]->0.pool != needs[1]->0.pool,
        ensures
            final(self).sound() && final(self).same(*old(self)),
            took is Places ==> runs && forall|i: int|
                0 <= i < 2 && (#[trigger] needs[i]) is Some ==> old(self).free(needs[i]->0),
            forall|at: At|
             #[trigger]
            // One that waits keeps its turn until the next walk.

                final(self).has(at) ==> final(self).takes(at) == old(self).takes(at)
                    + if took is Places && (needs[0] == Some(at) || needs[1] == Some(at)) {
                    1int
                } else {
                    0
                } && (old(self).awaited(at) ==> final(self).awaited(at)),
            took matches Took::Space(at) ==> final(self).awaited(at) && !old(self).free(at) && (
            needs[0] == Some(at) || needs[1] == Some(at)),
    {
        assert(needs[0] is Some ==> self.has(needs[0]->0));
        assert(needs[1] is Some ==> self.has(needs[1]->0));
        match needs[0] {
            Some(at) if !self.is_free(at) => {
                self.await_one(at);
                return Took::Space(at);
            },
            _ => {},
        }
        match needs[1] {
            Some(at) if !self.is_free(at) => {
                self.await_one(at);
                assert(needs[0] is Some ==> self.has(needs[0]->0));
                self.claim(needs[0]);
                assert(self.has(at));
                return Took::Space(at);
            },
            _ => {},
        }
        if !runs {
            self.claim(needs[0]);
            assert(needs[1] is Some ==> self.has(needs[1]->0));
            self.claim(needs[1]);
            return Took::Lane;
        }
        self.enter(needs[0]);
        assert(needs[1] is Some ==> self.has(needs[1]->0));
        self.enter(needs[1]);
        Took::Places
    }

    /// Frees one of the places `at`; gives whether a copy of the walk waits for one.
    pub fn leave(&mut self, at: At) -> (awaited: bool)
        requires
            old(self).sound() && old(self).has(at) && old(self).takes(at) > 0,
        ensures
            final(self).sound() && final(self).same(*old(self)),
            awaited == old(self).awaited(at),
            forall|other: At| #[trigger]
                final(self).has(other) ==> final(self).takes(other) == old(self).takes(other)
                    - if other == at {
                    1int
                } else {
                    0
                },
    {
        let room = self.pools[at.pool][at.size];
        assert(room.sound());
        self.pools[at.pool][at.size] = Room { taken: room.taken - 1, ..room };
        room.awaited
    }

    /// How many of the places `at` hold an expert or have one copied into them.
    pub fn taken(&self, at: At) -> (taken: u32)
        requires
            self.has(at),
        ensures
            taken == self.takes(at),
    {
        self.pools[at.pool][at.size].taken
    }

    fn is_free(&self, at: At) -> (free: bool)
        requires
            self.sound() && self.has(at),
        ensures
            free == self.free(at),
    {
        self.pools[at.pool][at.size].free()
    }

    /// Whether all is as in `before` , but for the places `at` , of which there are as many.
    closed spec fn but_for(self, before: Self, at: At) -> bool {
        &&& self.sound() && self.same(before)
        &&& forall|other: At| #[trigger]
            self.has(other) && (other.pool != at.pool || other.size != at.size) ==> self.at(other)
                == before.at(other)
    }

    /// Has a copy wait for one of the places `at` .
    fn await_one(&mut self, at: At)
        requires
            old(self).sound() && old(self).has(at),
        ensures
            final(self).but_for(*old(self), at),
            final(self).at(at) == (Room { awaited: true, ..old(self).at(at) }),
    {
        let room = self.pools[at.pool][at.size];
        assert(room.sound());
        self.pools[at.pool][at.size] = Room { awaited: true, ..room };
    }

    /// Sets a place aside from the copies later in the walk.
    fn claim(&mut self, at: Option<At>)
        requires
            old(self).sound(),
            at matches Some(at) ==> old(self).has(at) && old(self).free(at),
        ensures
            at is None ==> *final(self) == *old(self),
            at matches Some(at) ==> {
                let was = old(self).at(at);
                final(self).but_for(*old(self), at) && final(self).at(at) == (Room {
                    claimed: (was.claimed + 1) as u32,
                    ..was
                })
            },
    {
        if let Some(at) = at {
            let room = self.pools[at.pool][at.size];
            assert(room.sound());
            self.pools[at.pool][at.size] = Room { claimed: room.claimed + 1, ..room };
        }
    }

    /// Takes a place for a copy that starts.
    fn enter(&mut self, at: Option<At>)
        requires
            old(self).sound(),
            at matches Some(at) ==> old(self).has(at) && old(self).free(at),
        ensures
            at is None ==> *final(self) == *old(self),
            at matches Some(at) ==> {
                let was = old(self).at(at);
                final(self).but_for(*old(self), at) && final(self).at(at) == (Room {
                    taken: (was.taken + 1) as u32,
                    ..was
                })
            },
    {
        if let Some(at) = at {
            let room = self.pools[at.pool][at.size];
            assert(room.sound());
            self.pools[at.pool][at.size] = Room { taken: room.taken + 1, ..room };
        }
    }
}

} // verus!
