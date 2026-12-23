//! What a step of a plan does next, and how many places of each pool are taken, decided on plain numbers: pools and
//! the sizes of their places by their number.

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Took {
    /// It has them and starts.
    Places,
    /// It waits for one of these.
    Space(At),
    /// It waits for its lane alone.
    Lane,
}

/// What a step that `asks` for this does next, its gate being `open` or not.
pub fn next(open: bool, asks: Asks) -> Next {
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

impl Room {
    /// Whether one of its places is for the copy the walk is at.
    fn free(&self) -> bool {
        !self.awaited && self.taken + self.claimed < self.count
    }
}

impl Rooms {
    /// Those of pools with `counts` places of each size, of which `held` of each hold an expert; the number of a pool
    /// that they do not fit otherwise.
    pub fn new(counts: &[Vec<u32>], held: &[Vec<u32>]) -> Result<Self, usize> {
        let mut pools = Vec::with_capacity(counts.len());
        for (pool, counts) in counts.iter().enumerate() {
            let mut rooms = Vec::with_capacity(counts.len());
            for (size, &count) in counts.iter().enumerate() {
                let taken = held[pool][size];
                if taken > count {
                    return Err(pool);
                }
                rooms.push(Room {
                    count,
                    taken,
                    claimed: 0,
                    awaited: false,
                });
            }
            pools.push(rooms);
        }
        Ok(Self { pools })
    }

    /// Begins a walk, before which no copy claims a place or waits for one.
    pub fn begin(&mut self) {
        for room in self.pools.iter_mut().flatten() {
            (room.claimed, room.awaited) = (0, false);
        }
    }

    /// Takes the places a copy `needs` at once, where all are free and its lane `runs` it. Otherwise it claims those
    /// that are free, and is the next to get the first that is not.
    pub fn take(&mut self, needs: [Option<At>; 2], runs: bool) -> Took {
        if let Some(at) = needs[0]
            && !self.room(at).free()
        {
            self.room(at).awaited = true;
            return Took::Space(at);
        }
        if let Some(at) = needs[1]
            && !self.room(at).free()
        {
            self.room(at).awaited = true;
            self.claim(needs[0]);
            return Took::Space(at);
        }
        if !runs {
            self.claim(needs[0]);
            self.claim(needs[1]);
            return Took::Lane;
        }
        for at in needs.into_iter().flatten() {
            self.room(at).taken += 1;
        }
        Took::Places
    }

    /// Frees one of the places `at`; gives whether a copy of the walk waits for one.
    pub fn leave(&mut self, at: At) -> bool {
        let room = self.room(at);
        room.taken -= 1;
        room.awaited
    }

    /// How many of the places `at` hold an expert or have one copied into them.
    pub fn taken(&self, At { pool, size }: At) -> u32 {
        self.pools[pool][size].taken
    }

    /// Sets a place aside from the copies later in the walk.
    fn claim(&mut self, at: Option<At>) {
        if let Some(at) = at {
            self.room(at).claimed += 1;
        }
    }

    fn room(&mut self, At { pool, size }: At) -> &mut Room {
        &mut self.pools[pool][size]
    }
}
