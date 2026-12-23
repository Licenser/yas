//! Whether a layer could wait for ever for a move of a transition, decided on plain numbers before that is taken:
//! the places of each size in each pool, and the moments in the order they come.
//!
//! Verus proves ( [`Board::held_up`] ), for any transition and any order in which its copies end: where it finds none, no
//! layer waits once every copy that started has ended and none can start. It takes as given that every copy that
//! started ends, that the numbers are those of the transition, and that a copy starts wherever a place is left
//! beside those for the waiting copies before it, and only there ( [`Board::starts`] , [`Board::stuck`] ).
use vstd::prelude::*;

verus! {

/// A step of an entry.
#[derive(Clone, Copy, Debug)]
pub struct Move {
    /// The places one of which its copy takes, if it makes one.
    pub takes: Option<usize>,
    /// Those one of which its drop frees, if it makes one.
    pub frees: Option<usize>,
    /// Whether its copy finds the expert at its source.
    pub ready: bool,
    /// The moment after which it may start; the first is 0.
    pub gate: u64,
    /// The moment that waits for it, if one does.
    pub due: Option<u64>,
}

/// A transition before its first step.
#[derive(Clone, Debug)]
pub struct Board {
    /// How many places there are, of each size in each pool.
    pub count: Vec<u32>,
    /// How many of them hold an expert.
    pub held: Vec<u32>,
    /// The steps of each entry, in the planner's order.
    pub entries: Vec<Vec<Move>>,
}

/// How far a transition is.
#[cfg(verus_only)]
pub ghost struct State {
    /// How many steps of each entry began.
    pub began: Seq<int>,
    /// Whether the last of those is a copy that runs.
    pub runs: Seq<bool>,
}

/// The sum of the first `n` of `f` .
pub open spec fn sum(f: spec_fn(int) -> int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum(f, n - 1) + f(n - 1)
    }
}

/// How many of the first `n` of `steps` take a place `k` .
pub open spec fn into(steps: Seq<Move>, k: usize, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        into(steps, k, n - 1) + one(steps[n - 1].takes == Some(k))
    }
}

/// How many of them free one.
pub open spec fn out(steps: Seq<Move>, k: usize, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        out(steps, k, n - 1) + one(steps[n - 1].frees == Some(k))
    }
}

pub open spec fn one(is: bool) -> int {
    if is {
        1
    } else {
        0
    }
}

/// Whether the first of `steps` asks for a place `k` from the first moment on.
pub open spec fn asks(steps: Seq<Move>, k: usize) -> bool {
    steps.len() > 0 && steps[0].takes == Some(k) && steps[0].ready && steps[0].gate == 0
}

/// Whether no other of `steps` takes one.
pub open spec fn only_asks(steps: Seq<Move>, k: usize) -> bool {
    forall|s: int|
        0 <= s < steps.len() && (#[trigger] steps[s]).takes == Some(k) ==> s == 0 && asks(steps, k)
}

impl Board {
    pub open spec fn steps(self, i: int) -> Seq<Move> {
        self.entries[i]@
    }

    pub open spec fn len(self) -> int {
        self.entries.len() as int
    }

    pub open spec fn sound(self) -> bool {
        &&& self.count.len() == self.held.len()
        &&& forall|i: int, s: int|
            0 <= i < self.len() && 0 <= s < self.steps(i).len() ==> {
                let step = #[trigger] self.steps(i)[s];
                &&& step.takes matches Some(k) ==> k < self.count.len() && step.frees is None
                &&& step.frees matches Some(k) ==> k < self.count.len()
            }
    }

    /// How many places `k` are taken where so many steps of each entry began.
    pub open spec fn taken(self, began: Seq<int>, k: usize) -> int {
        self.held[k as int] + sum(self.net(began, k), self.len())
    }

    pub open spec fn net(self, began: Seq<int>, k: usize) -> spec_fn(int) -> int {
        |i: int| into(self.steps(i), k, began[i]) - out(self.steps(i), k, began[i])
    }

    /// Whether an entry waits with its first step for a place `k` .
    pub open spec fn asking(self, began: Seq<int>, k: usize) -> spec_fn(int) -> int {
        |i: int| one(began[i] == 0 && asks(self.steps(i), k))
    }

    /// The next step of an entry that is not done.
    pub open spec fn at(self, state: State, i: int) -> Move {
        self.steps(i)[state.began[i]]
    }

    pub open spec fn is_state(self, state: State) -> bool {
        &&& state.began.len() == self.len() && state.runs.len() == self.len()
        &&& forall|i: int|
            0 <= i < self.len() ==> 0 <= #[trigger] state.began[i] <= self.steps(i).len()
    }

    pub open spec fn begins(self) -> State {
        State {
            began: Seq::new(self.entries.len() as nat, |i: int| 0),
            runs: Seq::new(self.entries.len() as nat, |i: int| false),
        }
    }

    /// Whether the next step of entry `i` can start: a copy leaves a place to each of those before it that ask for one
    /// from the first moment on.
    pub open spec fn starts(self, state: State, i: int) -> bool {
        &&& 0 <= i < self.len() && !state.runs[i] && state.began[i] < self.steps(i).len()
        &&& self.at(state, i).takes matches Some(k) ==> self.taken(state.began, k) + sum(
            self.asking(state.began, k),
            i,
        ) < self.count[k as int]
    }

    /// Whether `next` comes after `state` : a step of an entry starts or its copy ends.
    pub open spec fn follows(self, state: State, next: State) -> bool {
        exists|i: int|
            {
                ||| #[trigger] self.starts(state, i) && next == (State {
                    began: state.began.update(i, state.began[i] + 1),
                    runs: state.runs.update(i, self.at(state, i).takes is Some),
                })
                ||| 0 <= i < self.len() && state.runs[i] && next == (State {
                    began: state.began,
                    runs: state.runs.update(i, false),
                })
            }
    }

    /// Whether the transition can be as far as `state` , by the states of `path` .
    pub open spec fn leads(self, path: Seq<State>, state: State) -> bool {
        &&& path.len() > 0 && path[0] == self.begins() && path.last() == state
        &&& forall|n: int| 0 < n < path.len() ==> self.follows(path[n - 1], #[trigger] path[n])
    }

    pub open spec fn reaches(self, state: State) -> bool {
        exists|path: Seq<State>| self.leads(path, state)
    }

    /// Whether an entry waits with its next step for a place `k` .
    pub open spec fn waiting(self, state: State, k: usize) -> spec_fn(int) -> int {
        |i: int| one(state.began[i] < self.steps(i).len() && self.at(state, i).takes == Some(k))
    }

    /// Whether nothing goes on before moment `now` : no copy runs, and each step that could start is a copy without a
    /// place, all taken or for waiting copies before it.
    pub open spec fn stuck(self, state: State, now: u64) -> bool {
        &&& forall|i: int| 0 <= i < self.len() ==> !#[trigger] state.runs[i]
        &&& forall|i: int|
            0 <= i < self.len() && #[trigger] state.began[i] < self.steps(i).len() ==> {
                let step = self.at(state, i);
                step.gate < now && step.ready ==> {
                    &&& step.takes is Some
                    &&& self.taken(state.began, step.takes->0) + sum(
                        self.waiting(state, step.takes->0),
                        i,
                    ) >= self.count[step.takes->0 as int]
                }
            }
    }

    /// Whether so many steps of each entry are done wherever nothing goes on before `now` .
    pub open spec fn surely(self, done: Seq<usize>, now: u64) -> bool {
        forall|state: State, i: int| #[trigger]
            self.reaches(state) && self.stuck(state, now) && 0 <= i < self.len() ==> done[i]
                <= #[trigger] state.began[i]
    }

    /// Whether no layer waits for step `s` of entry `i` where nothing goes on.
    pub open spec fn never_waits(self, i: int, s: int) -> bool {
        self.steps(i)[s].due matches Some(due) ==> forall|state: State, now: u64|
            #![trigger self.reaches(state), self.stuck(state, now)]
            self.reaches(state) && self.stuck(state, now) && due <= now ==> s < state.began[i]
    }

    /// Whether the entries up to `i` take places `k` with their first steps alone, asking from the first moment on.
    pub open spec fn in_turn(self, i: int, k: usize) -> bool {
        forall|j: int| 0 <= j <= i ==> only_asks(#[trigger] self.steps(j), k)
    }

    /// How many copies into places `k` an entry has.
    pub open spec fn all(self, k: usize) -> spec_fn(int) -> int {
        |i: int| into(self.steps(i), k, self.steps(i).len() as int)
    }

    pub open spec fn freed(self, done: Seq<usize>, k: usize) -> spec_fn(int) -> int {
        |i: int| out(self.steps(i), k, done[i] as int)
    }

    /// Whether a later entry took one of the places `k` only while places were left for all that ask before it.
    pub open spec fn fair(self, state: State, i: int, k: usize) -> bool {
        self.in_turn(i, k) && asks(self.steps(i), k) && state.began[i] == 0 ==> {
            ||| self.taken(state.began, k) + sum(self.asking(state.began, k), i + 1)
                <= self.count[k as int]
            ||| forall|j: int|
                i < j < self.len() ==> into(#[trigger] self.steps(j), k, state.began[j]) == 0
        }
    }
}

proof fn no_more(f: spec_fn(int) -> int, g: spec_fn(int) -> int, n: int)
    requires
        forall|i: int| 0 <= i < n ==> #[trigger] f(i) <= g(i),
    ensures
        sum(f, n) <= sum(g, n),
    decreases n,
{
    if n > 0 {
        no_more(f, g, n - 1);
    }
}

/// Sums that differ in the one at `at` alone.
proof fn but_one(f: spec_fn(int) -> int, g: spec_fn(int) -> int, at: int, n: int)
    requires
        0 <= at,
        forall|i: int| 0 <= i < n && i != at ==> #[trigger] f(i) == g(i),
    ensures
        sum(g, n) == sum(f, n) + if at < n {
            g(at) - f(at)
        } else {
            0
        },
    decreases n,
{
    if n > 0 {
        but_one(f, g, at, n - 1);
    }
}

proof fn both(f: spec_fn(int) -> int, g: spec_fn(int) -> int, n: int)
    ensures
        sum(|i: int| f(i) + g(i), n) == sum(f, n) + sum(g, n),
    decreases n,
{
    if n > 0 {
        both(f, g, n - 1);
    }
}

/// A sum whose summands from `m` on are none.
proof fn cut(f: spec_fn(int) -> int, m: int, n: int)
    requires
        0 <= m <= n,
        forall|i: int| m <= i < n ==> #[trigger] f(i) == 0,
    ensures
        sum(f, n) == sum(f, m),
    decreases n - m,
{
    if m < n {
        cut(f, m, n - 1);
    }
}

proof fn grows(f: spec_fn(int) -> int, m: int, n: int)
    requires
        0 <= m <= n,
        forall|i: int| 0 <= i < n ==> #[trigger] f(i) >= 0,
    ensures
        0 <= sum(f, m) <= sum(f, n),
    decreases n,
{
    if m < n {
        grows(f, m, n - 1);
    } else if n > 0 {
        grows(f, n - 1, n - 1);
    }
}

proof fn counts(steps: Seq<Move>, k: usize, m: int, n: int)
    requires
        0 <= m <= n <= steps.len(),
    ensures
        0 <= into(steps, k, m) <= into(steps, k, n),
        0 <= out(steps, k, m) <= out(steps, k, n),
        m < n && steps[m].takes == Some(k) ==> into(steps, k, m) < into(steps, k, n),
    decreases n,
{
    if m < n {
        counts(steps, k, m, n - 1);
        if m == n - 1 {
            counts(steps, k, m, m);
        }
    } else if n > 0 {
        counts(steps, k, n - 1, n - 1);
    }
}

/// Every place taken in turn stays so by one more step.
proof fn stays_fair(board: Board, state: State, next: State, i: int, k: usize)
    requires
        board.sound() && board.is_state(state) && board.follows(state, next),
        0 <= i < board.len() && k < board.count.len(),
        board.fair(state, i, k),
    ensures
        board.is_state(next) && board.fair(next, i, k),
{
    let by = choose|by: int|
        {
            ||| #[trigger] board.starts(state, by) && next == (State {
                began: state.began.update(by, state.began[by] + 1),
                runs: state.runs.update(by, board.at(state, by).takes is Some),
            })
            ||| 0 <= by < board.len() && state.runs[by] && next == (State {
                began: state.began,
                runs: state.runs.update(by, false),
            })
        };
    if next.began != state.began && board.in_turn(i, k) && asks(board.steps(i), k) && next.began[i]
        == 0 {
        let step = board.at(state, by);
        let steps = board.steps(by);
        assert(step == steps[state.began[by]]);
        assert(by != i);
        but_one(board.net(state.began, k), board.net(next.began, k), by, board.len());
        but_one(board.asking(state.began, k), board.asking(next.began, k), by, i + 1);
        assert(into(steps, k, next.began[by]) == into(steps, k, state.began[by]) + one(
            step.takes == Some(k),
        ));
        assert(out(steps, k, next.began[by]) == out(steps, k, state.began[by]) + one(
            step.frees == Some(k),
        ));
        if step.takes == Some(k) {
            if by < i {
                assert(only_asks(board.steps(by), k));
            } else {
                grows(board.asking(state.began, k), i + 1, by);
            }
        }
        if forall|j: int|
            i < j < board.len() ==> into(#[trigger] board.steps(j), k, state.began[j]) == 0 {
            if step.takes != Some(k) || by < i {
                assert forall|j: int| i < j < board.len() implies into(
                    #[trigger] board.steps(j),
                    k,
                    next.began[j],
                ) == 0 by {}
            }
        }
    }
}

proof fn is_fair(board: Board, path: Seq<State>, state: State, i: int, k: usize)
    requires
        board.sound() && board.leads(path, state) && 0 <= i < board.len() && k < board.count.len(),
    ensures
        board.is_state(state) && board.fair(state, i, k),
    decreases path.len(),
{
    if path.len() == 1 {
        assert(state == board.begins());
    } else {
        let before = path.drop_last();
        assert(board.leads(before, before.last())) by {
            assert forall|n: int| 0 < n < before.len() implies board.follows(
                before[n - 1],
                #[trigger] before[n],
            ) by {
                assert(board.follows(path[n - 1], path[n]));
            }
        }
        is_fair(board, before, before.last(), i, k);
        assert(board.follows(path[path.len() - 2], path[path.len() - 1]));
        stays_fair(board, before.last(), state, i, k);
    }
}

/// A copy with a place left beside all copies that may come before it is done wherever nothing goes on.
proof fn finds_a_place(board: Board, done: Seq<usize>, now: u64, i: int, others: int)
    requires
        board.sound() && done.len() == board.len() && board.surely(done, now),
        0 <= i < board.len() && done[i] < board.steps(i).len() <= usize::MAX,
        forall|j: int| 0 <= j < board.len() ==> #[trigger] done[j] <= board.steps(j).len(),
        ({
            let step = board.steps(i)[done[i] as int];
            &&& step.gate < now && step.ready
            &&& step.takes matches Some(k) ==> {
                &&& board.held[k as int] + others < board.count[k as int] + sum(
                    board.freed(done, k),
                    board.len(),
                )
                &&& others == sum(board.all(k), board.len()) - 1 || board.in_turn(i, k) && others
                    == sum(board.all(k), i)
            }
        }),
    ensures
        board.surely(done.update(i, (done[i] + 1) as usize), now),
{
    let more = done.update(i, (done[i] + 1) as usize);
    assert forall|state: State, j: int| #[trigger]
        board.reaches(state) && board.stuck(state, now) && 0 <= j < board.len() implies more[j]
        <= #[trigger] state.began[j] by {
        assert(done[j] <= state.began[j]);
        assert(done[i] <= state.began[i]);
        if j == i && state.began[i] == done[i] {
            let path = choose|path: Seq<State>| board.leads(path, state);
            let step = board.at(state, i);
            assert(step.takes is Some);
            let k = step.takes->0;
            assert(board.steps(i)[done[i] as int].takes == Some(k));
            is_fair(board, path, state, i, k);
            let n = board.len();
            let (net, waiting) = (board.net(state.began, k), board.waiting(state, k));
            let (all, freed) = (board.all(k), board.freed(done, k));
            assert forall|j: int| 0 <= j < n implies {
                &&& #[trigger] net(j) + waiting(j) + freed(j) <= all(j)
                &&& freed(j) >= 0 && all(j) >= 0 && waiting(j) >= 0
            } by {
                assert(done[j] <= state.began[j]);
                counts(board.steps(j), k, state.began[j], board.steps(j).len() as int);
                counts(board.steps(j), k, done[j] as int, state.began[j]);
            }
            // What is taken and waits before this copy, beside what the entries after it took.
            let before = |j: int|
                if j < i {
                    waiting(j)
                } else {
                    0
                };
            cut(before, i, n);
            no_more(waiting, before, i);
            no_more(before, waiting, i);
            let most = |j: int| net(j) + before(j);
            both(net, before, n);
            assert(sum(most, n) == sum(net, n) + sum(waiting, i));
            let here = |j: int| most(j) + freed(j);
            both(most, freed, n);
            if board.in_turn(i, k) && others == sum(all, i) {
                assert(only_asks(board.steps(i), k));
                assert(board.steps(i)[done[i] as int].takes == Some(k));
                assert(state.began[i] == 0);
                let asking = board.asking(state.began, k);
                assert forall|j: int| 0 <= j < i implies #[trigger] waiting(j) <= asking(j) by {
                    assert(only_asks(board.steps(j), k));
                }
                no_more(waiting, asking, i);
                assert(sum(asking, i + 1) == sum(asking, i) + 1);
                let its = |j: int|
                    if j < i {
                        all(j)
                    } else {
                        0
                    };
                assert forall|j: int| 0 <= j < n implies #[trigger] here(j) <= its(j) by {
                    assert(net(j) + waiting(j) + freed(j) <= all(j));
                    assert(done[j] <= state.began[j]);
                    counts(board.steps(j), k, done[j] as int, state.began[j]);
                    if j == i {
                        assert(into(board.steps(i), k, 0) == 0);
                    } else if j > i {
                        assert(into(board.steps(j), k, state.began[j]) == 0);
                    }
                }
                no_more(here, its, n);
                cut(its, i, n);
                no_more(its, all, i);
            } else {
                let its = |j: int|
                    if j == i {
                        all(j) - 1
                    } else {
                        all(j)
                    };
                assert forall|j: int| 0 <= j < n implies #[trigger] here(j) <= its(j) by {
                    assert(net(j) + waiting(j) + freed(j) <= all(j));
                    assert(waiting(i) == 1);
                }
                no_more(here, its, n);
                but_one(all, its, i, n);
            }
            assert(false);
        }
    }
}

proof fn one_more(board: Board, done: Seq<usize>, i: int, k: usize)
    requires
        done.len() == board.len() && 0 <= i < board.len() && done[i] < board.steps(i).len()
            <= usize::MAX,
    ensures
        sum(board.freed(done.update(i, (done[i] + 1) as usize), k), board.len()) == sum(
            board.freed(done, k),
            board.len(),
        ) + one(board.steps(i)[done[i] as int].frees == Some(k)),
{
    but_one(
        board.freed(done, k),
        board.freed(done.update(i, (done[i] + 1) as usize), k),
        i,
        board.len(),
    );
}

/// Whether `soonest` is no later than `due` .
spec fn by(soonest: Option<(u64, usize)>, due: u64) -> bool {
    soonest matches Some((now, _)) && now <= due
}

/// How many steps of the entries are not done.
spec fn left_of(board: Board, done: Seq<usize>) -> int {
    sum(|i: int| board.steps(i).len() - done[i], board.len())
}

proof fn is_state(board: Board, path: Seq<State>, state: State)
    requires
        board.leads(path, state),
    ensures
        board.is_state(state),
    decreases path.len(),
{
    if path.len() > 1 {
        let before = path.drop_last();
        assert forall|n: int| 0 < n < before.len() implies board.follows(
            before[n - 1],
            #[trigger] before[n],
        ) by {
            assert(board.follows(path[n - 1], path[n]));
        }
        is_state(board, before, before.last());
        assert(board.follows(path[path.len() - 2], path[path.len() - 1]));
    }
}

proof fn not_below_none(board: Board, done: Seq<usize>)
    requires
        forall|i: int| 0 <= i < board.len() ==> #[trigger] done[i] <= board.steps(i).len(),
    ensures
        left_of(board, done) >= 0,
{
    grows(|i: int| board.steps(i).len() - done[i], 0, board.len());
}

/// What is known goes on with the next step of entry `i` , as [`finds_a_place`] tells.
proof fn knows_more(
    board: Board,
    done: Seq<usize>,
    free: Seq<u32>,
    freed: Seq<u32>,
    now: u64,
    i: int,
    others: int,
)
    requires
        board.knows(done, free, now) && board.none_before(done, now),
        0 <= i < board.len() && done[i] < board.steps(i).len() <= usize::MAX,
        ({
            let step = board.steps(i)[done[i] as int];
            &&& step.gate < now && step.ready
            &&& step.takes matches Some(k) ==> {
                &&& board.held[k as int] + others < board.count[k as int] + free[k as int]
                &&& others == sum(board.all(k), board.len()) - 1 || board.in_turn(i, k) && others
                    == sum(board.all(k), i)
            }
            &&& freed.len() == free.len()
            &&& forall|k: usize|
                k < free.len() ==> #[trigger] freed[k as int] == free[k as int] + one(
                    step.frees == Some(k),
                )
        }),
    ensures
        ({
            let more = done.update(i, (done[i] + 1) as usize);
            &&& board.knows(more, freed, now) && board.none_before(more, now)
            &&& left_of(board, more) == left_of(board, done) - 1
        }),
{
    let more = done.update(i, (done[i] + 1) as usize);
    let step = board.steps(i)[done[i] as int];
    finds_a_place(board, done, now, i, others);
    assert forall|k: usize| k < freed.len() implies #[trigger] freed[k as int] == sum(
        board.freed(more, k),
        board.len(),
    ) by {
        assert(free[k as int] == sum(board.freed(done, k), board.len()));
        one_more(board, done, i, k);
    }
    but_one(
        |j: int| board.steps(j).len() - done[j],
        |j: int| board.steps(j).len() - more[j],
        i,
        board.len(),
    );
    assert forall|j: int, t: int|
        0 <= j < board.len() && 0 <= t < more[j] implies #[trigger] board.never_waits(j, t) by {
        if j == i && t == done[i] {
            if let Some(due) = step.due {
                assert forall|state: State, later: u64|
                    #![trigger board.reaches(state), board.stuck(state, later)]
                    board.reaches(state) && board.stuck(state, later) && due <= later implies t
                    < state.began[i] by {
                    assert(board.stuck(state, now));
                    assert(more[i] <= state.began[i]);
                }
            }
        } else {
            assert(t < done[j]);
        }
    }
}

proof fn knows_at_first(board: Board, done: Seq<usize>, free: Seq<u32>)
    requires
        board.sound() && done.len() == board.len() && free.len() == board.count.len(),
        forall|i: int| 0 <= i < done.len() ==> #[trigger] done[i] == 0,
        forall|k: int| 0 <= k < free.len() ==> #[trigger] free[k] == 0,
    ensures
        board.knows(done, free, 0),
{
    assert forall|state: State, i: int| #[trigger]
        board.reaches(state) && board.stuck(state, 0) && 0 <= i < board.len() implies done[i]
        <= #[trigger] state.began[i] by {
        is_state(board, choose|path: Seq<State>| board.leads(path, state), state);
    }
    assert forall|k: usize| k < free.len() implies #[trigger] free[k as int] == sum(
        board.freed(done, k),
        board.len(),
    ) by {
        cut(board.freed(done, k), 0, board.len());
    }
}

/// Where nothing goes on before a moment, nothing does before the ones ahead of it either.
proof fn knows_later(board: Board, done: Seq<usize>, free: Seq<u32>, now: u64, later: u64)
    requires
        board.knows(done, free, now) && now <= later,
    ensures
        board.knows(done, free, later),
{
    assert forall|state: State, i: int| #[trigger]
        board.reaches(state) && board.stuck(state, later) && 0 <= i < board.len() implies done[i]
        <= #[trigger] state.began[i] by {
        assert(board.stuck(state, now));
    }
}

/// The copies into each place.
struct Copies {
    /// For each entry whose first copy gets its place in turn, how many come before it.
    before: Vec<Option<u32>>,
    all: Vec<u32>,
}

impl Copies {
    spec fn of(self, board: Board) -> bool {
        &&& self.before.len() == board.len() && self.all.len() == board.count.len()
        &&& forall|k: usize|
            k < self.all.len() ==> #[trigger] self.all[k as int] == sum(board.all(k), board.len())
        &&& forall|i: int|
            0 <= i < board.len() ==> (#[trigger] self.before[i] matches Some(before) ==> {
                &&& board.steps(i).len() > 0 && board.steps(i)[0].takes is Some
                &&& board.in_turn(i, board.steps(i)[0].takes->0)
                &&& before == sum(board.all(board.steps(i)[0].takes->0), i)
            })
    }
}

impl Board {
    /// Counts the copies; none where there are too many.
    fn copies(&self) -> (copies: Option<Copies>)
        requires
            self.sound(),
        ensures
            copies matches Some(copies) ==> copies.of(*self),
    {
        let sizes = self.count.len();
        let mut all: Vec<u32> = Vec::with_capacity(sizes);
        let mut in_turn: Vec<bool> = Vec::with_capacity(sizes);
        while all.len() < sizes
            invariant
                all.len() == in_turn.len() <= sizes,
                forall|k: int| 0 <= k < all.len() ==> #[trigger] all[k] == 0,
            decreases sizes - all.len(),
        {
            all.push(0);
            in_turn.push(true);
        }
        let mut before: Vec<Option<u32>> = Vec::with_capacity(self.entries.len());
        while before.len() < self.entries.len()
            invariant
                self.sound(),
                before.len() <= self.entries.len(),
                all.len() == in_turn.len() == sizes == self.count.len(),
                forall|k: usize|
                    k < sizes ==> #[trigger] all[k as int] == sum(self.all(k), before.len() as int),
                forall|k: usize, j: int|
                    k < sizes && #[trigger] in_turn[k as int] && 0 <= j < before.len()
                        ==> only_asks(#[trigger] self.steps(j), k),
                forall|i: int|
                    0 <= i < before.len() ==> (#[trigger] before[i] matches Some(n) ==> {
                        &&& self.steps(i).len() > 0 && self.steps(i)[0].takes is Some
                        &&& self.in_turn(i, self.steps(i)[0].takes->0)
                        &&& n == sum(self.all(self.steps(i)[0].takes->0), i)
                    }),
            decreases self.entries.len() - before.len(),
        {
            let i = before.len();
            let steps = &self.entries[i];
            let first = if !steps.is_empty() {
                assert(self.steps(i as int)[0] == steps[0]);
                steps[0].takes
            } else {
                None
            };
            let own = match first {
                Some(k) => all[k],
                None => 0,
            };
            let ghost was = in_turn@;
            let mut s: usize = 0;
            while s < steps.len()
                invariant
                    self.sound() && i < self.entries.len() && steps == self.entries[i as int],
                    s <= steps.len(),
                    all.len() == in_turn.len() == sizes == self.count.len() == was.len(),
                    forall|k: usize|
                        k < sizes ==> #[trigger] all[k as int] == sum(self.all(k), i as int) + into(
                            steps@,
                            k,
                            s as int,
                        ),
                    forall|k: usize|
                        k < sizes && #[trigger] in_turn[k as int] ==> was[k as int] && forall|
                            t: int,
                        |
                            0 <= t < s && (#[trigger] steps[t]).takes == Some(k) ==> t == 0 && asks(
                                steps@,
                                k,
                            ),
                decreases steps.len() - s,
            {
                let step = steps[s];
                assert(self.steps(i as int)[s as int] == step);
                if let Some(k) = step.takes {
                    if all[k] == u32::MAX {
                        return None;
                    }
                    all[k] += 1;
                    if s > 0 || step.gate > 0 || !step.ready {
                        in_turn[k] = false;
                    }
                }
                s += 1;
            }
            let mut n = None;
            match first {
                Some(k) if in_turn[k] => {
                    n = Some(own);
                    assert forall|j: int| 0 <= j <= i implies only_asks(
                        #[trigger] self.steps(j),
                        k,
                    ) by {
                        assert(was[k as int]);
                    }
                },
                _ => {},
            }
            assert forall|k: usize, j: int|
                k < sizes && #[trigger] in_turn[k as int] && 0 <= j < i + 1 implies only_asks(
                #[trigger] self.steps(j),
                k,
            ) by {
                assert(was[k as int]);
            }
            before.push(n);
        }
        Some(Copies { before, all })
    }

    /// Whether step `s` of entry `i` is surely done where nothing goes on before `now` , as those are that are done
    /// before it, which leave so many places `free` .
    fn goes_on(&self, i: usize, s: usize, copies: &Copies, free: &[u32], now: u64) -> (yes: bool)
        requires
            self.sound() && copies.of(*self) && free.len() == self.count.len(),
            i < self.entries.len() && s < self.steps(i as int).len(),
        ensures
            yes ==> {
                let step = self.steps(i as int)[s as int];
                &&& step.gate < now && step.ready
                &&& step.takes matches Some(k) ==> exists|others: int|
                    {
                        &&& #[trigger] (self.held[k as int] + others) < self.count[k as int]
                            + free[k as int]
                        &&& others == sum(self.all(k), self.len()) - 1 || self.in_turn(i as int, k)
                            && others == sum(self.all(k), i as int)
                    }
            },
    {
        let step = self.entries[i][s];
        assert(step == self.steps(i as int)[s as int]);
        if step.gate >= now || !step.ready {
            return false;
        }
        let Some(k) = step.takes else {
            return true;
        };
        let (held, places) = (self.held[k] as u64, self.count[k] as u64 + free[k] as u64);
        match copies.before[i] {
            Some(before) if s == 0 && held + (before as u64) < places => {
                assert(copies.before[i as int] is Some);
                assert(self.held[k as int] + sum(self.all(k), i as int) < self.count[k as int]
                    + free[k as int]);
                return true;
            },
            _ => {},
        }
        let all = copies.all[k] as u64;
        assert(self.held[k as int] + (sum(self.all(k), self.len()) - 1) < self.count[k as int]
            + free[k as int] <==> held + all < places + 1);
        held + all < places + 1
    }

    /// The soonest that a step that is not done is due, and its entry.
    fn soonest(&self, done: &[usize]) -> (soonest: Option<(u64, usize)>)
        requires
            done.len() == self.entries.len(),
        ensures
            soonest is None ==> forall|i: int, s: int|
                0 <= i < self.len() && done[i] <= s < self.steps(i).len() ==> (
                #[trigger] self.steps(i)[s]).due is None,
            soonest matches Some((now, _)) ==> forall|i: int, s: int|
                0 <= i < self.len() && done[i] <= s < self.steps(i).len() ==> ((
                #[trigger] self.steps(i)[s]).due matches Some(due) ==> now <= due),
    {
        let mut soonest: Option<(u64, usize)> = None;
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                i <= self.entries.len() == done.len(),
                forall|j: int, s: int|
                    0 <= j < i && done[j] <= s < self.steps(j).len() ==> ((#[trigger] self.steps(
                        j,
                    )[s]).due matches Some(due) ==> by(soonest, due)),
            decreases self.entries.len() - i,
        {
            let steps = &self.entries[i];
            let mut s = done[i];
            while s < steps.len()
                invariant
                    i < self.entries.len() == done.len() && steps == self.entries[i as int],
                    done[i as int] <= s,
                    forall|j: int, t: int|
                        0 <= j < i && done[j] <= t < self.steps(j).len() ==> ((
                        #[trigger] self.steps(j)[t]).due matches Some(due) ==> by(soonest, due)),
                    forall|t: int|
                        done[i as int] <= t < s && t < steps.len() ==> ((#[trigger] self.steps(
                            i as int,
                        )[t]).due matches Some(due) ==> by(soonest, due)),
                decreases steps.len() - s,
            {
                assert(self.steps(i as int)[s as int] == steps[s as int]);
                if let Some(due) = steps[s].due {
                    let sooner = match soonest {
                        Some((now, _)) => due < now,
                        None => true,
                    };
                    if sooner {
                        soonest = Some((due, i));
                    }
                }
                s += 1;
            }
            i += 1;
        }
        soonest
    }

    /// Whether so many steps are surely done where nothing goes on before `now` , no layer waits for those, and so
    /// many places are `free` by them.
    spec fn knows(self, done: Seq<usize>, free: Seq<u32>, now: u64) -> bool {
        &&& self.sound() && done.len() == self.len() && free.len() == self.count.len()
        &&& self.surely(done, now)
        &&& forall|i: int| 0 <= i < self.len() ==> #[trigger] done[i] <= self.steps(i).len()
        &&& forall|k: usize|
            k < free.len() ==> #[trigger] free[k as int] == sum(self.freed(done, k), self.len())
        &&& forall|i: int, s: int|
            0 <= i < self.len() && 0 <= s < done[i] ==> #[trigger] self.never_waits(i, s)
    }

    /// Whether no step that is not done is due before `now` .
    spec fn none_before(self, done: Seq<usize>, now: u64) -> bool {
        forall|i: int, s: int|
            0 <= i < self.len() && done[i] <= s < self.steps(i).len() ==> ((#[trigger] self.steps(
                i,
            )[s]).due matches Some(due) ==> now <= due)
    }

    /// Takes in that the next step of entry `i` is done, which goes on; false where too many places are free.
    fn take_in(
        &self,
        i: usize,
        done: &mut [usize],
        free: &mut [u32],
        Ghost(now): Ghost<u64>,
    ) -> (fits: bool)
        requires
            self.knows(old(done)@, old(free)@, now) && self.none_before(old(done)@, now),
            i < self.len() && old(done)[i as int] < self.steps(i as int).len(),
            ({
                let step = self.steps(i as int)[old(done)[i as int] as int];
                &&& step.gate < now && step.ready
                &&& step.takes matches Some(k) ==> exists|others: int|
                    {
                        &&& #[trigger] (self.held[k as int] + others) < self.count[k as int] + old(
                            free,
                        )[k as int]
                        &&& others == sum(self.all(k), self.len()) - 1 || self.in_turn(i as int, k)
                            && others == sum(self.all(k), i as int)
                    }
            }),
        ensures
            fits ==> self.knows(final(done)@, final(free)@, now) && self.none_before(
                final(done)@,
                now,
            ),
            fits ==> left_of(*self, final(done)@) < left_of(*self, old(done)@),
    {
        hide(Board::surely);
        hide(Board::never_waits);
        let ghost was = done@;
        let s = done[i];
        let step = self.entries[i][s];
        assert(step == self.steps(i as int)[s as int]);
        if let Some(k) = step.frees {
            if free[k] == u32::MAX {
                return false;
            }
            free[k] += 1;
        }
        assert(s < self.entries[i as int].len());
        done[i] = s + 1;
        proof {
            let others = match step.takes {
                Some(k) => choose|others: int|
                    {
                        &&& #[trigger] (self.held[k as int] + others) < self.count[k as int] + old(
                            free,
                        )[k as int]
                        &&& others == sum(self.all(k), self.len()) - 1 || self.in_turn(i as int, k)
                            && others == sum(self.all(k), i as int)
                    },
                None => 0,
            };
            knows_more(*self, was, old(free)@, free@, now, i as int, others);
        }
        true
    }

    /// Takes in all steps that go on, as far as each entry gets by those before it; none where too many places are free,
    /// and otherwise whether there was any.
    fn go_round(&self, copies: &Copies, done: &mut [usize], free: &mut [u32], now: u64) -> (moved:
        Option<bool>)
        requires
            self.knows(old(done)@, old(free)@, now) && self.none_before(old(done)@, now),
            copies.of(*self),
        ensures
            moved is Some ==> self.knows(final(done)@, final(free)@, now) && self.none_before(
                final(done)@,
                now,
            ),
            moved == Some(true) ==> left_of(*self, final(done)@) < left_of(*self, old(done)@),
    {
        hide(Board::surely);
        hide(Board::never_waits);
        let mut moved = false;
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                self.knows(done@, free@, now) && self.none_before(done@, now),
                copies.of(*self),
                left_of(*self, done@) <= left_of(*self, old(done)@),
                moved ==> left_of(*self, done@) < left_of(*self, old(done)@),
            decreases self.entries.len() - i, left_of(*self, done@),
        {
            proof {
                not_below_none(*self, done@);
            }
            let s = done[i];
            if s < self.entries[i].len() && self.goes_on(i, s, copies, free, now) {
                if !self.take_in(i, done, free, Ghost(now)) {
                    return None;
                }
                moved = true;
                proof {
                    not_below_none(*self, done@);
                }
            } else {
                i += 1;
            }
        }
        Some(moved)
    }

    /// An entry that may have a layer wait for ever; where there is none, **no layer waits for a step where nothing goes on
    /// any more**.
    pub fn held_up(&self) -> (late: Option<usize>)
        requires
            self.sound(),
        ensures
            late is None ==> forall|i: int, s: int|
                0 <= i < self.len() && 0 <= s < self.steps(i).len() ==> #[trigger] self.never_waits(
                    i,
                    s,
                ),
    {
        hide(Board::surely);
        let Some(copies) = self.copies() else {
            return Some(0);
        };
        let mut done: Vec<usize> = Vec::with_capacity(self.entries.len());
        while done.len() < self.entries.len()
            invariant
                done.len() <= self.entries.len(),
                forall|i: int| 0 <= i < done.len() ==> #[trigger] done[i] == 0,
            decreases self.entries.len() - done.len(),
        {
            done.push(0);
        }
        let mut free: Vec<u32> = Vec::with_capacity(self.count.len());
        while free.len() < self.count.len()
            invariant
                free.len() <= self.count.len(),
                forall|k: int| 0 <= k < free.len() ==> #[trigger] free[k] == 0,
            decreases self.count.len() - free.len(),
        {
            free.push(0);
        }
        let mut now: u64 = 0;
        proof {
            knows_at_first(*self, done@, free@);
        }
        loop
            invariant
                self.knows(done@, free@, now) && copies.of(*self),
            decreases u64::MAX - now,
        {
            let Some((due, late)) = self.soonest(&done) else {
                assert forall|i: int, s: int|
                    0 <= i < self.len() && 0 <= s < self.steps(
                        i,
                    ).len() implies #[trigger] self.never_waits(i, s) by {
                    assert(s >= done[i] ==> self.steps(i)[s].due is None);
                }
                return None;
            };
            if due <= now {
                return Some(late);
            }
            proof {
                knows_later(*self, done@, free@, now, due);
            }
            now = due;
            loop
                invariant
                    self.knows(done@, free@, now) && self.none_before(done@, now),
                    copies.of(*self),
                ensures
                    self.knows(done@, free@, now),
                decreases left_of(*self, done@),
            {
                proof {
                    not_below_none(*self, done@);
                }
                match self.go_round(&copies, &mut done, &mut free, now) {
                    Some(true) => {
                        proof {
                            not_below_none(*self, done@);
                        }
                    },
                    Some(false) => break,
                    None => return Some(late),
                }
            }
        }
    }
}

} // verus!
