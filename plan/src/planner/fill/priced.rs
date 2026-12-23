//! That prices as `pays` in the planner reckons them meet what [`rests`] and [`rests_alone`] ask for.
//!
//! The numbers here are real ones, and each step of the reckoning is rounded by some `round` that keeps their order
//! and 0, as floating point does. That `pays` reckons by [`Price::pays`] is read from it, not proven.
use super::*;
use vstd::prelude::*;

verus! {

/// What a waiting expert's move is priced by.
pub struct Price {
    /// The picks a token an expert of a heat gets.
    pub rate: spec_fn(u64) -> real,
    /// The tokens until its heat halved.
    pub fades: real,
    /// What the card saves on a pick, less than nothing where a faster one runs the expert already.
    pub pick: real,
    /// What the copies to the card add to the steps.
    pub copied: real,
    /// The nearest number that the machine has.
    pub round: spec_fn(real) -> real,
}

impl Price {
    /// Hotter experts get no fewer picks, copies cost no less than nothing, and rounding keeps order.
    pub open spec fn sound(self) -> bool {
        &&& forall|a: u64, b: u64| a <= b ==> #[trigger] (self.rate)(a) <= #[trigger] (self.rate)(b)
        &&& forall|a: u64| #[trigger] (self.rate)(a) >= 0real
        &&& self.fades >= 0real && self.copied >= 0real
        &&& forall|a: real, b: real|
            a <= b ==> #[trigger] (self.round)(a) <= #[trigger] (self.round)(b)
        &&& (self.round)(0real) == 0real
    }

    /// The picks that end where an expert of that heat leaves: none where a card before runs it too.
    pub open spec fn ends(self, over: Option<u64>) -> real {
        match over {
            Some(heat) => (self.rate)(heat),
            None => 0real,
        }
    }

    /// Whether steps save more by the move than copies that add `copied` to them.
    pub open spec fn pays(self, heat: u64, over: Option<u64>, copied: real) -> bool {
        let more = (self.round)((self.rate)(heat) - self.ends(over));
        (self.round)((self.round)(more * self.fades) * self.pick) > copied
    }
}

/// It pays the more to end the fewer picks, as long as the waiting expert gets no fewer than end.
proof fn pays_the_more(price: Price, heat: u64, less: Option<u64>, over: Option<u64>, copied: real)
    requires
        price.sound() && copied >= 0real,
        price.ends(less) <= price.ends(over) <= (price.rate)(heat),
        price.pays(heat, over, copied),
    ensures
        price.pays(heat, less, copied),
{
    let (round, f, k) = (price.round, price.fades, price.pick);
    let few = round((price.rate)(heat) - price.ends(over));
    let more = round((price.rate)(heat) - price.ends(less));
    assert(0real <= few <= more);
    assert(0real <= few * f <= more * f) by (nonlinear_arith)
        requires
            0real <= few <= more,
            f >= 0real,
    ;
    let (few, more) = (round(few * f), round(more * f));
    assert(0real <= few <= more);
    if k >= 0real {
        assert(few * k <= more * k) by (nonlinear_arith)
            requires
                few <= more,
                k >= 0real,
        ;
    } else {
        assert(few * k <= 0real) by (nonlinear_arith)
            requires
                few >= 0real,
                k < 0real,
        ;
        assert(round(few * k) <= round(0real));
    }
}

/// **Where a plan moves nothing to the card at once, no such move pays by [`Price::pays`].** Whichever expert in `twice` leaves, the
/// copies are those to the card.
pub proof fn rests_priced(all: Places, start: Left, w: int, one: Waiting, p: Pays, price: Price)
    requires
        price.sound() && within(all, start) && untouched(all, start),
        !goes(all, start, w, one, p),
        forall|s: int, i: int, j: int|
            0 <= s < all.bytes.len() && 0 <= i < j < all.twice[s].len() ==> before(
                #[trigger] all.twice[s][j],
                #[trigger] all.twice[s][i],
            ),
        p(w as usize, None) == price.pays(one.heat, None, price.copied),
        forall|s: int, i: int|
            0 <= s < all.bytes.len() && 0 <= i < all.twice[s].len() ==> p(
                w as usize,
                Some((#[trigger] all.twice[s][i]).expert),
            ) == price.pays(one.heat, all.twice[s][i].heat, price.copied),
    ensures
        forall|s: int|
            0 <= s < all.bytes.len() && all.bytes[s] >= one.bytes && #[trigger] all.free[s] > 0
                ==> !price.pays(one.heat, None, price.copied),
        forall|s: int, i: int|
            0 <= s < all.bytes.len() && all.bytes[s] >= one.bytes && 0 <= i < all.twice[s].len()
                && colder((#[trigger] all.twice[s][i]).heat, one.heat) ==> !price.pays(
                one.heat,
                all.twice[s][i].heat,
                price.copied,
            ),
{
    let c = price.copied;
    assert forall|s: int, i: int, t: int, j: int|
        0 <= s < all.bytes.len() && 0 <= i < all.twice[s].len() && 0 <= t < all.bytes.len() && 0
            <= j < all.twice[t].len() && before(
            #[trigger] all.twice[s][i],
            #[trigger] all.twice[t][j],
        ) && colder(all.twice[t][j].heat, one.heat) && p(
            w as usize,
            Some(all.twice[t][j].expert),
        ) implies p(w as usize, Some(all.twice[s][i].expert)) by {
        pays_the_more(price, one.heat, all.twice[s][i].heat, all.twice[t][j].heat, c);
    }
    assert forall|s: int, i: int|
        0 <= s < all.bytes.len() && 0 <= i < all.twice[s].len() && colder(
            (#[trigger] all.twice[s][i]).heat,
            one.heat,
        ) && p(w as usize, Some(all.twice[s][i].expert)) implies p(w as usize, None) by {
        pays_the_more(price, one.heat, None, all.twice[s][i].heat, c);
    }
    rests(all, start, w, one, p);
}

/// **Nor does one whose expert would have to come back to memory first**: `back` adds the copies back of the experts of each size in `alone` ,
/// which are of one size themselves.
pub proof fn rests_alone_priced(
    all: Places,
    start: Left,
    w: int,
    one: Waiting,
    p: Pays,
    price: Price,
    back: spec_fn(int) -> real,
)
    requires
        price.sound() && within(all, start) && untouched_alone(all, start),
        forall|s: int| #[trigger] back(s) >= price.copied,
        !waits(all, start, w, one, p),
        forall|s: int, i: int, j: int|
            0 <= s < all.alone_bytes.len() && 0 <= i < j < all.alone[s].len() ==> before(
                #[trigger] all.alone[s][j],
                #[trigger] all.alone[s][i],
            ),
        p(w as usize, None) == price.pays(one.heat, None, price.copied),
        forall|s: int, i: int|
            0 <= s < all.alone_bytes.len() && 0 <= i < all.alone[s].len() ==> p(
                w as usize,
                Some((#[trigger] all.alone[s][i]).expert),
            ) == price.pays(one.heat, all.alone[s][i].heat, back(s)),
    ensures
        forall|s: int, i: int|
            0 <= s < all.alone_bytes.len() && all.alone_bytes[s] >= one.bytes && 0 <= i
                < all.alone[s].len() && colder((#[trigger] all.alone[s][i]).heat, one.heat)
                ==> !price.pays(one.heat, all.alone[s][i].heat, back(s)),
{
    assert forall|s: int, i: int, j: int|
        0 <= s < all.alone_bytes.len() && 0 <= i < all.alone[s].len() && 0 <= j < all.alone[s].len()
            && before(#[trigger] all.alone[s][j], #[trigger] all.alone[s][i]) && colder(
            all.alone[s][i].heat,
            one.heat,
        ) && p(w as usize, Some(all.alone[s][i].expert)) implies p(
        w as usize,
        Some(all.alone[s][j].expert),
    ) by {
        pays_the_more(price, one.heat, all.alone[s][j].heat, all.alone[s][i].heat, back(s));
    }
    assert forall|s: int, i: int|
        0 <= s < all.alone_bytes.len() && 0 <= i < all.alone[s].len() && colder(
            (#[trigger] all.alone[s][i]).heat,
            one.heat,
        ) && p(w as usize, Some(all.alone[s][i].expert)) implies p(w as usize, None) by {
        pays_the_more(price, one.heat, None, all.alone[s][i].heat, back(s));
        assert(back(s) >= price.copied);
    }
    rests_alone(all, start, w, one, p);
}

/// What [`rests_priced`] asks for can be met: a copy costs 4 picks, so that the waiting expert of 6 is worth a free place, but not that
/// of one of 5 or 3.
proof fn rests_priced_applies(all: Places, start: Left)
    requires
        within(all, start) && untouched(all, start),
        all.bytes@ == seq![8u64],
        all.free@ == seq![0u32],
        all.twice[0]@ == seq![Held { heat: Some(5), expert: 1 }, Held { heat: Some(3), expert: 2 }],
{
    let price = Price {
        rate: |heat: u64| heat as real,
        fades: 1real,
        pick: 1real,
        copied: 4real,
        round: |x: real| x,
    };
    let one = Waiting { bytes: 8, heat: 6 };
    let p: Pays = |w: usize, over: Option<u32>| over is None;
    assert(all.twice[0][0] == Held { heat: Some(5), expert: 1 });
    assert(all.twice[0][1] == Held { heat: Some(3), expert: 2 });
    rests_priced(all, start, 0, one, p, price);
    assert(price.pays(6, None, 4real) && !price.pays(6, Some(5), 4real));
}

} // verus!
