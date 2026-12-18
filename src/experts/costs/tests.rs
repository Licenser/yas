use super::{Costs, Link, Loose, Prices, Rate, Rows, Told};
use crate::experts::ExpertId;
use crate::gpu::Bytes;
use crate::timings::count;
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::{Duration, Instant};

/// The latest times of work that takes `seconds` a byte.
fn rate(seconds: f64) -> Rate {
    let mut rate = Rate::default();
    (0..3).for_each(|_| rate.push(seconds));
    rate
}

/// Work that takes `seconds` a byte, whatever its size.
fn prices(seconds: f64) -> Prices {
    let mut prices = Prices::default();
    let bytes = 1 << 40;
    let took = Duration::from_secs_f64(seconds * count(bytes));
    (0..3).for_each(|_| prices.push(Bytes(bytes), took));
    prices
}

/// A link that copies a byte in `seconds`.
fn link(seconds: f64) -> Link {
    Link {
        rate: rate(seconds),
        ..Link::default()
    }
}

/// The experts picked by as many tokens as `drawn` says, of so many bytes.
fn loose(drawn: &[(usize, usize)]) -> Vec<Loose> {
    let expert = |(id, &(tokens, bytes)): (usize, &(usize, usize))| Loose {
        id: ExpertId(id),
        tokens,
        bytes: Bytes(bytes),
    };
    drawn.iter().enumerate().map(expert).collect()
}

/// The seconds a layer takes for `loose`, of which the card gets those `there` says, on a link that
/// is still to copy `behind` bytes.
fn seconds(
    loose: &[Loose],
    (link, host): (f64, f64),
    rows: Rows,
    behind: usize,
    there: impl Fn(&Loose) -> bool,
) -> f64 {
    let (here, left): (Vec<&Loose>, Vec<&Loose>) = loose.iter().partition(|expert| there(expert));
    let copies = behind + here.iter().map(|expert| expert.bytes.0).sum::<usize>();
    let run: f64 = left
        .iter()
        .map(|expert| count(expert.on_host().0) * host)
        .sum();
    let picks: usize = left.iter().map(|expert| expert.tokens).sum();
    let tokens = if rows.anyway {
        rows.tokens
    } else {
        rows.tokens.min(picks)
    };
    let rows = count(tokens * rows.row.0) * link;
    (count(copies) * link).max(rows + run) + rows
}

proptest! {
    /// Whatever the link and the host take, the copies fit the room, and no fixed number of tokens
    /// from which experts are copied would end the layer sooner, nor would copying all of them or
    /// none, but by more than the room holds.
    #[test]
    fn no_fixed_number_of_tokens_shares_the_experts_better(
        drawn in vec((1_usize..200, 1_usize..1 << 24), 0..60),
        a_copy in 1e-11_f64..1e-8,
        a_run in 1e-11_f64..1e-8,
        (tokens, row, anyway) in (1_usize..4096, 1_usize..1 << 16, any::<bool>()),
        behind in 0_usize..1 << 28,
        room in 0_usize..1 << 30,
        least in 1_usize..200,
    ) {
        let experts = loose(&drawn);
        let rows = Rows { tokens, row: Bytes(row), anyway };
        let (mut link, now) = (link(a_copy), Instant::now());
        link.queued(Bytes(behind), now);
        let host = prices(a_run);
        let costs = Costs::of(&link, &host);
        let over = costs.share(&experts, rows, Bytes(room), now).over;
        let bytes = |there: &dyn Fn(&Loose) -> bool| -> usize {
            experts.iter().filter(|expert| there(expert)).map(|expert| expert.bytes.0).sum()
        };
        let found = |expert: &Loose| over.contains(&expert.id);
        prop_assert!(bytes(&found) <= room);
        let takes = |there: &dyn Fn(&Loose) -> bool| {
            seconds(&experts, (a_copy, a_run), rows, behind, there)
        };
        // The link's clock tells nanoseconds.
        let most = |there: &dyn Fn(&Loose) -> bool| takes(there) * (1.0 + 1e-9) + 2e-9;
        prop_assert!(takes(&found) <= most(&|_| false));
        prop_assert!(bytes(&|_| true) > room || takes(&found) <= most(&|_| true));
        let many = |expert: &Loose| expert.tokens >= least;
        if bytes(&many) <= room {
            prop_assert!(takes(&found) <= most(&many));
        }
    }

    /// Where every layer leaves the link the same time before its routes are known, the copies ahead
    /// come to take just that.
    #[test]
    fn copies_ahead_come_to_take_the_time_the_link_has(
        window in 1e-4_f64..1e-1,
        a_copy in 1e-11_f64..1e-9,
        first in 0_usize..1 << 31,
    ) {
        let (mut link, mut now) = (link(a_copy), Instant::now());
        let mut ahead = Bytes(first);
        for _ in 0..4 {
            link.queued(ahead, now);
            now += Duration::from_secs_f64(window);
            let idle = link.clock().unwrap().idle(now);
            ahead = Told { idle, beyond: f64::NEG_INFINITY }.ahead(ahead);
            now = now.max(link.done.unwrap());
        }
        let takes = count(ahead.0) * a_copy;
        prop_assert!((takes / window - 1.0).abs() < 0.01, "{takes} s of {window} s");
    }
}

/// Until the link and the host were timed, an expert that many tokens picked is copied and one that a
/// single token picked is not.
#[test]
fn an_expert_of_many_tokens_is_copied_before_anything_was_timed() {
    let host = Prices::default();
    let costs = Costs::of(&Link::default(), &host);
    let rows = Rows {
        tokens: 64,
        row: Bytes(1 << 14),
        anyway: false,
    };
    let experts = loose(&[(1, 1 << 23), (40, 1 << 23), (1, 1 << 23)]);
    let sharing = costs.share(&experts, rows, Bytes(usize::MAX), Instant::now());
    assert_eq!((sharing.over, sharing.told), (vec![ExpertId(1)], None));
}

/// Copies ahead grow by what is left beyond the room, and shrink no further than to what the link has
/// time for and what leaves the rest room.
#[test]
fn copies_ahead_leave_the_rest_room() {
    let told = |idle, beyond| Told { idle, beyond }.ahead(Bytes(100));
    assert_eq!(told(-30.0, 20.0), Bytes(120));
    assert_eq!(told(-30.0, -60.0), Bytes(70));
    assert_eq!(told(-130.0, -160.0), Bytes(0));
}

/// Work of each doubling of bytes has a price of its own, and work of no bytes none.
#[test]
fn each_doubling_of_work_has_a_price_of_its_own() {
    let mut prices = Prices::default();
    for bytes in [1024, 2047, 2048, 0] {
        prices.push(Bytes(bytes), Duration::from_millis(1));
    }
    assert_eq!(prices.sizes(), 2);
}

/// The host's work is priced by the nearest size timed, so little work at what little took.
#[test]
fn the_host_works_at_the_price_of_the_nearest_size() {
    let mut host = Prices::default();
    for _ in 0..3 {
        host.push(Bytes(1 << 10), Duration::from_micros(10));
        host.push(Bytes(1 << 30), Duration::from_millis(100));
    }
    let costs = Costs::of(&link(1e-10), &host);
    let near = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-6;
    assert!(near(costs.host(Bytes(1 << 12)), 4.0 * 1e-5 / 1e-10));
    assert!(near(costs.host(Bytes(1 << 28)), 0.025 / 1e-10));
}

/// A size has a price of its own from three times on, so one slow time neither sets it nor keeps
/// the split from the work that would time it again.
#[test]
fn a_size_has_a_price_from_three_times_on() {
    let mut host = Prices::default();
    (0..3).for_each(|_| host.push(Bytes(1 << 28), Duration::from_millis(100)));
    host.push(Bytes(1 << 30), Duration::from_secs(3));
    host.push(Bytes(1 << 30), Duration::from_millis(500));
    let near = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-6;
    let price = |host: &Prices| Costs::of(&link(1e-10), host).host(Bytes(1 << 30));
    assert!(near(price(&host), 0.4 / 1e-10));
    host.push(Bytes(1 << 30), Duration::from_millis(500));
    assert!(near(price(&host), 0.5 / 1e-10));
}
