use super::{
    Alike, AtOnce, Beside, CardLanes, Costs, LATELY, Link, Loose, PerToken, Prices, Rate, Rows,
    Spare, Told, Trips, Worth,
};
use crate::experts::ExpertId;
use crate::gpu::{Bytes, Ordinal};
use crate::progress::ReadSpeed;
use crate::stats::{BytesPerSecond, ExpertCount, Speed};
use crate::timings::count;
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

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
    let mut link = Link::default();
    link.up.prices = prices(seconds);
    link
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
        let over = costs.share(&experts, rows, Bytes(room), &[], now).over;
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

    /// Where every layer leaves the link the same time before its routes are known, the copies ahead of likely
    /// experts come to take just that, whatever went ahead before.
    #[test]
    fn copies_ahead_come_to_take_the_time_the_link_has(
        window in 1e-4_f64..1e-1,
        a_copy in 1e-11_f64..1e-9,
        ahead in vec(0_usize..1 << 31, 16),
        (picked, saves) in (0.5_f64..1.0, 0.2_f64..1.0),
    ) {
        let (mut link, mut now, mut spare) = (link(a_copy), Instant::now(), Spare::default());
        prop_assert!(!spare.takes(Bytes(1), 1.0), "nothing told yet");
        for bytes in ahead.into_iter().map(Bytes) {
            link.queued(bytes, now);
            now += Duration::from_secs_f64(window);
            let idle = link.copied_in(link.idle(now).unwrap()).unwrap();
            spare.learn(Told { idle, beyond: f64::NEG_INFINITY, saves: Some(saves) }, bytes);
            now = now.max(link.done.unwrap());
        }
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "bytes of a link")]
        let share = |of: f64| Bytes((window / a_copy * of) as usize);
        prop_assert!(spare.takes(share(0.99), picked) && !spare.takes(share(1.01), picked));
    }

    /// Copies of both ways go one after the other, whatever their order.
    #[test]
    fn a_link_is_busy_until_the_copies_of_both_ways_are_done(
        each in 1e-11_f64..1e-9,
        copies in vec((any::<bool>(), 1_usize..1 << 24), 1..20),
    ) {
        let (mut link, now) = (link(each), Instant::now());
        link.down.prices = prices(2.0 * each);
        let mut takes = 0.0;
        for (back, bytes) in copies {
            if back {
                link.queued_back(Bytes(bytes), now);
            } else {
                link.queued(Bytes(bytes), now);
            }
            takes += count(bytes) * each * if back { 2.0 } else { 1.0 };
        }
        // The link's clock tells nanoseconds.
        prop_assert!((link.busy(now) - takes).abs() < 1e-6 * takes + 2e-8);
    }

    /// An expert goes ahead only where the link had the time more often than not, and then so do a likelier one, one
    /// that saves more and one with fewer bytes before it.
    #[test]
    fn an_expert_goes_ahead_where_it_likely_saves(
        times in vec(0.0_f64..1e9, 1..20),
        (bytes, picked, saves) in (0_usize..1 << 30, 0.0_f64..1.0, 0.0_f64..1.0),
        (fewer, likelier, more) in (0.0_f64..1.0, 0.0_f64..1.0, 0.0_f64..1.0),
    ) {
        let spare = |saves| {
            let mut spare = Spare::default();
            for &idle in &times {
                spare.learn(Told { idle, beyond: f64::NEG_INFINITY, saves: Some(saves) }, Bytes(0));
            }
            spare
        };
        if spare(saves).takes(Bytes(bytes), picked) {
            let latest = &times[times.len().saturating_sub(16)..];
            let in_time = latest.iter().filter(|&&time| time >= count(bytes)).count();
            prop_assert!(2 * in_time > latest.len());
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "less than `bytes`")]
            let fewer = Bytes((count(bytes) * fewer) as usize);
            prop_assert!(spare(saves).takes(fewer, picked));
            prop_assert!(spare(saves).takes(Bytes(bytes), picked + (1.0 - picked) * likelier));
            prop_assert!(spare(saves + (1.0 - saves) * more).takes(Bytes(bytes), picked));
        }
    }
}

proptest! {
    /// Another card never has the layer end later than without it, whatever its link, its runs and the experts it
    /// holds take; each expert goes to one card at most, and the copies fit the room of each.
    #[test]
    fn another_card_never_holds_the_layer_up(
        drawn in vec((1_usize..200, 1_usize..1 << 24), 0..60),
        [a_copy, a_run, its_copy, its_run] in [1e-11_f64..1e-8, 1e-11..1e-8, 1e-11..1e-8, 1e-12..1e-9],
        (tokens, row) in (1_usize..4096, 1_usize..1 << 16),
        held in 0_usize..1 << 28,
        [room, its_room] in [0_usize..1 << 30, 0..1 << 30],
    ) {
        let experts = loose(&drawn);
        let rows = Rows { tokens, row: Bytes(row), anyway: true };
        let (link, its_link, now) = (link(a_copy), link(its_copy), Instant::now());
        let (host, runs) = (prices(a_run), prices(its_run));
        let costs = Costs::of(&link, &host);
        let card = Beside { card: 1, link: &its_link, runs: &runs, held: Bytes(held), room: Bytes(its_room) };
        let share = |beside: &[Beside]| costs.share(&experts, rows, Bytes(room), beside, now);
        let (alone, both) = (share(&[]), share(&[card]));
        let there = |ids: &[ExpertId]| -> Vec<&Loose> {
            experts.iter().filter(|expert| ids.contains(&expert.id)).collect()
        };
        let bytes = |ids: &[ExpertId]| there(ids).iter().map(|expert| expert.bytes.0).sum::<usize>();
        prop_assert!(both.beside.iter().all(|(card, ids)| *card == 1 && !ids.is_empty()));
        let its = both.beside.first().map_or(&[][..], |(_, ids)| ids);
        prop_assert!(its.iter().all(|id| !both.over.contains(id)));
        prop_assert!(bytes(&both.over) <= room && bytes(its) <= its_room);
        let way = count(tokens * row);
        let takes = |over: &[ExpertId], its: &[ExpertId]| {
            let gone = |expert: &Loose| over.contains(&expert.id) || its.contains(&expert.id);
            let host: usize = (experts.iter().filter(|expert| !gone(expert)))
                .map(|expert| expert.on_host().0)
                .sum();
            let on_card: usize = there(its).iter().map(|expert| expert.on_card().0).sum();
            let trip = way * (a_copy + 2.0 * its_copy);
            let ran = count(bytes(its)) * its_copy + count(held + on_card) * its_run;
            let its = if held > 0 || !its.is_empty() { trip + ran } else { 0.0 };
            let host = way * a_copy + count(host) * a_run;
            (count(bytes(over)) * a_copy).max(its).max(host)
        };
        let (alone, both) = (takes(&alone.over, &[]), takes(&both.over, its));
        prop_assert!(both <= alone * (1.0 + 1e-9), "{both} s, {alone} s without it");
    }
}

/// Of experts alike, two cards with links alike get as many each where the host is slow, and a card that was not
/// timed yet gets none.
#[test]
fn two_cards_alike_share_the_experts() {
    let (link, runs, host) = (link(1e-10), prices(1e-13), prices(1e-6));
    let rows = Rows {
        tokens: 64,
        row: Bytes(1 << 10),
        anyway: false,
    };
    let experts = loose(&[(16, 1 << 23); 6]);
    let room = Bytes(usize::MAX);
    let untimed = Prices::default();
    let given = |runs| {
        let card = Beside {
            card: 2,
            link: &link,
            runs,
            held: Bytes(0),
            room,
        };
        let sharing = Costs::of(&link, &host).share(&experts, rows, room, &[card], Instant::now());
        let its = sharing.beside.first().map_or(0, |(_, ids)| ids.len());
        (sharing.over.len(), its)
    };
    assert_eq!(given(&runs), (3, 3));
    assert_eq!(given(&untimed), (6, 0));
}

proptest! {
    /// However slow small copies were of late, large ones are split between the link and the host as if
    /// those had never been.
    #[test]
    fn slow_small_copies_change_nothing_for_large_ones(
        drawn in vec((1_usize..200, 1_usize << 26..1 << 27), 4..12),
        slower in 1.0_f64..1e4,
        since in 0_u64..5_000,
    ) {
        let experts = loose(&drawn);
        let rows = Rows { tokens: 4096, row: Bytes(1 << 14), anyway: false };
        let (host, now) = (prices(1e-10), Instant::now());
        let large = Duration::from_secs_f64(4e-11 * count(1 << 26));
        let split = |small: Option<f64>| {
            let mut link = Link::default();
            (0..3).for_each(|_| link.up.prices.push(Bytes(1 << 26), large));
            if let Some(slower) = small {
                let took = Duration::from_secs_f64(slower * 4e-11 * count(1 << 21));
                (0..15).for_each(|_| link.up.prices.push(Bytes(1 << 21), took));
            }
            link.queued(Bytes(1 << 26), now);
            let at = now + Duration::from_micros(since);
            Costs::of(&link, &host).share(&experts, rows, Bytes(usize::MAX), &[], at)
        };
        prop_assert_eq!(split(Some(slower)).over, split(None).over);
    }
}

/// Until the link and the host were timed, an expert that many tokens picked is copied and one that a
/// single token picked is not.
#[test]
fn an_expert_of_many_tokens_is_copied_before_anything_was_timed() {
    let host = Prices::default();
    let link = Link::default();
    let costs = Costs::of(&link, &host);
    let rows = Rows {
        tokens: 64,
        row: Bytes(1 << 14),
        anyway: false,
    };
    let experts = loose(&[(1, 1 << 23), (40, 1 << 23), (1, 1 << 23)]);
    let sharing = costs.share(&experts, rows, Bytes(usize::MAX), &[], Instant::now());
    assert_eq!((sharing.over, sharing.told), (vec![ExpertId(1)], None));
}

/// As much goes ahead as leaves the rest room, however late and unlikely, and no more of what comes late.
#[test]
fn copies_ahead_leave_the_rest_room() {
    let takes = |beyond, bytes| {
        let mut spare = Spare::default();
        let told = Told {
            idle: -30.0,
            beyond,
            saves: None,
        };
        spare.learn(told, Bytes(100));
        spare.takes(Bytes(bytes), 0.0)
    };
    assert!(takes(20.0, 120) && !takes(20.0, 121));
    assert!(takes(-60.0, 40) && !takes(-60.0, 41));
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
    let link = link(1e-10);
    let costs = Costs::of(&link, &host);
    let near = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-6;
    assert!(near(costs.host(Bytes(1 << 12)), 4.0 * 1e-5));
    assert!(near(costs.host(Bytes(1 << 28)), 0.025));
}

proptest! {
    /// Runs of every size get a price however often one that has a price is queued before them, and a run
    /// under way gives its turn to another only for that.
    #[test]
    fn every_size_run_gets_a_price(sizes in vec(10_u32..30, 1..5)) {
        let mut prices = Prices::default();
        let passes = 3 * sizes.len();
        for _ in 0..passes {
            let mut timing = None;
            for bytes in sizes.iter().map(|size| Bytes(1 << size)) {
                if prices.times_next(timing, bytes) {
                    prop_assert!(timing.is_none_or(|timed| prices.has(timed)));
                    timing = Some(bytes);
                }
            }
            prices.push(timing.expect("a run timed"), Duration::from_micros(1));
        }
        prop_assert!(sizes.iter().all(|size| prices.has(Bytes(1 << size))));
    }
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
    assert!(near(price(&host), 0.4));
    host.push(Bytes(1 << 30), Duration::from_millis(500));
    assert!(near(price(&host), 0.5));
}

proptest! {
    /// Only copies that none of the latest choices of trades needed are spare, less those given up since.
    #[test]
    fn copies_are_spare_once_no_choice_lately_needed_them(
        unused in vec(0_usize..50, 1..3 * LATELY),
        given in 0_usize..60,
    ) {
        let mut worth = Worth::default();
        for &copies in &unused {
            worth.unused(copies);
        }
        (0..given).for_each(|_| worth.give_up());
        let least = unused.iter().rev().take(LATELY).min().unwrap();
        let least = if unused.len() < LATELY { 0 } else { *least };
        prop_assert_eq!(worth.spare(), least.saturating_sub(given));
    }
}

/// A copy is worth what is typical of the latest swaps, once there were a few; a pick of one token
/// costs the host its expert's bytes twice, to read them and to run it.
#[test]
fn copies_are_worth_what_swaps_save() {
    let mut worth = Worth::default();
    for saves in [3.0, 1.0] {
        worth.swapped(PerToken(saves));
        assert_eq!(worth.of_copy(), None);
    }
    worth.swapped(PerToken(2.0));
    assert_eq!(worth.of_copy(), Some(PerToken(2.0)));
    let pick = prices(1e-9).pick(Bytes(1 << 20)).unwrap();
    assert!((pick - 2e-9 * count(1 << 20)).abs() < 1e-9, "{pick}");
    assert_eq!(Prices::default().pick(Bytes(1)), None);
}

/// A size's speed is the bytes a second of its price, from the least bytes of the size on; sizes
/// without a price yet have none.
#[test]
fn each_priced_size_goes_at_the_bytes_a_second_of_its_price() {
    let mut prices = Prices::default();
    for _ in 0..3 {
        prices.push(Bytes(3 << 20), Duration::from_millis(3));
        prices.push(Bytes(1 << 10), Duration::from_micros(2));
    }
    prices.push(Bytes(1 << 30), Duration::from_secs(1));
    let speeds = serde_json::to_value(prices.speeds()).unwrap();
    let speed = |at: usize| speeds[at]["bytes_per_second"].as_f64().unwrap();
    let near = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-6;
    assert_eq!(speeds.as_array().unwrap().len(), 2, "{speeds}");
    assert_eq!(speeds[0]["bytes"], 1 << 10);
    assert!(near(speed(0), 512e6), "{speeds}");
    assert_eq!(speeds[1]["bytes"], 2 << 20);
    assert!(near(speed(1), count(1 << 20) * 1e3), "{speeds}");
}

/// Work that took no time has no speed, so that none is infinite.
#[test]
fn work_without_time_has_no_speed() {
    assert_eq!(BytesPerSecond::of(0.0), None);
    assert_eq!(BytesPerSecond::of(0.5), Some(BytesPerSecond(2.0)));
}

/// A card tells how fast its link copied experts over, the largest copies and by the copies' size each way, and
/// how fast it ran them, under the names the page reads; a link not timed yet tells nothing.
#[test]
fn a_card_tells_its_link_and_its_runs() {
    let mut link = link(2e-10);
    link.down.prices = prices(5e-10);
    let runs = [&prices(1e-10), &prices(4e-10)];
    let mut updates = Rate::default();
    for took in [1e-5, 2e-5, 9e-5] {
        updates.push(took);
    }
    let trips = Trips::default();
    for waited in [50, 60, 300] {
        trips.push(Duration::from_micros(waited), Duration::from_micros(20));
    }
    let card = CardLanes::of(
        Ordinal(2),
        &link,
        runs,
        [Bytes(70), Bytes(30)],
        Alike::of([40, 30, 30].map(Bytes)),
        (48, &updates),
        trips.took(),
    );
    let told = serde_json::to_value(&card).unwrap();
    let near = |value: &Value, want: f64| (value.as_f64().unwrap() / want - 1.0).abs() < 1e-6;
    assert_eq!(told["ordinal"], 2);
    assert_eq!(
        (&told["room_bytes"], &told["lent_bytes"]),
        (&json!(70), &json!(30))
    );
    assert_eq!(
        told["places"],
        json!([{"bytes": 30, "count": 2}, {"bytes": 40, "count": 1}])
    );
    assert!(near(&told["link"]["bytes_per_second"], 5e9), "{told}");
    assert_eq!(told["passes"][0]["bytes"], json!(1_u64 << 40));
    assert!(near(&told["passes"][0]["bytes_per_second"], 1e10), "{told}");
    assert!(near(&told["steps"][0]["bytes_per_second"], 2.5e9), "{told}");
    assert!(
        near(&told["from_host"][0]["bytes_per_second"], 5e9),
        "{told}"
    );
    assert!(near(&told["to_host"][0]["bytes_per_second"], 2e9), "{told}");
    assert_eq!(told["tables"], 48);
    assert!(near(&told["table_update"]["milliseconds"], 0.02), "{told}");
    assert!(near(&told["trip"]["milliseconds"], 0.04), "{told}");
    let none = Prices::default();
    let untimed = CardLanes::of(
        Ordinal(0),
        &Link::default(),
        [&none; 2],
        [Bytes(0); 2],
        Vec::new(),
        (0, &Rate::default()),
        None,
    );
    let expected = json!({
        "ordinal": 0,
        "room_bytes": 0,
        "lent_bytes": 0,
        "places": [],
        "copies_at_once": 1,
        "times_over": 1,
        "link": null,
        "from_host": [],
        "to_host": [],
        "passes": [],
        "steps": [],
        "tables": 0,
        "table_update": null,
        "trip": null,
    });
    assert_eq!(serde_json::to_value(&untimed).unwrap(), expected);
}

/// How fast the load read tells how fast experts are read until that is timed, for each number by itself, and
/// those reads are asked for all the same.
#[test]
fn the_loads_read_speeds_hold_until_reads_of_as_many_experts_are_timed() {
    let speed = |seconds| Speed::of(seconds, Instant::now()).unwrap();
    let told = |reads: &AtOnce| {
        let told = reads.speeds().into_iter();
        let told = told.map(|read| (read.experts.0, read.speed.bytes_per_second));
        told.collect::<Vec<_>>()
    };
    let per_second = |bytes| BytesPerSecond::of(1.0 / bytes).unwrap();
    let mut reads = AtOnce::default();
    let load = [(1, 1.0), (4, 0.25)];
    reads.loaded(load.map(|(readers, seconds)| ReadSpeed {
        readers,
        speed: speed(seconds),
    }));
    assert_eq!(told(&reads), [(1, per_second(1.0)), (4, per_second(4.0))]);
    assert_eq!(reads.stale(Instant::now(), 8), Some(1));
    for _ in 0..3 {
        reads.push(ExpertCount(1), Bytes(1), Duration::from_millis(500));
        reads.push(ExpertCount(2), Bytes(1), Duration::from_millis(500));
    }
    let want = [(1, 2.0), (2, 2.0), (4, 4.0)].map(|(experts, bytes)| (experts, per_second(bytes)));
    assert_eq!(told(&reads), want);
}

/// Reads are asked for from one expert at once to the most, each number as often as a speed needs and
/// once more after a new start.
#[test]
fn reads_at_once_are_asked_for_until_each_number_is_timed() {
    let asked = |reads: &mut AtOnce, since: Instant| {
        let mut asked = Vec::new();
        while let Some(experts) = reads.stale(since, 8) {
            reads.push(ExpertCount(experts), Bytes(experts), Duration::from_secs(1));
            asked.push(experts);
        }
        asked
    };
    let mut reads = AtOnce::default();
    let all = asked(&mut reads, Instant::now());
    assert_eq!(all, [1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8]);
    assert_eq!(asked(&mut reads, Instant::now()), [1, 2, 4, 8]);
}
