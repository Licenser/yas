#[cfg(feature = "share-weights")]
mod shared;

use super::unused::{Unused, blank};
use super::{Blocks, Contents, Lending, Places, Prices, Settings, Turns};
use crate::experts::activation::Activation;
use crate::experts::ahead::{Ahead, Handing, Hottest};
use crate::experts::costs::Spare;
use crate::experts::fixture::{
    DISK, EXPERTS, Laid, MEMORY, both, cards, drawn, drawn_alike, drawn_joined, layer_in, layer_of,
    on, read_dense, step, stq_decoded, wait_for_copies,
};
use crate::experts::heat::Heat;
use crate::experts::limits::{AHEAD_SHARE, DECODED};
use crate::experts::pictured::Pictured;
use crate::experts::placement::Seat;
use crate::experts::profile::Profile;
use crate::experts::{
    ExpertBonus, ExpertId, FirstTokens, Moe, Owner, Picked, PickedIn, Picks, PlaceId, Run,
    STEP_TOKENS,
};
use crate::gpu::{Bytes, CopyMemory, Gpu, GpuError, Slot, several_of_each_architecture};
use crate::matrix::Matrix;
use crate::model_files::fixture::in_planes;
use crate::model_files::{ModelFiles, NumberFormat, Order};
use crate::pass::family::Runs;
use crate::pass::length::Lengths;
use crate::quant::basalt;
use crate::quant::fixture::{drawn_nvfp4, drawn_packed};
use crate::quant::packed::{Packed, Side};
use crate::quant::stq::Rate;
use crate::sequence::fixture::only;
use crate::stats::ExpertCount;
use crate::timings::count;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::plan::Plan;
use proptest::collection::vec;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;
use std::{fs, iter, slice};
use yas_plan::model::LayerType;
use yas_plan::units::{Layer, StepTokens};

/// The first card twice, as what places do with experts is the same on any card.
pub(super) fn one_card() -> impl Iterator<Item = [&'static Gpu; 2]> {
    cards().take(1)
}

/// The width of the layers' tokens.
pub(super) const DIM: usize = 256;

/// Tokens of a pass long enough to copy experts over a layer ahead.
const LONG: usize = 1100;

/// The file of a layer of `IQ1_M` experts drawn from `seed`.
pub(super) fn layer(seed: u64) -> &'static ModelFiles {
    drawn(seed, DIM, |_| [NumberFormat::IQ1_M; 3])
}

/// The bytes an expert of the layer takes of a card.
pub(super) fn span(file: &ModelFiles) -> Bytes {
    Slot::span(layer_in(file, 2, 0.0).routed.sizes(ExpertId(0)).each())
}

/// Room for `experts` experts of the layer, and the page tables of the others.
fn room(file: &ModelFiles, experts: usize) -> Bytes {
    Bytes(span(file).0 * experts + span(file).0 / 2)
}

/// The bytes of an expert of the layer.
fn bytes(file: &ModelFiles) -> usize {
    let sizes = layer_in(file, 2, 0.0).routed.sizes(ExpertId(0));
    sizes.each().map(|size| size.0).sum()
}

pub(super) fn tokens(count: usize, rng: &mut StdRng) -> Vec<f32> {
    (0..count * DIM)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect()
}

/// Asserts that `got` is `want` but for the rounding of tokens to int8, 3% of its norm.
pub(super) fn assert_near(got: &[f32], want: &[f32], what: &str) {
    assert_within(0.03, got, want, what);
}

/// Asserts that `got` is off `want` by at most `most` of its norm.
pub(super) fn assert_within(most: f64, got: &[f32], want: &[f32], what: &str) {
    let norm = |values: &mut dyn Iterator<Item = f32>| {
        values.map(|v| f64::from(v).powi(2)).sum::<f64>().sqrt()
    };
    let off = norm(&mut got.iter().zip(want).map(|(g, w)| g - w));
    let off = off / norm(&mut want.iter().copied());
    assert!(off <= most, "{what}: off by {off}");
}

/// The layer of `file` as a model loads it on the first of `cards`, with at most `experts` experts on
/// each, and passes of up to [`LONG`] tokens.
pub(super) fn loaded<'a>(
    file: &'a ModelFiles,
    cards: impl IntoIterator<Item = &'a Gpu>,
    experts: usize,
    profile: Option<&Profile>,
) -> Laid<'a> {
    let settings = Settings {
        profile,
        ram: Some(Bytes(2 * span(file).0)),
        card: room(file, experts),
        ..Settings::default()
    };
    Laid::placed(file, layer_in(file, 2, 0.0), cards, settings, LONG)
}

/// A bonus set between passes steers every layer that joined, in each of its runs, until another or none is set.
#[test]
fn a_bonus_set_between_passes_steers_every_run_of_every_layer() {
    let file = layer(29);
    let bonus = |share: f32| ExpertBonus::try_from(share).ok();
    let settings = Settings {
        bonus: bonus(0.5),
        ..Settings::default()
    };
    let places = Places::new(iter::empty(), settings).unwrap();
    let mut runs: Vec<_> = (0..2)
        .map(|row| {
            let mut moe = layer_in(file, 2, 0.0);
            places.join(file, row, &mut moe, Runs::ALL);
            moe
        })
        .collect();
    runs.push(places.again(2, &runs[0]));
    let steered = || -> Vec<_> { runs.iter().map(|moe| moe.steering.bonus()).collect() };
    assert_eq!(steered(), [bonus(0.5); 3]);
    for next in [bonus(0.1), None, bonus(0.0), bonus(1.0)] {
        places.steer(next);
        assert_eq!(steered(), [next; 3]);
    }
}

/// The layers of `files`, each a network of its own, whose experts lie together among `cards`, the
/// first of which runs the layers in passes of up to `pass` tokens.
fn together<'a>(
    files: &[&'a ModelFiles],
    cards: &[&'a Gpu],
    settings: Settings,
    pass: usize,
) -> (Arc<Places<'a>>, Vec<Moe<'a>>) {
    let places = Places::new(cards.iter().copied(), settings).unwrap();
    let join = |(row, file): (usize, &&'a ModelFiles)| {
        let mut layer = layer_in(file, 2, 0.0);
        places.join(file, row, &mut layer, Runs::ALL);
        read_dense(&mut layer, Some(cards[0]));
        layer
    };
    let layers = files.iter().enumerate().map(join).collect();
    let blocks = Blocks {
        gpu: cards[0],
        pass,
        dim: DIM,
        looked_up: 0,
        room: Bytes(0),
        unused: Bytes(0),
        foresees: false,
    };
    let last = files[files.len() - 1];
    let mut plan = Plan::new(last);
    let placing = places.place(last, &mut plan, Some(blocks)).unwrap();
    let mut read = plan.read().unwrap();
    places.settle(placing, &mut read).unwrap();
    (places, layers)
}

/// The outputs of `layer`, of row `row` in `places`, for the tokens of `x` in one pass.
fn run<'a>(places: &Places<'a>, row: usize, layer: &Moe<'a>, x: &[f32]) -> Vec<f32> {
    let gpu = places.layers_on();
    let mut held = places.pass(gpu, row..row + 1, x.len() / DIM, None).unwrap();
    let mut out = vec![0.0; x.len()];
    held.apply(layer, x, x, &mut out).unwrap();
    held.end().unwrap();
    out
}

/// Every expert lies somewhere: on a card, or else in memory.
fn assert_none_lost(layer: &Laid) {
    for (id, place) in layer.places.places()[0].iter().enumerate() {
        let memory = layer.places.cards().len();
        let there = place.0 < memory || layer.moe.routed.in_memory(ExpertId(id)).is_some();
        assert!(there, "expert {id}");
    }
}

/// On each architecture, the experts that the text picks move to the first place, whatever held its
/// slots and whether memory holds those too, and push those picked before them one place back; the
/// outputs stay the host's all the while.
#[test]
fn hot_experts_move_forward_and_push_others_one_place_back() {
    let mut rng = StdRng::seed_from_u64(51);
    let file = layer(52);
    let host = Laid::new(
        file,
        layer_in(file, 2, 0.0),
        [],
        Settings::default(),
        |_| MEMORY,
    );
    let picks = |x: &[f32]| -> Vec<usize> {
        let routes = host.moe.router.route(x, &Pictured::NONE);
        routes[0].iter().map(|choice| choice.expert.0).collect()
    };
    // Two tokens of four different experts.
    let first = tokens(1, &mut rng);
    let second = iter::repeat_with(|| tokens(1, &mut rng))
        .find(|x| picks(x).iter().all(|id| !picks(&first).contains(id)))
        .unwrap();
    for cards in one_card() {
        let others = |e: usize| (picks(&first).contains(&e), picks(&second).contains(&e));
        // Two experts in each place but memory, none of them hot yet; memory holds one of each two.
        let cold: Vec<usize> = (0..EXPERTS)
            .filter(|&e| others(e) == (false, false))
            .collect();
        let laid = Laid::new(
            file,
            layer_in(file, 2, 0.0),
            cards,
            Settings::default(),
            |e| match cold.iter().position(|&c| c == e) {
                Some(0) => both(0),
                Some(1) => on(0),
                Some(2) => both(1),
                Some(3) => on(1),
                _ => MEMORY,
            },
        );
        for (x, before) in [(&first, None), (&second, Some(&first))] {
            let want = host.run(x);
            let wanted = picks(x);
            let there = |laid: &Laid| {
                let places = laid.places.places().swap_remove(0);
                wanted.iter().all(|&e| places[e] == PlaceId(0))
                    && before.is_none_or(|x| picks(x).iter().all(|&e| places[e] == PlaceId(1)))
            };
            for pass in 0.. {
                assert!(pass < 200, "{wanted:?} in {:?}", laid.places.places());
                assert_near(&laid.run(x), &want, "a token while experts move");
                assert_none_lost(&laid);
                if there(&laid) {
                    break;
                }
                for gpu in cards {
                    wait_for_copies(gpu);
                }
            }
            assert_near(&laid.run(x), &want, "a token once they have");
        }
    }
}

/// While experts trade places, the picks that the GPU runs by itself and those the host adds sum up to
/// what they give with the whole layer on the card.
#[test]
fn picks_the_gpu_runs_by_itself_follow_the_experts() {
    let mut rng = StdRng::seed_from_u64(53);
    let file = layer(54);
    for cards in one_card() {
        let laid = |seat: fn(usize) -> Seat| {
            Laid::new(
                file,
                layer_in(file, 2, 0.0),
                cards,
                Settings::default(),
                seat,
            )
        };
        let (whole, part) = (
            laid(|_| on(0)),
            laid(|e| if e < EXPERTS / 2 { both(0) } else { MEMORY }),
        );
        let mut lay = BTreeSet::new();
        for _ in 0..6 {
            let x = tokens(1, &mut rng);
            let sum = |laid: &Laid| {
                let (ids, rows) = laid.picked(&x).expect("picks on the GPU");
                let sum = |i| rows.iter().skip(i).step_by(DIM).sum();
                (ids, (0..DIM).map(sum).collect::<Vec<f32>>())
            };
            let (ids, want) = sum(&whole);
            for _ in 0..6 {
                let (same, got) = sum(&part);
                assert_eq!(same, ids);
                assert_near(&got, &want, "picks while experts move");
                lay.insert(part.places.places());
                for gpu in cards {
                    wait_for_copies(gpu);
                }
            }
        }
        assert!(lay.len() > 2, "experts that move");
    }
}

/// The time of a table's update is that of experts that came or went, not of the table's making; a table
/// that no expert changes is updated between passes to time that, and the GPU picks by it as before.
#[test]
fn a_table_is_timed_as_it_is_brought_up_to_date() {
    let mut rng = StdRng::seed_from_u64(55);
    let file = layer(54);
    for cards in one_card() {
        let laid = |seat: fn(usize) -> Seat| {
            let moe = layer_in(file, 2, 0.0);
            Laid::new(file, moe, cards, Settings::default(), seat)
        };
        let told = |laid: &Laid| {
            let lanes = serde_json::to_value(laid.places.lanes()).unwrap();
            let card = &lanes["cards"][0];
            let took = card["table_update"]["milliseconds"].as_f64();
            (card["tables"].as_u64().unwrap(), took)
        };
        let whole = laid(|_| on(0));
        assert_eq!(told(&whole), (0, None));
        let x = tokens(1, &mut rng);
        let picked = whole.picked(&x).expect("picks on the GPU");
        assert_eq!(told(&whole), (1, None));
        let mut unused = Unused::default();
        while unused.slice(&whole.places).unwrap() {}
        assert!(told(&whole).1.is_some_and(|took| took > 0.0));
        assert!(whole.picked(&x) == Some(picked), "other picks");

        let part = laid(|e| if e < EXPERTS / 2 { both(0) } else { MEMORY });
        for _ in 0..36 {
            part.picked(&tokens(1, &mut rng)).expect("picks on the GPU");
            for gpu in cards {
                wait_for_copies(gpu);
            }
        }
        assert!(told(&part).1.is_some_and(|took| took > 0.0));
    }
}

/// Starts a pass of `tokens` tokens of `laid` on `gpu` beside a conversation that leaves the experts
/// `unused` bytes of it, and ends it.
fn pass_beside(laid: &Laid, gpu: &Gpu, tokens: usize, unused: Bytes) {
    let lending = Lending {
        room: None,
        unused: &mut |_| Ok(unused),
    };
    let held = laid.places.pass(Some(gpu), 0..1, tokens, Some(lending));
    held.unwrap().end().unwrap();
}

/// Runs short passes of `laid` on `gpu` beside a conversation that leaves `unused` bytes of it, until
/// copies fill them.
pub(super) fn lend(laid: &Laid, gpu: &Gpu, unused: Bytes) {
    laid.places.fill(|| pass_beside(laid, gpu, 2, unused));
}

/// How many experts of `laid` lie on the first card.
fn on_first(laid: &Laid) -> usize {
    let places = laid.places.places().swap_remove(0);
    places.iter().filter(|&&place| place == PlaceId(0)).count()
}

/// A sequence whose next pass fits the memory left on a card leaves the experts what they were lent,
/// and one whose pass does not gets back what it lacks, as far as the loan goes.
#[test]
fn a_sequence_that_lacks_memory_gets_back_what_experts_were_lent() {
    let file = layer(56);
    let two = Bytes(2 * span(file).0);
    for [gpu, _] in one_card() {
        let laid = loaded(file, [gpu], 2, None);
        for unused in [two, Bytes(2 * two.0)] {
            lend(&laid, gpu, unused);
            pass_beside(&laid, gpu, LONG, unused);
        }
        let lacks = |pass: Bytes| {
            let lengths = Lengths::new(1, 1, |_| pass, |_| Bytes(0));
            let (mut sequence, reads) = (only((), |(), _, _| Ok(())), Position(0)..Position(1));
            let lacks = lengths.lacks((gpu, &laid.places), &mut sequence, &reads, 1);
            lacks.unwrap() > Bytes(0)
        };
        assert!(!lacks(Bytes(0)));
        assert_eq!(on_first(&laid), 6, "copies beside a pass that fits");
        assert!(laid.places.give_back(Bytes(1)).unwrap());
        assert_eq!(on_first(&laid), 4, "a part of the loan covers it");
        assert!(lacks(Bytes(1 << 50)));
        assert_eq!(on_first(&laid), 2, "the slots' experts stay");
        assert!(!laid.places.give_back(Bytes(1)).unwrap(), "nothing is lent");
    }
}

/// With room for every expert on the first card nothing is kept for others: no expert in memory, no
/// memory for copies, and a pass that has nothing to learn or to wait for.
#[test]
fn with_every_expert_on_the_card_nothing_is_kept_for_others() {
    let file = layer(55);
    for cards in one_card() {
        let laid = loaded(file, cards, EXPERTS, None);
        assert_eq!(laid.places.places(), [vec![PlaceId(0); EXPERTS]]);
        let held = laid.places.pass(Some(cards[0]), 0..1, 1, None).unwrap();
        assert!(held.settled && held.state.loans.is_empty());
        let memory = |id| laid.moe.routed.in_memory(ExpertId(id)).is_some();
        assert!(!(0..EXPERTS).any(memory));
    }
}

/// The experts of two networks in files of their own share one order: the hottest of both lie on the
/// card, and each network runs as on the host.
#[test]
fn networks_share_the_places_by_one_order_of_heat() {
    let mut rng = StdRng::seed_from_u64(56);
    let files = [layer(57), layer(58)];
    // Even experts of the first network and odd ones of the second are the hot ones.
    let counts = (0..2 * EXPERTS).map(|i| {
        let hot = (i < EXPERTS) == (i % 2 == 0);
        if hot { 100_u32 } else { 1 }
    });
    let bytes: Vec<u8> = counts.flat_map(u32::to_le_bytes).collect();
    let profile = Profile::from_bytes(&bytes, EXPERTS).unwrap();
    let x = tokens(40, &mut rng);
    for [gpu, _] in one_card() {
        let settings = Settings {
            profile: Some(&profile),
            card: room(files[0], EXPERTS),
            ..Settings::default()
        };
        let (places, layers) = together(&files, &[gpu], settings, 8);
        let lies = |row: usize, id: usize| PlaceId((row + id) % 2);
        let want = [0, 1].map(|row| (0..EXPERTS).map(|id| lies(row, id)).collect::<Vec<_>>());
        assert_eq!(places.places(), want);
        for (row, (file, layer)) in files.into_iter().zip(&layers).enumerate() {
            let host = Laid::new(
                file,
                layer_in(file, 2, 0.0),
                [],
                Settings::default(),
                |_| MEMORY,
            );
            let out = run(&places, row, layer, &x);
            assert_near(&out, &host.run(&x), &format!("network {row}"));
        }
    }
}

/// On each architecture, a pass of many tokens has the host run the experts that no card holds where
/// it is the quicker by the latest times, and copies them over where the link is; it gives the host's
/// outputs either way and times the one that did the work.
#[test]
fn the_quicker_of_host_and_link_runs_the_experts_off_the_cards() {
    let mut rng = StdRng::seed_from_u64(61);
    let file = layer(62);
    let laid = |cards: &[&'static Gpu]| {
        let cards = cards.iter().copied();
        let moe = layer_in(file, 2, 0.0);
        Laid::new(file, moe, cards, Settings::default(), |_| MEMORY)
    };
    let x = tokens(4 * STEP_TOKENS, &mut rng);
    let want = laid(&[]).run(&x);
    for [card, _] in one_card() {
        for (link, host) in [(1e-3, 1e-9), (1e-9, 1e-3)] {
            let laid = laid(&[card]);
            {
                let state = &mut *laid.places.state();
                takes(&mut state.cards[0].link.up.prices, link);
                takes(&mut state.host, host);
            }
            assert_near(&laid.run(&x), &want, "a pass of many tokens");
            wait_for_copies(card);
            let state = &mut *laid.places.state();
            state.cards[0].link.learn(None).unwrap();
            let timed = [
                state.cards[0].link.up.prices.sizes() > 1,
                state.host.sizes() > 1,
            ];
            assert_eq!(timed, [link < host, host < link]);
        }
    }
}

/// On each architecture, what the host takes for the experts of a step, of as many tokens as the places count
/// as one, is kept apart from what it takes for those of more tokens, as it shares the work in other ways.
#[test]
fn the_hosts_experts_are_timed_apart_in_steps_and_in_chunks() {
    const MOST: u32 = 3;
    let mut rng = StdRng::seed_from_u64(67);
    let file = layer(68);
    for [gpu, _] in one_card() {
        for (count, want) in [(1, [1, 0]), (MOST, [1, 0]), (MOST + 1, [0, 1])] {
            let moe = layer_in(file, 2, 0.0);
            let laid = Laid::new(file, moe, [gpu], Settings::default(), |_| MEMORY);
            laid.places.steps_of_up_to(StepTokens(MOST));
            let count = usize::try_from(count).unwrap();
            takes(&mut laid.places.state().host, 1e-12);
            takes(&mut laid.places.state().cards[0].link.up.prices, 1.0);
            laid.run(&tokens(count, &mut rng));
            let state = laid.places.state();
            let timed = [state.steps.sizes(), state.host.sizes() - 1];
            assert_eq!(timed, want, "{count} tokens");
        }
    }
}

/// Has work priced by `prices` take `seconds` a byte, whatever its size.
fn takes(prices: &mut Prices, seconds: f64) {
    const MUCH: Bytes = Bytes::gib(1 << 10);
    let took = Duration::from_secs_f64(seconds * count(MUCH.0));
    (0..3).for_each(|_| prices.push(MUCH, took));
}

/// On each architecture, long passes copy as many experts ahead of a layer as the link has time for
/// by its latest times: none where it is slow, and where it is fast all that their memory holds; they
/// give the host's outputs either way.
#[test]
fn long_passes_copy_ahead_what_the_link_has_time_for() {
    let mut rng = StdRng::seed_from_u64(63);
    // Experts of more bytes than the rows of the tokens.
    let file = drawn(64, DIM, |_| [NumberFormat::F32; 3]);
    let x = tokens(LONG, &mut rng);
    let moe = layer_in(file, 2, 0.0);
    let want = Laid::new(file, moe, [], Settings::default(), |_| MEMORY).run(&x);
    for [card, _] in one_card() {
        for (link, host) in [(1e-3, 1e-12), (1e-15, 1e-3)] {
            let laid = loaded(file, [card], 2, None);
            {
                let state = &mut *laid.places.state();
                takes(&mut state.cards[0].link.up.prices, link);
                takes(&mut state.host, host);
            }
            for _ in 0..4 {
                assert_near(&laid.run(&x), &want, "a long pass");
            }
            let state = laid.places.state();
            let streaming = state.loans[0].long.as_ref().unwrap();
            let size = streaming.long.memories[0].size();
            let spare = streaming.long.spare.as_ref().unwrap();
            assert_eq!(spare.takes(size, 1.0), link < host);
        }
    }
}

/// On each architecture, long passes take memory for copies of the layer that has the most off the
/// card, and none for a larger one that lies there whole; both layers give the host's outputs.
#[test]
fn the_memory_for_copies_is_that_of_the_layer_most_off_the_card() {
    let mut rng = StdRng::seed_from_u64(70);
    let alike = |seed, kind| drawn_alike(8, seed, DIM, kind);
    let files =
        [(71, NumberFormat::IQ1_M), (72, NumberFormat::Q8_0)].map(|(seed, kind)| alike(seed, kind));
    let x = tokens(LONG, &mut rng);
    let [small, large] = files.map(|file| layer_in(file, 2, 0.0).routed.apart(ExpertId(0)));
    assert!(large > small);
    // The last layer's experts are the hotter ones.
    let counts = [[0_u32; 8], [1; 8]].into_iter().flatten();
    let bytes: Vec<u8> = counts.flat_map(u32::to_le_bytes).collect();
    let profile = Profile::from_bytes(&bytes, 8).unwrap();
    let settings = Settings {
        profile: Some(&profile),
        card: Bytes(8 * span(files[1]).0 + room(files[0], 2).0),
        ram: Some(Bytes(0)),
        ..Settings::default()
    };
    for [card, _] in one_card() {
        let (places, layers) = together(&files, &[card], settings, LONG);
        {
            let state = places.state();
            let streaming = state.loans[0].long.as_ref().unwrap();
            let sizes = |turns: &Turns| turns.memories.each_ref().map(CopyMemory::size);
            assert_eq!(sizes(&streaming.long), [Bytes(4 * small.0); 2]);
            assert_eq!(sizes(&streaming.short), [Bytes(2 * small.0); 2]);
        }
        for (row, (file, layer)) in files.into_iter().zip(&layers).enumerate() {
            let moe = layer_in(file, 2, 0.0);
            let host = Laid::new(file, moe, [], Settings::default(), |_| MEMORY);
            assert_near(&run(&places, row, layer, &x), &host.run(&x), "a long pass");
        }
    }
}

/// On each architecture, copies ahead of a layer give its outputs however soon the wait they go over
/// in ends: before they are laid out, with some of them queued, or with all.
#[test]
fn copies_ahead_go_over_until_a_wait_ends() {
    let mut rng = StdRng::seed_from_u64(66);
    let file = drawn(64, DIM, |_| [NumberFormat::F32; 3]);
    let x = tokens(LONG, &mut rng);
    let moe = layer_in(file, 2, 0.0);
    let want = Laid::new(file, moe, [], Settings::default(), |_| MEMORY).run(&x);
    for [card, _] in one_card() {
        let laid = loaded(file, [card], 2, None);
        for (polls, whole) in [(0, None), (2, Some(false)), (usize::MAX, Some(true))] {
            let mut held = laid.places.pass(Some(card), 0..1, LONG, None).unwrap();
            let state = &mut *held.state;
            let memory = &mut state.loans[0].long.as_mut().unwrap().long.memories[0];
            let mut handing = Handing {
                gpu: card,
                memory,
                hottest: Some(Hottest {
                    layer: laid.moe.next(),
                    cards: &state.cards,
                    reads: &state.read_heats,
                    weight: state.read_heats.weight(),
                    tokens: LONG,
                    spare: None,
                }),
                ahead: None,
            };
            let left = Cell::new(polls);
            let landed = || Ok(left.replace(left.get().saturating_sub(1)) == 0);
            handing.until(landed).unwrap();
            let queued = handing.ahead.as_ref().map(Ahead::is_queued);
            assert_eq!(queued, whole, "after {polls} polls");
            held.begun = handing.ahead;
            held.copy_ahead(&laid.moe, LONG).unwrap();
            let mut out = vec![0.0; x.len()];
            held.apply(&laid.moe, &x, &x, &mut out).unwrap();
            held.end().unwrap();
            assert_near(&out, &want, "after a wait");
        }
    }
}

/// The copies ahead of a layer are, of its experts that memory holds and no card runs, the hottest by the read heats
/// first, as many as the bytes allowed hold, or a share of them where none are told.
#[test]
fn copies_ahead_are_the_hottest_by_the_read_heats() {
    let mut rng = StdRng::seed_from_u64(68);
    let file = drawn(64, DIM, |_| [NumberFormat::F32; 3]);
    for [card, _] in one_card() {
        let laid = loaded(file, [card], 2, None);
        let mut state = laid.places.state();
        let next = laid.moe.next();
        let (row, routed) = (next.run.owner, Arc::clone(&next.routed));
        for id in (0..routed.count()).map(ExpertId) {
            state
                .read_heats
                .picked((row, id), Picks(rng.random_range(0..100)));
        }
        let weight = TokenCount(rng.random_range(1..64));
        let rate = |id: ExpertId| state.read_heats.rate((row, id), weight);
        let off: Vec<ExpertId> = (0..routed.count())
            .map(ExpertId)
            .filter(|&id| {
                routed.space(id).is_some() && !state.cards.iter().any(|card| card.runs((row, id)))
            })
            .collect();
        let apart = routed.apart(off[0]);
        assert!(
            off.iter().all(|&id| routed.apart(id) == apart),
            "experts alike in size"
        );
        for most in [None, Some(Bytes(apart.0 * rng.random_range(0..=off.len())))] {
            let size = Bytes(apart.0 * rng.random_range(0..=off.len()));
            let told = most.map(Spare::at_least);
            let hottest = Hottest {
                layer: laid.moe.next(),
                cards: &state.cards,
                reads: &state.read_heats,
                weight,
                tokens: LONG,
                spare: told.as_ref(),
            };
            let chosen = hottest.chosen(size);
            assert!(chosen.iter().all(|id| off.contains(id)));
            assert!(chosen.windows(2).all(|two| rate(two[0]) >= rate(two[1])));
            let coldest = chosen.last().map_or(f64::INFINITY, |&id| rate(id));
            assert!(
                off.iter()
                    .filter(|id| !chosen.contains(id))
                    .all(|&id| rate(id) <= coldest)
            );
            let share = most.map_or(AHEAD_SHARE.of(off.len()), |_| off.len());
            let fit = most.map_or(size, |most| most.min(size)).0 / apart.0;
            assert_eq!(chosen.len(), share.min(fit), "{most:?} in {size:?}");
        }
    }
}

/// On each architecture, with one card or two, the layers of a long pass give the host's outputs
/// while the copies ahead of each go over in the waits of the one before.
#[test]
fn long_passes_copy_ahead_while_a_layer_waits() {
    let mut rng = StdRng::seed_from_u64(67);
    let files = [64, 65].map(|seed| drawn(seed, DIM, |_| [NumberFormat::F32; 3]));
    let x = tokens(LONG, &mut rng);
    let want = files.map(|file| {
        let moe = layer_in(file, 2, 0.0);
        Laid::new(file, moe, [], Settings::default(), |_| MEMORY).run(&x)
    });
    let settings = Settings {
        ram: Some(Bytes(2 * span(files[0]).0)),
        card: room(files[0], 4),
        ..Settings::default()
    };
    for cards in one_card() {
        for count in [1, 2] {
            let (places, layers) = together(&files, &cards[..count], settings, LONG);
            {
                let state = &mut *places.state();
                takes(&mut state.cards[0].link.up.prices, 1e-15);
                takes(&mut state.host, 1e-18);
            }
            for _ in 0..3 {
                let mut held = places.pass(places.layers_on(), 0..2, LONG, None).unwrap();
                let mut out = vec![0.0; x.len()];
                held.copy_ahead(&layers[0], LONG).unwrap();
                held.announce(&layers[1], LONG);
                held.apply(&layers[0], &x, &x, &mut out).unwrap();
                assert_near(&out, &want[0], "the first layer");
                assert!(held.begun.iter().all(|ahead| ahead.run().row == 1));
                held.copy_ahead(&layers[1], LONG).unwrap();
                held.apply(&layers[1], &x, &x, &mut out).unwrap();
                assert_near(&out, &want[1], "the second layer");
                held.end().unwrap();
            }
        }
    }
}

/// On each architecture, with one card or two, the longest pass exchanges rows and sums with each
/// other place in memory locked when the experts were placed, and locks none as large itself.
#[test]
fn the_longest_pass_finds_its_memory_locked() {
    let mut rng = StdRng::seed_from_u64(68);
    let files = [layer(69)];
    let x = tokens(LONG, &mut rng);
    let settings = Settings {
        ram: Some(Bytes(0)),
        card: room(files[0], 2),
        ..Settings::default()
    };
    for own in several_of_each_architecture::<2>() {
        let cards = own.each_ref().map(|card| &**card);
        let locked = || cards.map(|card| card.locked_for(Bytes(size_of_val(&*x))));
        for count in [1, 2] {
            let [first, second] = locked();
            let (places, layers) = together(&files, &cards[..count], settings, LONG);
            let ready = locked();
            assert_eq!(ready, [first + count, second + count - 1], "{count} cards");
            takes(&mut places.state().host, 1e-18);
            let mut held = places.pass(places.layers_on(), 0..1, LONG, None).unwrap();
            held.apply(&layers[0], &x, &x, &mut vec![0.0; x.len()])
                .unwrap();
            held.end().unwrap();
            assert_eq!(locked(), ready, "{count} cards");
        }
    }
}

/// On each architecture, every expert on a card makes way for those a text picks, whichever layers
/// they are of and wherever these lie: layers of other counts and sizes start whole on one card or
/// two, and beside them memory holds one expert of each size, or of each card.
#[test]
fn experts_of_any_layer_make_way_for_those_of_any_other() {
    let mut rng = StdRng::seed_from_u64(60);
    let small = |experts, seed| drawn_alike(experts, seed, DIM, NumberFormat::IQ1_M);
    let (first, last) = (small(8, 61), small(6, 62));
    let (large, middle) = (drawn_alike(5, 63, DIM, NumberFormat::Q8_0), small(5, 64));
    let bytes = |file| (layer_in(file, 2, 0.0).routed.sizes(ExpertId(0))).map(|size| size.0);
    let bytes = |file| bytes(file).iter().sum::<usize>();
    let cases = [
        (
            [first, large, last],
            1,
            Bytes(room(last, 6).0 + 5 * span(large).0),
            bytes(first) + bytes(large),
            [vec![2; 8], vec![0; 5], vec![0; 6]],
            [0, 2, 1],
        ),
        (
            [first, middle, last],
            2,
            room(last, 6),
            2 * bytes(first),
            [[vec![2; 7], vec![1]].concat(), vec![1; 5], vec![0; 6]],
            [1, 0, 2],
        ),
    ];
    // Later layers are hotter, the second less than the last by picks of an expert that it does not have.
    let counts: [[u32; 8]; 3] = [[0; 8], [1, 1, 1, 1, 1, 0, 0, 5], [1, 1, 1, 1, 1, 1, 0, 0]];
    let bytes: Vec<u8> = (counts.into_iter().flatten().flat_map(u32::to_le_bytes)).collect();
    let profile = Profile::from_bytes(&bytes, 8).unwrap();
    for (files, count, card, ram, lie, texts) in cases {
        let host = files.map(|file| {
            let layer = layer_in(file, 2, 0.0);
            Laid::new(file, layer, [], Settings::default(), |_| MEMORY)
        });
        // Four tokens of each layer that pick more experts than memory has places to spare.
        let texts = texts.map(|row| {
            let text = iter::repeat_with(|| tokens(4, &mut rng)).find_map(|x| {
                let routes = host[row].moe.router.route(&x, &Pictured::NONE);
                let picks: BTreeSet<usize> = (routes.iter().flatten())
                    .map(|choice| choice.expert.0)
                    .collect();
                (4..=5).contains(&picks.len()).then_some((x, picks))
            });
            let (x, picks) = text.unwrap();
            (row, host[row].run(&x), x, picks)
        });
        for cards in one_card() {
            let settings = Settings {
                profile: Some(&profile),
                card,
                ram: Some(Bytes(ram)),
                ..Settings::default()
            };
            let (places, layers) = together(&files, &cards[..count], settings, 8);
            places.steps_of_up_to(StepTokens(4));
            let on = |place| if place == count { 2 } else { place };
            let at_start = places.for_good().into_iter();
            let at_start = at_start.map(|row| row.iter().map(|place| on(place.0)).collect());
            assert_eq!(at_start.collect::<Vec<Vec<_>>>(), lie);
            for (row, want, x, picks) in &texts {
                for pass in 0.. {
                    let lie = places.for_good();
                    assert!(pass < 50, "{picks:?} of layer {row} in {lie:?}");
                    assert_near(&run(&places, *row, &layers[*row], x), want, "a pass");
                    if picks.iter().all(|&id| lie[*row][id] == PlaceId(0)) {
                        break;
                    }
                    for gpu in &cards[..count] {
                        wait_for_copies(gpu);
                    }
                }
                let homes = layers.iter().zip(places.for_good());
                for (layer, lie) in homes {
                    let memory = |id| layer.routed.in_memory(ExpertId(id)).is_some();
                    let there = |(id, place): (usize, &PlaceId)| place.0 < count || memory(id);
                    assert!(lie.iter().enumerate().all(there), "an expert lost");
                }
            }
        }
    }
}

/// On each architecture, an expert gets the place in memory chosen for it, whatever becomes of the one
/// that gave it up before the copy is queued: here that one is back by then, in a smaller place.
#[test]
fn an_expert_gets_the_place_chosen_for_it() {
    let large = drawn_alike(5, 65, DIM, NumberFormat::Q8_0);
    let small = drawn_alike(8, 66, DIM, NumberFormat::IQ1_M);
    let [wide, moving, narrow] = [(0, ExpertId(0)), (1, ExpertId(0)), (1, ExpertId(1))];
    for [gpu, _] in one_card() {
        let seat = |expert| if expert == moving { on(0) } else { both(0) };
        let (places, layers) = laid_by(&[large, small], Some(gpu), seat);
        let queue = |run, layers| {
            places.state().queue_trades(run, layers).unwrap();
            wait_for_copies(gpu);
            places.state().arrive().unwrap();
        };
        places.state().trade(0, moving, wide);
        queue(1, 1);
        places.state().trade(0, wide, moving);
        places.state().trade(0, moving, narrow);
        places.state().trades.1 = 2;
        queue(1, 2);
        queue(2, 2);
        for (row, id) in [wide, moving] {
            let routed = &layers[row].routed;
            let there = routed.in_memory(id).expect("an expert in memory");
            for (matrix, file) in there.iter().zip(routed.file(id).iter()) {
                assert!(matrix.bytes() == file.bytes(), "expert {id:?} of row {row}");
            }
        }
        assert!(layers[narrow.0].routed.in_memory(narrow.1).is_none());
    }
}

/// On each architecture, the place of an expert that left a card stays free until another is copied
/// there, which the card runs once the copy is done.
#[test]
fn a_place_on_a_card_is_free_until_the_next_expert_is_there() {
    let file = layer(67);
    let [old, kept, new] = [0, 1, 2].map(|id| (0, ExpertId(id)));
    for [gpu, _] in one_card() {
        let seat = |expert| match expert {
            _ if expert == old => both(0),
            _ if expert == kept => on(0),
            _ => MEMORY,
        };
        let (places, layers) = laid_by(&[file], Some(gpu), seat);
        let on_card = || on_first_card(&places, gpu).into_keys().collect::<Vec<_>>();
        let place = places.state().free_slot(0, old);
        assert_eq!(on_card(), [(0, 1)], "once one left");
        let copy = places.state().copy_in(0, new, place).unwrap();
        (places.state().cards[0].expect(vec![copy], false)).unwrap();
        assert_eq!(on_card(), [(0, 1)], "while the next is on its way");
        wait_for_copies(gpu);
        places.state().arrive().unwrap();
        assert_eq!(on_card(), [(0, 1), (0, 2)], "once it is there");
        let bytes = layers[0].routed.file(new.1).iter().map(Matrix::bytes);
        let held = on_first_card(&places, gpu);
        assert!(
            held[&(0, 2)] == bytes.collect::<Vec<_>>().concat(),
            "its own bytes"
        );
    }
}

/// The layers of as many networks as memory needs to read one's experts from disk, on the first of
/// `cards`, or on the host without one, each expert where `seat` says.
pub(super) fn laid_by<'a>(
    files: &[&'a ModelFiles],
    cards: impl IntoIterator<Item = &'a Gpu>,
    seat: impl Fn(Owner) -> Seat,
) -> (Arc<Places<'a>>, Vec<Moe<'a>>) {
    laid_in(files, cards, Settings::default(), seat, 0)
}

/// As [`laid_by`], with `settings`, the last `looped` layers a drafter's, which steps run once more and reads not at all.
pub(super) fn laid_in<'a>(
    files: &[&'a ModelFiles],
    cards: impl IntoIterator<Item = &'a Gpu>,
    settings: Settings,
    seat: impl Fn(Owner) -> Seat,
    looped: usize,
) -> (Arc<Places<'a>>, Vec<Moe<'a>>) {
    let places = Places::new(cards, settings).unwrap();
    let gpu = places.layers_on();
    let join = |(row, file): (usize, &&'a ModelFiles)| {
        let mut layer = layer_in(file, 2, 0.0);
        if row + looped < files.len() {
            places.join(file, row, &mut layer, Runs::ALL);
        } else {
            let runs = Runs {
                steps: LayerType::Looped,
                reads: TokenCount(0),
            };
            places.join(file, row, &mut layer, runs);
        }
        read_dense(&mut layer, gpu);
        layer
    };
    let layers = files.iter().enumerate().map(join).collect();
    places.lay(files[0], seat);
    (places, layers)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    /// A read leaves a drafter's experts as hot as those of a layer it runs, whether its pass names the drafter's layer or not.
    #[test]
    fn a_read_keeps_a_drafters_experts_as_hot_as_the_trunks(
        reads in vec((2_usize..2_000, 1_usize..=2), 1..5),
    ) {
        let files = [layer(960), layer(961)];
        let (places, _) = laid_in(&files, None, Settings::default(), |_| MEMORY, 1);
        for (count, rows) in reads {
            places.pass(None, 0..rows, count, None).unwrap().end().unwrap();
            let picked = Picked {
                expert: ExpertId(3),
                tokens: Picks(u32::try_from(2 * count).unwrap()),
                first: FirstTokens::default(),
            };
            places.state().learn(Run::default(), count, vec![picked], false);
            let rates: Vec<f64> = places.rates().iter().map(|row| row.iter().sum()).collect();
            let [trunk, drafter] = rates[..] else { panic!("two layers") };
            prop_assert!((drafter / trunk - 1.0).abs() < 1e-9, "{drafter} for {trunk}");
        }
    }

    /// A pass of a drafter's layers alone, which runs their experts, notes no picks but theirs, however long it is.
    #[test]
    fn a_pass_of_drafts_heats_no_expert_it_did_not_pick(count in 1_usize..40) {
        let files = [layer(960), layer(961)];
        let (places, _) = laid_in(&files, None, Settings::default(), |_| MEMORY, 1);
        places.pass(None, 1..2, count, None).unwrap().end().unwrap();
        prop_assert!(places.rates().concat().iter().all(|&rate| rate == 0.0));
    }
}

/// A layer that runs twice a pass gives the same outputs in both runs, and its experts get the picks of both.
#[test]
fn a_layer_runs_again_with_its_own_experts() {
    let files = [layer(960), layer(961)];
    let (places, layers) = laid_by(&files, None, |_| MEMORY);
    let again = places.again(2, &layers[0]);
    let x = tokens(5, &mut StdRng::seed_from_u64(7));
    let mut held = places.pass(None, 0..3, 5, None).unwrap();
    let outs = [&layers[0], &layers[1], &again].map(|layer| {
        let mut out = vec![0.0; x.len()];
        held.enter(Some(layer)).unwrap();
        held.apply(layer, &x, &x, &mut out).unwrap();
        out
    });
    held.end().unwrap();
    assert_eq!(outs[2], outs[0]);
    assert_ne!(outs[1], outs[0]);
    let picks = places.take_picks();
    let of = |row: usize| picks[row].iter().map(|picks| picks.0).sum::<u32>();
    let run: u32 = 5 * 2 * DECODED.0;
    assert_eq!([0, 1, 2].map(of), [2 * run, run, 0]);
    let told = [places.places().len(), places.lent().len()];
    assert_eq!(told, [2, 2], "a page is told of each layer once");
    assert_eq!(
        [
            places.picked().len(),
            places.picked_in(PickedIn::Passes).len()
        ],
        [2, 2]
    );
}

/// The runs of a pass are its layers and those that run one of them once more, which have no experts of their own.
#[test]
fn a_run_names_the_layer_it_repeats() {
    let files = [layer(960), layer(961), layer(962)];
    let (places, layers) = laid_by(&files, None, |_| MEMORY);
    let _again = places.again(4, &layers[1]);
    let state = places.state();
    let runs = state.runs_in(0..5);
    assert_eq!(
        (&runs[..], state.joined(0..5)),
        (&[0, 1, 2, 4][..], vec![0, 1, 2])
    );
    assert_eq!(state.runs_in(2..5), [2], "without the layer it repeats");
    let told = state.layer_experts(&runs);
    let [first, .., last] = &told[..] else {
        panic!("four runs")
    };
    assert_eq!((first.experts.0, last.experts.0), (EXPERTS, 0));
    assert_eq!(
        (first.layer_type, first.picks),
        (LayerType::Once, last.picks)
    );
    assert_eq!(last.layer_type, LayerType::Repeats(Layer(1)));
}

/// A plan that readies places for a read counts no picks of a layer that reads run none of the experts of.
#[test]
fn a_read_picks_none_of_a_drafters_experts() {
    let files = [layer(960), layer(961)];
    let (places, _) = laid_in(&files, None, Settings::default(), |_| MEMORY, 1);
    let state = places.state();
    let picks = [0, 1].map(|row| state.layer(row).read_picks());
    assert_eq!(picks, [2, 0].map(ExpertCount));
}

/// Half of each layer's experts on disk, the rest in memory.
fn half_on_disk((_, ExpertId(id)): Owner) -> Seat {
    if id % 2 == 0 { DISK } else { MEMORY }
}

/// Experts make way for a run's by where the runs of their layers stand in the pass: none that a run beside it
/// runs, and first those of layers that no later run runs.
#[test]
fn experts_make_way_by_the_runs_of_their_layers() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(900 + seed)).collect();
    let (places, layers) = laid_by(&files, None, half_on_disk);
    let _runs = [(8, 2), (9, 3), (10, 4)].map(|(row, of)| places.again(row, &layers[of]));
    let mut state = places.state();
    for (row, last, first) in [
        (1, vec![3, 4, 5, 6, 7], vec![]),
        (4, vec![2, 6, 7], vec![0, 1]),
        (8, vec![4], vec![0, 1, 5, 6]),
        (10, vec![], vec![0, 1, 2, 5, 6, 7]),
    ] {
        let owner = state.owner(row);
        let mut spread = state.spread(0, Run { row, owner });
        let fetch = spread.disk.as_mut().expect("experts on disk");
        fetch.next = Some(0);
        let (leaving, _) = fetch.leaving();
        let rows: Vec<usize> = leaving.iter().map(|&(_, (row, _), _)| row).collect();
        let from = rows.iter().position(|row| first.contains(row));
        let (late, soon) = rows.split_at(from.unwrap_or(rows.len()));
        let of = |rows: &[usize]| BTreeSet::from_iter(rows.iter().copied());
        assert_eq!((of(late), of(soon)), (of(&last), of(&first)), "run {row}");
    }
}

/// Experts on disk give the outputs of experts in memory, on the host alone and beside a GPU, for one
/// token and for many; those picked are in memory then, and as many others on disk.
#[test]
fn experts_on_disk_run_as_those_in_memory() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(900 + seed)).collect();
    let gpus = iter::once(None).chain(one_card().map(|[gpu, _]| Some(gpu)));
    for gpu in gpus {
        let (memory, expected) = laid_by(&files, gpu, |_| MEMORY);
        let (disk, layers) = laid_by(&files, gpu, half_on_disk);
        let mut rng = StdRng::seed_from_u64(17);
        let there = disk.on_disk();
        assert_eq!(there.len(), files.len() * EXPERTS / 2);
        for count in [1, 1, 3, 40] {
            for row in 0..files.len() {
                let x = tokens(count, &mut rng);
                let _ = disk.take_picks();
                let got = run(&disk, row, &layers[row], &x);
                let want = run(&memory, row, &expected[row], &x);
                assert_near(
                    &got,
                    &want,
                    &format!("{count} tokens, GPU {}", gpu.is_some()),
                );
                let on_disk = disk.on_disk();
                assert_eq!(on_disk.len(), there.len());
                let picks = disk.take_picks();
                let picked = |&(row, id): &Owner| picks[row][id.0] != Picks(0);
                assert!(!on_disk.iter().any(picked), "{count} tokens");
            }
        }
        assert_ne!(disk.on_disk(), there);
    }
}

/// The experts that the disk alone holds lie in the place behind memory's, also once a pass has changed which.
#[test]
fn experts_on_disk_lie_behind_those_in_memory() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(900 + seed)).collect();
    let (places, layers) = laid_by(&files, None, half_on_disk);
    let behind = || -> Vec<Owner> {
        let lie = places.places();
        let experts = (lie.iter().enumerate())
            .flat_map(|(row, lie)| (0..lie.len()).map(move |id| (row, ExpertId(id))));
        experts
            .filter(|&(row, id)| lie[row][id.0] == PlaceId(1))
            .collect()
    };
    let there = behind();
    assert_eq!(there.len(), files.len() * EXPERTS / 2);
    let half = Contents {
        copies: ExpertCount(0),
        bytes: Bytes(there.len() * bytes(files[0])),
        card: None,
    };
    assert_eq!(places.contents(), [half; 2]);
    let x = tokens(3, &mut StdRng::seed_from_u64(23));
    for (row, layer) in layers.iter().enumerate() {
        run(&places, row, layer, &x);
        assert_eq!(behind(), places.on_disk());
    }
    assert_ne!(behind(), there);
}

/// Experts that a file holds in planes give the outputs of the same experts in blocks, whether the load
/// brings them to memory or to a card, or a pass that picks them from disk.
#[test]
fn experts_in_planes_run_as_those_in_blocks() {
    let kinds = |_| [NumberFormat::MXFP4; 3];
    let blocks: Vec<&ModelFiles> = (0..8).map(|seed| drawn(940 + seed, DIM, kinds)).collect();
    let planes: Vec<ModelFiles> = blocks.iter().map(|file| in_planes(file)).collect();
    run_alike(&blocks, &planes.iter().collect::<Vec<_>>());
}

/// As those in planes, experts whose matrices up and down a file holds packed together.
#[test]
fn packed_experts_run_as_those_in_blocks() {
    let shape = [DIM; 2];
    let order = |side| Order::Packed(Packed::new(side, shape).unwrap());
    let orders = [(1, order(Side::Up)), (2, order(Side::Down))];
    let files = (0..8).map(|seed| drawn_joined(980 + seed, DIM, drawn_packed, &orders));
    let (packed, blocks): (Vec<_>, Vec<_>) = files.map(|[packed, blocks]| (packed, blocks)).unzip();
    run_alike(&blocks, &packed);
}

/// As those in planes, experts in `NVFP4` in Basalt's form.
#[test]
fn experts_in_one_run_of_bytes_run_as_those_in_blocks() {
    let parts = basalt::Part::of_expert(basalt::Form::Nvfp4, [DIM; 2]).unwrap();
    let orders: Vec<_> = parts.map(Order::Basalt).into_iter().enumerate().collect();
    let files = (0..8).map(|seed| drawn_joined(1020 + seed, DIM, drawn_nvfp4, &orders));
    let (joined, blocks): (Vec<_>, Vec<_>) = files.map(|[joined, blocks]| (joined, blocks)).unzip();
    run_alike(&blocks, &joined);
}

/// Checks that the experts of the layers in `stored` give the outputs of those in `blocks`, from memory, a card and disk.
fn run_alike(blocks: &[&ModelFiles], stored: &[&ModelFiles]) {
    let mut rng = StdRng::seed_from_u64(19);
    let x = tokens(40, &mut rng);
    let everywhere = |(_, ExpertId(id)): Owner| [on(0), MEMORY, DISK][id % 3];
    let gpus = iter::once(None).chain(one_card().map(|[gpu, _]| Some(gpu)));
    for gpu in gpus {
        let seat = if gpu.is_some() {
            everywhere
        } else {
            half_on_disk
        };
        let (whole, expected) = laid_by(blocks, gpu, seat);
        let (laid, layers) = laid_by(stored, gpu, seat);
        for row in 0..blocks.len() {
            let want = run(&whole, row, &expected[row], &x);
            let got = run(&laid, row, &layers[row], &x);
            assert_near(&got, &want, &format!("layer {row}, GPU {}", gpu.is_some()));
        }
    }
}

/// Experts in STQ, each matrix at a rate of its own, give the host the outputs of their decoded weights but for
/// the rounding of tokens to 13 bits, from memory and from disk, for one token and for many.
#[test]
fn experts_in_stq_run_as_their_decoded_weights() {
    let rate = |words| NumberFormat::STQ(Rate::new(words).unwrap());
    let kinds = |e: usize| [[40, 44, 64], [48, 48, 48], [24, 26, 60]][e % 3].map(rate);
    let files: Vec<&ModelFiles> = (0..8).map(|seed| drawn(960 + seed, DIM, kinds)).collect();
    let floats: Vec<&ModelFiles> = files.iter().map(|file| stq_decoded(file)).collect();
    let (whole, expected) = laid_by(&floats, None, |_| MEMORY);
    let (places, layers) = laid_by(&files, None, half_on_disk);
    let mut rng = StdRng::seed_from_u64(22);
    let there = places.on_disk();
    for count in [1, 1, 3, 40] {
        for row in 0..files.len() {
            let x = tokens(count, &mut rng);
            let got = run(&places, row, &layers[row], &x);
            let want = run(&whole, row, &expected[row], &x);
            assert_within(0.002, &got, &want, &format!("{count} tokens, layer {row}"));
        }
    }
    assert_ne!(places.on_disk(), there, "experts read from disk");
}

/// A model within a limit leaves its coldest experts on disk, and runs long passes, each layer's read
/// ahead of it, as one that memory holds whole; as many lack a place after a pass, whole or given up.
#[test]
fn long_passes_run_experts_on_disk() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(920 + seed)).collect();
    let mut rng = StdRng::seed_from_u64(18);
    let x = tokens(LONG, &mut rng);
    for [gpu, _] in one_card() {
        let settings = |most| Settings {
            card: room(files[0], 6),
            most,
            ..Settings::default()
        };
        let (whole, expected) = together(&files, &[gpu], settings(None), LONG);
        let limit = Some(Bytes(40 * bytes(files[0])));
        let (within, layers) = together(&files, &[gpu], settings(limit), LONG);
        assert_eq!(whole.on_disk(), []);
        let lacking = within.lacking();
        assert_eq!(lacking, files.len() * EXPERTS - 46);
        for given_up in [false, true, false] {
            let mut held = within.pass(Some(gpu), 0..files.len(), LONG, None).unwrap();
            for (row, layer) in layers.iter().enumerate() {
                let next = layers.get(row + 1);
                held.copy_ahead(layer, LONG).unwrap();
                if let Some(next) = next {
                    held.announce(next, LONG);
                }
                let mut got = vec![0.0; x.len()];
                held.apply(layer, &x, &x, &mut got).unwrap();
                let want = run(&whole, row, &expected[row], &x);
                assert_near(&got, &want, &format!("layer {row}"));
                let ahead = held.state.disk.as_ref().unwrap().read_ahead();
                assert_eq!(ahead, next.map(|_| row + 1));
                if given_up && row == 4 {
                    break;
                }
            }
            held.end().unwrap();
            if !given_up {
                assert_eq!(within.lacking(), lacking);
            }
        }
    }
}

/// A layer whose experts are larger than the others', too few to leave any on disk, has them all in
/// memory for each long pass, wherever it runs: smaller ones never take their places.
#[test]
fn smaller_experts_from_disk_leave_larger_ones_their_places() {
    let [gpu, _] = one_card().next().unwrap();
    let mut rng = StdRng::seed_from_u64(21);
    let x = tokens(LONG, &mut rng);
    for large in [2, 4, 7] {
        let file = |row: usize| {
            let kind = [NumberFormat::IQ1_M, NumberFormat::Q8_0][usize::from(row == large)];
            drawn(960 + row as u64, DIM, |_| [kind; 3])
        };
        let files: Vec<&ModelFiles> = (0..10).map(file).collect();
        let settings = Settings {
            card: room(files[0], 6),
            most: Some(Bytes(33 * bytes(files[0]) + EXPERTS * bytes(files[large]))),
            ..Settings::default()
        };
        let (places, layers) = together(&files, &[gpu], settings, LONG);
        let there = places.on_disk().len();
        for _ in 0..2 {
            let mut held = places.pass(Some(gpu), 0..files.len(), LONG, None).unwrap();
            for (row, layer) in layers.iter().enumerate() {
                held.copy_ahead(layer, LONG).unwrap();
                if let Some(next) = layers.get(row + 1) {
                    held.announce(next, LONG);
                }
                held.apply(layer, &x, &x, &mut vec![0.0; x.len()]).unwrap();
            }
            held.end().unwrap();
            let on_disk = places.on_disk();
            assert_eq!(on_disk.len(), there);
            assert!(on_disk.iter().all(|&(row, _)| row != large), "{on_disk:?}");
        }
    }
}

/// Experts that memory needs places for lie there even where it is to hold none, and run.
#[test]
fn the_few_places_experts_need_are_taken_all_the_same() {
    let file = layer(950);
    let x = tokens(40, &mut StdRng::seed_from_u64(20));
    let settings = |most| Settings {
        most,
        ..Settings::default()
    };
    let placed = |most| {
        let laid = Laid::placed(file, layer_in(file, 2, 0.0), [], settings(most), LONG);
        (laid.places.on_disk(), laid.run(&x))
    };
    assert_eq!(placed(Some(Bytes(0))), placed(None));
}

/// Reads from disk that a layer waits for are timed where they are of one expert.
#[test]
fn reads_of_one_expert_are_timed() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(980 + seed)).collect();
    let (places, layers) = laid_by(&files, None, half_on_disk);
    let mut rng = StdRng::seed_from_u64(22);
    let mut alone = 0;
    for (row, layer) in layers.iter().enumerate() {
        let before = places.on_disk();
        let _ = places.take_picks();
        run(&places, row, layer, &tokens(1, &mut rng));
        let picks = places.take_picks();
        let picked = |&&(of, id): &&Owner| of == row && picks[of][id.0] != Picks(0);
        alone += usize::from(before.iter().filter(picked).count() == 1);
    }
    assert!(alone > 0);
    assert_eq!(places.state().disk.as_ref().unwrap().one.held(), alone);
}

/// Reads from disk that a layer waits for are timed by how many experts they bring at once.
#[test]
fn reads_are_timed_by_how_many_experts_come_at_once() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(1060 + seed)).collect();
    let (places, layers) = laid_by(&files, None, half_on_disk);
    let mut rng = StdRng::seed_from_u64(26);
    let mut reads = BTreeMap::new();
    for (row, layer) in layers.iter().enumerate() {
        let before = places.on_disk();
        let _ = places.take_picks();
        run(&places, row, layer, &tokens(1 + row % 2, &mut rng));
        let picks = places.take_picks();
        let picked = |&&(of, id): &&Owner| of == row && picks[of][id.0] != Picks(0);
        if let Some(size) = before.iter().filter(picked).count().checked_ilog2() {
            *reads.entry(size).or_insert(0) += 1;
        }
    }
    assert!(reads.len() > 1, "{reads:?}");
    assert_eq!(places.state().reads.held(), reads);
}

/// The host tells its room and the layers' experts, and how fast it read experts from disk and ran them
/// once it timed both; a host without cards tells of none.
#[test]
fn the_host_tells_how_fast_it_read_and_ran_experts() {
    let files: Vec<&ModelFiles> = (0..2).map(|seed| layer(990 + seed)).collect();
    let (places, _) = laid_by(&files, None, half_on_disk);
    let lanes = |places: &Places| serde_json::to_value(places.lanes()).unwrap();
    let each = places.state().layer(0).needs(ExpertId(0));
    let experts = |row| json!({"row": row, "experts": EXPERTS, "bytes": each, "picks": 2, "layer_type": "once"});
    let untimed = json!({
        "cards": [],
        "host": {
            "room_bytes": each.0 * EXPERTS,
            "places": [{"bytes": each, "count": EXPERTS}],
            "reads_at_once": 8,
            "times_over": 2,
            "one_from_disk": null,
            "from_disk": [],
            "passes": [],
            "steps": [],
            "trip": null,
        },
        "begins": [],
        "layers": [],
        "heads": [],
        "mib_copied_adds": null,
        "mib_on_host_adds": null,
        "experts": [experts(0), experts(1)],
    });
    assert_eq!(lanes(&places), untimed);
    {
        let mut state = places.state();
        takes(&mut state.host, 1e-12);
        let disk = state.disk.as_mut().unwrap();
        (0..3).for_each(|_| disk.one.push(1e-9));
        let second = Duration::from_secs(1);
        for _ in 0..3 {
            (state.reads).push(ExpertCount(5), Bytes(3_000_000_000), second);
        }
    }
    let told = lanes(&places);
    let near = |value: &Value, want: f64| (value.as_f64().unwrap() / want - 1.0).abs() < 1e-6;
    assert!(
        near(&told["host"]["one_from_disk"]["bytes_per_second"], 1e9),
        "{told}"
    );
    let at_once = &told["host"]["from_disk"][0];
    assert_eq!(at_once["experts"], 4);
    assert!(near(&at_once["bytes_per_second"], 3e9), "{told}");
    assert_eq!(
        told["host"]["passes"][0]["bytes"],
        json!(Bytes::gib(1 << 10).0)
    );
    assert!(
        near(&told["host"]["passes"][0]["bytes_per_second"], 1e12),
        "{told}"
    );
    assert_eq!(told["host"]["steps"], json!([]));
}

/// The outputs of `layers` for one pass of the tokens of `x` through each of them, after which the
/// experts on their way are there.
fn run_all(places: &Places<'static>, layers: &[Moe<'static>], x: &[f32]) -> Vec<Vec<f32>> {
    let (gpu, count) = (places.layers_on().unwrap(), x.len() / DIM);
    let mut held = places
        .pass(Some(gpu), 0..layers.len(), count, None)
        .unwrap();
    let outs = layers.iter().map(|layer| {
        let mut out = vec![0.0; x.len()];
        held.apply(layer, x, x, &mut out).unwrap();
        out
    });
    let outs = outs.collect();
    held.end().unwrap();
    wait_for_copies(gpu);
    places.state().arrive().unwrap();
    outs
}

/// How many experts of `places` a card holds and memory too.
fn held_twice(places: &Places) -> usize {
    let state = places.state();
    let twice = |&(row, id): &Owner| {
        state.cards[0].runs_for_good((row, id)) && state.layer(row).routed.space(id).is_some()
    };
    state.experts().filter(twice).count()
}

/// The layers of `files` on `gpu`, each expert where `seat` says and all as hot as one another, where
/// the host takes a nanosecond and a read from disk `read` seconds a byte, and at most `ram` bytes of
/// memory hold experts on the GPU too.
fn tight(
    files: &[&'static ModelFiles],
    gpu: &'static Gpu,
    seat: impl Fn(usize) -> Seat,
    read: f64,
    ram: Option<Bytes>,
) -> (Arc<Places<'static>>, Vec<Moe<'static>>) {
    let (places, layers) = laid_by(files, Some(gpu), |(_, ExpertId(id))| seat(id));
    {
        let mut state = places.state();
        state.ram = ram;
        for row in 0..files.len() {
            state.heats.join(row, vec![Heat::steady(0.01); EXPERTS]);
        }
        takes(&mut state.steps, 1e-9);
        let one = &mut state.disk.as_mut().unwrap().one;
        // As many as are kept, so that the few reads of a test do not change what is typical.
        (0..15).for_each(|_| one.push(read));
    }
    (places, layers)
}

/// Where no expert on the GPU has a copy in memory, the coldest there leave it for such copies, until
/// the GPU runs what the text picks, but only where reads from disk cost less than that saves and
/// within the memory for copies; the outputs stay the same, also for tokens that pick every expert.
#[test]
fn the_coldest_make_way_for_copies_where_that_saves_time() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(1000 + seed)).collect();
    let seat = |id| match id {
        0 | 1 => on(0),
        6 | 7 => DISK,
        _ => MEMORY,
    };
    let mut rng = StdRng::seed_from_u64(23);
    let (text, many) = (tokens(1, &mut rng), tokens(40, &mut rng));
    for [gpu, _] in one_card() {
        let (whole, expected) = laid_by(&files, Some(gpu), |_| MEMORY);
        let want = [&text, &many].map(|x| run_all(&whole, &expected, x));
        let two = Bytes(2 * bytes(files[0]));
        for (read, ram, most) in [
            (0.0, None, usize::MAX),
            (1e-3, None, 0),
            (0.0, Some(two), 2),
        ] {
            let (places, layers) = tight(&files, gpu, seat, read, ram);
            let there = places.on_disk().len();
            let near = |x: &[f32], want: &[Vec<f32>]| {
                for (got, want) in run_all(&places, &layers, x).iter().zip(want) {
                    assert_near(got, want, &format!("{} tokens", x.len() / DIM));
                }
            };
            let _ = places.take_picks();
            near(&text, &want[0]);
            let picks = places.take_picks();
            let picked = |&(row, id): &Owner| picks[row][id.0] != Picks(0);
            let experts = (0..files.len()).flat_map(|row| (0..EXPERTS).map(move |id| (row, id)));
            let experts = experts.map(|(row, id)| (row, ExpertId(id)));
            let picked: Vec<Owner> = experts.filter(picked).collect();
            let arrived = || {
                let lie = places.for_good();
                picked.iter().all(|&(row, id)| lie[row][id.0] == PlaceId(0))
            };
            for _ in 0..if most > 0 { 30 } else { 8 } {
                if arrived() {
                    break;
                }
                near(&text, &want[0]);
            }
            let twice = held_twice(&places);
            assert_eq!(places.on_disk().len(), there + twice, "a place for each");
            assert!(twice <= most, "{twice} in memory too");
            assert_eq!((arrived(), twice > 0), (most > 0, most > 0));
            near(&many, &want[1]);
        }
    }
}

/// The copies of experts that change places while an answer is written are timed on their way to the
/// card and back to memory, by the bytes of an expert.
#[test]
fn the_copies_of_swaps_are_timed_each_way() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(1040 + seed)).collect();
    let seat = |id| match id {
        0 | 1 => on(0),
        6 | 7 => DISK,
        _ => MEMORY,
    };
    let mut rng = StdRng::seed_from_u64(25);
    for [gpu, _] in one_card() {
        let (places, layers) = tight(&files, gpu, seat, 0.0, None);
        for _ in 0..30 {
            run_all(&places, &layers, &tokens(1, &mut rng));
        }
        let state = places.state();
        let link = &state.cards[0].link;
        let timed = [&link.up, &link.down].map(|way| way.prices.sizes());
        assert!(timed.iter().all(|sizes| *sizes > 0), "{timed:?}");
    }
}

/// The bytes of each expert that the first card holds, by its layer's row and its own number.
fn on_first_card(places: &Places<'static>, gpu: &Gpu) -> BTreeMap<(usize, usize), Vec<u8>> {
    let state = places.state();
    let mut held = BTreeMap::new();
    let layers = state.layers.iter().enumerate();
    for (row, layer) in layers.filter_map(|(row, layer)| Some((row, layer.as_ref()?))) {
        for id in 0..layer.routed.count() {
            let Some(copy) = state.cards[0].copies(row).get(ExpertId(id)) else {
                continue;
            };
            let file = layer.routed.file(ExpertId(id));
            let memory = blank(file, gpu).unwrap();
            let to = file.with(memory.matrices(file.iter()));
            for (matrix, to) in copy.matrices_on(gpu).unwrap().each().zip(to.iter()) {
                // SAFETY: nothing reads the memory until the GPU is done.
                unsafe { gpu.copy_back(matrix, to.bytes()) }.unwrap();
            }
            gpu.mark_copies().unwrap().wait().unwrap();
            held.insert(
                (row, id),
                to.iter().map(Matrix::bytes).collect::<Vec<_>>().concat(),
            );
        }
    }
    held
}

/// Every way that no pass used is timed until each has a speed, then each once more when asked anew; every
/// expert keeps its place and its bytes.
#[test]
fn ways_that_passes_leave_unused_are_timed_between_them() {
    let files: Vec<&ModelFiles> = (0..3).map(|seed| layer(1070 + seed)).collect();
    let mut rng = StdRng::seed_from_u64(27);
    let x = tokens(40, &mut rng);
    let gpus = one_card().map(|[gpu, _]| Some(gpu));
    for gpu in iter::once(None).chain(gpus) {
        let seat = |(_, ExpertId(id)): Owner| match gpu {
            Some(_) if id < 3 => on(0),
            _ => MEMORY,
        };
        let (places, layers) = laid_by(&files, gpu, seat);
        for (row, layer) in layers.iter().enumerate() {
            run(&places, row, layer, &x);
        }
        let lie = || (places.places(), gpu.map(|gpu| on_first_card(&places, gpu)));
        let before = lie();
        let mut unused = Unused::default();
        // How many reads of one, two, four and eight experts are timed, each as often.
        for times in [3, 4] {
            while unused.slice(&places).unwrap() {}
            let held = BTreeMap::from([0, 1, 2, 3].map(|size| (size, times)));
            assert_eq!(places.state().reads.held(), held);
            unused.give_way();
        }
        let told = serde_json::to_value(places.lanes()).unwrap();
        let reads = told["host"]["from_disk"].as_array().unwrap();
        let reads: Vec<&Value> = reads.iter().map(|read| &read["experts"]).collect();
        assert_eq!(reads, [1, 2, 4, 8], "{told}");
        for way in gpu.iter().flat_map(|_| ["from_host", "to_host"]) {
            let speeds = told["cards"][0][way].as_array().unwrap();
            assert!(!speeds.is_empty(), "{way}: {told}");
        }
        assert!(before == lie(), "an expert moved or changed");
    }
}

/// Copies in memory that no choice of trades needed for long give their places to the experts that the
/// text brings from disk, which leaves fewer there; until then, as many stay as at first.
#[test]
fn copies_without_use_give_their_places_to_experts_from_disk() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(1020 + seed)).collect();
    let seat = |id| match id {
        0..4 => both(0),
        6 | 7 => DISK,
        _ => MEMORY,
    };
    let mut rng = StdRng::seed_from_u64(24);
    let text = tokens(1, &mut rng);
    for [gpu, _] in one_card() {
        let (places, layers) = tight(&files, gpu, seat, 0.0, None);
        let there = places.on_disk().len();
        for _ in 0..31 {
            run_all(&places, &layers, &text);
            assert_eq!((places.on_disk().len(), held_twice(&places)), (there, 32));
        }
        for _ in 0..10 {
            run_all(&places, &layers, &tokens(1, &mut rng));
        }
        let (left, twice) = (places.on_disk().len(), held_twice(&places));
        assert!(left < there, "{left} of {there} on disk");
        assert_eq!(there - left, 32 - twice, "a place for each");
    }
}

/// A layer that runs but the last tokens of a pass picks the experts of a picture's among them by their own bias.
#[test]
fn the_last_tokens_of_a_pass_keep_their_kind() {
    let file = layer(948);
    let mut moe = layer_in(file, 2, 0.0);
    // Far enough apart that each token of a picture goes to the first two experts.
    let bias = (0..moe.routed.count()).map(|id| if id < 2 { 100.0 } else { 0.0 });
    let router = Arc::into_inner(moe.router).expect("a router of one run");
    moe.router = Arc::new(router.with_pictures(bias.collect()));
    let laid = Laid::new(file, moe, [], Settings::default(), |_| MEMORY);
    let run = |x: &[f32], of: usize, picture: Range<usize>| {
        let shown: Vec<TokenId> = (0..of)
            .map(|token| TokenId(u32::from(picture.contains(&token))))
            .collect();
        let mut held = laid.places.pass(None, 0..1, of, None).unwrap();
        held.show(Pictured::among(&shown, Some(TokenId(1))));
        let mut out = vec![0.0; x.len()];
        held.apply(&laid.moe, x, x, &mut out).unwrap();
        held.end().unwrap();
        out
    };
    let x = tokens(4, &mut StdRng::seed_from_u64(20));
    let (shown, text) = x.split_at(2 * DIM);
    let want = [run(shown, 2, 0..2), run(text, 2, 0..0)].concat();
    assert_ne!(want, run(&x, 4, 0..0), "a bias that tells");
    assert_near(&run(&x, 10, 1..8), &want, "the last four of ten");
}

/// An expert whose file ends early fails its pass, and the next passes run.
#[test]
fn a_failed_read_fails_its_pass_alone() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(940 + seed)).collect();
    let (places, layers) = laid_by(&files, None, half_on_disk);
    let mut rng = StdRng::seed_from_u64(19);
    let x = tokens(40, &mut rng);
    let cut = files[0].paths().next().unwrap();
    let cut = fs::OpenOptions::new().write(true).open(cut).unwrap();
    cut.set_len(0).unwrap();
    let mut held = places.pass(None, 0..1, 40, None).unwrap();
    let failed = held.apply(&layers[0], &x, &x, &mut vec![0.0; x.len()]);
    assert!(matches!(failed, Err(GpuError::Disk(_))), "{failed:?}");
    drop(held);
    let (memory, expected) = laid_by(&files[3..4], None, |_| MEMORY);
    let got = run(&places, 3, &layers[3], &x);
    assert_eq!(got, run(&memory, 0, &expected[0], &x));
}

/// A load tells how fast experts are copied to the card that it brought some to, as all matrices of one.
#[test]
fn a_load_times_the_copies_of_experts_to_the_cards() {
    let file = layer(62);
    let activations = [
        Activation::SwiGlu { limit: 0.0 },
        Activation::SquaredRelu { limit: 0.2 },
    ];
    let each = |[gpu, _]: [_; 2]| activations.map(|activation| (gpu, activation));
    for (gpu, activation) in one_card().flat_map(each) {
        let moe = layer_of(file, 2, activation);
        let matrix = moe.routed.sizes(ExpertId(0)).map(|size| size.0);
        let settings = Settings {
            card: room(file, 3),
            ..Settings::default()
        };
        let laid = Laid::placed(file, moe, [gpu], settings, 1);
        let state = laid.places.state();
        let up = &state.cards[0].link.up.prices;
        let bytes = matrix.map(|bytes| Bytes(activation.inner() * bytes + bytes));
        assert!(bytes.each().any(|bytes| up.times(bytes) > 0));
    }
}

/// Steps on trial leave every expert where it is and as hot as it was, and unnoticed ones teach nothing of what the parts
/// of a step take either; those of answers do not.
#[test]
fn steps_on_trial_move_no_expert_and_heat_none() {
    let file = layer(60);
    for [gpu, _] in one_card() {
        let settings = Settings {
            card: room(file, 3),
            ..Settings::default()
        };
        let seat = |id| if id < 3 { both(0) } else { MEMORY };
        let laid = Laid::new(file, layer_in(file, 2, 0.0), [gpu], settings, seat);
        let mut rng = StdRng::seed_from_u64(61);
        let mut steps = || {
            for _ in 0..16 {
                laid.run(&tokens(1, &mut rng));
                step(
                    &laid.places,
                    slice::from_ref(&laid.moe),
                    &tokens(1, &mut rng),
                );
                wait_for_copies(gpu);
            }
        };
        let lie = || {
            let heats = format!("{:?}", laid.places.state().heats);
            (laid.places.places(), heats)
        };
        let taught = || format!("{:?}", laid.places.state().besides);
        let (before, knew) = (lie(), taught());
        laid.places.unnoticed(&mut steps);
        assert_eq!((&lie(), &taught()), (&before, &knew));
        laid.places.on_trial(&mut steps);
        assert_eq!(lie(), before);
        assert_ne!(taught(), knew);
        steps();
        let after = lie();
        assert!(after.0 != before.0 && after.1 != before.1);
    }
}
