use super::beside::Beside;
use crate::experts::card::Place;
use crate::experts::fixture::{
    DISK, Laid, MEMORY, both, drawn_alike, on, step, step_ahead, step_from, wait_for_copies,
};
use crate::experts::pictured::Pictured;
use crate::experts::places::basis::tests::{EXPERTS, LAYERS};
use crate::experts::places::foretold::Scoring;
use crate::experts::places::pool::Pool;
use crate::experts::places::tests::{
    DIM, assert_within, laid_by, laid_in, layer, lend, loaded, one_card, span, tokens,
};
use crate::experts::places::{Lending, Places, Settings, State};
use crate::experts::{ExpertBonus, ExpertId, Moe, Owner, PlaceId};
use crate::gpu::{Bytes, Gpu, Tokens, opened_for_models};
use crate::model_files::{ModelFiles, NumberFormat};
use crate::rows::RowKernels;
use crate::stats::glados::{Cut, Watch};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::iter;
use std::slice;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use yas_plan::flow::{By, Doublings, Flows};
use yas_plan::heat::Heats;
use yas_plan::live::{CPU, READ, Told, device_of, pool_of, setup_of, up_of};
use yas_plan::plan::Item;
use yas_plan::planner::Hottest;
use yas_plan::units::StepTokens;
use yas_plan::units::{Chance, DeviceId, LaneId, Layer, RunCount};

/// The most that a single token's output is off by the rounding of experts' inputs to int8, of its norm.
const ROUNDING: f64 = 0.05;

/// The period of a page that asks once an hour, whose watch stays on through slow steps.
const HOURLY: Duration = Duration::from_secs(3600);

/// Layers whose experts lie in `cards`, in memory and on disk, every other of larger experts, and the same
/// layers with every expert on the first card.
fn laid(cards: &[&'static Gpu]) -> [(Arc<Places<'static>>, Vec<Moe<'static>>); 2] {
    laid_with(cards, 0)
}

/// As [`laid`], the last `looped` layers of the first a drafter's, which steps run once more.
fn laid_with(
    cards: &[&'static Gpu],
    looped: usize,
) -> [(Arc<Places<'static>>, Vec<Moe<'static>>); 2] {
    let kinds = [NumberFormat::IQ1_M, NumberFormat::IQ4_NL]
        .into_iter()
        .cycle();
    let file = |(seed, kind)| drawn_alike(EXPERTS, seed, DIM, kind);
    let files: Vec<&ModelFiles> = (1200..).zip(kinds.take(LAYERS)).map(file).collect();
    let last = cards.len() - 1;
    let settings = Settings {
        ram: None,
        ..Settings::default()
    };
    let seat = |(_, ExpertId(id)): Owner| match id {
        0 => on(0),
        1 => on(last),
        2 => both(0),
        7 => DISK,
        _ => MEMORY,
    };
    let part = laid_in(&files, cards.iter().copied(), settings, seat, looped);
    let whole = laid_by(&files, cards[..1].iter().copied(), |_| on(0));
    [part, whole].map(|(places, mut layers)| {
        // Steps give what the routed experts do, with a table or without.
        for moe in &mut layers {
            moe.shared = None;
        }
        (places, layers)
    })
}

/// Each layer's output for a token from those of its picks.
fn sums(picks: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let sum = |rows: &Vec<f32>| {
        let value = |i| rows.iter().skip(i).step_by(DIM).sum();
        (0..DIM).map(value).collect()
    };
    picks.iter().map(sum).collect()
}

/// Runs the token `x` through the one layer of `laid`.
fn step_of(laid: &Laid<'static>, x: &[f32]) -> Vec<f32> {
    let picks = step(&laid.places, slice::from_ref(&laid.moe), x);
    sums(&picks).remove(0)
}

/// Times the steps through `layers` and the ways of experts as a load does, then runs a step of a single token,
/// which goes by a plan.
fn plan(places: &Places<'static>, layers: &[Moe<'static>], rng: &mut StdRng) {
    // A layer that waits for the disk in a step goes untimed in it.
    let timed = places.on_trial(|| {
        (0..100).any(|_| {
            step(places, layers, &tokens(1, rng));
            places.logits_given(Some(Instant::now()));
            places.steps_are_timed()
        })
    });
    assert!(timed, "steps time every part");
    places.time_links().unwrap();
    places.answers();
    step(places, layers, &tokens(1, rng));
    let planned = places.state().planned.is_some();
    assert!(planned, "the first step goes by a plan");
}

/// The places there are: in memory, and on each card for good.
fn count(state: &State) -> (usize, Vec<usize>) {
    let homes = state
        .experts()
        .filter(|&(row, id)| state.layer(row).routed.space(id).is_some());
    let disk = state.disk.iter();
    let free = disk.map(|disk| disk.free.len() + disk.pool.as_ref().map_or(0, Pool::vacant));
    let homes = homes.count() + free.sum::<usize>() + state.vacant.homes.len();
    let slots = state.cards.iter().enumerate().map(|(c, card)| {
        let held = state.experts().filter(|&expert| card.runs_for_good(expert));
        held.count() + state.vacant.slots.get(c).map_or(0, Vec::len)
    });
    (homes, slots.collect())
}

/// The read heats of the experts the cards hold for good, and the most that the experts of each size held could
/// have.
fn held_by_reads(state: &State) -> (f64, f64) {
    let weight = state.read_heats.weight();
    let mut sizes: Vec<(Bytes, Vec<f64>, usize)> = Vec::new();
    let mut held = 0.0;
    for expert in state.experts() {
        let (size, rate) = (state.needs(expert), state.read_heats.rate(expert, weight));
        let at = sizes.iter().position(|(of, ..)| *of == size);
        let at = at.unwrap_or_else(|| {
            sizes.push((size, Vec::new(), 0));
            sizes.len() - 1
        });
        sizes[at].1.push(rate);
        if state.cards.iter().any(|card| card.runs_for_good(expert)) {
            sizes[at].2 += 1;
            held += rate;
        }
    }
    let most = sizes.into_iter().map(|(_, mut rates, held)| {
        rates.sort_by(|a, b| b.total_cmp(a));
        rates[..held].iter().sum::<f64>()
    });
    (held, most.sum())
}

/// Every expert that a step of the token `x` picks.
fn picked(layers: &[Moe<'static>], x: &[f32]) -> Vec<Owner> {
    let picks = layers.iter().enumerate().flat_map(|(row, moe)| {
        let routes = moe.router().route(x, &Pictured::NONE);
        let picks = routes[0].iter().map(|choice| (row, choice.expert));
        picks.collect::<Vec<_>>()
    });
    picks.collect()
}

/// Reads whose answers end before a step are scored apart, each by its own passes.
#[test]
fn reads_end_with_their_answers() {
    let mut rng = StdRng::seed_from_u64(74);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        plan(&places, &layers, &mut rng);
        for read in [3, 5] {
            step(&places, &layers, &tokens(read, &mut rng));
            places.end_read();
            let passed = places.state().scoring.as_ref().map(Scoring::passed);
            assert_eq!(passed, Some(read * layers.len()));
        }
    }
}

/// Readying for a read brings the hottest experts by the read heats to the places the cards hold for good, and runs
/// none from lent memory; a pass ends it wherever it stands, and no place is lost.
#[test]
fn readying_brings_the_reads_hottest_to_the_places_held_for_good() {
    let mut rng = StdRng::seed_from_u64(73);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        plan(&places, &layers, &mut rng);
        // A read of a few tokens, whose picks the read heats keep, then a step by a plan.
        step(&places, &layers, &tokens(3, &mut rng));
        step(&places, &layers, &tokens(1, &mut rng));
        let there = count(&places.state());
        assert!(places.ready().unwrap(), "a plan readies the places");
        places.ready_slice().unwrap();
        step(&places, &layers, &tokens(1, &mut rng));
        assert!(!places.state().readies(), "a pass ends readying");
        assert_eq!(count(&places.state()), there);
        let (before, _) = held_by_reads(&places.state());
        assert!(places.ready().unwrap(), "a plan readies the places");
        for at in 0.. {
            assert!(at < 1_000_000, "readying comes to an end");
            if !places.ready_slice().unwrap() {
                break;
            }
        }
        let state = places.state();
        let (held, most) = held_by_reads(&state);
        assert!(
            before < most,
            "the steps' places hold fewer of the read's picks"
        );
        assert!((held - most).abs() <= most * 1e-9, "{held} of {most}");
        assert!(!state.experts().any(|expert| state.runs_lent(expert)));
        assert_eq!(count(&state), there);
    }
}

/// Steps by a plan give what steps give with every expert on the card while its copies, reads and table updates
/// bring a token's experts to the card, one from disk too; a pass of a few tokens ends the plan, the next step
/// starts another, and no place is lost.
#[test]
fn steps_by_a_plan_give_what_they_give_with_every_expert_on_the_card() {
    let mut rng = StdRng::seed_from_u64(71);
    for both in one_card() {
        for cards in [&both[..1], &both[..]] {
            let [(places, layers), (all, whole)] = laid(cards);
            plan(&places, &layers, &mut rng);
            places.state().end_plan().unwrap();
            let there = count(&places.state());
            let lies = |expert: Owner| {
                let state = places.state();
                let held = state.layer(expert.0).routed.space(expert.1).is_some();
                held || state.cards.iter().any(|card| card.holds(expert))
            };
            // A token that picks an expert that only the disk holds.
            let (x, read) = iter::repeat_with(|| tokens(1, &mut rng))
                .find_map(|x| {
                    let read = picked(&layers, &x).into_iter().find(|&one| !lies(one));
                    read.map(|read| (x, read))
                })
                .unwrap();
            let before = places.for_good();
            for at in 0..20 {
                if at == 10 {
                    assert!(
                        lies(read) && places.for_good() != before,
                        "{read:?} on disk"
                    );
                }
                let x = if at == 10 {
                    tokens(3, &mut rng)
                } else {
                    x.clone()
                };
                let (got, want) = (step(&places, &layers, &x), step(&all, &whole, &x));
                let what = format!("step {at} on {} cards", cards.len());
                if x.len() == DIM {
                    for (got, want) in sums(&got).iter().zip(sums(&want)) {
                        assert_within(ROUNDING, got, &want, &what);
                    }
                }
                assert_eq!(places.state().planned.is_some(), x.len() == DIM, "{what}");
            }
            places.state().end_plan().unwrap();
            assert_eq!(count(&places.state()), there);
            assert!(!places.state().moving());
        }
    }
}

/// Steps whose layers' work is captured ahead, while a plan's moves change where their experts lie, give what steps
/// give with every expert on the card, whether the card picks by its tables or the host by the routes. The card is
/// the test's own, as a capture takes its queue from all others.
#[test]
fn work_captured_ahead_of_a_plans_moves_runs_the_experts_where_they_leave_them() {
    static OWN: LazyLock<Vec<Gpu>> = LazyLock::new(opened_for_models);
    let mut rng = StdRng::seed_from_u64(83);
    for gpu in OWN.iter().filter(|gpu| gpu.captures()).take(1) {
        // The host picks where a bonus steers, and one of nothing leaves the picks as they are.
        for bonus in [None, Some(ExpertBonus(0.0))] {
            let [(places, mut layers), (all, whole)] = laid(&[gpu]);
            for moe in &mut layers {
                moe.bonus = bonus;
            }
            plan(&places, &layers, &mut rng);
            let mut ahead = 0;
            // When moves come depends on how fast the card is, so steps go on until some met a layer captured ahead.
            for at in 0..1000 {
                if at >= 40 && ahead > 0 {
                    break;
                }
                // The picks change every few steps, and the plan brings the new ones.
                let mut picks = StdRng::seed_from_u64(at / 3);
                let x = tokens(1, &mut picks);
                let want = step(&all, &whole, &x);
                // SAFETY: a step's work reads a copy only once it is there, as in a model's pass.
                let untracked = unsafe { gpu.untracked() };
                let (got, moving) = step_ahead(&places, 0, &layers, &x);
                drop(untracked);
                ahead += moving;
                for (got, want) in sums(&got).iter().zip(sums(&want)) {
                    assert_within(ROUNDING, got, &want, &format!("{bonus:?}, step {at}"));
                }
            }
            assert!(ahead > 0, "{bonus:?}: moves of layers captured ahead");
        }
    }
}

/// Passes through a looped layer alone run beside the plan, after steps through it or through the layers before
/// it, and give what they give with every expert on the card; the plan goes on through them.
#[test]
fn passes_through_a_looped_layer_alone_run_beside_the_plan() {
    let mut rng = StdRng::seed_from_u64(77);
    let last = LAYERS - 1;
    for [gpu, _] in one_card() {
        for runs in [LAYERS, last] {
            let [(places, layers), (all, whole)] = laid_with(&[gpu], 1);
            plan(&places, &layers, &mut rng);
            let steps = || {
                let state = places.state();
                state.planned.as_ref().map(|planned| planned.log.steps.0)
            };
            let first = steps().unwrap();
            for at in 1..=10 {
                let x = tokens(1, &mut rng);
                let what = format!("step {at} through {runs} layers");
                let got = step(&places, &layers[..runs], &x);
                let want = step(&all, &whole[..runs], &x);
                for (got, want) in sums(&got).iter().zip(sums(&want)) {
                    assert_within(ROUNDING, got, &want, &what);
                }
                let got = step_from(&places, last, &layers[last..], &x);
                let want = step_from(&all, last, &whole[last..], &x);
                assert_within(ROUNDING, &sums(&got)[0], &sums(&want)[0], &what);
                assert_eq!(steps(), Some(first + at), "{what}");
            }
        }
    }
}

/// What a step takes after its head runs from its logits to the next step's start, through the logits of kept
/// drafts and the passes that make drafts; an answer's first logits start it anew.
#[test]
fn the_time_after_a_head_runs_until_the_next_step_begins() {
    let mut rng = StdRng::seed_from_u64(79);
    let (gap, last) = (Duration::from_millis(40), LAYERS - 1);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid_with(&[gpu], 1);
        let x = tokens(1, &mut rng);
        for _ in 0..4 {
            step(&places, &layers[..last], &x);
            places.logits_given(Instant::now().checked_sub(gap));
            // The logits of a kept draft, then a pass that makes the next drafts.
            places.logits_given(Some(Instant::now()));
            step_from(&places, last, &layers[last..], &x);
        }
        let took = places.state().sampled().unwrap();
        assert!(took.milliseconds >= 40.0, "{took:?}");
        let pushed = places.state().sampling.last();
        places.logits_given(None);
        step(&places, &layers[..last], &x);
        assert_eq!(places.state().sampling.last(), pushed);
    }
}

/// Passes that make drafts time no part of their own, so that steps of as many tokens keep times of their own.
#[test]
fn passes_that_make_drafts_time_nothing() {
    let mut rng = StdRng::seed_from_u64(80);
    let last = LAYERS - 1;
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid_with(&[gpu], 1);
        places.steps_of_up_to(StepTokens(2));
        places.on_trial(|| {
            for _ in 0..6 {
                step(&places, &layers[..last], &tokens(2, &mut rng));
                step_from(&places, last, &layers[last..], &tokens(1, &mut rng));
            }
        });
        let told = serde_json::to_value(places.lanes()).unwrap();
        let told: Told = serde_json::from_value(told).unwrap();
        assert!(!told.begins.is_empty() && !told.heads.is_empty());
        let passes = told.begins.iter().chain(&told.heads);
        assert!(passes.map(|time| time.tokens).all(|tokens| tokens == 2));
        let layers = told.layers.iter().map(|time| (time.row, time.tokens));
        assert!(
            layers
                .clone()
                .all(|(row, tokens)| row < last && tokens == 2),
            "{:?}",
            layers.collect::<Vec<_>>()
        );
    }
}

/// Steps go by a plan beside a drafter's layer of fewer and larger experts than memory has places to read from
/// disk into.
#[test]
fn a_drafters_fewer_larger_experts_leave_steps_their_plan() {
    let mut rng = StdRng::seed_from_u64(81);
    for [gpu, _] in one_card() {
        let last = LAYERS - 1;
        let layers = (1300..).take(last);
        let layers = layers.map(|seed| drawn_alike(EXPERTS, seed, DIM, NumberFormat::IQ1_M));
        let drafter = drawn_alike(EXPERTS / 2, 1299, DIM, NumberFormat::F32);
        let files: Vec<&ModelFiles> = layers.chain([drafter]).collect();
        let settings = Settings {
            ram: None,
            ..Settings::default()
        };
        let seat = |(row, ExpertId(id)): Owner| match (row, id) {
            (row, _) if row == last => on(0),
            (_, 0) => on(0),
            (_, 7) => DISK,
            _ => MEMORY,
        };
        let (places, layers) = laid_in(&files, [gpu], settings, seat, 1);
        places.steps_of_up_to(StepTokens(2));
        let timed = places.on_trial(|| {
            (0..100).any(|_| {
                step(&places, &layers[..last], &tokens(1, &mut rng));
                places.logits_given(Some(Instant::now()));
                step(&places, &layers[..last], &tokens(2, &mut rng));
                places.steps_are_timed()
            })
        });
        assert!(timed, "steps time every part");
        places.time_links().unwrap();
        places.answers();
        for size in [1, 2, 1, 2] {
            step(&places, &layers[..last], &tokens(size, &mut rng));
            assert!(places.state().planned.is_some(), "a step of {size}");
        }
    }
}

/// Each step by a plan tells its tokens, what was copied since the last and what the host ran, once its logits are
/// given; one whose logits go to no sampler tells nothing.
#[test]
fn steps_by_a_plan_tell_what_they_copied_and_ran_on_the_host() {
    let mut rng = StdRng::seed_from_u64(82);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        plan(&places, &layers, &mut rng);
        places.logits_given(None);
        let x = tokens(1, &mut rng);
        for _ in 0..16 {
            step(&places, &layers, &x);
            places.logits_given(Some(Instant::now()));
            wait_for_copies(gpu);
        }
        let told = places.state().added.batch().to_vec();
        assert!(
            !told.is_empty() && told.iter().all(|step| step.tokens.0 == 1),
            "{told:?}"
        );
        assert!(
            told.iter().any(|step| step.copied.0 > 0),
            "no copies: {told:?}"
        );
        assert!(
            told.iter().any(|step| step.on_host.0 > 0),
            "none on the host: {told:?}"
        );
        step(&places, &layers, &x);
        places.logits_given(None);
        assert_eq!(places.state().added.batch().len(), told.len());
    }
}

/// The experts that tokens pick over and over come to the card, from the disk too, and make way for those
/// picked after them.
#[test]
fn the_plan_brings_the_experts_that_tokens_pick() {
    let mut rng = StdRng::seed_from_u64(72);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        plan(&places, &layers, &mut rng);
        for _ in 0..2 {
            let x = tokens(1, &mut rng);
            let wanted = picked(&layers, &x);
            let there = || {
                let lie = places.for_good();
                wanted.iter().all(|&(row, id)| lie[row][id.0] == PlaceId(0))
            };
            for at in 0.. {
                assert!(at < 2000, "{wanted:?} in {:?}", places.for_good());
                step(&places, &layers, &x);
                if there() {
                    break;
                }
            }
        }
    }
}

/// While a page watches, steps by a plan tell the watch GLADOS's machine, each step, and the places the plan holds
/// on the card.
#[test]
fn a_watched_plan_tells_its_machine_steps_and_places() {
    let mut rng = StdRng::seed_from_u64(72);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        let watch = Arc::new(Watch::default());
        places.watch(Arc::clone(&watch));
        plan(&places, &layers, &mut rng);
        let start = Instant::now();
        watch.cut(start, HOURLY);
        let mut steps = 0;
        while steps == 0 || !watch.knows_machine() {
            assert!(steps < 2000, "the planner shows its machine");
            step(&places, &layers, &tokens(1, &mut rng));
            steps += 1;
        }
        let cut = watch.cut(start + HOURLY, HOURLY);
        assert_eq!(cut.flows.steps.0, steps);
        let now = cut.now.expect("where the plan stands");
        let card = &now.taken[usize::from(pool_of(0).0)];
        assert!(card.iter().any(|&(_, taken)| taken.0 > 0), "{card:?}");
    }
}

/// Once the moves between answers are done, a page opened then is told the places the plan holds on the card, though
/// none watched the steps.
#[test]
fn a_page_opened_between_answers_is_told_the_places_held() {
    let mut rng = StdRng::seed_from_u64(72);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        let watch = Arc::new(Watch::default());
        places.watch(Arc::clone(&watch));
        plan(&places, &layers, &mut rng);
        while places.state().moves_between().unwrap() {}
        let now = watch.cut(Instant::now(), HOURLY).now;
        let card = &now.expect("where the plan stands").taken[usize::from(pool_of(0).0)];
        assert!(card.iter().any(|&(_, taken)| taken.0 > 0), "{card:?}");
    }
}

/// Where the card holds every expert, so that no plan moves any, a page is told the machine and the full card, both
/// before any step it watches and with the steps it watches.
#[test]
fn a_page_is_told_of_a_machine_whose_card_holds_every_expert() {
    let mut rng = StdRng::seed_from_u64(74);
    for [gpu, _] in one_card() {
        let [_, (places, layers)] = laid(&[gpu]);
        let watch = Arc::new(Watch::default());
        places.watch(Arc::clone(&watch));
        places.answers();
        let full = |cut: &Cut| {
            let now = cut.now.as_ref().expect("where the experts lie");
            let card = &now.taken[usize::from(pool_of(0).0)];
            let held: u32 = card.iter().map(|(_, taken)| taken.0).sum();
            assert_eq!(held as usize, LAYERS * EXPERTS);
            assert!(
                card.iter().all(|(alike, taken)| alike.count == *taken),
                "{card:?}"
            );
        };
        assert!(!places.state().moves_between().unwrap());
        let start = Instant::now();
        full(&watch.cut(start, HOURLY));
        assert!(watch.knows_machine());
        let steps = 3;
        for _ in 0..steps {
            step(&places, &layers, &tokens(1, &mut rng));
        }
        assert!(places.state().planned.is_none());
        let cut = watch.cut(start + HOURLY, HOURLY);
        full(&cut);
        assert_eq!(cut.flows.steps.0, steps);
    }
}

/// While a page watches, steps by their picks record what each device ran and the moves their picks had made:
/// the reads from disk of the experts that lie there alone, and the copies to the card; a longer pass records the
/// copies it makes for its own layers.
#[test]
fn watched_steps_by_their_picks_record_the_devices_work_and_their_moves() {
    let mut rng = StdRng::seed_from_u64(73);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        let watch = Arc::new(Watch::default());
        places.watch(Arc::clone(&watch));
        let start = Instant::now();
        watch.cut(start, HOURLY);
        let steps = 20;
        for _ in 0..steps {
            step(&places, &layers, &tokens(1, &mut rng));
        }
        let flows = watch.cut(start + HOURLY, HOURLY).flows;
        assert_eq!(flows.steps.0, steps);
        let work = |device: DeviceId| &flows.devices[usize::from(device.0)];
        let (host, card) = (work(CPU), work(device_of(0)));
        assert!(host.timed.is_some_and(|took| took.0 > 0.0), "{host:?}");
        assert_eq!(host.items.get(&Item::Sampling), Some(&RunCount(steps)));
        assert_ne!(card.over, Doublings::default());
        let rows = (0..LAYERS).map(|row| Item::Layer(Layer(u32::try_from(row).unwrap())));
        for item in [Item::Begin, Item::Head].into_iter().chain(rows) {
            assert_eq!(card.items.get(&item), Some(&RunCount(steps)), "{item:?}");
        }
        for lane in [READ, up_of(0)] {
            assert!(picked_over(&flows, lane), "{lane:?}: {flows:?}");
        }
        // A trial makes none of the old rules' copies, so those of a longer pass are for its own layers.
        places.on_trial(|| step(&places, &layers, &tokens(64, &mut rng)));
        let flows = watch.cut(start + 2 * HOURLY, HOURLY).flows;
        assert!(picked_over(&flows, up_of(0)), "{flows:?}");
    }
}

/// Whether `flows` hold moves over `lane` that picks had made, among them the latest shown.
fn picked_over(flows: &Flows, lane: LaneId) -> bool {
    let picks = flows.lanes.get(usize::from(lane.0)).map(|flow| flow.picks);
    let mut latest = flows.recent.of(lane).filter(|shown| shown.by == By::Picks);
    picks.is_some_and(|picks| picks.count.0 > 0 && picks.bytes.0 > 0) && latest.next().is_some()
}

/// A step's end hands the planner's next moves over once the last are done, and asks at once for the ones after
/// them, from where those leave the experts, while they are still to come.
#[test]
fn a_steps_end_asks_for_the_next_moves_from_where_those_handed_over_leave_the_experts() {
    let mut rng = StdRng::seed_from_u64(87);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        plan(&places, &layers, &mut rng);
        let (listening, asks, answers) = Beside::listening();
        places.state().planned.as_mut().unwrap().planner = listening;
        step(&places, &layers, &tokens(1, &mut rng));
        let ask = asks
            .try_recv()
            .expect("a step's end asks for the next moves");
        // Heats other than those the experts lie by, so that the planner moves some.
        let count = ask.told.experts.iter().map(|layer| layer.experts as usize);
        let chances = (0..count.sum()).map(|_| Chance(rng.random())).collect();
        let setup = setup_of(&ask.told, ask.sampling, chances).unwrap().setup;
        let planner = Hottest::new(&setup.machine, &setup.model).unwrap();
        let next = planner
            .lent(ask.lent.clone())
            .next(&ask.held, &Heats::steady(&setup.model));
        answers
            .send(super::beside::Answer {
                costs: None,
                moves: Some(next.expect("moves towards other heats")),
            })
            .unwrap();
        step(&places, &layers, &tokens(1, &mut rng));
        let ahead = asks.try_recv().expect("the next step's end asks again");
        let state = places.state();
        let executor = state.planned.as_ref().unwrap().ledger.executor();
        assert!(
            !executor.settled(),
            "the moves handed over are still to come"
        );
        assert_eq!(ahead.held, executor.ahead());
        assert_ne!(&ahead.held, executor.base());
    }
}

/// A step reads the expert it picks from disk alone into the executor's own places, which the plan counts as
/// disk, so its experts lie as it says; the next step finds it there and reads nothing.
#[test]
fn misses_go_to_places_of_the_executor_that_the_plan_counts_as_disk() {
    let mut rng = StdRng::seed_from_u64(82);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        plan(&places, &layers, &mut rng);
        // The first plan moves nothing, and no other comes.
        places.state().planned.as_mut().unwrap().planner = Beside::idle();
        let lies = |state: &State, expert: Owner| {
            state.layer(expert.0).routed.space(expert.1).is_some()
                || state.cards.iter().any(|card| card.holds(expert))
        };
        // A token that picks one expert from disk alone, whose place no other read takes.
        let (x, read) = iter::repeat_with(|| tokens(1, &mut rng))
            .find_map(|x| {
                let state = places.state();
                let picks = picked(&layers, &x).into_iter();
                match picks.filter(|&one| !lies(&state, one)).collect::<Vec<_>>()[..] {
                    [read] => Some((x, read)),
                    _ => None,
                }
            })
            .unwrap();
        let seen = || {
            let state = places.state();
            let held = state
                .planned
                .as_ref()
                .unwrap()
                .ledger
                .executor()
                .base()
                .clone();
            let disk = state.disk.as_ref().unwrap();
            let pool = disk.pool.as_ref().unwrap();
            (held, disk.waited, pool.places(), pool.holds(read))
        };
        let (held, waited, pool, _) = seen();
        step(&places, &layers, &x);
        let (after, read_once, kept, holds) = seen();
        assert!(holds, "{read:?} in the pool");
        assert!(read_once > waited, "a layer reads {read:?}");
        assert_eq!(
            (&after, kept),
            (&held, pool),
            "the plan's experts after a miss"
        );
        step(&places, &layers, &x);
        let (after, waits, kept, holds) = seen();
        assert!(holds, "{read:?} in the pool");
        assert_eq!(waits, read_once, "a step reads {read:?} again");
        assert_eq!(
            (&after, kept),
            (&held, pool),
            "the plan's experts after a hit"
        );
    }
}

/// Steps of an answer leave the experts on the cards where they are while no plan can be made yet, and other
/// steps move them.
#[test]
fn experts_stay_on_their_cards_until_there_is_a_plan() {
    let mut rng = StdRng::seed_from_u64(76);
    for cards in one_card() {
        let [(places, layers), _] = laid(&cards);
        let there = || {
            let on = |&place: &PlaceId| (place.0 < cards.len()).then_some(place);
            let lie = places.for_good();
            let lie = lie.iter().map(|lie| lie.iter().map(on).collect());
            lie.collect::<Vec<Vec<_>>>()
        };
        let (before, x) = (there(), tokens(1, &mut rng));
        for answers in [true, false] {
            // Before an answer, the experts that a token picks move in its first step.
            places.state().moves = if answers {
                crate::experts::places::Moves::Plans
            } else {
                crate::experts::places::Moves::Picks
            };
            for _ in 0..4 {
                step(&places, &layers, &x);
                for gpu in cards {
                    wait_for_copies(gpu);
                }
                assert!(places.planning().is_none());
            }
            assert_eq!(there() == before, answers);
        }
    }
}

/// An answer without drafts runs on the host alone as one with them does.
#[test]
fn steps_without_a_card_go_by_no_plan() {
    let mut rng = StdRng::seed_from_u64(77);
    let file = layer(78);
    let [single, drafted] = [(); 2].map(|()| loaded(file, None, 0, None));
    single.places.answers();
    for _ in 0..3 {
        let x = tokens(1, &mut rng);
        assert_eq!(single.run(&x), drafted.run(&x));
        assert!(single.places.planning().is_none());
    }
}

/// Steps by a plan use the copies in memory lent to experts, go on as it is taken back, and lend none.
#[test]
fn memory_lent_to_experts_may_go_while_steps_go_by_a_plan() {
    let mut rng = StdRng::seed_from_u64(73);
    let file = layer(74);
    for cards in one_card() {
        let laid = |experts| loaded(file, cards.into_iter().take(1), experts, None);
        let (part, whole) = (laid(2), laid(EXPERTS));
        plan(&part.places, slice::from_ref(&part.moe), &mut rng);
        part.places.state().end_plan().unwrap();
        lend(&part, cards[0], Bytes(2 * span(file).0));
        for at in 0..60 {
            if at == 30 {
                assert!(part.places.give_back(Bytes(usize::MAX)).unwrap());
            }
            let x = tokens(1, &mut rng);
            assert_within(
                ROUNDING,
                &step_of(&part, &x),
                &step_of(&whole, &x),
                &format!("step {at}"),
            );
            assert!(part.places.state().planned.is_some());
            assert!(!part.places.fills());
        }
    }
}

/// While moves handed over are still to come, the planner is asked with those they copy to the card that memory is
/// lent to among the lent, as they may land in it.
#[test]
fn the_copies_to_come_to_the_card_with_lent_memory_count_as_lent() {
    let mut rng = StdRng::seed_from_u64(86);
    let file = layer(84);
    for cards in one_card() {
        let part = loaded(file, cards.into_iter().take(1), 2, None);
        plan(&part.places, slice::from_ref(&part.moe), &mut rng);
        let (listening, asks, answers) = Beside::listening();
        part.places.state().planned.as_mut().unwrap().planner = listening;
        step_of(&part, &tokens(1, &mut rng));
        let ask = asks.try_recv().expect("a step's end asks");
        // Heats other than those the experts lie by, so that the planner moves some.
        let count = ask.told.experts.iter().map(|layer| layer.experts as usize);
        let chances = (0..count.sum()).map(|_| Chance(rng.random())).collect();
        let setup = setup_of(&ask.told, ask.sampling, chances).unwrap().setup;
        let planner = Hottest::new(&setup.machine, &setup.model).unwrap();
        let next = planner
            .lent(ask.lent.clone())
            .next(&ask.held, &Heats::steady(&setup.model));
        answers
            .send(super::beside::Answer {
                costs: None,
                moves: Some(next.expect("moves towards other heats")),
            })
            .unwrap();
        step_of(&part, &tokens(1, &mut rng));
        let ahead = asks.try_recv().expect("the next step's end asks again");
        let state = part.places.state();
        let executor = state.planned.as_ref().unwrap().ledger.executor();
        let card = pool_of(
            state
                .streaming
                .as_ref()
                .expect("memory lent to a card")
                .card,
        );
        let comes = setup.model.every().filter(|&expert| {
            ahead.held.holds(card, expert) && !executor.base().holds(card, expert)
        });
        let comes: Vec<_> = comes.collect();
        assert!(!comes.is_empty(), "the moves copy some to the card");
        assert!(
            comes.iter().all(|expert| ahead.lent.contains(*expert)),
            "{comes:?}"
        );
    }
}

/// A loan to a card ends the plan, whose places include it, before it ends, and no slot of it stays vacant.
#[test]
fn a_loan_ends_after_the_plan() {
    let mut rng = StdRng::seed_from_u64(83);
    let file = layer(84);
    for cards in one_card() {
        let part = loaded(file, cards.into_iter().take(1), 2, None);
        plan(&part.places, slice::from_ref(&part.moe), &mut rng);
        part.places.state().end_plan().unwrap();
        lend(&part, cards[0], Bytes(2 * span(file).0));
        step_of(&part, &tokens(1, &mut rng));
        assert!(part.places.state().planned.is_some());
        assert!(part.places.give_back(Bytes(usize::MAX)).unwrap());
        let state = part.places.state();
        assert!(state.planned.is_none());
        assert!(state.vacant.slots.iter().flatten().all(Place::lasts));
    }
}

/// Runs the token `x` through the one layer of `laid` in a step beside a conversation that leaves `unused` bytes of
/// the card's memory.
fn step_beside(laid: &Laid<'static>, x: &[f32], unused: Bytes) {
    let gpu = laid.places.first().unwrap();
    let kernels = RowKernels::new(gpu).unwrap();
    let lending = Lending {
        room: None,
        unused: &mut |_| Ok(unused),
    };
    let mut held = (laid.places.pass(Some(gpu), 0..1, 1, Some(lending))).unwrap();
    let moe = &laid.moe;
    held.ready(slice::from_ref(moe)).unwrap();
    let x = gpu.upload(x).unwrap();
    held.enter(Some(moe)).unwrap();
    if held.picks_here(moe, 1) {
        let (ids, weights) = moe
            .router()
            .pick_on_gpu(&kernels, Tokens::Floats(&x))
            .unwrap();
        let picking = held.start_picks(moe, Tokens::Floats(&x), (&ids, &weights));
        held.finish_picks(moe, picking.unwrap(), 1).unwrap();
    } else {
        let early = held
            .start(moe, Tokens::Floats(&x), Tokens::Floats(&x))
            .unwrap();
        held.finish(moe, Tokens::Floats(&x), early).unwrap();
    }
    held.enter(None).unwrap();
    held.end().unwrap();
}

/// How many experts lie in the memory lent to the card of `state` that steps run beside long passes.
fn in_lent(state: &State) -> usize {
    let streaming = state.streaming.as_ref().unwrap();
    let card = &state.cards[streaming.card];
    let pieces = streaming.pieces.iter();
    pieces.map(|piece| card.lent_in(piece).count()).sum()
}

/// The first step of an answer goes by a plan at once: the memory still to be filled is lent to the experts and
/// left empty, as places of the card that the plan's copies fill while steps go on.
#[test]
fn the_first_step_goes_by_a_plan_with_lent_memory_empty() {
    let mut rng = StdRng::seed_from_u64(79);
    let file = layer(80);
    for [gpu, _] in one_card() {
        let laid = loaded(file, [gpu], 2, None);
        plan(&laid.places, slice::from_ref(&laid.moe), &mut rng);
        {
            let mut state = laid.places.state();
            state.end_plan().unwrap();
            state.give_back(Bytes(usize::MAX)).unwrap();
        }
        let unused = Bytes(3 * span(file).0);
        step_beside(&laid, &tokens(1, &mut rng), unused);
        {
            let state = laid.places.state();
            assert!(state.planned.is_some() && !state.fills());
            let streaming = state.streaming.as_ref().unwrap();
            assert!(streaming.lent.loan() >= unused, "the loan in full");
            assert_eq!(in_lent(&state), 0, "lent memory holds what the plan brings");
            let empty = state.vacant.slots[0].iter().filter(|place| !place.lasts());
            assert!(
                empty.count() >= 3,
                "an empty place for each expert lent memory holds"
            );
        }
        for at in 0.. {
            assert!(at < 2000, "the plan brings experts into lent memory");
            step_beside(&laid, &tokens(1, &mut rng), unused);
            if in_lent(&laid.places.state()) > 0 {
                break;
            }
        }
    }
}

/// A plan's end gives the GPU back the memory lent to experts that holds none of them, and leaves no place of
/// it vacant.
#[test]
fn a_plans_end_gives_back_lent_memory_that_holds_no_expert() {
    let mut rng = StdRng::seed_from_u64(85);
    let file = layer(86);
    for [gpu, _] in one_card() {
        let laid = loaded(file, [gpu], 2, None);
        plan(&laid.places, slice::from_ref(&laid.moe), &mut rng);
        {
            let mut state = laid.places.state();
            state.end_plan().unwrap();
            state.give_back(Bytes(usize::MAX)).unwrap();
        }
        step_beside(&laid, &tokens(1, &mut rng), Bytes(3 * span(file).0));
        let mut state = laid.places.state();
        assert!(state.streaming.as_ref().unwrap().lent.loan() > Bytes(0));
        state.end_plan().unwrap();
        assert_eq!(state.streaming.as_ref().unwrap().lent.loan(), Bytes(0));
        assert!(state.vacant.slots.iter().flatten().all(Place::lasts));
    }
}

/// The read of an expert beside the steps tells how long it took, and that it was read alone.
#[test]
fn a_read_beside_the_steps_tells_what_it_took() {
    let mut rng = StdRng::seed_from_u64(81);
    for [gpu, _] in one_card() {
        let [(places, layers), _] = laid(&[gpu]);
        plan(&places, &layers, &mut rng);
        let mut state = places.state();
        state.end_plan().unwrap();
        let (row, id) = (0, ExpertId(7));
        let routed = Arc::clone(&state.layer(row).routed);
        let mut held = (0..EXPERTS)
            .map(ExpertId)
            .filter(|&one| routed.space(one).is_some());
        let home = state.free_home((row, held.next().unwrap()));
        let disk = state.disk.as_ref().unwrap();
        let read = disk.read_beside(state.layer(row), id, &home, Arc::default());
        let (experts, took) = read.unwrap().recv().unwrap().unwrap().unwrap();
        assert!(experts.0 == 1 && !took.is_zero());
        state.disk.as_mut().unwrap().free.push(home);
    }
}
