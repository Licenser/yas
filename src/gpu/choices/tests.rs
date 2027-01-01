use super::{Choice, ChoiceFor, Choices, Ranked, Trial, Way, Written};
use crate::backend::ReadShape;
use crate::gpu::fixture::some_of;
use crate::gpu::tests::{KINDS, SMALL_BLOCKS, rows_for};
use crate::gpu::{
    Buffer, FEW_TOKENS, Form, Gpu, GpuMatrix, Kind, Launched, MIXED, Slice, TokenPicks, Tokens,
    int8_row_bytes, opened,
};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use crate::quant::fixture::drawn;
use crate::tokens::TokenCount;
use proptest::collection::btree_set;
use proptest::prelude::*;
use proptest::sample::{select, subsequence};
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::{RngExt, SeedableRng};
use std::collections::BTreeSet;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The GPUs of the properties that have their launches take each way in turn, each for one trial at a time.
static OWN: LazyLock<Vec<Mutex<Gpu>>> =
    LazyLock::new(|| opened().into_iter().map(Mutex::new).collect());

/// The one of [`OWN`] at `at`, also after a trial failed on it.
fn alone_on(at: usize) -> MutexGuard<'static, Gpu> {
    OWN[at].lock().unwrap_or_else(PoisonError::into_inner)
}

/// A read of a model's streams after a write, whose ways are four.
const READ: Choice = Choice::StreamRead {
    shape: ReadShape {
        down: WeightType::Q8_0,
        copies: 4,
        dim: 2048,
        rank: 256,
        apart: false,
    },
    up: WeightType::Q6_K,
    write: Some(Written::Summed),
    router: None,
};

/// Products of a few tokens with a matrix, whose ways are two.
const FEW: Choice = Choice::FewTokens {
    launched: Launched::Alone,
    kind: Kind::Rows(WeightType::Q8_0),
    rows: 2048,
    columns: 2048,
};

fn of(choice: Choice, tokens: u32) -> ChoiceFor {
    ChoiceFor {
        choice,
        tokens: TokenCount(tokens),
    }
}

fn ranked(tokens: u32, ways: &[Way], begun: Way) -> Ranked {
    Ranked {
        tokens: TokenCount(tokens),
        ways: ways.to_vec(),
        begun,
    }
}

/// Launches `launches`, each a choice with the way it begins with, in a pass that is yet to end, and gives the race of
/// each whose ways that `runs` tells of are not all timed, with the microseconds that its way `took`.
fn launched(
    choices: &mut Choices,
    launches: &[(ChoiceFor, Way)],
    runs: impl Fn(Way) -> bool,
    took: impl Fn(ChoiceFor, Way) -> u64,
) -> Vec<(usize, u64)> {
    choices.trial.get_or_insert_default().runs = true;
    let mut timed = Vec::new();
    for &(of, begun) in launches {
        let race = choices.race(of, begun, &runs);
        let way = race.and_then(|at| choices.trial.as_ref()?.races[at].way());
        timed.extend(race.zip(way).map(|(at, way)| (at, took(of, way))));
    }
    timed
}

/// Runs passes of `launches` until all ways that `runs` tells of are timed, or `most` of them, and gives how many.
fn passes(
    choices: &mut Choices,
    launches: &[(ChoiceFor, Way)],
    runs: impl Fn(Way) -> bool,
    took: impl Fn(ChoiceFor, Way) -> u64,
    most: usize,
) -> usize {
    for passes in 0..most {
        let timed = launched(choices, launches, &runs, &took);
        choices.trial.as_mut().unwrap().runs = false;
        if timed.is_empty() {
            return passes;
        }
        for (at, micros) in timed {
            choices.time(at, 1, Duration::from_micros(micros));
        }
    }
    most
}

/// Runs a trial of as many [`passes`] as time all ways, and gives how many.
fn trial(
    choices: &mut Choices,
    launches: &[(ChoiceFor, Way)],
    runs: impl Fn(Way) -> bool,
    took: impl Fn(ChoiceFor, Way) -> u64,
) -> usize {
    let ran = passes(choices, launches, runs, took, 100);
    assert!(ran < 100, "the passes end");
    choices.end_trial();
    ran
}

proptest! {
    /// Launches take the way they begin with until all are timed, and from then on the soonest of those there are kernels
    /// for, also with more tokens up to the next count that was timed. What was timed is not timed again.
    #[test]
    fn launches_take_the_soonest_way(
        ways in subsequence(READ.ways().to_vec(), 2..=4),
        times in [1_000..2_000_u64, 1_000..2_000, 1_000..2_000, 1_000..2_000],
        counts in btree_set(1..500_u32, 1..5),
        more in 0..500_u32,
    ) {
        let place = |way: Way| READ.ways().iter().position(|of| *of == way).unwrap();
        // The soonest way changes from one count to the next.
        let took = |of: ChoiceFor, way: Way| times[(place(way) + of.tokens.0 as usize) % 4];
        let runs = |way: Way| ways.contains(&way);
        let begun = ways[0];
        let mut choices = Choices::default();
        let launches: Vec<_> = counts.iter().map(|&tokens| (of(READ, tokens), begun)).collect();
        for &(of, begun) in &launches {
            prop_assert_eq!(choices.way(of, begun, runs), begun);
        }
        prop_assert!(trial(&mut choices, &launches, runs, took) > 0);
        let soonest = |of: ChoiceFor| {
            ways.iter().copied().min_by_key(|&way| (took(of, way), way != begun)).unwrap()
        };
        for &(of, begun) in &launches {
            prop_assert_eq!(choices.way(of, begun, runs), soonest(of));
        }
        let fewer = counts.range(..=more).next_back();
        let want = fewer.map_or(begun, |&tokens| soonest(of(READ, tokens)));
        prop_assert_eq!(choices.way(of(READ, more), begun, runs), want);
        prop_assert_eq!(trial(&mut choices, &launches, runs, took), 0);

        // The next start knows as much.
        let mut next = Choices::default();
        choices.all().into_iter().for_each(|(choice, ranked)| next.know(choice, ranked));
        for &(of, begun) in &launches {
            prop_assert_eq!(next.way(of, begun, runs), soonest(of));
        }
        prop_assert_eq!(trial(&mut next, &launches, runs, took), 0);
    }

    /// A trial dropped after any of its passes, or within one that failed, leaves no trace: launches go as they did before
    /// it and are timed no more, and the next trial times them all.
    #[test]
    fn a_dropped_trial_teaches_nothing(
        times in [1_000..2_000_u64, 1_000..2_000, 1_000..2_000, 1_000..2_000],
        (before, counts) in (btree_set(1..50_u32, 0..3), btree_set(50..100_u32, 1..4)),
        ran in 0..40_usize,
        failed in any::<bool>(),
    ) {
        let place = |way: Way| READ.ways().iter().position(|of| *of == way).unwrap();
        let took = |of: ChoiceFor, way: Way| times[(place(way) + of.tokens.0 as usize) % 4];
        let runs = |way: Way| READ.ways()[..4].contains(&way);
        let begun = READ.ways()[0];
        let launches = |counts: &BTreeSet<u32>| -> Vec<_> {
            counts.iter().map(|&tokens| (of(READ, tokens), begun)).collect()
        };
        let mut choices = Choices::default();
        trial(&mut choices, &launches(&before), runs, took);
        let all = launches(&(&before | &counts));
        let ways = |choices: &Choices| -> Vec<Way> {
            all.iter().map(|&(of, begun)| choices.way(of, begun, runs)).collect()
        };
        let known = (ways(&choices), choices.all());
        passes(&mut choices, &all, runs, took, ran);
        if failed {
            launched(&mut choices, &all, runs, took);
            choices.held_back = all.iter().map(|&(of, _)| of).collect();
        }
        choices.drop_trial();
        prop_assert_eq!((ways(&choices), choices.all()), known);
        prop_assert!(all.iter().all(|&(of, begun)| choices.race(of, begun, runs).is_none()));
        prop_assert!(trial(&mut choices, &all, runs, took) > 0);
        prop_assert_eq!(choices.all()[&READ].len(), all.len());
    }

    /// Choices that whole passes never confirmed go as they began and are timed no more in this start; the next one times
    /// them and no others.
    #[test]
    fn what_is_left_untimed_is_timed_by_the_next_start(
        counts in btree_set(1..100_u32, 1..6),
        unconfirmed in btree_set(1..100_u32, 0..6),
        odd in 0..2_u32,
    ) {
        let begun = Way::WarpARow;
        // Every other count is quicker the other way.
        let took = |of: ChoiceFor, way: Way| 10 + u64::from((way == begun) == (of.tokens.0 % 2 == odd));
        let launches: Vec<_> = counts.iter().map(|&tokens| (of(FEW, tokens), begun)).collect();
        let mut choices = Choices::default();
        trial(&mut choices, &launches, |_| true, took);
        let unconfirmed: Vec<u32> = counts.intersection(&unconfirmed).copied().collect();
        for &tokens in &unconfirmed {
            choices.leave_untimed(of(FEW, tokens));
        }
        prop_assert!(unconfirmed.iter().all(|&tokens| choices.way(of(FEW, tokens), begun, |_| true) == begun));
        prop_assert_eq!(trial(&mut choices, &launches, |_| true, took), 0);

        let mut next = Choices::default();
        choices.all().into_iter().for_each(|(choice, ranked)| next.know(choice, ranked));
        let timed = launched(&mut next, &launches, |_| true, took);
        prop_assert_eq!(timed.len(), unconfirmed.len());
        let races = next.trial.iter().flat_map(|trial| &trial.races);
        prop_assert_eq!(races.map(|race| race.of.tokens.0).collect::<Vec<_>>(), unconfirmed);
    }
}

/// What a trial found for a count of tokens tells for less than twice as many, and any count is timed in its passes.
#[test]
fn times_tell_for_less_than_twice_the_tokens() {
    let mut choices = Choices::default();
    let timed = ranked(4, &[Way::WarpARow, Way::Spread], Way::WarpARow);
    choices.know(FEW, [timed]);
    choices.leave_untimed(of(FEW, 8));
    let told = |choices: &Choices| [3, 4, 7, 8, 9].map(|tokens| choices.times(of(FEW, tokens)));
    assert_eq!(told(&choices), [false, true, true, false, false]);
    choices.trial.get_or_insert_default().runs = true;
    assert_eq!(told(&choices), [true; 5]);
}

/// Where the way that a rule names stayed, the rule names those of the counts of tokens after it too.
#[test]
fn a_rule_goes_on_where_its_way_stayed() {
    let mut choices = Choices::default();
    let kept = ranked(4, &[Way::WarpARow, Way::Spread], Way::WarpARow);
    let changed = ranked(8, &[Way::Spread, Way::WarpARow], Way::WarpARow);
    choices.know(FEW, [kept, changed]);
    for (tokens, begun, want) in [
        (4, Way::WarpARow, Way::WarpARow),
        (5, Way::Spread, Way::Spread),
        (8, Way::WarpARow, Way::Spread),
        (9, Way::WarpARow, Way::Spread),
    ] {
        assert_eq!(choices.way(of(FEW, tokens), begun, |_| true), want);
    }
    choices.take_back(of(FEW, 8));
    assert_eq!(
        choices.way(of(FEW, 8), Way::WarpARow, |_| true),
        Way::WarpARow
    );
}

/// A way that no start before was allowed is timed once it is, and one that this start is not allowed is passed over
/// for the next.
#[test]
fn only_ways_allowed_are_taken_and_missing_ones_are_timed() {
    let timed = ranked(2, &[Way::ByRows, Way::Apart], Way::Apart);
    for (allowed, way, times) in [
        (&[Way::ByRows, Way::Apart][..], Way::ByRows, false),
        (&[Way::Apart], Way::Apart, false),
        (
            &[Way::ByRows, Way::ByColumns, Way::Apart],
            Way::ByRows,
            true,
        ),
    ] {
        let mut choices = Choices::default();
        choices.know(READ, [timed.clone()]);
        let runs = |way: Way| allowed.contains(&way);
        assert_eq!(choices.way(of(READ, 2), Way::Apart, runs), way);
        let passes = trial(&mut choices, &[(of(READ, 2), Way::Apart)], runs, |_, _| 1);
        assert_eq!(passes > 0, times);
    }
}

/// Launches that others are part of are not timed in a pass in which those take turns.
#[test]
fn a_choice_within_another_is_timed_first() {
    let mut choices = Choices::default();
    choices.trial.get_or_insert_default().runs = true;
    let outer = choices.race(of(READ, 2), Way::Apart, |_| true).unwrap();
    let inner = choices.race(of(FEW, 2), Way::Spread, |_| true).unwrap();
    let mut disturbed = |inner_first: bool| {
        let trial: &mut Trial = choices.trial.as_mut().unwrap();
        if inner_first {
            trial.open(inner);
            trial.close(inner);
        }
        trial.open(outer);
        if !inner_first {
            trial.open(inner);
            trial.close(inner);
        }
        trial.close(outer);
        [outer, inner].map(|at| std::mem::take(&mut trial.races[at].disturbed))
    };
    assert_eq!(disturbed(false), [true, false]);
    assert_eq!(disturbed(true), [false, false]);
    let mut now = |choice, begun| choices.now(of(choice, 2), begun, |_| true);
    assert_eq!(now(READ, Way::Apart).1, Some(outer));
    assert_eq!(now(FEW, Way::Spread).1, Some(inner));
    while let Some(way) = choices.trial.as_ref().unwrap().races[inner].way() {
        let took = if way == Way::Spread { 2 } else { 1 };
        choices.time(inner, 1, Duration::from_micros(took));
    }
    // Launches of a choice that is timed take the soonest way, and no events of theirs count for those around them.
    let (way, race) = choices.now(of(FEW, 2), Way::Spread, |_| true);
    assert!(way != Way::Spread && race.is_none());
    assert_eq!(
        choices.now(of(READ, 2), Way::Apart, |_| true).1,
        Some(outer)
    );
}

/// Each way of taking experts finds blocks of its own before the race of these ways goes on, so that a way wins which
/// is only sooner in other blocks than the rest, and each has its soonest blocks after it.
#[test]
fn each_way_of_taking_experts_finds_blocks_of_its_own() {
    let kind = Kind::Rows(WeightType::Q4_K);
    let experts = Choice::PromptExperts {
        kind,
        rows: 512,
        columns: 2048,
        halves: false,
    };
    let begun = Way::SpreadFirst;
    let blocks_of = |way: Way| Choice::PromptBlocks {
        kind,
        rows: 512,
        columns: 2048,
        halves: false,
        experts: (way != begun).then_some(way),
    };
    let ways = experts.ways();
    let soonest = |way: Way| Way::BLOCKS[ways.iter().position(|&other| other == way).unwrap()];
    let (experts, first) = (of(experts, 512), soonest(begun));
    let mut choices = Choices {
        trial: Some(Trial::default()),
        ..Choices::default()
    };
    loop {
        choices.trial.as_mut().unwrap().runs = true;
        let (way, outer) = choices.now(experts, begun, |_| true);
        let (block, inner) = choices.now(of(blocks_of(way), 512), first, |_| true);
        choices.trial.as_mut().unwrap().runs = false;
        let Some(at) = inner.or(outer) else {
            break;
        };
        let least = if way == Way::UpTo32Tokens { 90 } else { 100 };
        let more = if block == soonest(way) { 0 } else { 20 };
        choices.time(at, 1, Duration::from_micros(least + more));
    }
    choices.end_trial();
    assert_eq!(choices.way(experts, begun, |_| true), Way::UpTo32Tokens);
    for &way in ways {
        let blocks = choices.way(of(blocks_of(way), 512), first, |_| true);
        assert_eq!(blocks, soonest(way), "{way:?}");
    }
}

/// A launch that spreads rows takes the blocks that the work around it chooses, with the same bits in each, and is not
/// timed by itself there.
#[test]
fn work_chooses_the_blocks_of_its_launches() {
    for gpu in opened() {
        let (rows, cols, tokens) = (4096, 1024, 3);
        let mut rng = StdRng::seed_from_u64(7);
        let bytes = drawn(NumberFormat::Q8_0, rows, cols, &mut rng);
        let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
        let on = (gpu.matrix(&Matrix::new(NumberFormat::Q8_0, &dims, &bytes).unwrap())).unwrap();
        let x: Vec<f32> = (0..tokens * cols)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let x = gpu.upload(&x).unwrap();
        let pass = || {
            gpu.begin_pass();
            let mut out = gpu.zeros(tokens * rows).unwrap();
            let work = || on.apply(&gpu, Tokens::Floats(&x), &mut out);
            gpu.in_blocks_beside(&on, (8, 2), tokens, work).unwrap();
            let left = gpu.end_pass(true).unwrap();
            let out = gpu.download(&out).unwrap();
            (left, out.into_iter().map(f32::to_bits).collect::<Vec<_>>())
        };
        let (_, want) = pass();
        let mut left = 1;
        for _ in 0..100 {
            let got = pass();
            assert_eq!(got.1, want);
            left = got.0;
            if left == 0 {
                break;
            }
        }
        assert_eq!(left, 0, "all ways are timed");
        gpu.end_trial();
        let known = gpu.known_choices();
        assert!(known.contains_key(&Choice::blocks_beside(&on, 8, 2)));
        assert!(
            !known
                .keys()
                .any(|choice| matches!(choice, Choice::SpreadBlocks { .. }))
        );
    }
}

/// What a way saves in a pass is the time of all its launches there.
#[test]
fn a_change_saves_the_time_of_all_launches() {
    let mut choices = Choices::default();
    choices.trial.get_or_insert_default().runs = true;
    let race = choices.race(of(FEW, 2), Way::WarpARow, |_| true).unwrap();
    while let Some(way) = choices.trial.as_ref().unwrap().races[race].way() {
        let micros = if way == Way::Spread { 30 } else { 32 };
        choices.time(race, 40, Duration::from_micros(micros));
    }
    let changed = choices.end_trial().changed;
    let saves: Vec<_> = (changed.iter())
        .map(|changed| (changed.of, changed.saves.as_micros()))
        .collect();
    assert_eq!(saves, [(of(FEW, 2), 80)]);
}

/// Blocks that change are told where the experts are taken in the way of these, or in the way before: passes of the
/// others' would tell nothing, and these keep what their own times found.
#[test]
fn only_blocks_that_passes_can_take_are_told() {
    let kind = Kind::Rows(WeightType::Q4_K);
    let experts = Choice::PromptExperts {
        kind,
        rows: 512,
        columns: 2048,
        halves: false,
    };
    let (begun, first) = (Way::SpreadFirst, Way::BLOCKS[0]);
    let blocks_of = |way: Way| {
        let blocks = Choice::PromptBlocks {
            kind,
            rows: 512,
            columns: 2048,
            halves: false,
            experts: (way != begun).then_some(way),
        };
        of(blocks, 512)
    };
    for soonest in [begun, Way::UpTo32Tokens] {
        let mut choices = Choices::default();
        let launches: Vec<_> = [(of(experts, 512), begun)]
            .into_iter()
            .chain(experts.ways().iter().map(|&way| (blocks_of(way), first)))
            .collect();
        choices.trial.get_or_insert_default().runs = true;
        for (of, begun) in launches {
            let race = choices.race(of, begun, |_| true).unwrap();
            while let Some(way) = choices.trial.as_ref().unwrap().races[race].way() {
                let quick = way == soonest || way == Way::BLOCKS[1];
                choices.time(race, 1, Duration::from_micros(if quick { 90 } else { 100 }));
            }
        }
        let found = choices.end_trial();
        let told: BTreeSet<_> = found.changed.iter().map(|changed| changed.of).collect();
        let mut want = BTreeSet::from([blocks_of(begun), blocks_of(soonest)]);
        if soonest != begun {
            want.insert(of(experts, 512));
        }
        assert_eq!(told, want);
        for &way in experts.ways() {
            let blocks = choices.way(blocks_of(way), first, |_| true);
            assert_eq!(blocks, Way::BLOCKS[1], "{way:?}");
        }
    }
}

/// A choice whose ways were not all timed when a trial ends stays as it is.
#[test]
fn a_race_cut_short_changes_nothing() {
    let mut choices = Choices::default();
    choices.trial.get_or_insert_default().runs = true;
    assert!(choices.race(of(FEW, 2), Way::WarpARow, |_| true).is_some());
    let found = choices.end_trial();
    assert_eq!((found.timed, found.changed), (0, Vec::new()));
    assert_eq!(
        choices.way(of(FEW, 2), Way::WarpARow, |_| true),
        Way::WarpARow
    );
    assert!(choices.all().is_empty());
}

/// Products whose launches have ways.
#[derive(Clone, Copy, Debug)]
enum Products {
    /// Of each matrix with all tokens.
    Alone,
    /// The same in f32.
    InFull,
    /// Of all matrices with all tokens in one launch.
    Together,
    /// Of each matrix with tokens of its own, from int8 rows or f16 ones.
    Spans { halves: bool },
    /// Of the matrices that each token picks from a table, which other products wait for where `awaited`.
    Picked {
        runs: usize,
        one_row: bool,
        awaited: bool,
    },
    /// Of all matrices of a table, which each token picks in their order.
    WholeTable,
}

fn products() -> impl Strategy<Value = Products> {
    prop_oneof![
        3 => Just(Products::Alone),
        1 => Just(Products::InFull),
        1 => Just(Products::Together),
        2 => any::<bool>().prop_map(|halves| Products::Spans { halves }),
        3 => (1..=2_usize, any::<bool>(), any::<bool>())
            .prop_map(|(runs, one_row, awaited)| Products::Picked { runs, one_row, awaited }),
        2 => Just(Products::WholeTable),
    ]
}

/// The types of the matrices of `products`: of any one that they take, or for picks of the [`MIXED`] ones.
fn kinds(products: Products) -> BoxedStrategy<Vec<NumberFormat>> {
    let one = |kinds: &[NumberFormat]| select(kinds.to_vec()).prop_map(|kind| vec![kind]);
    match products {
        Products::Alone | Products::InFull => prop_oneof![one(&KINDS[0]), one(&KINDS[1])].boxed(),
        Products::Together | Products::Spans { halves: false } => one(&KINDS[1]).boxed(),
        Products::Spans { halves: true } => one(&[
            NumberFormat::IQ3_XXS,
            NumberFormat::IQ1_S,
            NumberFormat::IQ2_S,
        ])
        .boxed(),
        Products::Picked { .. } | Products::WholeTable => {
            // The types whose packed picks read a grid in 4 bits a value.
            let ranked = one(&[
                NumberFormat::IQ1_M,
                NumberFormat::IQ2_XXS,
                NumberFormat::IQ2_XS,
                NumberFormat::IQ2_S,
                NumberFormat::IQ3_XXS,
                NumberFormat::IQ3_S,
                NumberFormat::IQ1_S,
            ]);
            let mixed = Just(MIXED.map(WeightType::format).to_vec());
            prop_oneof![3 => one(&KINDS[1]), 1 => mixed, 3 => ranked].boxed()
        }
    }
}

/// The tokens of `products`: few, or many of those that take as many.
fn tokens(products: Products) -> BoxedStrategy<usize> {
    match products {
        Products::Alone | Products::InFull | Products::Spans { .. } => {
            prop_oneof![1..=40_usize, select(vec![129_usize, 300, 640])].boxed()
        }
        Products::Together | Products::Picked { .. } | Products::WholeTable => {
            (1..=FEW_TOKENS).boxed()
        }
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Whatever way a launch goes, its products are the same bits: passes whose launches take their ways in turn give
    /// those of the first.
    #[test]
    fn every_way_gives_the_same_bits(
        gpu in some_of((0..OWN.len()).collect()),
        (products, kinds, tokens) in products().prop_flat_map(|of| (Just(of), kinds(of), tokens(of))),
        (count, warps, odd) in (1..5_usize, prop_oneof![4 => 1..40_usize, 1 => 40..200_usize], 0..2_usize),
        cols in select(vec![256_usize, 768, 1024, 2048, 2304, 4096, 5120]),
        seed in any::<u64>(),
    ) {
        let Some(held) = gpu.map(alone_on) else { return Ok(()) };
        let gpu = &*held;
        let in_half = WeightType::of(kinds[0]).is_some_and(|kind| gpu.halves(kind));
        prop_assume!(in_half || !matches!(products, Products::Spans { halves: true }));
        let mut rng = StdRng::seed_from_u64(seed);
        // Few-bit types' warps take eight rows.
        let rows = if matches!(products, Products::Alone | Products::InFull) { warps * 8 + odd } else { warps * 8 };
        let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
        let runs = if let Products::Picked { runs, .. } = products { runs } else { 1 };
        let on: Vec<GpuMatrix> = (0..runs * count.max(kinds.len()))
            .map(|at| {
                let bytes = drawn(kinds[at % kinds.len()], rows, cols, &mut rng);
                gpu.matrix(&Matrix::new(kinds[at % kinds.len()], &dims, &bytes).unwrap()).unwrap()
            })
            .collect();
        let all: Vec<&GpuMatrix> = on.iter().collect();
        let (count, float) = (on.len() / runs, all[0].kind().is_none_or(|kind| gpu.int8_for(kind, cols).is_none()));
        prop_assume!(!float || matches!(products, Products::Alone | Products::InFull));
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let x = gpu.upload(&x).unwrap();
        let in_order = matches!(products, Products::WholeTable);
        let picks: Vec<u32> = (0..tokens)
            .flat_map(|_| if in_order { (0..count).collect() } else { sample(&mut rng, count, count.min(2)).into_vec() })
            .map(|pick| u32::try_from(pick).unwrap())
            .collect();
        let spans: Vec<(usize, usize)> =
            (0..count).map(|at| (at * tokens / count, (at + 1) * tokens / count - at * tokens / count)).collect();
        let pass = || -> Vec<u32> {
            let of_each = if let Products::Picked { .. } | Products::WholeTable = products { runs * picks.len() } else { tokens };
            let mut out = gpu.zeros(rows * of_each).unwrap();
            match products {
                Products::Alone | Products::InFull | Products::Together => {
                    let mut outs: Vec<Buffer<f32>> = all.iter().map(|_| gpu.zeros(tokens * rows).unwrap()).collect();
                    if matches!(products, Products::Together) {
                        let rounded = gpu.rounded(all[0].rounding().unwrap(), &x, cols).unwrap();
                        let mut each: Vec<&mut Slice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
                        gpu.one_row_int8_products(&all, &rounded, tokens, &mut each).unwrap();
                    } else {
                        let given = if matches!(products, Products::InFull) { Tokens::Full(&x) } else { Tokens::Floats(&x) };
                        all.iter().zip(&mut outs).for_each(|(matrix, out)| matrix.apply(gpu, given, out).unwrap());
                    }
                    return outs.iter().flat_map(|out| gpu.download(out).unwrap()).map(f32::to_bits).collect();
                }
                Products::Spans { halves: true } => {
                    let half = gpu.token_rows(&x.slice(..), cols, tokens, Form::Half).unwrap();
                    gpu.grouped(&all, &spans, &half, None, &mut out).unwrap();
                }
                Products::Spans { halves: false } => {
                    gpu.grouped_products(&all, &spans, &rows_for(gpu, &all, &x, cols), None, &mut out).unwrap();
                }
                Products::Picked { .. } | Products::WholeTable => {
                    let (one_row, awaited) = match products {
                        Products::Picked { one_row, awaited, .. } => (one_row, awaited),
                        _ => (false, true),
                    };
                    let table = gpu.matrix_table(&all.iter().copied().map(Some).collect::<Vec<_>>()).unwrap();
                    let per_token = picks.len() / tokens;
                    let (of, per_row) = if one_row { (gpu.rows_of(&x, cols, 1), per_token) } else { (gpu.rows_of(&x, cols, per_token), 1) };
                    let ids = gpu.upload(&picks).unwrap();
                    let picked = TokenPicks { ids: &ids, tokens, per_row, awaited, in_order };
                    let rounded = rows_for(gpu, &all, &of, cols);
                    gpu.picked_int8_products(&table, picked, (&rounded, int8_row_bytes(cols)), runs, &mut out).unwrap();
                }
            }
            gpu.download(&out).unwrap().into_iter().map(f32::to_bits).collect()
        };
        let want = pass();
        // Three rounds of the most ways that a launch and one within it have.
        for _ in 0..3 * 12 {
            gpu.begin_pass();
            let got = pass();
            let left = gpu.end_pass(true).unwrap();
            prop_assert!(got == want, "{:?}", gpu.compared_choices().last());
            if left == 0 {
                break;
            }
        }
        gpu.end_trial();
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Whatever way they go, picks of rows with an odd number of steps of 64 columns give the bits of the same rows with a
    /// step of zeros behind them. A card takes them of the types whose rows then start at whole words.
    #[test]
    fn picks_of_odd_steps_are_those_with_a_step_of_zeros(
        gpu in some_of((0..OWN.len()).collect()),
        kind in select(SMALL_BLOCKS.to_vec()),
        (rows, count, tokens) in (1..140_usize, 1..=64_usize, 1..=FEW_TOKENS),
        // GLM's heads read 192 columns.
        steps in prop_oneof![Just(3_usize), (0..20_usize).prop_map(|half| 2 * half + 1)],
        awaited: bool,
        seed in any::<u64>(),
    ) {
        let Some(held) = gpu.map(alone_on) else { return Ok(()) };
        let gpu = &*held;
        let mut rng = StdRng::seed_from_u64(seed);
        let (cols, layout) = (steps * 64, kind.layout());
        let words = (cols / layout.block * layout.bytes).is_multiple_of(4);
        let bytes: Vec<Vec<u8>> = (0..count).map(|_| drawn(kind, rows, cols, &mut rng)).collect();
        let x: Vec<f32> = (0..tokens * count * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let ids: Vec<u32> = (0..tokens).flat_map(|_| 0..u32::try_from(count).unwrap()).collect();
        let ids = gpu.upload(&ids).unwrap();
        // The products with `more` columns of zeros behind each row.
        let table = |more: usize| {
            let dims = [cols + more, rows].map(|n| u64::try_from(n).unwrap());
            let on: Vec<GpuMatrix> = (bytes.iter())
                .map(|bytes| {
                    let rows = bytes.chunks_exact(cols / layout.block * layout.bytes);
                    let zeros = vec![0; more / layout.block * layout.bytes];
                    let wide: Vec<u8> = rows.flat_map(|row| [row, &zeros].concat()).collect();
                    gpu.matrix(&Matrix::new(kind, &dims, &wide).unwrap()).unwrap()
                })
                .collect();
            let all: Vec<&GpuMatrix> = on.iter().collect();
            assert_eq!(gpu.picks_among(&all), words || more > 0, "{kind:?} of {} columns", cols + more);
            if !gpu.picks_among(&all) {
                return None;
            }
            let wide: Vec<f32> = x.chunks_exact(cols).flat_map(|x| [x, &vec![0.0; more]].concat()).collect();
            let rounded = rows_for(gpu, &all, &gpu.upload(&wide).unwrap(), cols + more);
            Some((gpu.matrix_table(&all.into_iter().map(Some).collect::<Vec<_>>()).unwrap(), rounded))
        };
        let Some(odd) = table(0) else { return Ok(()) };
        let products = |(table, rounded): &(_, _), cols: usize| -> Vec<u32> {
            let mut out = gpu.zeros(tokens * count * rows).unwrap();
            let picked = TokenPicks { ids: &ids, tokens, per_row: 1, awaited, in_order: true };
            gpu.picked_int8_products(table, picked, (rounded, int8_row_bytes(cols)), 1, &mut out).unwrap();
            gpu.download(&out).unwrap().into_iter().map(f32::to_bits).collect()
        };
        let want = products(&table(64).unwrap(), cols + 64);
        for _ in 0..3 * 12 {
            gpu.begin_pass();
            let got = products(&odd, cols);
            let left = gpu.end_pass(true).unwrap();
            prop_assert!(got == want, "{:?}", gpu.compared_choices().last());
            if left == 0 {
                break;
            }
        }
        gpu.end_trial();
    }
}

impl Gpu {
    /// The rows of `x`, tokens of `cols` values, each `times` times in turn.
    fn rows_of(&self, x: &Slice<f32>, cols: usize, times: usize) -> Buffer<f32> {
        let x = self.download(x).unwrap();
        let rows = x.chunks_exact(cols).flat_map(|row| row.repeat(times));
        self.upload(&rows.collect::<Vec<_>>()).unwrap()
    }
}
