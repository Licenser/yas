//! Experts in memory shared with later runs, however they move.

use super::*;
use crate::experts::fixture::step;
use crate::experts::places::basis::tests as basis;
use crate::shared::{Shared, share};
use std::fs::File;
use std::time::Instant;

/// The files of `files`, opened anew, whose weights lie in `memory`.
fn shared(files: &[&ModelFiles], memory: &File) -> Vec<ModelFiles> {
    let memory = Shared::open(&crate::shared::tests::path(memory)).unwrap();
    let open = |file: &&ModelFiles| {
        let mut file = ModelFiles::open(file.paths().next().unwrap()).unwrap();
        file.lie_in(&memory).unwrap();
        file
    };
    files.iter().map(open).collect()
}

/// Asserts that a run which has every expert of `files` in `memory` finds each as in its file, and gives
/// how many the runs before left there otherwise.
fn assert_as_in_files(files: &[&ModelFiles], memory: &File) -> usize {
    let files = shared(files, memory);
    let missing = |file: &ModelFiles| {
        let layer = layer_in(file, 2, 0.0);
        let groups = (0..layer.routed.count()).map(|id| {
            let matrices = layer.routed.file(ExpertId(id)).iter();
            let part = matrices.map(|m| (file.locate(m.bytes()).unwrap(), m.bytes().len()));
            part.collect()
        });
        let share = file.share().unwrap();
        let extents = share.extents(groups, None).unwrap();
        extents
            .iter()
            .filter(|extent| !share.is_filled(extent))
            .count()
    };
    let missing = files.iter().map(missing).sum();
    let all: Vec<&ModelFiles> = files.iter().collect();
    let (_places, layers) = laid_by(&all, None, |_| MEMORY);
    for (row, layer) in layers.iter().enumerate() {
        for id in (0..layer.routed.count()).map(ExpertId) {
            let there = layer.routed.in_memory(id).unwrap();
            let same = (there.iter().zip(layer.routed.file(id).iter()))
                .all(|(a, b)| a.bytes() == b.bytes());
            assert!(same, "expert {id:?} of layer {row}");
        }
    }
    missing
}

/// Experts read from disk into shared memory, over others there, give the outputs of experts in memory of
/// the process; a later run has every one as in the files.
#[test]
fn experts_from_disk_leave_shared_memory_whole_for_later_runs() {
    let files: Vec<&ModelFiles> = (0..8).map(|seed| layer(940 + seed)).collect();
    let mut rng = StdRng::seed_from_u64(19);
    let memory = share().unwrap();
    {
        let there = shared(&files, &memory);
        let there: Vec<&ModelFiles> = there.iter().collect();
        let (own, expected) = laid_by(&files, None, |_| MEMORY);
        let (disk, layers) = laid_by(&there, None, half_on_disk);
        for _ in 0..3 {
            for row in 0..files.len() {
                let x = tokens(2, &mut rng);
                let got = run(&disk, row, &layers[row], &x);
                assert_near(&got, &run(&own, row, &expected[row], &x), "two tokens");
            }
        }
    }
    // Those that lay on disk were never read to extents of their own.
    assert!(assert_as_in_files(&files, &memory) > files.len() * EXPERTS / 2);
    assert_eq!(assert_as_in_files(&files, &memory), 0);
}

/// Experts that GPUs copy back into shared memory, over others there, leave it whole for a later run.
#[test]
fn experts_that_trade_places_leave_shared_memory_whole_for_later_runs() {
    let file = layer(961);
    let mut rng = StdRng::seed_from_u64(20);
    for cards in cards() {
        let memory = share().unwrap();
        assert_eq!(assert_as_in_files(&[file], &memory), EXPERTS);
        {
            let there = shared(&[file], &memory).remove(0);
            let seat = |e| match e {
                0 => both(0),
                1 => on(0),
                2 => both(1),
                3 => on(1),
                _ => MEMORY,
            };
            let settings = Settings::default();
            let laid = Laid::new(&there, layer_in(&there, 2, 0.0), cards, settings, seat);
            let before = laid.places.places();
            for pass in 0.. {
                assert!(pass < 200, "no expert moved");
                laid.run(&tokens(1, &mut rng));
                cards.into_iter().for_each(wait_for_copies);
                if pass > 20 && laid.places.places() != before {
                    break;
                }
            }
        }
        assert_ne!(assert_as_in_files(&[file], &memory), 0);
        assert_eq!(assert_as_in_files(&[file], &memory), 0);
    }
}

/// Experts that a plan moves, in shared memory whose every extent was filled, leave it whole for a later run.
#[test]
fn experts_that_a_plan_moves_leave_shared_memory_whole_for_later_runs() {
    let kinds = [NumberFormat::IQ1_M, NumberFormat::IQ4_NL]
        .into_iter()
        .cycle();
    let file = |(seed, kind)| drawn_alike(basis::EXPERTS, seed, DIM, kind);
    let files: Vec<&ModelFiles> = (1300..).zip(kinds.take(basis::LAYERS)).map(file).collect();
    let mut rng = StdRng::seed_from_u64(21);
    for [card, _] in one_card() {
        let memory = share().unwrap();
        let every = files.len() * basis::EXPERTS;
        assert_eq!(assert_as_in_files(&files, &memory), every);
        {
            let there = shared(&files, &memory);
            let there: Vec<&ModelFiles> = there.iter().collect();
            let seat = |(_, ExpertId(id)): Owner| match id {
                0 | 1 => on(0),
                2 => both(0),
                7 => DISK,
                _ => MEMORY,
            };
            let settings = Settings {
                ram: None,
                ..Settings::default()
            };
            let (places, mut layers) = laid_in(&there, [card], settings, seat, 0);
            for moe in &mut layers {
                moe.shared = None;
            }
            let timed = places.on_trial(|| {
                (0..100).any(|_| {
                    step(&places, &layers, &tokens(1, &mut rng));
                    places.logits_given(Some(Instant::now()));
                    places.steps_are_timed()
                })
            });
            assert!(timed, "steps time every part");
            places.time_links().unwrap();
            places.answers();
            for _ in 0..40 {
                step(&places, &layers, &tokens(1, &mut rng));
                assert!(places.state().planned.is_some(), "a step by a plan");
            }
            places.state().end_plan().unwrap();
        }
        assert_ne!(
            assert_as_in_files(&files, &memory),
            0,
            "no place was written"
        );
        assert_eq!(assert_as_in_files(&files, &memory), 0);
    }
}
