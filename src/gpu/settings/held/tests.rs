use super::{At, Held, HeldError};
use crate::backend::Holding;
use crate::gpu::settings::tests::ARCHITECTURES;
use crate::gpu::settings::{Fixed, Setting, of};
use proptest::prelude::*;

/// The settings that yas leaves to a run on each card.
const TRIED: [Setting; 20] = [
    Setting::DecodeAMatrixToF16Once,
    Setting::MultiplyFloatsInTiles,
    Setting::TilesOfFloatsAMultiprocessor,
    Setting::DecodeStqMatricesOnce,
    Setting::SplitAMatrixByColumns,
    Setting::LeastWarpsOfSpreadRows,
    Setting::BlocksOfPicksBesideLongerWork,
    Setting::IndexScoresABlock,
    Setting::IndexScoresATokenAtATime,
    Setting::PickIndexKeysFromF16Scores,
    Setting::AttendOverSharedRows,
    Setting::AttendWithEightHeadsAKey,
    Setting::AttendWithQueriesInRegisters,
    Setting::DeltaNetInChunks,
    Setting::TakeADeltaNetBackInTheNextScan,
    Setting::AttendInWideTiles,
    Setting::ScoreWideIndexKeysInTiles,
    Setting::StartKernelsBesideThoseBefore,
    Setting::UpdateGraphsOfCapturedWork,
    Setting::RunAllForkedWorkAside,
];

/// The settings whose values follow that of `setting`.
fn following(setting: Setting) -> &'static [Setting] {
    match setting {
        Setting::DecodeAMatrixToF16Once => &[Setting::MultiplyInFp8WhereAllowed],
        Setting::ScoreWideIndexKeysInTiles => &[
            Setting::IndexScoresATokenAtATime,
            Setting::PickIndexKeysFromF16Scores,
        ],
        _ => &[],
    }
}

/// Every setting that a card's kernels go by is timed by yas, or by a run at the values it is worth a try at.
#[test]
fn a_setting_is_timed_by_yas_or_held_by_a_run() {
    for backend in ARCHITECTURES {
        for Fixed {
            setting,
            until_timed,
            ..
        } in of(*backend)
        {
            assert_eq!(!until_timed, TRIED.contains(&setting), "{setting:?}");
        }
    }
}

/// A setting that is held changes its own value and those that follow it, on every architecture that goes by it.
#[test]
fn a_held_setting_changes_alone() {
    for &backend in ARCHITECTURES {
        let own = of(backend);
        for setting in TRIED {
            let trials = setting.trials().expect("a setting that a run holds");
            for &at in trials.worth {
                let held = of(&Holding::new(backend, &[Held { setting, at }]));
                let only = |all: &[Fixed], its: bool| -> Vec<Fixed> {
                    let follows = |of: Setting| of == setting || following(setting).contains(&of);
                    let some = all.iter().filter(|of| follows(of.setting) == its);
                    some.cloned().collect()
                };
                assert_eq!(only(&held, false), only(&own, false), "{setting:?} at {at}");
                let goes = own.iter().any(|of| of.setting == setting);
                let changed = only(&held, true) != only(&own, true);
                // A count may be the architecture's own.
                let may = changed || matches!(at, At::Count(_));
                assert!(if goes { may } else { !changed }, "{setting:?} at {at}");
            }
        }
    }
}

/// Of two values of a setting the last holds, and one that is off has no entry where its kernels were chosen by it.
#[test]
fn the_last_value_holds() {
    let held =
        |text: &str| -> Vec<Held> { text.split(',').map(|held| held.parse().unwrap()).collect() };
    for &backend in ARCHITECTURES {
        let both = held("attend_over_shared_rows=6,attend_over_shared_rows=1");
        let last = held("attend_over_shared_rows=1");
        assert_eq!(
            of(&Holding::new(backend, &both)),
            of(&Holding::new(backend, &last))
        );
        let off = held("start_kernels_beside_those_before=off");
        let off = of(&Holding::new(backend, &off));
        assert!(
            off.iter()
                .all(|of| of.setting != Setting::StartKernelsBesideThoseBefore)
        );
    }
}

/// A text that names no setting, one that yas times, or a value outside what its kernels take is told as such.
#[test]
fn wrong_settings_are_told() {
    let of = |text: &str| text.parse::<Held>().unwrap_err();
    assert_eq!(of("delta_net_in_chunks"), HeldError::Form);
    assert_eq!(of("chunks=1"), HeldError::Setting("chunks".into()));
    let timed = "token_tiles_a_group";
    assert_eq!(of(&format!("{timed}=2")), HeldError::Timed(timed.into()));
    for (text, takes) in [
        (
            "delta_net_in_chunks=16",
            "off or a count from 17 to 1048576",
        ),
        ("least_warps_of_spread_rows=off", "a count from 1 to 24"),
        ("attend_with_eight_heads_a_key=8", "takes off"),
        (
            "split_a_matrix_by_columns=-1",
            "off or a count from 1 to 48",
        ),
    ] {
        let told = of(text).to_string();
        assert!(told.contains(takes), "{told}");
    }
}

proptest! {
    /// A held setting is read back from how it is written, wherever its values allow it.
    #[test]
    fn a_held_setting_reads_as_it_is_written(at in 0..TRIED.len(), count in 0..100_u32) {
        let setting = TRIED[at];
        let trials = setting.trials().expect("a setting that a run holds");
        for at in trials.worth.iter().copied().chain([At::Count(count)]) {
            let held = Held { setting, at };
            let read = held.to_string().parse::<Held>();
            prop_assert_eq!(read.ok(), trials.allow(at).then_some(held));
        }
    }
}
