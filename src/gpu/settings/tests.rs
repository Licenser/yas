use super::{Case, Value, most_warps, of};
#[cfg(any(feature = "cuda", feature = "arc"))]
use super::{Fixed, Setting};
use crate::backend::Backend;
#[cfg(feature = "cuda")]
use crate::backend::{Ada, Ampere, Blackwell, Turing};
#[cfg(feature = "arc")]
use crate::backend::{OpenCl, Xe2};
#[cfg(feature = "amd")]
use crate::backend::{Rdna3, Rdna4};
use crate::quant::WeightType;
use proptest::prelude::*;
use proptest::sample::select;
#[cfg(any(feature = "cuda", feature = "arc"))]
use serde_json::{Value as Json, json};

pub(super) const ARCHITECTURES: &[&dyn Backend] = &[
    #[cfg(feature = "cuda")]
    &Turing,
    #[cfg(feature = "cuda")]
    &Ampere,
    #[cfg(feature = "cuda")]
    &Ada { own: false },
    #[cfg(feature = "cuda")]
    &Ada { own: true },
    #[cfg(feature = "cuda")]
    &Blackwell { own: false },
    #[cfg(feature = "cuda")]
    &Blackwell { own: true },
    #[cfg(feature = "amd")]
    &Rdna3,
    #[cfg(feature = "amd")]
    &Rdna4 { own: false },
    #[cfg(feature = "amd")]
    &Rdna4 { own: true },
    #[cfg(feature = "arc")]
    &OpenCl,
    #[cfg(feature = "arc")]
    &Xe2,
];

/// The entries of `setting` as the profile gives them.
#[cfg(any(feature = "cuda", feature = "arc"))]
fn told(all: &[Fixed], setting: Setting) -> Vec<Json> {
    let of = all.iter().filter(|fixed| fixed.setting == setting);
    of.map(|fixed| serde_json::to_value(fixed).unwrap())
        .collect()
}

/// Whoever reads a list finds one value for each setting, type and case.
#[test]
fn a_type_has_one_value_of_a_setting_in_a_case() {
    for backend in ARCHITECTURES {
        let all = of(*backend);
        for (at, fixed) in all.iter().enumerate() {
            for (at, kind) in fixed.types.iter().enumerate() {
                assert!(
                    !fixed.types[at + 1..].contains(kind),
                    "{kind:?} of {fixed:?}"
                );
            }
            for other in &all[at + 1..] {
                let same = (fixed.setting, fixed.case) == (other.setting, other.case);
                let both = fixed.types.is_empty() && other.types.is_empty();
                let shared = fixed.types.iter().any(|kind| other.types.contains(kind));
                assert!(!(same && (both || shared)), "{fixed:?} and {other:?}");
            }
        }
    }
}

proptest! {
    /// A row takes the warps of the last step that its columns reach.
    #[test]
    fn steps_of_columns_give_each_row_its_warps(
        at in 0..ARCHITECTURES.len(),
        kind in select(WeightType::ALL),
        chunks in 1_usize..512,
    ) {
        let (backend, cols) = (ARCHITECTURES[at], chunks * 64);
        let steps = most_warps(backend, kind);
        let reached = steps.iter().rfind(|(case, _)| match case {
            Some(Case::ColumnsFrom(from)) => *from <= cols,
            _ => true,
        });
        let warps = Value::Warps(backend.spread_warps(kind, cols).0);
        prop_assert_eq!(reached.map(|(_, value)| *value), Some(warps));
    }
}

/// An entry says what is set, for which types and in which case, to what and on which cards that was timed.
#[cfg(feature = "cuda")]
#[test]
fn an_entry_tells_its_types_case_value_and_cards() {
    let ampere = of(&Ampere);
    assert_eq!(
        told(&ampere, Setting::DecodeAMatrixToF16Once)[1],
        json!({
            "setting": "decode_a_matrix_to_f16_once",
            "types": ["Q5_K", "Q6_K", "Q8_0"],
            "from_tokens": 1024,
            "timed_on": ["NVIDIA A40"],
            "until_timed": false,
        })
    );
    assert_eq!(
        told(&ampere, Setting::FloatRowsWithATokenABlock),
        [json!({
            "setting": "float_rows_with_a_token_a_block",
            "up_to_blocks_a_multiprocessor": 2,
            "timed_on": ["NVIDIA A40"],
            "until_timed": true,
        })]
    );
    assert_eq!(
        told(&ampere, Setting::WriteOneTokensPartsAsStreamsAreRead)[0],
        json!({
            "setting": "write_one_tokens_parts_as_streams_are_read",
            "streams": {
                "down": "Q8_0", "copies": 4, "dim": 2048, "rank": 256, "apart": false, "up": "Q4_K",
            },
            "used": false,
            "timed_on": ["NVIDIA A40"],
            "until_timed": true,
        })
    );
    assert_eq!(
        told(&ampere, Setting::ReadStreamsByColumns)[3],
        json!({
            "setting": "read_streams_by_columns",
            "streams": {
                "down": "Q4_K", "copies": 4, "dim": 2048, "rank": 256, "apart": false, "up": "Q4_K",
            },
            "from_tokens": 3,
            "timed_on": ["NVIDIA A40"],
            "until_timed": true,
        })
    );
    let turing = of(&Turing);
    assert_eq!(
        told(&turing, Setting::MostWarpsOfSpreadRows)[1..3],
        [
            json!({
                "setting": "most_warps_of_spread_rows",
                "types": ["Q4_K", "Q5_K"],
                "columns_from": 64,
                "warps": 24,
                "timed_on": ["NVIDIA GeForce RTX 2080 Ti"],
                "until_timed": true,
            }),
            json!({
                "setting": "most_warps_of_spread_rows",
                "types": ["Q4_K"],
                "columns_from": 2368,
                "warps": 12,
                "timed_on": ["NVIDIA GeForce RTX 2080 Ti"],
                "until_timed": true,
            }),
        ]
    );
    assert_eq!(
        told(&turing, Setting::TakeADeltaNetBackInTheNextScan)[2],
        json!({
            "setting": "take_a_delta_net_back_in_the_next_scan",
            "delta_net": {"keys": 128, "values": 64, "updates": 3},
            "up_to_tokens": 2,
            "timed_on": ["NVIDIA GeForce RTX 2080 Ti"],
            "until_timed": false,
        })
    );
}

/// Ada's and Blackwell's own kernels round to FP8 at the counts from which others multiply in f16, which no card has timed.
#[cfg(feature = "cuda")]
#[test]
fn no_card_has_timed_products_in_fp8() {
    let counts = [
        (Setting::MultiplyInFp8WhereAllowed, 1024),
        (Setting::MultiplyFloatTilesInFp8WhereAllowed, 96),
    ];
    for (setting, tokens) in counts {
        let cards: [[&dyn Backend; 2]; 2] = [
            [&Ada { own: true }, &Ada { own: false }],
            [&Blackwell { own: true }, &Blackwell { own: false }],
        ];
        for [own, shared] in cards {
            let own = told(&of(own), setting);
            let mut values = own.iter().map(|of| (&of["from_tokens"], &of["timed_on"]));
            assert_eq!(values.next_back(), Some((&json!(tokens), &json!([]))));
            assert_eq!(told(&of(shared), setting), Vec::<Json>::new());
        }
    }
}

/// Over OpenCL the values are those of an A40 and of a 2080 Ti, or calculated, and none is an Intel card's.
#[cfg(feature = "arc")]
#[test]
fn an_intel_card_runs_by_other_cards_timings() {
    for backend in [&OpenCl as &dyn Backend, &Xe2] {
        let all = of(backend);
        assert_eq!(
            told(&all, Setting::IndexScoresABlock),
            [json!({
                "setting": "index_scores_a_block",
                "block": {"keys": 64, "tokens": 64},
                "timed_on": [],
                "until_timed": false,
            })]
        );
        let summed = told(&all, Setting::WriteASummedOutputAsStreamsAreRead);
        let cards: Vec<_> = summed.iter().map(|of| of["timed_on"][0].as_str()).collect();
        let (ti, a40) = (Some("NVIDIA GeForce RTX 2080 Ti"), Some("NVIDIA A40"));
        assert_eq!(cards, [ti, ti, ti, None, None, None, a40, a40]);
    }
}

/// A type that takes another's value has it told apart from the types that were timed.
#[cfg(feature = "cuda")]
#[test]
fn a_value_taken_over_names_no_card() {
    use super::TimedOn;
    for (backend, card) in [
        (&Ampere as &dyn Backend, TimedOn::A40),
        (&Turing, TimedOn::Rtx2080Ti),
    ] {
        let all = of(backend);
        let whole = |kind| {
            let mut whole = all.iter().filter(|fixed| {
                fixed.setting == Setting::PickedRowsAWarpEach && fixed.types.contains(&kind)
            });
            whole.next().expect("a type of levels")
        };
        let (timed, taken) = (whole(WeightType::Q8_0), whole(WeightType::Q8_F32));
        assert_eq!(timed.value, taken.value);
        assert_eq!((&*timed.timed_on, &*taken.timed_on), (&[card][..], &[][..]));
    }
}
