use super::{Kind, Packing, Picked, PickedBy, PickedReads, SHARING, rounds_of};
#[cfg(feature = "cuda")]
use crate::backend::{Ampere, Backend, Product, Turing};
use crate::backend::{Counts, PickedTokens};
use crate::gpu::Choice;
use crate::gpu::Kind::Rows;
use crate::gpu::tests::{KINDS, assert_picked_as_alone};
use crate::gpu::{in_turn, single_lanes};
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use proptest::prelude::*;
use proptest::sample::select;

/// Bytes of shared memory a block may take.
const ROOM: usize = 64 << 10;

/// Types with spread kernels and without, as an A40 runs them.
const IQ2_S: Kind = Kind {
    tokens: PickedTokens::on_a40(WeightType::IQ2_S),
    tables: Some(5120),
    by_16_bytes: None,
    bulk_row: None,
};
const IQ3_XXS: Kind = Kind {
    tokens: PickedTokens::on_a40(WeightType::IQ3_XXS),
    tables: Some(2048),
    by_16_bytes: None,
    bulk_row: None,
};
const IQ4_NL: Kind = Kind {
    tokens: PickedTokens::on_a40(WeightType::IQ4_NL),
    tables: None,
    by_16_bytes: None,
    bulk_row: None,
};
const Q2_K: Kind = Kind {
    tokens: PickedTokens::on_a40(WeightType::Q2_K),
    tables: None,
    by_16_bytes: None,
    bulk_row: None,
};
const Q8_0: Kind = Kind {
    tokens: PickedTokens::on_a40(WeightType::Q8_0),
    tables: None,
    by_16_bytes: None,
    bulk_row: None,
};

const S2_E8P: Kind = Kind {
    tokens: PickedTokens::on_a40(WeightType::S2_E8P),
    tables: None,
    by_16_bytes: None,
    bulk_row: None,
};

/// One token's ten gates and ten ups of Flash-Next, which its downs wait for.
const FLASH_NEXT_GATES: Picked = Picked {
    rows: 640,
    cols: 2560,
    count: 10,
    runs: 2,
    tokens: 1,
    per_row: 10,
    awaited: true,
    in_order: false,
    aside: None,
};

/// The downs behind them, each with a row of its own.
const FLASH_NEXT_DOWNS: Picked = Picked {
    rows: 2560,
    cols: 640,
    runs: 1,
    per_row: 1,
    awaited: false,
    ..FLASH_NEXT_GATES
};

/// One token's ten ups of Mistral 5 Nano, which its downs wait for beside the mixer.
const NANO_UPS: Picked = Picked {
    rows: 4096,
    cols: 768,
    runs: 1,
    ..FLASH_NEXT_GATES
};

/// One token's ten ups of Mistral 5 Flash.
const FLASH_UPS: Picked = Picked {
    rows: 7168,
    cols: 1536,
    runs: 1,
    ..FLASH_NEXT_GATES
};

const NANO_DOWNS: Picked = Picked {
    rows: 768,
    cols: 4096,
    ..FLASH_NEXT_DOWNS
};

/// One token's six gates and six ups of `DeepSeek` 1214, and its ten downs of Mistral 5 Flash.
const DEEPSEEK_GATES: Picked = Picked {
    rows: 2304,
    cols: 5120,
    count: 6,
    per_row: 6,
    ..FLASH_NEXT_GATES
};
#[cfg(feature = "cuda")]
const FLASH_DOWNS: Picked = Picked {
    rows: 1536,
    cols: 7168,
    ..FLASH_NEXT_DOWNS
};

/// One token's six downs of `DeepSeek` 1214.
const DEEPSEEK_DOWNS: Picked = Picked {
    rows: 5120,
    cols: 2304,
    count: 6,
    ..FLASH_NEXT_DOWNS
};

/// What multiplies `picked` matrices of `kind` until its ways are timed.
fn by(picked: Picked, kind: Kind, room: usize) -> PickedBy {
    let way = picked.begun(kind, room);
    (picked.in_way(way, kind, room)).expect("a way that runs")
}

/// `picked` by one token, as `tokens` tokens pick them.
fn of(tokens: usize, picked: Picked) -> Picked {
    let count = tokens * picked.count;
    Picked {
        count,
        tokens,
        ..picked
    }
}

/// Experts' matrices go to the kernels that the models run fastest with.
#[test]
fn experts_take_the_kernels_that_suit_their_layer() {
    let packed = |lanes| PickedBy::Packed {
        kernel: Packing::Several,
        lanes,
    };
    let alone = |lanes| PickedBy::Packed {
        kernel: Packing::One,
        lanes,
    };
    let awaited_downs = Picked {
        awaited: true,
        ..FLASH_NEXT_DOWNS
    };
    for (picked, kind, want) in [
        (FLASH_NEXT_DOWNS, IQ4_NL, alone(2)),
        (FLASH_NEXT_DOWNS, IQ2_S, alone(2)),
        (FLASH_NEXT_DOWNS, Q8_0, alone(4)),
        (DEEPSEEK_DOWNS, IQ3_XXS, packed(4)),
        (DEEPSEEK_DOWNS, Q8_0, packed(8)),
        (FLASH_UPS, IQ4_NL, packed(8)),
        (of(8, FLASH_UPS), IQ4_NL, packed(4)),
        // Other streams' launches would come before the products that wait for these.
        (awaited_downs, IQ4_NL, packed(2)),
        (of(2, FLASH_NEXT_DOWNS), IQ4_NL, packed(2)),
        (NANO_UPS, Q2_K, packed(4)),
        (of(2, NANO_UPS), Q2_K, packed(4)),
        (of(8, NANO_UPS), Q2_K, packed(2)),
        (of(8, NANO_UPS), IQ4_NL, packed(4)),
        (NANO_DOWNS, IQ2_S, PickedBy::Rows),
        (of(2, NANO_DOWNS), IQ2_S, PickedBy::Rows),
        (FLASH_NEXT_GATES, IQ4_NL, packed(8)),
        (NANO_DOWNS, IQ4_NL, PickedBy::Rows),
        (NANO_DOWNS, S2_E8P, alone(16)),
        (of(2, NANO_DOWNS), IQ4_NL, packed(16)),
        (DEEPSEEK_GATES, IQ4_NL, PickedBy::Rows),
        (of(2, DEEPSEEK_GATES), IQ4_NL, packed(16)),
        (DEEPSEEK_GATES, IQ3_XXS, PickedBy::Rows),
        (of(8, NANO_DOWNS), IQ2_S, PickedBy::Rows),
        (of(8, NANO_DOWNS), IQ3_XXS, packed(16)),
    ] {
        assert_eq!(by(picked, kind, ROOM), want, "{picked:?} of {kind:?}");
    }
    for (picked, one, four_lanes) in [
        (FLASH_NEXT_GATES, true, false),
        (of(2, FLASH_NEXT_GATES), false, false),
        (FLASH_UPS, true, false),
        (of(8, FLASH_UPS), false, false),
        (NANO_UPS, true, true),
        (of(3, NANO_UPS), false, true),
        (of(2, DEEPSEEK_GATES), false, false),
        (of(8, DEEPSEEK_GATES), false, false),
    ] {
        let by = by(picked, IQ2_S, ROOM);
        assert!(
            matches!(by, PickedBy::Spread { single, narrow, .. } if (single, narrow) == (one, four_lanes)),
            "{picked:?} by {by:?}"
        );
    }
}

/// A card takes the form that is the faster one there: lanes to a row of Flash-Next's downs and the bytes loaded at a
/// time, and a warp or packed rows to Mistral 5 Flash's.
#[cfg(feature = "cuda")]
#[test]
fn each_card_takes_its_own_forms() {
    let on = |backend: &dyn Backend, kind, tables, picked: Picked| {
        let Product::Levels(levels) = backend.product(kind) else {
            panic!("a type of int8 levels");
        };
        let kind = Kind {
            tokens: backend.picked_tokens(kind),
            tables,
            by_16_bytes: levels.int8.picked_by_16_bytes.map(|by| by.begins),
            bulk_row: None,
        };
        by(picked, kind, ROOM)
    };
    let packed = |kernel, lanes| PickedBy::Packed { kernel, lanes };
    let cards: [&dyn Backend; 2] = [&Ampere, &Turing];
    let downs = cards.map(|card| on(card, WeightType::IQ4_NL, None, of(8, FLASH_NEXT_DOWNS)));
    let want = [packed(Packing::Several, 2), packed(Packing::By16Bytes, 4)];
    assert_eq!(downs, want);
    let downs = cards.map(|card| on(card, WeightType::IQ2_XS, Some(5120), of(4, FLASH_DOWNS)));
    assert_eq!(downs, [PickedBy::Rows, packed(Packing::Several, 16)]);
}

/// One token's last picks take several rounds a block where longer work runs beside them: Nano's downs
/// beside the mixer four on the 84 multiprocessors of an A40 and five on the 68 of a 2080 Ti.
#[test]
fn last_picks_leave_room_for_longer_work_beside_them() {
    let aside = |multiprocessors, picked| Picked {
        aside: Some(multiprocessors * Counts::default().blocks_beside),
        ..picked
    };
    let awaited = Picked {
        awaited: true,
        ..NANO_DOWNS
    };
    for (picked, kind, want) in [
        (aside(84, NANO_DOWNS), IQ2_S, PickedBy::Rounds(4)),
        (aside(68, NANO_DOWNS), IQ2_S, PickedBy::Rounds(5)),
        // As many multiprocessors as start all blocks of one round with room left.
        (aside(320, NANO_DOWNS), IQ2_S, PickedBy::Rows),
        (NANO_DOWNS, IQ2_S, PickedBy::Rows),
        (aside(84, awaited), IQ2_S, PickedBy::Rows),
        (aside(84, of(2, NANO_DOWNS)), IQ2_S, PickedBy::Rows),
        (aside(84, NANO_DOWNS), IQ4_NL, PickedBy::Rows),
    ] {
        assert_eq!(by(picked, kind, ROOM), want, "{picked:?}");
    }
    for picked in [NANO_UPS, FLASH_NEXT_GATES, FLASH_NEXT_DOWNS] {
        let [alone, beside] = [picked, aside(84, picked)].map(|picked| by(picked, IQ2_S, ROOM));
        assert_eq!(beside, alone, "{picked:?}");
    }
}

/// One token's rows that eight lanes divide spread up to 4,096 columns, and beyond where packed ones take eight lanes too.
#[test]
fn rows_spread_by_their_width() {
    let spread = |cols: usize| {
        let picked = Picked {
            cols,
            ..FLASH_NEXT_GATES
        };
        matches!(by(picked, IQ2_S, ROOM), PickedBy::Spread { .. })
    };
    let widths: Vec<usize> = (256..=8192)
        .step_by(256)
        .filter(|&cols| spread(cols))
        .collect();
    let up_to_4096 = [768, 1024, 1280, 1536, 2048, 2560, 3072, 3584];
    assert_eq!(
        widths,
        [&up_to_4096[..], &[4608, 5632, 6656, 7680]].concat()
    );
}

/// Matrices spread where a block has the shared memory for it, to the byte, and warps take whole rows.
#[test]
fn matrices_spread_where_a_block_holds_what_they_need() {
    let PickedBy::Spread { shared, .. } = by(FLASH_NEXT_GATES, IQ2_S, ROOM) else {
        panic!("Flash-Next's gates spread");
    };
    let spreads = |picked: Picked, room| matches!(by(picked, IQ2_S, room), PickedBy::Spread { .. });
    assert!(spreads(FLASH_NEXT_GATES, shared));
    assert!(!spreads(FLASH_NEXT_GATES, shared - 1));
    // Eight lanes make four rows of a warp, four lanes eight.
    for (picked, part) in [(FLASH_NEXT_GATES, 2), (NANO_UPS, 4)] {
        let uneven = Picked {
            rows: picked.rows + part,
            ..picked
        };
        assert!(!spreads(uneven, ROOM), "{uneven:?}");
    }
}

proptest! {
    /// The way that picks begin with has a kernel, and each way that has one gives it rows and lanes that it takes.
    #[test]
    fn every_way_of_picks_takes_rows_as_its_kernel_does(
        (rows, cols) in (1_usize..400, 1_usize..256).prop_map(|(rows, steps)| (rows * 32, steps * 64)),
        (tokens, per_token) in (1_usize..9, 1_usize..10),
        (awaited, in_order, kind) in (any::<bool>(), any::<bool>(), select(vec![IQ2_S, IQ3_XXS, IQ4_NL, Q2_K, Q8_0, S2_E8P])),
        by_16_bytes in any::<Option<bool>>(),
        bulk_row in proptest::option::of(1_usize..5000),
        room in 0_usize..=ROOM,
    ) {
        let kind = Kind { by_16_bytes, bulk_row: bulk_row.zip(Some(Counts::default().bulk)), ..kind };
        let picked = Picked { rows, cols, count: tokens * per_token, tokens, awaited, in_order, ..FLASH_NEXT_DOWNS };
        prop_assert!(picked.in_way(picked.begun(kind, room), kind, room).is_some());
        let choice = Choice::PickedRows { kind: Rows(WeightType::IQ2_S), rows: 1, columns: 1, picks: 1, runs: 1, awaited };
        for &way in choice.ways() {
            match picked.in_way(way, kind, room) {
                Some(PickedBy::Packed { kernel, lanes }) => {
                    prop_assert!((2..=32).contains(&lanes) && lanes.is_power_of_two());
                    prop_assert!(kernel != Packing::One || tokens == 1 && !awaited);
                    prop_assert!(kernel != Packing::By16Bytes || by_16_bytes.is_some());
                }
                Some(PickedBy::Spread { narrow, shared, .. }) => {
                    let lanes = if narrow { 4 } else { 8 };
                    prop_assert!(cols.is_multiple_of(64 * lanes) && shared <= room);
                }
                Some(PickedBy::Bulk(tiles)) => {
                    prop_assert!(bulk_row.is_some() && tiles.shared as usize <= room);
                }
                Some(PickedBy::WholeTable) => {
                    prop_assert!(in_order && single_lanes(cols) * 64 >= cols, "a step for each thread");
                }
                Some(PickedBy::Rows | PickedBy::Rounds(_)) | None => {}
            }
        }
    }
}

/// A table that holds the three types one launch multiplies, and one more, gives each pick its own matrix's floats, at
/// the width of Mistral 5 Nano's ups.
#[test]
fn mixed_types_and_one_more_are_the_single_token_kernels() {
    let kinds = [
        NumberFormat::S2_E8P,
        NumberFormat::S3_K,
        NumberFormat::MXFP4,
        NumberFormat::Q8_0,
    ];
    for gpu in in_turn() {
        for tokens in [1, 3] {
            let picked = Picked {
                rows: 64,
                ..of(tokens, NANO_UPS)
            };
            assert_picked_as_alone(gpu, &kinds, picked);
        }
    }
}

/// Matrices of every type that tokens pick in the table's order multiply to the floats of their own single-token
/// kernels, for each count of tokens that a block has code for and for more.
#[test]
fn whole_tables_are_the_single_token_kernels() {
    for gpu in in_turn() {
        for &kind in &KINDS[1] {
            for (tokens, cols) in [(1, 2048), (2, 768), (3, 2048), (4, 256), (7, 512)] {
                let picked = Picked {
                    rows: 140,
                    cols,
                    count: 3 * tokens,
                    tokens,
                    awaited: true,
                    in_order: true,
                    ..FLASH_NEXT_DOWNS
                };
                assert_picked_as_alone(gpu, &[kind], picked);
            }
        }
    }
}

/// One token's downs of Flash-Next are the floats of their own single-token kernels, in the types its
/// files hold them in.
#[test]
fn a_tokens_downs_are_the_single_token_kernels() {
    for gpu in in_turn() {
        for kind in [NumberFormat::IQ4_NL, NumberFormat::Q2_0] {
            assert_picked_as_alone(gpu, &[kind], FLASH_NEXT_DOWNS);
        }
    }
}

proptest! {
    /// The rounds of a block hold all of a pick's, the picks fit in the blocks there are where a block
    /// a pick does, and no fewer rounds would do.
    #[test]
    fn rounds_fit_the_picks_in_the_blocks(
        blocks in 1..2000_u32,
        picks in 1..200_u32,
        most in 1..1000_u32,
    ) {
        let rounds = rounds_of(blocks, picks, most);
        let taken = |rounds: u32| picks * blocks.div_ceil(rounds);
        prop_assert!((1..=blocks).contains(&rounds));
        prop_assert!(taken(rounds) <= most.max(picks));
        prop_assert!(rounds == 1 || taken(rounds - 1) > most.max(picks));
    }
}

/// A read is of the matrix that each run has at the pick's place, 0 bytes of one the kernel leaves out, and up to
/// `sharing` picks of a matrix share it.
#[test]
fn a_matrix_is_read_once_for_the_picks_that_share_it() {
    let read = |sharing, picks: &[u32]| {
        let places = vec![10, 0, 300, 4000, 20, 100, 0, 6000];
        let reads = PickedReads {
            places,
            runs: 2,
            sharing,
        };
        reads.bytes(picks.iter().copied())
    };
    assert_eq!(read(SHARING, &[0, 3]), 10 + 4000 + 20 + 6000);
    assert_eq!(read(SHARING, &[0, 1, 0, 2]), 10 + 300 + 20 + 100);
    assert_eq!(read(1, &[0, 1, 0, 2]), 2 * 10 + 300 + 2 * 20 + 100);
    assert_eq!(read(SHARING, &[2; SHARING + 1]), 2 * 300);
}
