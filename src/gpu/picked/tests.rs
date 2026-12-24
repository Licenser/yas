use super::{LANES, Picked, PickedBy, ROWS, rounds_of};
use crate::gpu::tests::assert_picked_as_alone;
use crate::gpu::{in_turn, packed_lanes};
use crate::model_files::NumberFormat;
use proptest::prelude::*;

/// Bytes of shared memory a block may take, those of the tables of `IQ2_S`, and none for `IQ4_NL`.
const ROOM: usize = 64 << 10;
const IQ2_S: Option<usize> = Some(5120);
const IQ4_NL: Option<usize> = None;

/// One token's ten gates and ten ups of Flash-Next, which its downs wait for.
const FLASH_NEXT_GATES: Picked = Picked {
    rows: 640,
    cols: 2560,
    count: 10,
    runs: 2,
    tokens: 1,
    per_row: 10,
    awaited: true,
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

const NANO_DOWNS: Picked = Picked {
    rows: 768,
    cols: 4096,
    ..FLASH_NEXT_DOWNS
};

/// `picked` by one token, as `tokens` tokens pick them.
fn of(tokens: usize, picked: Picked) -> Picked {
    let count = tokens * picked.count;
    Picked {
        count,
        tokens,
        ..picked
    }
}

/// Experts' matrices go to the kernels that the models run fastest with: one token's own kernels
/// spread Flash-Next's gates and ups and pack its downs; Nano's ups keep the few tokens' kernel, as
/// the mixer beside them would come before the products that wait for them.
#[test]
fn experts_take_the_kernels_that_suit_their_layer() {
    let packed = |single| PickedBy::Packed { single };
    for (picked, tables, by) in [
        (FLASH_NEXT_DOWNS, IQ4_NL, packed(true)),
        (FLASH_NEXT_DOWNS, IQ2_S, packed(true)),
        (of(2, FLASH_NEXT_DOWNS), IQ4_NL, packed(false)),
        (NANO_UPS, IQ2_S, packed(false)),
        (of(2, NANO_UPS), IQ2_S, packed(false)),
        (NANO_DOWNS, IQ2_S, PickedBy::Rows),
        (of(2, NANO_DOWNS), IQ2_S, PickedBy::Rows),
        (FLASH_NEXT_GATES, IQ4_NL, packed(false)),
    ] {
        assert_eq!(picked.by(tables, ROOM), by, "{picked:?}");
    }
    for (picked, one) in [(FLASH_NEXT_GATES, true), (of(2, FLASH_NEXT_GATES), false)] {
        let by = picked.by(IQ2_S, ROOM);
        assert!(
            matches!(by, PickedBy::Spread { single, .. } if single == one),
            "{picked:?} by {by:?}"
        );
    }
}

/// One token's last picks take several rounds a block where longer work runs beside them: Nano's downs
/// beside the mixer four on the 84 multiprocessors of an A40 and five on the 68 of a 2080 Ti.
#[test]
fn last_picks_leave_room_for_longer_work_beside_them() {
    let aside = |multiprocessors, picked| Picked {
        aside: Some(multiprocessors),
        ..picked
    };
    let awaited = Picked {
        awaited: true,
        ..NANO_DOWNS
    };
    for (picked, tables, by) in [
        (aside(84, NANO_DOWNS), IQ2_S, PickedBy::Rounds(4)),
        (aside(68, NANO_DOWNS), IQ2_S, PickedBy::Rounds(5)),
        // As many multiprocessors as start all blocks of one round with room left.
        (aside(320, NANO_DOWNS), IQ2_S, PickedBy::Rows),
        (NANO_DOWNS, IQ2_S, PickedBy::Rows),
        (aside(84, awaited), IQ2_S, PickedBy::Rows),
        (aside(84, of(2, NANO_DOWNS)), IQ2_S, PickedBy::Rows),
        (aside(84, NANO_DOWNS), IQ4_NL, PickedBy::Rows),
    ] {
        assert_eq!(picked.by(tables, ROOM), by, "{picked:?}");
    }
    for picked in [NANO_UPS, FLASH_NEXT_GATES, FLASH_NEXT_DOWNS] {
        let [alone, beside] = [picked, aside(84, picked)].map(|picked| picked.by(IQ2_S, ROOM));
        assert_eq!(beside, alone, "{picked:?}");
    }
}

/// Matrices spread where a block has the shared memory for it, to the byte, and warps take whole rows.
#[test]
fn matrices_spread_where_a_block_holds_what_they_need() {
    let PickedBy::Spread { shared, .. } = FLASH_NEXT_GATES.by(IQ2_S, ROOM) else {
        panic!("Flash-Next's gates spread");
    };
    let spreads = |picked: Picked, room| matches!(picked.by(IQ2_S, room), PickedBy::Spread { .. });
    assert!(spreads(FLASH_NEXT_GATES, shared));
    assert!(!spreads(FLASH_NEXT_GATES, shared - 1));
    let rows = FLASH_NEXT_GATES.rows + ROWS / 2;
    let uneven = Picked {
        rows,
        ..FLASH_NEXT_GATES
    };
    assert!(!spreads(uneven, ROOM));
}

/// A row that spreads has a chunk of 64 columns for each turn of each lane, as the kernel of one token
/// loads a turn's first chunk unasked.
#[test]
fn rows_that_spread_have_a_chunk_for_every_turn() {
    for cols in (64..=1 << 15).step_by(64) {
        assert!(packed_lanes(cols) != LANES || cols / 64 >= 32, "{cols}");
    }
}

/// One token's downs of Flash-Next are the floats of their own single-token kernels, in the types its
/// files hold them in.
#[test]
fn a_tokens_downs_are_the_single_token_kernels() {
    for gpu in in_turn() {
        for kind in [NumberFormat::IQ4_NL, NumberFormat::Q2_0] {
            assert_picked_as_alone(gpu, kind, FLASH_NEXT_DOWNS);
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
