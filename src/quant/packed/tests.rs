use super::{Kernels, Packed, RUN, SHARED, Side};
use crate::instructions::Runnable;
use crate::model_files::NumberFormat;
use crate::quant::dequantize;
use crate::quant::fixture::drawn_packed;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// The values that a number of 4 bits counts through, of which two are zero.
const VALUES: [f32; 16] = [
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
];

/// The matrices up and down of an expert `packed`, row after row, read a weight at a time.
fn weights(packed: &[u8], [hidden, dim]: [usize; 2]) -> [Vec<f32>; 2] {
    let runs = dim / RUN;
    let flag = |unit: usize| usize::from(packed[unit / 8] >> (unit % 8) & 1);
    let [bases, steps] = [hidden / 4, hidden / 4 + hidden * runs];
    let scales = steps + 2 * hidden * runs;
    let units = scales + hidden / RUN * 3 * dim;
    // Units of 3 bits and then those of 4, first of the matrix up and then of the one down.
    let mut at = units;
    let mut starts = vec![0; 2 * hidden];
    for side in 0..2 {
        for long in 0..2 {
            for unit in (side * hidden..(side + 1) * hidden).filter(|&unit| flag(unit) == long) {
                starts[unit] = at;
                at += runs * [96, 128][long];
            }
        }
    }
    assert_eq!(at, packed.len());
    let value = |unit: usize, weight: usize| {
        let (run, place) = (weight / RUN, weight % RUN);
        // Weight 32 a + 8 b + c of a run has bit b + 4 c of word a.
        let t = place / 32 * 32 + place % 32 / 8 + place % 8 * 4;
        let planes = 3 + flag(unit);
        let bit_of = |plane: usize, t: Option<usize>| {
            let byte = |t: usize| packed[starts[unit] + 32 * (run * planes + plane) + t / 8];
            t.map_or(0, |t| usize::from(byte(t) >> (t % 8) & 1))
        };
        let path = |by: usize| bit_of(0, t.checked_sub(by));
        let lower = match planes {
            3 => [path(2) ^ path(4), path(0) ^ path(5) ^ path(6)],
            _ => [0, 1].map(|bit| bit_of(bit, Some(t))),
        };
        let upper = [planes - 2, planes - 1].map(|bit| bit_of(bit, Some(t)));
        VALUES[lower[0] | lower[1] << 1 | upper[0] << 2 | upper[1] << 3]
    };
    let scale =
        |base: u8, below: usize| 2_f32.powi(i32::from(base) - i32::try_from(below).unwrap() - 127);
    let up = (0..hidden * dim).map(|at| {
        let (row, weight) = (at / dim, at % dim);
        let run = row * runs + weight / RUN;
        let of_run =
            usize::from(packed[steps + 2 * run]) | usize::from(packed[steps + 2 * run + 1]) << 8;
        let below = of_run >> (2 * (weight % RUN / SHARED)) & 3;
        value(row, weight) * scale(packed[bases + run], below)
    });
    let down = (0..dim * hidden).map(|at| {
        let (row, column) = (at / hidden, at % hidden);
        let from = scales + column / RUN * 3 * dim + row;
        let share = column % RUN / SHARED;
        let below = usize::from(packed[from + (1 + share / 4) * dim]) >> (2 * (share % 4)) & 3;
        value(hidden + column, row) * scale(packed[from], below)
    });
    [up.collect(), down.collect()]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// The blocks of both matrices hold the weights that the form tells one at a time, on any vectors, as nothing is lost.
    #[test]
    fn a_packed_expert_unpacks_to_its_weights(
        hidden in 1..=3_usize,
        dim in 1..=3_usize,
        seed: u64,
    ) {
        let shape = [hidden * RUN, dim * RUN];
        let expert = drawn_packed(shape, &mut StdRng::seed_from_u64(seed));
        for (side, want) in [Side::Up, Side::Down].into_iter().zip(weights(&expert, shape)) {
            let packed = Packed::new(side, shape).unwrap();
            prop_assert!(packed.may_take(expert.len()));
            let mut blocks = vec![0xFF; packed.unpacked()];
            packed.unpack(&expert, &mut blocks).unwrap();
            for on in Runnable::all() {
                let Some(kernels) = Kernels::compiled(*on) else { continue };
                let mut same = vec![0xFF; packed.unpacked()];
                packed.write(&expert, packed.unit_bytes(&expert).unwrap(), kernels, &mut same);
                prop_assert!(same == blocks, "{:?} differs in {}", side, on.set());
            }
            let mut got = vec![f32::NAN; want.len()];
            dequantize(NumberFormat::MXFP4, &blocks, &mut got).unwrap();
            let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            prop_assert!(bits(&got) == bits(&want), "{:?}", side);
        }
    }

    /// An expert whose flags tell of more or fewer bytes than it has is refused.
    #[test]
    fn a_torn_expert_is_refused(seed: u64, flag in 0..2 * RUN, cut in 0..100_000_usize) {
        let shape = [RUN, RUN];
        let expert = drawn_packed(shape, &mut StdRng::seed_from_u64(seed));
        let mut flipped = expert.clone();
        flipped[flag / 8] ^= 1 << (flag % 8);
        let short = &expert[..cut % expert.len()];
        for side in [Side::Up, Side::Down] {
            let packed = Packed::new(side, shape).unwrap();
            let mut out = vec![0; packed.unpacked()];
            for torn in [&flipped, short] {
                prop_assert!(packed.unpack(torn, &mut out).is_err());
            }
        }
    }
}

/// Only whole runs pack, and only sizes that some flags tell are an expert's.
#[test]
fn shapes_and_sizes_that_no_expert_has_are_told() {
    for shape in [[0, 256], [256, 0], [100, 256], [256, 300]] {
        assert_eq!(Packed::new(Side::Up, shape), None, "{shape:?}");
    }
    let packed = Packed::new(Side::Down, [4096, 768]).unwrap();
    // Experts of the release whose units are all of 3 bits, and all of 4.
    let [least, most] = [2_434_048, 3_220_480];
    assert!(
        [least, least + 96, most]
            .iter()
            .all(|&bytes| packed.may_take(bytes))
    );
    let others = [0, least - 96, least + 1, most + 96];
    assert!(!others.iter().any(|&bytes| packed.may_take(bytes)));
}
