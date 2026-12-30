use super::{Head, Kernel, LANES, QUERIES, kernel_in, products, widened};
use crate::fixture::values;
use crate::instructions::Runnable;
use proptest::collection::vec;
use proptest::prelude::*;

/// What `count` queries take from the values of a head, step by step in double precision.
fn slowly(rows: &[f32], [dim, width, number]: [usize; 3], count: usize) -> Vec<f64> {
    let part = |patch: usize, part: usize| -> Vec<f64> {
        let at = (3 * patch + part) * dim + number * width;
        rows[at..][..width].iter().copied().map(f64::from).collect()
    };
    let patches = rows.len() / (3 * dim);
    let taken = |query: Vec<f64>| {
        let power = |patch| {
            let score: f64 = query.iter().zip(part(patch, 1)).map(|(q, k)| q * k).sum();
            (score / f64::from(u32::try_from(width).unwrap()).sqrt()).exp()
        };
        let powers: Vec<f64> = (0..patches).map(power).collect();
        let sum: f64 = powers.iter().sum();
        let mut out = vec![0.0; width];
        for (patch, power) in powers.into_iter().enumerate() {
            for (out, value) in out.iter_mut().zip(part(patch, 2)) {
                *out += power / sum * value;
            }
        }
        out
    };
    (0..count).flat_map(|patch| taken(part(patch, 0))).collect()
}

/// Factors of few bits, whose products with each other often lie halfway between two f32 when they are added.
fn coarse() -> impl Strategy<Value = f32> {
    let bit = (0_i32..24).prop_map(|power| 2.0_f32.powi(-power));
    let sign = prop_oneof![Just(1.0_f32), Just(-1.0)];
    (bit.clone(), bit, sign, 0_i32..3)
        .prop_map(|(a, b, sign, scale)| (a + sign * b) * 2.0_f32.powi(-8 * scale))
}

proptest! {
    /// Sums made in f64 have the bits of a fused multiply-add wherever they are given.
    #[test]
    fn sums_in_f64_are_rounded_once(
        rows in vec(coarse(), 2 * 6),
        lines in vec(vec(coarse(), LANES), 6),
    ) {
        let panel: Vec<[f32; LANES]> = lines.iter().map(|line| *line.as_array().unwrap()).collect();
        let bits = |sums: [[f32; LANES]; 2]| sums.map(|sums| sums.map(f32::to_bits));
        let want = bits(products::<2, true>(&rows, &panel));
        prop_assert_eq!(bits(products::<2, false>(&rows, &panel)), want);
    }

    /// Every form gives the same bits, near what attention is, whatever is left over of a vector and of the queries.
    #[test]
    fn every_form_is_attention(
        patches in 1_usize..100,
        width in 1_usize..40,
        (heads, number) in (1_usize..4).prop_flat_map(|heads| (Just(heads), 0..heads)),
        seed: u64,
    ) {
        let dim = heads * width;
        let rows = values(seed, patches * 3 * dim, 2.0);
        let head = Head::new(&rows, dim, width, number);
        let count = patches.min(QUERIES);
        let queries: Vec<f32> = (rows.chunks(3 * dim).take(count))
            .flat_map(|row| &row[number * width..][..width])
            .copied()
            .collect();
        let of = |kernel: Kernel| {
            let mut out = vec![f32::NAN; count * width];
            kernel(&head, &queries, head.scores(&mut Vec::new()), &mut out);
            out
        };
        let forms: Vec<_> = Runnable::all().iter().filter_map(|&on| kernel_in(on)).map(of).collect();
        for (got, want) in forms[0].iter().zip(slowly(&rows, [dim, width, number], count)) {
            prop_assert!((f64::from(*got) - want).abs() < 1e-5, "{got} for {want}");
        }
        let bits = |out: &[f32]| out.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        for form in &forms {
            prop_assert_eq!(bits(form), bits(&forms[0]));
        }
    }

    /// The parts of a row are its heads', each taken from by the queries of its own.
    #[test]
    fn each_head_fills_its_part_of_a_row(patches in 1_usize..30, seed: u64) {
        let (heads, width) = (3, 8);
        let dim = heads * width;
        let rows = values(seed, patches * 3 * dim, 2.0);
        let mut out = vec![f32::NAN; patches * dim];
        for number in 0..heads {
            Head::new(&rows, dim, width, number).attend(&rows, dim, number, &mut out);
        }
        for number in 0..heads {
            let want = slowly(&rows, [dim, width, number], patches);
            for (row, want) in out.chunks(dim).zip(want.chunks(width)) {
                for (got, want) in row[number * width..].iter().zip(want) {
                    prop_assert!((f64::from(*got) - want).abs() < 1e-5, "{got} for {want}");
                }
            }
        }
    }
}

/// Added to one and an f32's last bit, a product just short of half of that bit leaves them as they are; in f64 it is
/// first rounded to half, and then up.
#[test]
fn a_sum_that_would_be_rounded_twice_is_made_anew() {
    let step = 2.0_f32.powi(-20);
    let rows = [1.0, 2.0_f32.powi(-24) * (1.0 + step)];
    let panel = [[1.0 + f32::EPSILON; LANES], [1.0 - step; LANES]];
    assert_eq!(widened([&rows], &panel), None);
    assert_eq!(products::<1, false>(&rows, &panel), [panel[0]]);
}
