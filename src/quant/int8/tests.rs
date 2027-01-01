use super::forms::forms;
use super::{BLOCK, GROUP, Q8Blocks, Q8Token, product, quantize_in, quantized};
use crate::instructions::Runnable;
use crate::quant::fixture::head_of_trellis;
use crate::quant::{Minimums, Rounding, WeightType, dequantize, rotate};
use crate::tokens::TokenCount;
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Barrier, LazyLock};
use std::thread;

/// The types with an integer product.
static KINDS: LazyLock<Vec<WeightType>> = LazyLock::new(|| {
    let all = WeightType::ALL.iter().copied();
    all.filter(|&kind| product(kind).is_some()).collect()
});

/// Activations spread over magnitudes, in `blocks` whole blocks.
fn activations(blocks: usize) -> impl Strategy<Value = Vec<f32>> {
    let value = (-1.0_f32..1.0, -8_i32..8).prop_map(|(v, e)| v * 2.0_f32.powi(e));
    vec(value, blocks * BLOCK)
}

/// Whether rows of `kind` have minimums in a unit of their own beside the scale.
fn has_unit(kind: WeightType) -> bool {
    match kind.minimums() {
        Minimums::None | Minimums::Of8 | Minimums::Raised | Minimums::RaisedHalves => false,
        Minimums::Of16 | Minimums::Of32 => kind != WeightType::IQ1_S,
    }
}

/// `bytes`, blocks of `kind`, with each super-block scale set to `scale`; `MXFP4` blocks keep
/// exponents of their own, of scales from 2^-8 to 2^7.
fn scaled(kind: WeightType, mut bytes: Vec<u8>, scale: f16) -> Vec<u8> {
    let size = kind.format().layout().bytes;
    for block in bytes.chunks_exact_mut(size) {
        if kind == WeightType::MXFP4 {
            block[0] = 120 + block[0] % 16;
        } else if kind == WeightType::IQ1_M {
            // The scale's four nibbles top the block's last four 16-bit words.
            for i in 0..4 {
                let at = 48 + 2 * i;
                let word = u16::from_le_bytes([block[at], block[at + 1]]) & 0x0FFF;
                let word = word | (scale.to_bits() >> (4 * i) & 0xF) << 12;
                block[at..at + 2].copy_from_slice(&word.to_le_bytes());
            }
        } else if let WeightType::T4_K | WeightType::T5_K = kind {
            head_of_trellis(kind.format(), block, 63.4, scale.to_f32());
        } else if kind == WeightType::Q8_F32 {
            // A third of an f16 is mostly none itself.
            block[..4].copy_from_slice(&(scale.to_f32() / 3.0).to_le_bytes());
        } else if kind == WeightType::NVFP4 {
            block[..4].copy_from_slice(&(scale.to_f32() / 3.0).to_le_bytes());
            for scale in &mut block[4..12] {
                *scale %= 0x7F;
            }
        } else if kind == WeightType::Q2_K {
            block[80..82].copy_from_slice(&scale.to_le_bytes());
            block[82..].copy_from_slice(&scale.to_le_bytes());
        } else if kind == WeightType::Q3_K {
            block[108..].copy_from_slice(&scale.to_le_bytes());
        } else if kind == WeightType::Q6_K {
            block[208..].copy_from_slice(&scale.to_le_bytes());
        } else {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            if has_unit(kind) {
                block[2..4].copy_from_slice(&scale.to_le_bytes());
            }
        }
    }
    bytes
}

/// A kind with an integer product, a row of it with a scale within ±1, and tokens as long.
fn case(tokens: Range<usize>) -> impl Strategy<Value = (WeightType, Vec<u8>, Vec<Q8Token>)> {
    (prop::sample::select(&KINDS[..]), 1_usize..4).prop_flat_map(move |(kind, blocks)| {
        let layout = kind.format().layout();
        let size = blocks * BLOCK / layout.block * layout.bytes;
        (
            Just(kind),
            (vec(any::<u8>(), size), -1.0_f32..1.0)
                .prop_map(move |(bytes, scale)| scaled(kind, bytes, f16::from_f32(scale))),
            vec(
                activations(blocks).prop_map(move |x| Q8Token::of(kind, &x)),
                tokens.clone(),
            ),
        )
    })
}

/// The largest magnitude in `x`.
fn largest(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// The values `token` stands for.
fn decoded(token: &Q8Token) -> Vec<f32> {
    let (values, _) = token.values.as_chunks::<BLOCK>();
    values
        .iter()
        .zip(&token.scales)
        .flat_map(|(values, scale)| values.iter().map(move |q| f32::from(*q) * scale))
        .collect()
}

proptest! {
    /// Each value quantizes to its block's nearest step, and the block's largest magnitude to 127.
    #[test]
    fn values_round_to_the_nearest_step(x in (1_usize..4).prop_flat_map(activations)) {
        let token = Q8Token::new(&x);
        let (values, _) = token.values.as_chunks::<BLOCK>();
        for ((x, values), &scale) in x.as_chunks::<BLOCK>().0.iter().zip(values).zip(&token.scales) {
            let max = largest(x);
            prop_assert_eq!(scale.to_bits(), (max / 127.0).to_bits());
            prop_assert_eq!(values.iter().map(|q| q.unsigned_abs()).max(), Some(127));
            for (x, q) in x.iter().zip(values) {
                let off = (f32::from(*q) * scale - x).abs();
                prop_assert!(off <= 0.5 * scale + 4.0 * f32::EPSILON * max, "{x} as {q} × {scale}");
            }
        }
    }

    /// Each value is its step rounded to even, bit for bit, and within 127 also where its inverse scale is infinite.
    #[test]
    fn values_round_to_even((mut x, exponent, ties) in (activations(1), -149_i32..100, any::<bool>())) {
        // In two factors, as `powi` inverts 2^149, which is beyond f32.
        let step = 2.0_f32.powi(exponent / 2) * 2.0_f32.powi(exponent - exponent / 2);
        let max = largest(&x);
        for v in &mut x {
            // Halves of a step of the largest magnitude, 127, are ties.
            let steps = *v / max * 127.0;
            *v = if ties { (steps * 2.0).round() / 2.0 } else { steps } * step;
        }
        let max = largest(&x);
        let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
        let step = |v: &f32| (v * inverse).round_ties_even().clamp(-127.0, 127.0);
        #[expect(clippy::cast_possible_truncation, reason = "within an i8")]
        let want: Vec<i8> = x.iter().map(|v| step(v) as i8).collect();
        prop_assert_eq!(&Q8Token::new(&x).values, &want);
        prop_assert_eq!(quantized(&x, Minimums::None).values, want);
    }

    /// Tokens rounded a block at a time, in any order, are the tokens rounded whole.
    #[test]
    fn blocks_round_as_whole_tokens(
        kind in prop::sample::select(&KINDS[..]),
        (order, tokens) in (1_usize..5).prop_flat_map(|blocks| (
            Just((0..blocks).collect::<Vec<_>>()).prop_shuffle(),
            vec(activations(blocks), 1..4),
        )),
    ) {
        let blocks = Q8Blocks::new(kind, order.len(), TokenCount::of(tokens.len()));
        let mut got = None;
        for block in order {
            prop_assert!(got.is_none(), "tokens before the last block");
            let of_block = |x: &Vec<f32>| x[block * BLOCK..][..BLOCK].to_vec();
            got = blocks.round(block, &tokens.iter().flat_map(of_block).collect::<Vec<_>>());
        }
        let got = got.expect("the last block gives the tokens");
        prop_assert_eq!(got.len(), tokens.len());
        for (got, x) in got.iter().zip(&tokens) {
            let want = Q8Token::of(kind, x);
            prop_assert_eq!(&got.values, &want.values);
            prop_assert_eq!(&got.sums, &want.sums);
            let bits = |scales: &[f32]| scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            prop_assert_eq!(bits(&got.scales), bits(&want.scales));
        }
    }

    /// A row's integer product with each token is its decoded values' dot product with the
    /// values the token stands for, to within f32 rounding.
    #[test]
    fn products_are_the_decoded_dot_products((kind, row, tokens) in case(1..3 * GROUP)) {
        let mut got = vec![f32::NAN; tokens.len()];
        let products = product(kind).unwrap();
        let quickest = products.quickest(TokenCount::of(tokens.len()));
        quickest.multiply(&row, &tokens, &mut got);
        let mut weights = vec![0.0; tokens[0].values.len()];
        dequantize(kind.format(), &row, &mut weights).unwrap();
        let rotated = kind.rounding() == Rounding::Rotated;
        if rotated {
            rotate(&mut weights);
        }
        for (t, (token, got)) in tokens.iter().zip(got).enumerate() {
            let terms = weights.iter().zip(decoded(token)).map(|(w, x)| f64::from(*w) * f64::from(x));
            let exact: f64 = terms.clone().sum();
            let mut magnitude: f64 = terms.map(f64::abs).sum();
            if has_unit(kind) {
                // A level and its minimum round apart: up to 31 steps of scale and one of minimum, or a trellis's
                // levels up to 127 and their middle.
                let half = |at: usize| f16::from_le_bytes([row[at], row[at + 1]]).to_f32();
                let unit = |at: usize| f32::from_le_bytes(*row[at..].first_chunk().unwrap());
                let largest = match kind {
                    WeightType::T4_K => unit(36) * 192.0,
                    WeightType::T5_K => unit(68) * 192.0,
                    WeightType::Q2_K => half(80) * 63.0 * 32.0,
                    _ => half(0) * 63.0 * 32.0,
                };
                magnitude += decoded(token).iter().map(|x| f64::from(x.abs() * largest.abs())).sum::<f64>();
            }
            if rotated {
                // Each weight was rotated back and forth, so it is off by roundings of its run's largest.
                let largest = weights.iter().fold(0.0_f32, |m, w| m.max(w.abs()));
                magnitude += decoded(token).iter().map(|x| f64::from(x.abs())).sum::<f64>() * f64::from(largest) * 8.0;
            }
            let off = (f64::from(got) - exact).abs();
            prop_assert!(off <= 8.0 * f64::from(f32::EPSILON) * magnitude, "{kind} token {t}: {got} vs {exact}");
        }
    }

    /// Tokens never mix: a row's products with many tokens are each token's alone, bit for bit.
    #[test]
    fn tokens_are_independent((kind, row, tokens) in case(1..3 * GROUP)) {
        let products = product(kind).unwrap();
        let mut together = vec![f32::NAN; tokens.len()];
        let all = products.quickest(TokenCount::of(tokens.len()));
        all.multiply(&row, &tokens, &mut together);
        for (token, together) in tokens.iter().zip(together) {
            let mut alone = [f32::NAN];
            let one = products.quickest(TokenCount(1));
            one.multiply(&row, std::slice::from_ref(token), &mut alone);
            prop_assert_eq!(alone[0].to_bits(), together.to_bits());
        }
    }
}

/// Of threads that round a block at once one does, and one of them gives the tokens.
#[test]
fn one_thread_rounds_each_block() {
    const BLOCKS: usize = 4;
    let kind = WeightType::Q4_1;
    let x: [Vec<f32>; 2] = [0.5, -0.25].map(|step| {
        (0..BLOCKS * BLOCK)
            .map(|i| f32::from(u8::try_from(i % 37).unwrap()) * step)
            .collect()
    });
    let of_block = |block: usize| x.each_ref().map(|x| &x[block * BLOCK..][..BLOCK]).concat();
    let blocks = Q8Blocks::new(kind, BLOCKS, TokenCount::of(x.len()));
    let at_once = Barrier::new(3);
    let round = |block: usize| {
        let x = of_block(block);
        at_once.wait();
        catch_unwind(AssertUnwindSafe(|| blocks.round(block, &x)))
    };
    let rounds: Vec<Vec<_>> = thread::scope(|scope| {
        let threads = [(); 3].map(|()| scope.spawn(|| (0..BLOCKS).map(round).collect()));
        threads.map(|thread| thread.join().unwrap()).into()
    });
    for block in 0..BLOCKS {
        let rounded = rounds.iter().filter(|rounds| rounds[block].is_ok()).count();
        assert_eq!(rounded, 1, "block {block}");
    }
    let given: Vec<Vec<Q8Token>> = rounds.into_iter().flatten().flatten().flatten().collect();
    let [tokens] = given.try_into().expect("the tokens once");
    for (token, x) in tokens.iter().zip(&x) {
        let want = Q8Token::of(kind, x);
        assert_eq!(
            (&token.values, &token.scales, &token.sums),
            (&want.values, &want.scales, &want.sums)
        );
    }
}

/// Each form that this CPU runs, the scalar one first, with the bits of its products of `row` with `tokens`.
fn by_each_form(
    kind: WeightType,
    row: &[u8],
    tokens: &[Q8Token],
) -> impl Iterator<Item = (String, Vec<u32>)> {
    let sets = Runnable::all().iter();
    let forms = sets.flat_map(move |on| forms(*on, kind, tokens.len()));
    forms.map(|form| {
        let mut out = vec![f32::NAN; tokens.len()];
        form.grouped.multiply(row, tokens, &mut out);
        let bits = out.into_iter().map(f32::to_bits).collect();
        (form.to_string(), bits)
    })
}

/// No sum overflows: the largest levels with values of 127 and -127 give the scalar products.
#[test]
fn the_largest_sums_are_the_scalar_sums() {
    for &kind in KINDS.iter() {
        let size = BLOCK / kind.format().layout().block * kind.format().layout().bytes;
        // A value this small has an infinite inverse scale, so it saturates.
        let tokens = [1.0, -1.0, 1e-40, -1e-40].map(|value| Q8Token::of(kind, &[value; BLOCK]));
        for byte in 0..=u8::MAX {
            let row = scaled(kind, vec![byte; size], f16::ONE);
            let (_, want) = by_each_form(kind, &row, &tokens).next().unwrap();
            for (form, got) in by_each_form(kind, &row, &tokens) {
                assert_eq!(got, want, "{kind} of bytes {byte} by {form}");
            }
        }
    }
}

proptest! {
    /// The products by each form are the scalar products bit for bit, whatever the count of tokens.
    #[test]
    fn products_are_the_scalar_products((kind, row, tokens) in case(1..5 * GROUP)) {
        let (_, want) = by_each_form(kind, &row, &tokens).next().unwrap();
        for (form, got) in by_each_form(kind, &row, &tokens) {
            prop_assert_eq!(&got, &want, "{} by {}", kind, form);
        }
    }

    /// Every count of tokens in a group gives the scalar products bit for bit.
    #[test]
    fn each_count_of_tokens_gives_the_scalar_products((kind, row, tokens) in case(GROUP..GROUP + 1)) {
        let (_, want) = by_each_form(kind, &row, &tokens).next().unwrap();
        for count in 1..=GROUP {
            for (form, got) in by_each_form(kind, &row, &tokens[..count]) {
                prop_assert_eq!(&got, &want[..count], "{} by {}", kind, form);
            }
        }
    }

    /// Tokens quantize in each set as the scalar code quantizes them, bit for bit, and with the same sums.
    #[test]
    fn tokens_quantize_as_the_scalar_code_does(x in (1_usize..4).prop_flat_map(activations)) {
        let bits = |token: &Q8Token| token.scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let all = [
            Minimums::None,
            Minimums::Of16,
            Minimums::Of32,
            Minimums::Raised,
            Minimums::RaisedHalves,
        ];
        for minimums in all {
            let want = quantized(&x, minimums);
            for (on, quantize) in Runnable::all().iter().filter_map(|on| Some((on, quantize_in(*on)?))) {
                let got = quantize(&x, minimums);
                prop_assert_eq!(&got.values, &want.values, "{}", on.set());
                prop_assert_eq!(bits(&got), bits(&want), "{}", on.set());
                prop_assert_eq!(&got.sums, &want.sums, "{}", on.set());
            }
        }
    }
}

#[test]
fn zeros_quantize_to_zeros() {
    let token = Q8Token::new(&[0.0; 2 * BLOCK]);
    assert_eq!(token.scales, [0.0; 2]);
    assert!(token.values.iter().all(|q| *q == 0));
}

#[test]
#[should_panic(expected = "whole")]
fn tokens_are_whole_blocks() {
    let _ = Q8Token::new(&[1.0; BLOCK + 1]);
}
