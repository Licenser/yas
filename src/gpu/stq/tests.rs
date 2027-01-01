use super::{CHUNK, FEW, MANY, MOST_PARTS, Picked};
use crate::backend::{Counts, TileForm};
use crate::gpu::fixture::{each_architecture, own_in_fp8};
use crate::gpu::fp8::tests::{NORMAL, in_fp8, nearest, sharing};
use crate::gpu::{FEW_TOKENS, Gpu, GpuMatrix, Slice, TokenPicks};
use crate::matrix::Matrix;
use crate::quant::TURNED;
use crate::quant::exl3::Bits;
use crate::quant::fixture::drawn_stq;
use crate::quant::stq::{Code, Rate, Stq};
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::{RngExt, SeedableRng};
use std::iter::repeat;

/// What a row of products that no matrix gives holds before and after.
const LEFT: f32 = 7.0;

fn code() -> impl Strategy<Value = Code> {
    select(Code::all().collect::<Vec<_>>())
}

/// Codes of one family.
fn alike() -> impl Strategy<Value = Vec<Code>> {
    let like = |family: Code| {
        Code::all()
            .filter(move |code| code.is_like(family))
            .collect()
    };
    select(Code::families().map(like).to_vec())
}

/// STQ in `words` halves of words to a tile, and EXL3 with `bits` to two weights.
fn stq(words: u8) -> Code {
    Rate::new(words).unwrap().into()
}

fn exl3(bits: u8) -> Code {
    Bits::new(bits).unwrap().into()
}

/// The weights of a matrix of `rows` rows of `cols` whose `scales` are those of its columns, then of its rows.
fn decoded(code: Code, [rows, cols]: [usize; 2], [tiles, scales]: &[Vec<u8>; 2]) -> Vec<f32> {
    let (of_cols, of_rows) = scales.split_at(cols * size_of::<f16>());
    let mut weights = vec![0.0; rows * cols];
    let matrix = Stq::new(code, [rows, cols], tiles, [of_rows, of_cols]).unwrap();
    matrix.decode(&mut weights);
    weights
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Matrices of any rates give the tokens listed for them, or else those at their own rows, the products of
    /// their decoded weights, but for the rounding of tokens and weights to f16 and of sums in the form that has them
    /// so, however their columns are split, and leave the rows of others alone.
    #[test]
    fn products_are_those_of_the_decoded_weights(
        sides in [1_usize..4, 1_usize..4],
        its in vec((code(), 0_usize..3, 0_usize..45), 1..5),
        few in prop::option::of(1_usize..9),
        parts in 1..=MOST_PARTS,
        (form, least) in select(vec![(TileForm::Words, 1e-3), (TileForm::Halves, 2e-3)]),
        seed: u64,
    ) {
        let [rows, cols] = sides.map(|runs| runs * TURNED);
        let rng = &mut StdRng::seed_from_u64(seed);
        let count: usize = its.iter().map(|(_, gap, tokens)| gap + tokens).sum();
        let held = few.unwrap_or(count);
        let x: Vec<f32> = (0..held * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let listed: Option<Vec<u32>> = few.map(|few| {
            (0..count).map(|_| u32::try_from(rng.random_range(0..few)).unwrap()).collect()
        });
        let mut want = vec![LEFT; count * rows];
        let (mut drawn, mut spans, mut end) = (Vec::new(), Vec::new(), 0);
        for &(code, gap, tokens) in &its {
            let parts = drawn_stq(1.0, code, [cols, rows], rng);
            let weights = decoded(code, [rows, cols], &parts);
            for row in end + gap..end + gap + tokens {
                let token = listed.as_ref().map_or(row, |listed| listed[row] as usize);
                let token = &x[token * cols..][..cols];
                for (out, weights) in want[row * rows..][..rows].iter_mut().zip(weights.chunks_exact(cols)) {
                    *out = weights.iter().zip(token).map(|(w, x)| w * x).sum();
                }
            }
            drawn.push((code, parts));
            spans.push((end + gap, tokens));
            end += gap + tokens;
        }
        for gpu in each_architecture() {
            let matrices: Vec<GpuMatrix> = (drawn.iter())
                .map(|(code, [tiles, scales])| Matrix::stq(*code, [cols, rows], tiles, scales).unwrap())
                .map(|matrix| gpu.matrix(&matrix).unwrap())
                .collect();
            let matrices: Vec<_> = matrices.iter().zip(spans.iter().copied()).collect();
            let mut out = gpu.upload(&vec![LEFT; count * rows]).unwrap();
            let on_gpu = gpu.upload(&x).unwrap();
            let kernels = gpu.stq_launches(Some(form)).unwrap();
            let parts = Some(parts.min(cols / CHUNK));
            kernels.products(parts, &matrices, (&on_gpu, listed.as_deref()), &mut out).unwrap();
            let got = gpu.download(&out).unwrap();
            let mut end = 0;
            for &(first, tokens) in &spans {
                prop_assert!(got[end * rows..first * rows].iter().all(|&x| x == LEFT));
                for row in first..first + tokens {
                    let [got, want] = [&got, &want].map(|all| &all[row * rows..][..rows]);
                    let off: f32 = got.iter().zip(want).map(|(got, want)| (got - want).powi(2)).sum();
                    let all: f32 = want.iter().map(|want| want.powi(2)).sum();
                    prop_assert!(off.sqrt() < least * all.sqrt(), "token {row}: off by {off} of {all}");
                }
                end = first + tokens;
            }
        }
    }

    /// Experts of any rates add to each token's row what their matrices' products give one step after another, gated,
    /// clamped and weighed between them, however the columns are split.
    #[test]
    fn experts_add_what_their_steps_give(
        sides in [1_usize..4, 1_usize..4],
        its in vec(([code(), code(), code()], 1_usize..45), 1..4),
        tokens in 1_usize..50,
        limit in select(vec![0.0_f32, 0.5]),
        parts in 1..=MOST_PARTS,
        seed: u64,
    ) {
        let [hidden, dim] = sides.map(|runs| runs * TURNED);
        let rng = &mut StdRng::seed_from_u64(seed);
        let [x, before] = [(); 2].map(|()| -> Vec<f32> {
            (0..tokens * dim).map(|_| rng.random_range(-1.0..1.0)).collect()
        });
        let (mut spans, mut of) = (Vec::new(), Vec::<u32>::new());
        let mut order = vec![Vec::new(); tokens];
        for &(_, picks) in &its {
            let chosen = sample(rng, tokens, picks.min(tokens));
            spans.push((of.len(), chosen.len()));
            for token in chosen {
                order[token].push(u32::try_from(of.len()).unwrap());
                of.push(u32::try_from(token).unwrap());
            }
        }
        let drawn: Vec<_> = (its.iter())
            .map(|(codes, _)| {
                let shapes = [[dim, hidden], [dim, hidden], [hidden, dim]];
                [0, 1, 2].map(|at| (codes[at], shapes[at], drawn_stq(0.1, codes[at], shapes[at], rng)))
            })
            .collect();
        let count = of.len();
        let weights: Vec<f32> = (0..count).map(|_| rng.random_range(0.1..1.0)).collect();
        let per_token = order.iter().map(Vec::len).max().unwrap();
        let listed: Vec<u32> = (order.iter())
            .flat_map(|picks| picks.iter().copied().chain(repeat(u32::MAX)).take(per_token))
            .collect();
        let parts = Some(parts.min(hidden.min(dim) / CHUNK));
        for gpu in each_architecture() {
            let matrix = |(code, shape, [tiles, scales]): &(Code, [usize; 2], [Vec<u8>; 2])| {
                gpu.matrix(&Matrix::stq(*code, *shape, tiles, scales).unwrap()).unwrap()
            };
            let on_gpu: Vec<[GpuMatrix; 3]> = drawn.iter().map(|expert| expert.each_ref().map(matrix)).collect();
            let experts: Vec<_> = (on_gpu.iter().zip(&spans))
                .map(|(matrices, &span)| (matrices.each_ref(), span))
                .collect();
            let kernels = gpu.stq_launches(None).unwrap();
            let sent = gpu.upload(&x).unwrap();
            let products = |step: usize, x: &[f32], listed, width: usize| {
                let matrices: Vec<_> = experts.iter().map(|(matrices, span)| (matrices[step], *span)).collect();
                let mut out = gpu.zeros(count * width).unwrap();
                kernels.products(parts, &matrices, (&gpu.upload(x).unwrap(), listed), &mut out).unwrap();
                gpu.download(&out).unwrap()
            };
            let [gates, ups] = [0, 1].map(|step| products(step, &x, Some(&of[..]), hidden));
            let activated: Vec<f32> = (gates.iter().zip(&ups).enumerate())
                .map(|(at, (&g, &u))| {
                    let (g, u) = if limit > 0.0 { (g.min(limit), u.clamp(-limit, limit)) } else { (g, u) };
                    weights[at / hidden] * (g / (1.0 + (-g).exp()) * u)
                })
                .collect();
            let downs = products(2, &activated, None, dim);
            let (sent_weights, sent_order) = (gpu.upload(&weights).unwrap(), gpu.upload(&listed).unwrap());
            let picks = Picked {
                experts: &experts,
                tokens: &of,
                weights: &sent_weights.slice(..),
                order: &sent_order.slice(..),
                per_token,
                limit,
            };
            let mut out = gpu.upload(&before).unwrap();
            kernels.experts(parts, &picks, &sent, &mut out).unwrap();
            let got = gpu.download(&out).unwrap();
            for (token, picks) in order.iter().enumerate() {
                let mut want = before[token * dim..][..dim].to_vec();
                for &pick in picks {
                    let its = &downs[pick as usize * dim..][..dim];
                    want.iter_mut().zip(its).for_each(|(out, y)| *out += y);
                }
                let off: f32 = got[token * dim..].iter().zip(&want).map(|(got, want)| (got - want).powi(2)).sum();
                let all: f32 = want.iter().map(|want| want.powi(2)).sum();
                prop_assert!(off.sqrt() < 5e-4 * all.sqrt(), "token {token}: off by {off} of {all}");
            }
        }
    }

    /// The matrices of any rates in one format that a few tokens' picks name in each run of a table give the picks'
    /// rows, one a token or one a pick, the very products they give by themselves, and zeros where a place has none.
    #[test]
    fn picked_products_are_those_of_the_matrices_named(
        sides in [1_usize..4, 1_usize..4],
        (first, places) in alike().prop_flat_map(|codes| {
            let first = Just(codes[0]);
            (first, vec(prop::option::weighted(0.8, select(codes)), 4..12))
        }),
        (runs, tokens, used) in (1_usize..3, 1..=FEW_TOKENS, 1_usize..5),
        one_row: bool,
        parts in 1..=MOST_PARTS,
        seed: u64,
    ) {
        let [rows, cols] = sides.map(|runs| runs * TURNED);
        let rng = &mut StdRng::seed_from_u64(seed);
        let (span, count) = (places.len(), tokens * used);
        // One place always has a matrix, as a table holds one at least.
        let codes = (0..runs * span).map(|place| if place == 0 { Some(first) } else { places[place % span] });
        let drawn: Vec<_> = codes.map(|code| Some((code?, drawn_stq(1.0, code?, [cols, rows], rng)))).collect();
        let picks: Vec<usize> = (0..tokens).flat_map(|_| sample(rng, span, used).into_vec()).collect();
        let ids: Vec<u32> = picks.iter().map(|&pick| u32::try_from(pick).unwrap()).collect();
        let per_row = if one_row { used } else { 1 };
        let x: Vec<f32> = (0..count / per_row * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let listed: Vec<u32> = (0..runs * count).map(|at| u32::try_from(at % count / per_row).unwrap()).collect();
        let parts = Some(parts.min(cols / CHUNK));
        for gpu in each_architecture() {
            let matrix = |(code, [tiles, scales]): &(Code, [Vec<u8>; 2])| {
                gpu.matrix(&Matrix::stq(*code, [cols, rows], tiles, scales).unwrap()).unwrap()
            };
            let matrices: Vec<Option<GpuMatrix>> = drawn.iter().map(|drawn| drawn.as_ref().map(matrix)).collect();
            let matrices: Vec<Option<&GpuMatrix>> = matrices.iter().map(Option::as_ref).collect();
            let table = gpu.matrix_table(&matrices).unwrap();
            let kernels = gpu.stq_launches(None).unwrap();
            let (ids, x) = (&gpu.upload(&ids).unwrap(), &gpu.upload(&x).unwrap());
            let named = TokenPicks { ids, tokens, per_row, awaited: false, in_order: false };
            let mut got = gpu.upload(&vec![LEFT; runs * count * rows]).unwrap();
            kernels.picked(parts, &table, named, x, runs, &mut got).unwrap();
            let there: Vec<_> = (0..runs * count)
                .filter_map(|at| Some((matrices[at / count * span + picks[at % count]]?, (at, 1))))
                .collect();
            let mut want = gpu.zeros(runs * count * rows).unwrap();
            kernels.products(parts, &there, (x, Some(&listed)), &mut want).unwrap();
            let [got, want] = [got, want].map(|out| gpu.download(&out).unwrap());
            let bits = |out: Vec<f32>| out.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            prop_assert_eq!(bits(got), bits(want));
        }
    }
}

/// The weights that a few tokens take, told by tokens of a single 1, round to those that many take, which are stored as
/// f16, at every rate.
#[test]
fn weights_of_a_few_tokens_round_to_those_of_many() {
    let shape @ [rows, cols] = [TURNED; 2];
    let rng = &mut StdRng::seed_from_u64(7);
    let ones: Vec<f16> = (0..cols * cols)
        .map(|at| f16::from_f32(if at % (cols + 1) == 0 { 1.0 } else { 0.0 }))
        .collect();
    let drawn: Vec<_> = (0..=u8::MAX)
        .filter_map(Rate::new)
        .map(|rate| (rate, drawn_stq(1.0, rate, [cols, rows], rng)))
        .collect();
    for gpu in each_architecture() {
        let tokens = gpu.upload(&ones).unwrap();
        let kernels = gpu.stq_launches(Some(TileForm::Words)).unwrap();
        for (rate, [tiles, scales]) in &drawn {
            let matrix = Matrix::stq(*rate, [cols, rows], tiles, scales).unwrap();
            let matrix = gpu.matrix(&matrix).unwrap();
            let [few, many] = [FEW, MANY].map(|most| {
                let pieces: Vec<_> = (0..cols)
                    .step_by(most)
                    .map(|first| (&matrix, (first, most)))
                    .collect();
                let split = kernels.split(&pieces, shape).unwrap();
                let sums = kernels.multiply(&split, &tokens, shape, 1).unwrap();
                gpu.download(&sums).unwrap()
            });
            let rounded = few.iter().map(|weight| f16::from_f32(weight / 4096.0));
            let stored = many.iter().map(|weight| f16::from_f32(weight / 4096.0));
            assert!(rounded.eq(stored), "{rate:?}");
        }
    }
}

/// Sums in f16 of tokens whose sums f16 holds are near those in f32, and where it does not hold them they are those in
/// f32, bit for bit, in each form of the tiles.
#[test]
fn sums_in_f16_are_near_those_in_f32_or_the_same() {
    let shape @ [rows, cols] = [TURNED, 2 * TURNED];
    let rng = &mut StdRng::seed_from_u64(3);
    let codes = [42, 44].map(stq).into_iter();
    let codes = codes.chain([8, 10, 12, 14, 16].map(exl3));
    let drawn: Vec<_> = codes
        .map(|code| (code, drawn_stq(1.0, code, [cols, rows], rng)))
        .collect();
    let signs: Vec<f32> = (0..MANY * cols)
        .map(|_| if rng.random() { 1.0 } else { -1.0 })
        .collect();
    let bits = |sums: &[f32]| sums.iter().map(|sum| sum.to_bits()).collect::<Vec<_>>();
    for gpu in each_architecture() {
        for (code, [tiles, scales]) in &drawn {
            if gpu.tile_sums(*code).unwrap().many_in_half.is_none() {
                continue;
            }
            let matrix = Matrix::stq(*code, [cols, rows], tiles, scales).unwrap();
            let matrix = gpu.matrix(&matrix).unwrap();
            let sums = |form, size: f32| {
                let tokens = signs.iter().map(|sign| f16::from_f32(size * sign));
                let tokens = gpu.upload(&tokens.collect::<Vec<_>>()).unwrap();
                let kernels = gpu.stq_launches(Some(form)).unwrap();
                let split = kernels.split(&[(&matrix, (0, MANY))], shape).unwrap();
                let sums = kernels.multiply(&split, &tokens, shape, 1).unwrap();
                gpu.download(&sums).unwrap()
            };
            let both = |size| [TileForm::Words, TileForm::Halves].map(|form| sums(form, size));
            let [want, got] = both(1.0);
            let off: f32 = got
                .iter()
                .zip(&want)
                .map(|(got, want)| (got - want).powi(2))
                .sum();
            let all: f32 = want.iter().map(|want| want.powi(2)).sum();
            assert!(
                off > 0.0 && off.sqrt() < 1e-3 * all.sqrt(),
                "off by {off} of {all}"
            );
            let [want, got] = both(30_000.0);
            assert!(want.iter().any(|sum| sum.abs() > f16::MAX.to_f32()));
            assert_eq!(bits(&got), bits(&want));
        }
    }
}

/// The runs of rows that a list names, gathered into a matrix of their own, give the products of the whole matrix's rows.
#[test]
fn gathered_runs_give_the_products_of_their_rows() {
    let bits = |sums: &[f32]| sums.iter().map(|sum| sum.to_bits()).collect::<Vec<_>>();
    let rng = &mut StdRng::seed_from_u64(46);
    let [rows, cols] = [5, 3].map(|runs| runs * TURNED);
    let x: Vec<f32> = (0..cols).map(|_| rng.random_range(-1.0..1.0)).collect();
    for code in [stq(24), exl3(5), exl3(12)] {
        let [tiles, scales] = drawn_stq(1.0, code, [cols, rows], rng);
        let matrix = Matrix::stq(code, [cols, rows], &tiles, &scales).unwrap();
        for gpu in each_architecture() {
            let x = gpu.upload(&x).unwrap();
            let products = |matrix: &GpuMatrix| {
                let mut out = gpu.zeros(matrix.rows()).unwrap();
                matrix.apply(gpu, &x, &mut out).unwrap();
                bits(&gpu.download(&out).unwrap())
            };
            let whole = gpu.matrix(&matrix).unwrap();
            let all = products(&whole);
            let run = |start: usize| all[start * TURNED..][..TURNED].to_vec();
            let starts = [3, 0, 4].map(|run| u32::try_from(run * TURNED).unwrap());
            let gathered = gpu.gathered_runs(&whole, &starts).unwrap();
            assert_eq!(products(&gathered), [3, 0, 4].map(run).concat());
        }
    }
}

/// In FP8 a piece's sums are those of the values nearest to its weights times 2^15 in STQ and 2^3 in EXL3 and to its
/// tokens over the powers of two that their columns share, in each form of the tiles, however the columns are split or
/// decoded first: tokens of a single 1 tell the weights.
#[test]
fn sums_in_fp8_are_those_of_the_nearest_weights_and_tokens() {
    for gpu in own_in_fp8() {
        sums_in_fp8(gpu);
    }
}

fn sums_in_fp8(gpu: &Gpu) {
    let shape @ [rows, cols] = [TURNED, 2 * TURNED];
    let in_fp8_by = gpu.fp8().unwrap().expect("products in FP8");
    let rng = &mut StdRng::seed_from_u64(5);
    // The last piece holds fewer tokens than it may.
    let others = MANY + MANY / 2;
    let ones =
        (0..cols * cols).map(|at| f16::from_f32(if at % (cols + 1) == 0 { 1.0 } else { 0.0 }));
    let mut tokens: Vec<f16> = ones.collect();
    for t in 0..others {
        let most = 4_f32.powi(i32::try_from(t % 9).unwrap() - 4);
        tokens.extend((0..cols).map(|_| f16::from_f32(most * rng.random_range(-1.0..1.0))));
    }
    let on_gpu = gpu.upload(&tokens).unwrap();
    let in_stq = [(24, 1), (42, 3), (44, 1), (64, 3)].map(|(words, parts)| (stq(words), parts));
    let in_exl3 = [(2, 1), (7, 3), (10, 1), (12, 3), (14, 1), (16, 3)];
    let in_exl3 = in_exl3.map(|(bits, parts)| (exl3(bits), parts));
    for (code, parts) in in_stq.into_iter().chain(in_exl3) {
        let [tiles, scales] = drawn_stq(1.0, code, [cols, rows], rng);
        let matrix = Matrix::stq(code, [cols, rows], &tiles, &scales).unwrap();
        let matrix = gpu.matrix(&matrix).unwrap();
        let all = [(&matrix, (0, cols + others))];
        let added = |sums: &Slice<f32>, parts: usize| -> Vec<f64> {
            let sums = gpu.download(sums).unwrap();
            let stride = sums.len() / parts;
            (0..stride)
                .map(|at| {
                    (0..parts)
                        .map(|part| f64::from(sums[part * stride + at]))
                        .sum()
                })
                .collect()
        };
        let [stored, in_pieces] = [TileForm::Words, TileForm::Fp8].map(|form| {
            let kernels = gpu.stq_launches(Some(form)).unwrap();
            let split = kernels.split(&all, shape).unwrap();
            let sums = kernels.multiply(&split, &on_gpu, shape, parts).unwrap();
            added(&sums, parts)
        });
        let decoded = in_fp8_by.experts.is_some().then(|| {
            let kernels = gpu.stq_launches(None).unwrap();
            let tokens = (&*on_gpu, cols + others);
            let sums = kernels
                .multiply_decoded(in_fp8_by, &all, tokens, shape)
                .unwrap();
            added(&sums, 1)
        });
        // The kernels' sums are of STQ's weights times 2^12.
        let weight = |row: usize, col: usize| nearest(8.0 * stored[col * rows + row]);
        for (t, token) in tokens.chunks(cols).enumerate() {
            let wide: Vec<f64> = token.iter().map(|v| v.to_f64()).collect();
            let values = in_fp8(&wide, sharing(in_fp8_by.scaled, cols));
            for row in 0..rows {
                let (mut want, mut within) = (0.0, 0.0);
                for (col, (scale, v)) in values.iter().enumerate().filter(|(_, (_, v))| *v != 0.0) {
                    let w = weight(row, col);
                    want += w * v * scale;
                    // The tensor cores may take a value below the least of full precision as 0.
                    let below = w.abs() < NORMAL || v.abs() < NORMAL;
                    within += (w * v).abs() * scale * if below { 1.0 } else { 3e-5 };
                }
                let [want, within] = [want, within].map(|sum| sum / 8.0);
                for (first, got) in [Some(&in_pieces), decoded.as_ref()].into_iter().enumerate() {
                    let Some(got) = got.map(|got| got[t * rows + row]) else {
                        continue;
                    };
                    assert!(
                        (got - want).abs() <= within,
                        "{code:?}, decoded first {first}, token {t}, row {row}: {got} against {want}"
                    );
                }
            }
        }
    }
}

/// Matrices of many tokens decoded first beside others of few give each token the sums that its matrix gives in pieces, and
/// write no row between their tokens.
#[test]
fn matrices_decoded_first_keep_to_their_tokens() {
    let shape @ [rows, cols] = [2 * TURNED, 3 * TURNED];
    let rng = &mut StdRng::seed_from_u64(7);
    let decoded_from = Counts::default().stq_decoded_from;
    // Those decoded first end in more tokens than a piece in f32 takes, so each token is rounded to FP8 both ways.
    let spans = [
        (0, decoded_from),
        (66, 5),
        (75, 3 * TURNED + FEW + 1),
        (470, 40),
    ];
    let count = 510;
    let tokens: Vec<f16> = (0..count * cols)
        .map(|_| f16::from_f32(rng.random_range(-1.0..1.0)))
        .collect();
    let codes = [
        [stq(24), stq(44), stq(42), stq(64)],
        [stq(24), exl3(12), exl3(16), stq(64)],
        [exl3(7), stq(44), exl3(12), exl3(14)],
    ];
    let drawn =
        codes.map(|codes| codes.map(|code| (code, drawn_stq(1.0, code, [cols, rows], rng))));
    for gpu in own_in_fp8() {
        let kernels = gpu.fp8().unwrap().expect("products in FP8");
        if kernels.experts.is_none() {
            continue;
        }
        let on_gpu = gpu.upload(&tokens).unwrap();
        for drawn in &drawn {
            let matrices = drawn.each_ref().map(|(code, [tiles, scales])| {
                let matrix = Matrix::stq(*code, [cols, rows], tiles, scales).unwrap();
                gpu.matrix(&matrix).unwrap()
            });
            let all: Vec<_> = matrices.iter().zip(spans).collect();
            let launches = gpu.stq_launches(Some(TileForm::Fp8)).unwrap();
            let split = launches.split(&all, shape).unwrap();
            let want = launches.multiply(&split, &on_gpu, shape, 1).unwrap();
            let got = launches
                .multiply_decoded(kernels, &all, (&on_gpu, count), shape)
                .unwrap();
            let [want, got] = [want, got].map(|sums| gpu.download(&sums).unwrap());
            for row in 0..count {
                let [want, got] = [&want, &got].map(|sums| &sums[row * rows..][..rows]);
                if !spans
                    .iter()
                    .any(|&(first, its)| (first..first + its).contains(&row))
                {
                    assert!(
                        got.iter().all(|sum| sum.is_nan()),
                        "row {row} is no token's"
                    );
                    continue;
                }
                let off: f32 = got
                    .iter()
                    .zip(want)
                    .map(|(got, want)| (got - want).powi(2))
                    .sum();
                let all: f32 = want.iter().map(|want| want.powi(2)).sum();
                assert!(
                    off.sqrt() < 1e-4 * all.sqrt(),
                    "token {row}: off by {off} of {all}"
                );
            }
        }
    }
}

/// The kernels launched as dependents of the kernel before them.
#[cfg(feature = "warps")]
mod dependents {
    use super::super::{BUSY, BUSY_MANY, CHUNK, FEW, ROWS, Spanned, by_piece};
    use super::{decoded, exl3, stq};
    use crate::gpu::fixture::{Own, own_with_stand_ins};
    use crate::gpu::{FEW_TOKENS, GpuMatrix, TokenPicks};
    use crate::matrix::Matrix;
    use crate::quant::TURNED;
    use crate::quant::fixture::drawn_stq;
    use crate::quant::stq::Code;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    /// The rows and columns of each matrix.
    const SIDES: [usize; 2] = [TURNED, 4 * TURNED];
    /// The parts of the columns, as many as they have chunks, so that few pieces fill a GPU with blocks.
    const PARTS: usize = SIDES[1] / CHUNK;

    /// The GPUs whose kernels start early as dependents.
    fn early() -> impl Iterator<Item = Own> {
        own_with_stand_ins().filter(|gpu| gpu.backend().starts_dependents())
    }

    /// Tiles that the sums take in their form for narrow tiles, and those that they take in their form for wide ones,
    /// in each format.
    fn codes() -> [[Code; 2]; 2] {
        [[42, 44].map(stq), [8, 12].map(exl3)]
    }

    /// The pieces that fill `multiprocessors` with blocks of a kernel of which `busy` keep one busy.
    fn filling(multiprocessors: u32, busy: usize) -> usize {
        let [rows, _] = SIDES;
        (multiprocessors as usize * busy).div_ceil(rows / ROWS * PARTS)
    }

    /// The products with `token` of `weights`, a matrix with a column for each of its values.
    fn products(weights: &[f32], token: &[f32]) -> Vec<f32> {
        let rows = weights.chunks_exact(token.len());
        rows.map(|row| row.iter().zip(token).map(|(w, x)| w * x).sum())
            .collect()
    }

    /// Whether `got` is `want` but for the rounding of tokens and weights to f16.
    fn near(got: &[f32], want: &[f32]) -> bool {
        let squares = got.iter().zip(want).map(|(got, want)| (got - want).powi(2));
        let off: f32 = squares.sum();
        let all: f32 = want.iter().map(|want| want.powi(2)).sum();
        off.sqrt() < 1e-3 * all.sqrt()
    }

    /// The sums of few tokens and of many launched as dependents, with narrow tiles and wide ones, give the products of
    /// the decoded weights.
    #[test]
    fn products_of_dependents_are_those_of_the_decoded_weights() {
        for gpu in early() {
            for codes in codes() {
                let (gpu, [rows, cols]) = (&*gpu, SIDES);
                let rng = &mut StdRng::seed_from_u64(1);
                let drawn = codes.map(|code| (code, drawn_stq(1.0, code, [cols, rows], rng)));
                let weights = (drawn.each_ref()).map(|(code, parts)| decoded(*code, SIDES, parts));
                let matrices = drawn.each_ref().map(|(code, [tiles, scales])| {
                    let matrix = Matrix::stq(*code, [cols, rows], tiles, scales).unwrap();
                    gpu.matrix(&matrix).unwrap()
                });
                // A token a piece for the sums of few, then `FEW + 1` a piece for those of many, the matrices in turn.
                let pieces = [(BUSY, 1), (BUSY_MANY, FEW + 1)]
                    .map(|(busy, tokens)| (filling(gpu.multiprocessors(), busy), busy, tokens));
                let (mut spans, mut count) = (Vec::new(), 0);
                for (pieces, _, tokens) in pieces {
                    for piece in 0..pieces {
                        spans.push((piece % 2, (count, tokens)));
                        count += tokens;
                    }
                }
                let spanned: Vec<Spanned> = (spans.iter())
                    .map(|&(matrix, span)| (&matrices[matrix], span))
                    .collect();
                let x: Vec<f32> = (0..count * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let on_gpu = gpu.upload(&x).unwrap();
                let mut out = gpu.zeros(count * rows).unwrap();
                let kernels = gpu.stq_launches(None).unwrap();
                // SAFETY: the test's work is on the work's queue alone.
                let untracked = unsafe { gpu.untracked() };
                for (pieces, busy, _) in pieces {
                    assert!(kernels.ahead(by_piece(pieces, rows, PARTS), busy));
                }
                (kernels.products(Some(PARTS), &spanned, (&on_gpu, None), &mut out)).unwrap();
                drop(untracked);
                let got = gpu.download(&out).unwrap();
                for &(matrix, (first, tokens)) in &spans {
                    for token in first..first + tokens {
                        let want = products(&weights[matrix], &x[token * cols..][..cols]);
                        assert!(near(&got[token * rows..][..rows], &want), "token {token}");
                    }
                }
            }
        }
    }

    /// The sums of picks launched as a dependent give each pick the products of the decoded weights of its matrix,
    /// narrow tiles or wide ones, and zeros where it names a gap.
    #[test]
    fn picked_products_of_dependents_are_those_of_the_decoded_weights() {
        for gpu in early() {
            for codes in codes() {
                let (gpu, [rows, cols]) = (&*gpu, SIDES);
                let rng = &mut StdRng::seed_from_u64(2);
                // Each token picks every place of a run, the second of which is a gap.
                let [narrow, wide] = codes.map(Some);
                let places = [narrow, None, wide, narrow];
                let (span, tokens) = (places.len(), FEW_TOKENS);
                let count = tokens * span;
                let runs = filling(gpu.multiprocessors(), BUSY).div_ceil(count);
                let drawn: Vec<_> = (0..runs * span)
                    .map(|place| {
                        places[place % span]
                            .map(|code| (code, drawn_stq(1.0, code, [cols, rows], rng)))
                    })
                    .collect();
                let weights: Vec<_> = (drawn.iter())
                    .map(|drawn| (drawn.as_ref()).map(|(code, parts)| decoded(*code, SIDES, parts)))
                    .collect();
                let matrix = |(code, [tiles, scales]): &(Code, [Vec<u8>; 2])| {
                    gpu.matrix(&Matrix::stq(*code, [cols, rows], tiles, scales).unwrap())
                        .unwrap()
                };
                let matrices: Vec<Option<GpuMatrix>> = (drawn.iter())
                    .map(|drawn| drawn.as_ref().map(matrix))
                    .collect();
                let matrices: Vec<Option<&GpuMatrix>> =
                    matrices.iter().map(Option::as_ref).collect();
                let table = gpu.matrix_table(&matrices).unwrap();
                let picks: Vec<usize> = (0..count).map(|at| (at / span + at) % span).collect();
                let ids: Vec<u32> = (picks.iter())
                    .map(|&pick| u32::try_from(pick).unwrap())
                    .collect();
                let x: Vec<f32> = (0..tokens * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let (ids, on_gpu) = (&gpu.upload(&ids).unwrap(), &gpu.upload(&x).unwrap());
                let named = TokenPicks {
                    ids,
                    tokens,
                    per_row: span,
                    awaited: false,
                    in_order: false,
                };
                let mut out = gpu.upload(&vec![super::LEFT; runs * count * rows]).unwrap();
                let kernels = gpu.stq_launches(None).unwrap();
                // SAFETY: the test's work is on the work's queue alone.
                let untracked = unsafe { gpu.untracked() };
                assert!(kernels.ahead(by_piece(runs * count, rows, PARTS), BUSY));
                (kernels.picked(Some(PARTS), &table, named, on_gpu, runs, &mut out)).unwrap();
                drop(untracked);
                let got = gpu.download(&out).unwrap();
                for (at, got) in got.chunks_exact(rows).enumerate() {
                    let token = &x[at % count / span * cols..][..cols];
                    match &weights[at / count * span + picks[at % count]] {
                        Some(weights) => assert!(near(got, &products(weights, token)), "pick {at}"),
                        None => assert!(got.iter().all(|&x| x == 0.0), "pick {at} of a gap"),
                    }
                }
            }
        }
    }
}
