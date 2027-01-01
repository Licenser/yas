use super::{
    FEW, Launch, MOST, POSITIVE, Piece, Reads, Sums, even_warps, int8_row_bytes, launches,
    same_tokens,
};
use crate::backend::Warps;
#[cfg(feature = "cuda")]
use crate::backend::{Ada, Ampere, Backend, Blackwell, Turing};
use crate::gpu::picked::{Kind, Picked};
use crate::gpu::tests::{assert_picked_as_alone, rows_for};
use crate::gpu::{
    Buffer, FEW_TOKENS, Form, Gpu, GpuMatrix, MOST_MATRICES, Roundings, Slice, TokenPicks,
    TokenRows, Way, each_architecture, gpu_of, spreading, spreads_all,
};
use crate::kernels::Kernel;
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use crate::quant::fixture::drawn;
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::{RngExt, SeedableRng};

/// Tokens of a matrix that the tiles multiply.
const TILED: usize = 40;

/// Pieces read the same tokens where they name one run of rows that a launch for single sums takes.
#[test]
fn only_pieces_of_one_run_read_the_same_tokens() {
    let piece = |rows: &[u32]| Piece {
        at: 0,
        out: 0,
        rows: rows.to_vec(),
    };
    let run = [piece(&[3, 4, 5]), piece(&[3, 4, 5])];
    let many: Vec<Piece> = (0..=MOST_MATRICES).map(|_| piece(&[1])).collect();
    assert_eq!(same_tokens(Sums::Single, &run, 1), Some(TokenCount(3)));
    assert_eq!(
        same_tokens(Sums::Single, &[piece(&[7])], 3),
        Some(TokenCount(1))
    );
    assert_eq!(
        same_tokens(Sums::Single, &many[1..], 1),
        Some(TokenCount(1))
    );
    assert_eq!(same_tokens(Sums::Single, &many, 1), None);
    assert_eq!(same_tokens(Sums::Single, &run, 2), None);
    assert_eq!(same_tokens(Sums::Grouped, &run, 1), None);
    assert_eq!(same_tokens(Sums::Single, &[piece(&[3, 5])], 1), None);
    assert_eq!(
        same_tokens(Sums::Single, &[piece(&[3, 4]), piece(&[4, 5])], 1),
        None
    );
    assert_eq!(same_tokens(Sums::Single, &[], 1), None);
}

/// Turing's blocks take 24 warps for the rows a 2080 Ti spread sooner with them, and 12 for the others.
#[cfg(feature = "cuda")]
#[test]
fn turing_takes_24_warps_for_narrow_rows_of_q4_k_and_q5_k() {
    let most = |kind, cols| Turing.spread_warps(kind, cols).0;
    // DeepSeek 1214's 32,768 rows of 1,280 columns in Q5_K.
    assert_eq!(most(WeightType::Q5_K, 1280), 24);
    assert_eq!(
        [3072, 4096].map(|cols| most(WeightType::Q5_K, cols)),
        [24, 12]
    );
    assert_eq!(
        [2304, 3072].map(|cols| most(WeightType::Q4_K, cols)),
        [24, 12]
    );
    for kind in [WeightType::Q8_0, WeightType::S8_K, WeightType::Q6_K] {
        assert_eq!(most(kind, 1280), 12, "{kind:?}");
    }
}

proptest! {
    /// The launches give each matrix its products once, in order: at its address, for its tokens'
    /// rows, at its place; their groups hold as many matrices and stage as many rows each, no more
    /// than a block holds.
    #[test]
    fn launches_hold_each_piece_once(
        tokens in vec(vec(0..40_u32, 1..=MOST), 1..200),
        most_rows in MOST..50,
    ) {
        let pieces: Vec<Piece> = (0_u32..)
            .zip(tokens)
            .map(|(i, rows)| Piece { at: u64::from(i) * 64, out: i * 10, rows })
            .collect();
        let mut given = Vec::new();
        for launch in launches(&pieces, most_rows) {
            let Launch { spread, groups, matrices, staged } = launch;
            prop_assert!(matrices.is_multiple_of(groups) && staged.is_multiple_of(groups));
            prop_assert!(staged / groups <= most_rows);
            for m in 0..matrices {
                let group = m / (matrices / groups) * (staged / groups);
                let tokens = usize::from(spread.first[m])..usize::from(spread.first[m + 1]);
                let rows = (spread.row[tokens].iter()).map(|&row| {
                    assert!(usize::from(row) < staged / groups, "a row its block stages");
                    spread.staged[group + usize::from(row)]
                });
                given.push(Piece { at: spread.at[m], out: spread.out[m], rows: rows.collect() });
            }
        }
        prop_assert_eq!(given, pieces);
    }

    /// Even warps lie between the least and the most, and are the fewest for the most's rounds.
    #[test]
    fn even_warps_fill_the_fewest_rounds(
        rows in 1..40_000_usize,
        blocks in 1..200_u32,
        least in 1..=24_u32,
        most in 1..=24_u32,
    ) {
        let Warps(warps) = even_warps(rows, blocks, [least, most].map(Warps));
        let each = rows.div_ceil(blocks as usize);
        let rounds = |warps: u32| each.div_ceil(warps as usize);
        let fewest = least.min(most);
        prop_assert!((fewest..=most).contains(&warps));
        prop_assert_eq!(rounds(warps), rounds(most));
        prop_assert!(warps == fewest || rounds(warps - 1) > rounds(warps));
    }

    /// No architecture gives a block more warps than its threads hold, for any type and width.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_blocks_most_warps_fit_its_threads(
        kind in select(WeightType::ALL.to_vec()),
        cols in 1..20_000_usize,
    ) {
        for backend in [&Ampere as &dyn Backend, &Turing, &Ada { own: false }, &Blackwell { own: true }] {
            let Warps(most) = backend.spread_warps(kind, cols);
            prop_assert!((1..=super::THREADS / 32).contains(&most));
        }
    }

    /// On Turing a wider row of a type takes no more warps a block than a narrower one.
    #[cfg(feature = "cuda")]
    #[test]
    fn turing_gives_wider_rows_no_more_warps(
        kind in select(WeightType::ALL.to_vec()),
        cols in 1..20_000_usize,
        wider in 0..20_000_usize,
    ) {
        let Warps(narrow) = Turing.spread_warps(kind, cols);
        let Warps(wide) = Turing.spread_warps(kind, cols + wider);
        prop_assert!(wide <= narrow);
    }

    /// Matrices that each read as many rows of their own as half a block holds go in one launch,
    /// as few groups as hold them.
    #[test]
    fn rows_past_a_block_go_in_groups(matrices in 1..=4_usize, rows in 1..=8_usize) {
        let own = |m: usize| (0..rows).map(|i| u32::try_from(m * rows + i).unwrap()).collect();
        let pieces: Vec<Piece> =
            (0..2 * matrices).map(|m| Piece { at: 0, out: 0, rows: own(m) }).collect();
        let given = launches(&pieces, 2 * rows);
        prop_assert_eq!(given.len(), 1);
        prop_assert_eq!(given[0].groups, matrices);
    }
}

/// `kinds` as matrices of `rows` rows of `cols` columns on `gpu`.
fn matrices(
    gpu: &Gpu,
    kinds: &[NumberFormat],
    (rows, cols): (usize, usize),
    rng: &mut StdRng,
) -> Vec<GpuMatrix> {
    let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
    let matrix = |&kind: &NumberFormat| {
        let bytes = drawn(kind, rows, cols, rng);
        gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
            .unwrap()
    };
    kinds.iter().map(matrix).collect()
}

/// `tokens` tokens of `cols` values.
fn tokens(tokens: usize, cols: usize, rng: &mut StdRng) -> Vec<f32> {
    (0..tokens * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The few-bit types with kernels that spread.
const FEW_BIT: [NumberFormat; 7] = [
    NumberFormat::IQ2_XXS,
    NumberFormat::IQ2_XS,
    NumberFormat::IQ1_M,
    NumberFormat::IQ3_XXS,
    NumberFormat::IQ3_S,
    NumberFormat::IQ2_S,
    NumberFormat::IQ1_S,
];

/// The other types with kernels that spread.
const DENSE: [NumberFormat; 22] = [
    NumberFormat::Q2_K,
    NumberFormat::Q3_K,
    NumberFormat::Q4_K,
    NumberFormat::Q5_K,
    NumberFormat::Q6_K,
    NumberFormat::Q8_0,
    NumberFormat::Q8_F32,
    NumberFormat::T4_K,
    NumberFormat::T5_K,
    NumberFormat::IQ4_XS,
    NumberFormat::Q4_0,
    NumberFormat::Q4_1,
    NumberFormat::Q5_0,
    NumberFormat::Q5_1,
    NumberFormat::Q2_0,
    NumberFormat::S8_K,
    NumberFormat::S6_K,
    NumberFormat::S3_K,
    NumberFormat::S2_E8P,
    NumberFormat::MXFP4,
    NumberFormat::NVFP4,
    NumberFormat::IQ4_NL,
];

/// The types whose blocks hold at most 128 values, so that a row may end within 256 columns.
const SMALL_BLOCKS: [NumberFormat; 9] = [
    NumberFormat::Q8_0,
    NumberFormat::Q4_0,
    NumberFormat::Q4_1,
    NumberFormat::Q5_0,
    NumberFormat::Q5_1,
    NumberFormat::Q2_0,
    NumberFormat::MXFP4,
    NumberFormat::NVFP4,
    NumberFormat::IQ4_NL,
];

/// The types with kernels that spread for the floats of the grouped ones.
const GROUPED: [NumberFormat; 14] = [
    NumberFormat::IQ2_XXS,
    NumberFormat::IQ2_XS,
    NumberFormat::IQ1_M,
    NumberFormat::IQ3_XXS,
    NumberFormat::IQ3_S,
    NumberFormat::IQ2_S,
    NumberFormat::IQ1_S,
    NumberFormat::MXFP4,
    NumberFormat::NVFP4,
    NumberFormat::IQ4_NL,
    NumberFormat::S8_K,
    NumberFormat::S6_K,
    NumberFormat::S3_K,
    NumberFormat::S2_E8P,
];

/// The types with kernels that spread for the floats of the f16 ones.
const HALVES: [NumberFormat; 3] = [
    NumberFormat::IQ3_XXS,
    NumberFormat::IQ2_S,
    NumberFormat::IQ1_S,
];

/// One of `kinds` and the tokens its matrix reads, up to `tokens`.
fn each(kinds: &[NumberFormat], tokens: usize) -> impl Strategy<Value = (NumberFormat, usize)> {
    (select(kinds.to_vec()), 0..=tokens)
}

/// Whether `gpu` spreads the `picked` matrices of `kind`.
fn spreads(gpu: &Gpu, picked: Picked, kind: WeightType) -> bool {
    let kind = Kind {
        tokens: gpu.backend().picked_tokens(kind),
        tables: gpu.spreads_picked(kind).map(|spreads| spreads.tables),
        by_16_bytes: None,
        bulk_row: None,
    };
    picked.begun(kind, gpu.spread_shared) == Way::Spread
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Matrices that spread together give each token the floats their own single-token kernels give
    /// it, where a row ends in whole steps of its lanes or in a few chunks, for more tokens than a
    /// launch takes a matrix, whatever the rows between their products.
    #[test]
    fn single_sums_are_the_single_token_kernels(
        architecture in spreading(&[FEW_BIT.as_slice(), &DENSE].concat()),
        each in prop_oneof![vec(each(&FEW_BIT, FEW + 2), 1..8), vec(each(&DENSE, MOST + 2), 1..8)],
        rows in (1..5_usize).prop_map(|warps| warps * 8),
        cols in select(vec![256_usize, 1024, 2048, 2304, 3072, 5120]),
        count in 1..8_usize,
        step in 1..4_usize,
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let (kinds, picks): (Vec<_>, Vec<_>) = each.into_iter().unzip();
        let on = matrices(gpu, &kinds, (rows, cols), &mut rng);
        let on: Vec<&GpuMatrix> = on.iter().collect();
        prop_assert!(on.iter().all(|m| gpu.spreads(Sums::Single, m, 2)));
        // Each matrix's products lie `step` rows apart from a row of its own on.
        let each = picks.iter().max().unwrap() * step + 1;
        let spans: Vec<(usize, usize)> = (0..).step_by(each).zip(picks).collect();
        let listed: Vec<usize> = (0..each * on.len()).map(|_| rng.random_range(0..count)).collect();
        let x = tokens(count, cols, &mut rng);
        let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
        let rounded = |kind: WeightType| &**rounded.get(kind.rounding());
        let mut out = gpu.zeros(listed.len() * rows).unwrap();
        let to = &mut out.slice_mut(..);
        gpu.spread_products(Sums::Single, &on, (&spans, step), |i| listed[i], &rounded, to)
            .unwrap();
        let got = gpu.download(&out).unwrap();
        for (matrix, &(first, take)) in on.iter().zip(&spans) {
            for i in (first..).step_by(step).take(take) {
                let token = &x[listed[i] * cols..(listed[i] + 1) * cols];
                let mut alone = gpu.zeros(rows).unwrap();
                matrix.apply(gpu, &gpu.upload(token).unwrap(), &mut alone).unwrap();
                let want = gpu.download(&alone).unwrap();
                prop_assert_eq!(bits(&got[i * rows..(i + 1) * rows]), bits(&want), "row {}", i);
            }
        }
    }

    /// Matrices reading one run of tokens, from any row, give the floats of their single-token kernels.
    #[test]
    fn one_run_of_tokens_gives_the_single_token_kernels(
        architecture in spreading(&DENSE),
        kinds in vec(select(DENSE.to_vec()), 1..=3),
        rows in (1..5_usize).prop_map(|warps| warps * 8),
        cols in select(vec![256_usize, 2304, 3072]),
        count in 1..=MOST,
        from in 0..3_usize,
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let on = matrices(gpu, &kinds, (rows, cols), &mut rng);
        let on: Vec<&GpuMatrix> = on.iter().collect();
        prop_assert!(on.iter().all(|m| gpu.one_row_spread(&[*m], count).is_some()));
        // Each matrix's products of the run lie one after another.
        let spans: Vec<(usize, usize)> = (0..on.len()).map(|m| (m * count, count)).collect();
        let x = tokens(from + count, cols, &mut rng);
        let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
        let rounded = |kind: WeightType| &**rounded.get(kind.rounding());
        let mut out = gpu.zeros(on.len() * count * rows).unwrap();
        let to = &mut out.slice_mut(..);
        gpu.spread_products(Sums::Single, &on, (&spans, 1), |i| from + i % count, &rounded, to)
            .unwrap();
        let got = gpu.download(&out).unwrap();
        for (i, got) in got.chunks_exact(rows).enumerate() {
            let token = &x[(from + i % count) * cols..][..cols];
            let mut alone = gpu.zeros(rows).unwrap();
            on[i / count].apply(gpu, &gpu.upload(token).unwrap(), &mut alone).unwrap();
            prop_assert_eq!(bits(got), bits(&gpu.download(&alone).unwrap()), "row {}", i);
        }
    }

    /// Rows of whole chunks of 64 columns spread to the single-token kernels' floats, in any order.
    #[test]
    fn rows_of_whole_chunks_spread(
        architecture in spreading(&SMALL_BLOCKS),
        kind in select(SMALL_BLOCKS.to_vec()),
        rows in (1..5_usize).prop_map(|warps| warps * 8),
        cols in select(vec![128_usize, 384, 640, 2176]),
        count in 2..=MOST,
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let on = matrices(gpu, &[kind], (rows, cols), &mut rng);
        let on: Vec<&GpuMatrix> = on.iter().collect();
        prop_assert!(gpu.spreads(Sums::Single, on[0], count));
        prop_assert!(gpu.one_row_spread(&on, count).is_some());
        let x = tokens(count, cols, &mut rng);
        let rounded = rows_for(gpu, &on, &gpu.upload(&x).unwrap(), cols);
        let rounded = |kind: WeightType| &**rounded.get(kind.rounding());
        let orders: [fn(usize, usize) -> usize; 2] = [|i, _| i, |i, count| count - 1 - i];
        for row in orders {
            let mut out = gpu.zeros(count * rows).unwrap();
            let to = &mut out.slice_mut(..);
            let spans = (&[(0, count)][..], 1);
            gpu.spread_products(Sums::Single, &on, spans, |i| row(i, count), &rounded, to).unwrap();
            for (i, got) in gpu.download(&out).unwrap().chunks_exact(rows).enumerate() {
                let token = &x[row(i, count) * cols..][..cols];
                let mut alone = gpu.zeros(rows).unwrap();
                on[0].apply(gpu, &gpu.upload(token).unwrap(), &mut alone).unwrap();
                prop_assert_eq!(bits(got), bits(&gpu.download(&alone).unwrap()), "row {}", i);
            }
        }
    }

    /// Matrices that tokens pick from a table on the GPU spread, and give each pick the floats their
    /// own single-token kernels give it, whichever tokens pick the same one, and whether a token's
    /// picks read one row or a row each, in each run of the table.
    #[test]
    fn picked_sums_are_the_single_token_kernels(
        architecture in spreading(&FEW_BIT),
        kinds in vec(select(FEW_BIT.to_vec()), 32),
        (matrices_of_run, used) in (1..=16_usize).prop_flat_map(|all| (Just(all), 1..=all)),
        // A token alone has a kernel of its own.
        tokens in prop_oneof![Just(1), 1..=FEW_TOKENS],
        one_row: bool,
        awaited: bool,
        runs in 1..=2_usize,
        rows in (1..20_usize).prop_map(|warps| warps * 8),
        cols in select(vec![768_usize, 1024, 1280, 1536, 2048, 2560, 3584]),
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let on = matrices(gpu, &kinds[..runs * matrices_of_run], (rows, cols), &mut rng);
        let table = gpu.matrix_table(&on.iter().map(Some).collect::<Vec<_>>()).unwrap();
        // A token picks no matrix twice.
        let picks: Vec<usize> = (0..tokens)
            .flat_map(|_| sample(&mut rng, matrices_of_run, used).into_vec())
            .collect();
        let (n, per_row) = (picks.len(), if one_row { used } else { 1 });
        let staged = n / per_row;
        // Rows of their own for many picks are more than a block holds.
        let picked = Picked { rows, cols, count: n, runs, tokens, per_row, awaited, in_order: false, aside: None };
        prop_assume!(table.kinds.iter().all(|of| spreads(gpu, picked, of.kind)));
        let x = self::tokens(staged, cols, &mut rng);
        let on_gpu: Vec<&GpuMatrix> = on.iter().collect();
        let rounded = rows_for(gpu, &on_gpu, &gpu.upload(&x).unwrap(), cols);
        let ids: Vec<u32> = picks.iter().map(|&p| u32::try_from(p).unwrap()).collect();
        let ids = gpu.upload(&ids).unwrap();
        let mut out = gpu.zeros(runs * n * rows).unwrap();
        let named = TokenPicks { ids: &ids, tokens, per_row, awaited, in_order: false };
        gpu.picked_int8_products(&table, named, (&rounded, int8_row_bytes(cols)), runs, &mut out)
            .unwrap();
        let got = gpu.download(&out).unwrap();
        for (i, got) in got.chunks_exact(rows).enumerate() {
            let (run, pick) = (i / n, i % n);
            let token = &x[pick / per_row * cols..][..cols];
            let mut alone = gpu.zeros(rows).unwrap();
            on[run * matrices_of_run + picks[pick]]
                .apply(gpu, &gpu.upload(token).unwrap(), &mut alone)
                .unwrap();
            prop_assert_eq!(bits(got), bits(&gpu.download(&alone).unwrap()), "product {}", i);
        }
    }

    /// Matrices that one token picks from a table give the floats their own single-token kernels give,
    /// however many rounds of rows a block takes, and whether the picks read one row or a row each.
    #[test]
    fn picked_sums_in_rounds_are_the_single_token_kernels(
        architecture in spreading(&FEW_BIT),
        kind in select(FEW_BIT.to_vec()),
        (count, used) in (1..=8_usize).prop_flat_map(|count| (Just(count), 1..=count)),
        one_row: bool,
        rounds in 1..=5_u32,
        rows in 1..100_usize,
        cols in select(vec![256_usize, 2048, 4096, 6144, 10240]),
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(seed);
        let on = matrices(gpu, &vec![kind; count], (rows, cols), &mut rng);
        let table = gpu.matrix_table(&on.iter().map(Some).collect::<Vec<_>>()).unwrap();
        let picks = sample(&mut rng, count, used).into_vec();
        let per_row = if one_row { used } else { 1 };
        let x = tokens(used / per_row, cols, &mut rng);
        let on_gpu: Vec<&GpuMatrix> = on.iter().collect();
        let rounded = rows_for(gpu, &on_gpu, &gpu.upload(&x).unwrap(), cols);
        let ids: Vec<u32> = picks.iter().map(|&p| u32::try_from(p).unwrap()).collect();
        let ids = gpu.upload(&ids).unwrap();
        let named = TokenPicks { ids: &ids, tokens: 1, per_row, awaited: false, in_order: false };
        let of = &table.kinds[0];
        let by = gpu.picked_in_rounds(of.kind, (rows, cols), rounds).unwrap();
        let rounded = (&**rounded.get(of.kind.rounding()), int8_row_bytes(cols));
        let mut out = gpu.zeros(used * rows).unwrap();
        gpu.launch_picked(by, (&table, of), named, rounded, 1, &mut out).unwrap();
        let got = gpu.download(&out).unwrap();
        for (i, got) in got.chunks_exact(rows).enumerate() {
            let token = &x[i / per_row * cols..][..cols];
            let mut alone = gpu.zeros(rows).unwrap();
            on[picks[i]].apply(gpu, &gpu.upload(token).unwrap(), &mut alone).unwrap();
            prop_assert_eq!(bits(got), bits(&gpu.download(&alone).unwrap()), "product {}", i);
        }
    }

    /// Matrices that spread together give a few tokens the floats that the GPU's grouped kernels give
    /// them among more.
    #[test]
    fn grouped_sums_are_the_grouped_kernels(
        architecture in spreading(&GROUPED),
        each in vec(each(&GROUPED, FEW), 1..8),
        rows in (1..5_usize).prop_map(|warps| warps * 8),
        cols in select(vec![256_usize, 1024, 2304, 5120]),
        seed in any::<u64>(),
    ) {
        let Some(architecture) = architecture else { return Ok(()) };
        let gpu = gpu_of(architecture);
        let (kinds, picks): (Vec<_>, Vec<_>) = each.into_iter().unzip();
        let of = |picks: &[usize]| {
            grouped((gpu, Sums::Grouped), &kinds, (rows, cols), picks, seed)
        };
        let many = of(&vec![TILED; picks.len()]);
        for (few, many) in of(&picks).iter().zip(&many) {
            prop_assert_eq!(few, &many[..few.len()]);
        }
    }

    /// Matrices that spread together give a few f16 tokens the floats that the f16 tiles give them
    /// among more.
    #[test]
    fn f16_sums_are_the_f16_tiles(
        each in vec(each(&HALVES, MOST), 1..8),
        rows in (1..4_usize).prop_map(|warps| warps * 16),
        cols in select(vec![256_usize, 512, 2304]),
        seed in any::<u64>(),
    ) {
        let in_halves = |gpu: &&Gpu| gpu.halves(WeightType::IQ2_S);
        let Some(gpu) = each_architecture().iter().find(in_halves) else { return Ok(()) };
        let (kinds, picks): (Vec<_>, Vec<_>) = each.into_iter().unzip();
        let of = |picks: &[usize]| {
            grouped((gpu, Sums::Halves), &kinds, (rows, cols), picks, seed)
        };
        let many = of(&vec![TILED; picks.len()]);
        for (few, many) in of(&picks).iter().zip(&many) {
            prop_assert_eq!(few, &many[..few.len()]);
        }
    }
}

/// A warp to each row and the rows spread, the tokens staged first or a chunk decoded before, give dense matrices each
/// token's own floats at every count.
#[test]
fn both_ways_of_a_launch_give_each_tokens_products_alone() {
    let mut rng = StdRng::seed_from_u64(12);
    let spreading = |gpu: &&Gpu| spreads_all(gpu, &DENSE);
    for gpu in each_architecture().iter().filter(spreading) {
        for kind in DENSE {
            // 640 columns end within 256, and of 8,448 a block of Turing stages 6 tokens.
            let narrow = if SMALL_BLOCKS.contains(&kind) {
                640
            } else {
                768
            };
            let shapes = [
                (vec![37, 5], narrow, 1..=FEW_TOKENS),
                (vec![3], 8448, 6..=7),
            ];
            for (rows, cols, counts) in shapes {
                let on: Vec<GpuMatrix> = (rows.iter())
                    .flat_map(|&rows| matrices(gpu, &[kind], (rows, cols), &mut rng))
                    .collect();
                let on: Vec<&GpuMatrix> = on.iter().collect();
                assert!(gpu.one_row_spread(&on, 1).is_some(), "{kind:?} spreads");
                let x = tokens(FEW_TOKENS, cols, &mut rng);
                let floats = gpu.upload(&x).unwrap();
                let rounding = on[0].rounding().unwrap();
                let rounded = gpu.rounded(rounding, &floats, cols).unwrap();
                let alone: Vec<Vec<u32>> = (on.iter())
                    .map(|matrix| {
                        let of = |token: &[f32]| {
                            let mut out = gpu.zeros(matrix.rows()).unwrap();
                            let token = gpu.upload(token).unwrap();
                            matrix.apply(gpu, &token, &mut out).unwrap();
                            bits(&gpu.download(&out).unwrap())
                        };
                        x.chunks_exact(cols).flat_map(of).collect()
                    })
                    .collect();
                let kernels = gpu.int8_of(on[0]).unwrap();
                for count in counts {
                    for (way, first) in [
                        (Way::WarpARow, Way::TokensFirst),
                        (Way::Spread, Way::TokensFirst),
                        (Way::Spread, Way::ChunkFirst),
                        (Way::Spread, Way::PlainChunkFirst),
                    ] {
                        for all in [on[0].rows(), on.iter().map(|matrix| matrix.rows()).sum()] {
                            gpu.first_chunk_in(first, on[0], all, count);
                        }
                        let mut outs: Vec<Buffer<f32>> = (on.iter().chain(&on[..1]))
                            .map(|matrix| gpu.zeros(count * matrix.rows()).unwrap())
                            .collect();
                        let (own, together) = outs.split_last_mut().unwrap();
                        let mut each: Vec<&mut Slice<f32>> =
                            together.iter_mut().map(|out| &mut **out).collect();
                        (gpu.one_row_products_by(way, &on, &rounded, count, &mut each)).unwrap();
                        (on[0].few_in_int8(gpu, kernels, (&rounded, count), way, own)).unwrap();
                        for (launch, got) in outs.iter().enumerate() {
                            let matrix = launch % on.len();
                            let want = &alone[matrix][..count * on[matrix].rows()];
                            assert_eq!(
                                bits(&gpu.download(got).unwrap()),
                                want,
                                "{kind:?}, {cols} columns, {count} tokens, {way:?}, {first:?}, output {launch} on {gpu:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Kernels that load rows by 8 bytes give the products of those that load them by words, wherever in 8 bytes a chunk
/// begins.
#[test]
fn rows_by_8_bytes_give_the_products_of_those_by_words() {
    let mut rng = StdRng::seed_from_u64(55);
    let spreading = |gpu: &&Gpu| spreads_all(gpu, &FEW_BIT);
    for gpu in each_architecture().iter().filter(spreading) {
        for kind in FEW_BIT {
            // Rows of 2,304 columns end in a few chunks.
            for (sums, cols) in [
                (Sums::Single, 2048),
                (Sums::Single, 2304),
                (Sums::Grouped, 2304),
            ] {
                let on = &matrices(gpu, &[kind], (24, cols), &mut rng)[0];
                let spreading = gpu.spreading_of(sums, on).unwrap();
                let Some(by_8_bytes) = spreading.by_8_bytes else {
                    assert_eq!(kind, NumberFormat::IQ1_M, "blocks that align to 8 bytes");
                    continue;
                };
                let x = gpu.upload(&tokens(FEW, cols, &mut rng)).unwrap();
                let rounded = gpu.rounded(on.rounding().unwrap(), &x, cols).unwrap();
                let shared = spreading.tables + FEW * sums.staged_bytes(cols) + POSITIVE;
                for tokens in 1..=FEW {
                    let mut read = Reads::new(&gpu.stream);
                    let piece = Piece {
                        at: read.address(on),
                        out: 0,
                        rows: (0..u32::try_from(tokens).unwrap()).collect(),
                    };
                    let launch = &launches(&[piece], spreading.most_rows)[0];
                    let products = |kernel: &Kernel| {
                        let mut out = gpu.zeros(tokens * on.rows()).unwrap();
                        let to = &mut out.slice_mut(..);
                        gpu.launch_spread(kernel, launch, (on, 1), (shared, false), &rounded, to)
                            .unwrap();
                        bits(&gpu.download(&out).unwrap())
                    };
                    for (words, pairs) in spreading.kernels.into_iter().zip(by_8_bytes) {
                        // The kernel of matrices that each read one token takes no more.
                        if tokens > 1
                            && std::ptr::eq(words, spreading.kernels[1])
                            && !std::ptr::eq(words, spreading.kernels[0])
                        {
                            continue;
                        }
                        assert_eq!(
                            products(pairs),
                            products(words),
                            "{sums:?} of {kind:?}, {tokens} tokens on {gpu:?}"
                        );
                    }
                }
            }
        }
    }
}

/// The products' bits that `gpu` gives the first `picks` of [`TILED`] tokens with matrices of `kinds`,
/// spread for `sums` where a launch takes them, else of the tiles.
fn grouped(
    (gpu, sums): (&Gpu, Sums),
    kinds: &[NumberFormat],
    (rows, cols): (usize, usize),
    picks: &[usize],
    seed: u64,
) -> Vec<Vec<u32>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let on = matrices(gpu, kinds, (rows, cols), &mut rng);
    let on: Vec<&GpuMatrix> = on.iter().collect();
    assert!(on.iter().all(|m| gpu.takes_spread(sums, m)));
    let x = gpu.upload(&tokens(TILED, cols, &mut rng)).unwrap();
    let form = match sums {
        Sums::Halves => Form::Half,
        Sums::Single | Sums::Grouped => Form::Int8(Roundings::taken_by(on.iter().copied())),
    };
    let x = gpu.token_rows(&x.slice(..), cols, TILED, form).unwrap();
    let spans: Vec<(usize, usize)> = (0..).step_by(TILED).zip(picks.iter().copied()).collect();
    let listed: Vec<u32> = (on.iter())
        .flat_map(|_| 0..u32::try_from(TILED).unwrap())
        .collect();
    let mut out = gpu.zeros(listed.len() * rows).unwrap();
    let (all, list) = ((on.as_slice(), spans.as_slice()), Some(listed.as_slice()));
    let (on, left) = match &x {
        TokenRows::Int8(rounded) => {
            let rows = |kind: WeightType| -> &Slice<u8> { rounded.get(kind.rounding()) };
            gpu.spread_few(sums, all, &rows, list, &mut out)
        }
        TokenRows::Half(half) => gpu.spread_few(sums, all, &|_| half, list, &mut out),
        TokenRows::Floats(_) | TokenRows::Fp8(_) => panic!("rows for `sums`"),
    }
    .unwrap();
    gpu.grouped(&on, &left, &x, list, &mut out).unwrap();
    let out = gpu.download(&out).unwrap();
    let of = |&(first, take): &(usize, usize)| bits(&out[first * rows..(first + take) * rows]);
    spans.iter().map(of).collect()
}

/// One token's twenty gates and ups of Flash-Next spread to the floats of their own single-token
/// kernels, in each type: more rows than a launch's warps take at once, so that some take a second.
#[test]
fn a_tokens_gates_and_ups_are_the_single_token_kernels() {
    let picked = Picked {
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
    for gpu in each_architecture() {
        for kind in FEW_BIT {
            let weights = WeightType::of(kind).unwrap();
            if gpu.spreads_picked(weights).is_none() {
                continue;
            }
            assert!(spreads(gpu, picked, weights), "{kind:?}");
            assert_picked_as_alone(gpu, &[kind], picked);
        }
    }
}
