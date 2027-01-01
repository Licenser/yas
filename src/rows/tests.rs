use super::given::{GivenOrder, GivenRows, PickOrder, RowWeights};
use super::{
    Activated, Biased, CANDIDATES, LIKELIEST_PART, LayerNorm, MOST_SHARES, MOST_STREAMS, Match,
    Ngrams, Norm, READ_AT_ONCE, RoutedBy, RowKernels, SHARE_SPAN, Score, SharedToken, Squares,
    StreamRead, StreamWrite, THREADS, candidates, fewest_parts, token,
};
#[cfg(feature = "cuda")]
use super::{joined_parts, touched};
#[cfg(feature = "cuda")]
use crate::backend::{Ampere, Backend, Turing};
use crate::experts::activation::Activation;
use crate::fixture::{assert_close, layer_norm, needed, norm, values};
#[cfg(feature = "cuda")]
use crate::gpu::Bytes;
use crate::gpu::{
    Architecture, Formed, Forms, Gpu, Roundings, ToldBy, architecture, capturing_in_turn,
    each_architecture, in_turn, int8_row_bytes, own_blackwell,
};
use crate::logits::{Logits, Needs};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::ops::{pool, rms_norm, sigmoid};
use crate::quant::Rounding;
use crate::sampler::greedy;
use crate::tokens::TokenId;
use half::f16;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use proptest::sample::{Index, select, subsequence};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::{Arc, LazyLock};
#[cfg(feature = "arc")]
use std::{
    env,
    io::Write,
    iter,
    process::{Command, Stdio},
};

/// The kernels on each of [`each_architecture`].
static KERNELS: LazyLock<Vec<RowKernels<'static>>> = LazyLock::new(|| {
    each_architecture()
        .iter()
        .map(|gpu| RowKernels::new(gpu).unwrap())
        .collect()
});

/// The kernels on the GPU of [`own_blackwell`].
static IN_CLUSTERS: LazyLock<Option<RowKernels<'static>>> =
    LazyLock::new(|| own_blackwell().map(|gpu| RowKernels::new(gpu).unwrap()));

/// The kernels on the one of [`each_architecture`] of `architecture`.
fn kernels_of(architecture: Architecture) -> &'static RowKernels<'static> {
    KERNELS
        .iter()
        .find(|kernels| kernels.gpu.architecture() == architecture)
        .unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A cluster of blocks gives rows the keys, the logits after their bias and the shares of each part that spread blocks give,
/// bit for bit: rows with ties, without a finite logit, and shorter than a block.
#[test]
fn a_cluster_picks_as_spread_blocks_do() {
    let Some(kernels) = &*IN_CLUSTERS else { return };
    let gpu = kernels.gpu;
    let function = kernels
        .likeliest_in_cluster
        .as_ref()
        .expect("a kernel in clusters");
    let rng = &mut StdRng::seed_from_u64(9);
    let (starved, rows) = (f32::NEG_INFINITY, 3);
    for (n, biased) in [1_usize, 255, 4099, 20_000, 100_000]
        .into_iter()
        .zip([false, true].into_iter().cycle())
    {
        let few = [starved, -30.0, -1.5, -0.0, 0.0, 0.25, 2.0, f32::NAN];
        let mut logits: Vec<f32> = (0..2 * n)
            .map(|_| few[rng.random_range(0..few.len())])
            .collect();
        logits[..n]
            .iter_mut()
            .for_each(|logit| *logit += rng.random_range(0.0..1.0));
        logits.extend((0..n).map(|at| if at % 2 == 0 { starved } else { f32::NAN }));
        let bias: Vec<f32> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        let bias = biased.then(|| gpu.upload(&bias).unwrap());
        let parts = n.div_ceil(SHARE_SPAN).min(MOST_SHARES);
        let after = |in_cluster: bool| {
            let mut on_gpu = gpu.upload(&logits).unwrap();
            let mut view = on_gpu.slice_mut(..);
            let (keys, shares) = if in_cluster {
                let of = (&mut view, rows);
                let (keys, shares) = kernels
                    .in_cluster(function, of, bias.as_deref(), Some(parts))
                    .unwrap();
                (keys, shares.unwrap())
            } else {
                let keys = kernels
                    .likeliest_keys(&mut view, rows, bias.as_deref())
                    .unwrap();
                let shares = kernels.likeliest_shares(&view, &keys, parts).unwrap();
                (keys, shares)
            };
            let floats = [&*on_gpu, &*shares].map(|floats| bits(&gpu.download(floats).unwrap()));
            (gpu.download(&keys).unwrap(), floats)
        };
        let (want, got) = (after(false), after(true));
        assert_eq!(got.0, want.0, "the keys of rows of {n}");
        assert!(got.1 == want.1, "the logits and shares of rows of {n}");
    }
}

/// A cluster of blocks picks among a rough head's candidates and the later ids what spread blocks pick, with each part's
/// share, bit for bit: rows with ties, without a finite logit, and shorter than a block.
#[test]
fn a_cluster_picks_a_candidate_as_spread_blocks_do() {
    let Some(kernels) = &*IN_CLUSTERS else { return };
    let gpu = kernels.gpu;
    let clustered = kernels.likeliest_candidate_in_cluster.as_ref();
    assert!(clustered.is_some(), "a kernel in clusters");
    let rng = &mut StdRng::seed_from_u64(11);
    let few = [
        f32::NEG_INFINITY,
        -30.0,
        -1.5,
        -0.0,
        0.0,
        0.25,
        2.0,
        f32::NAN,
    ];
    for (n, later, values) in [
        (1_usize, 0_usize, &few[..]),
        (4099, 3, &[f32::NEG_INFINITY, f32::NAN]),
        (20_000, 0, &few),
        (150_000, 1500, &few),
    ] {
        let mut drawn = |len: usize| -> Vec<f32> {
            let drawn = |_| values[rng.random_range(0..values.len())] + rng.random_range(0.0..1.0);
            (0..len).map(drawn).collect()
        };
        let rough = drawn(n);
        // The first ids of each part, a zero key for each fourth.
        let keys: Vec<u64> = (0..candidates(n))
            .map(|at| {
                let id = at / CANDIDATES * THREADS as usize + at % CANDIDATES;
                let named = id < n && at % 4 != 3;
                if named {
                    !u64::from(u32::try_from(id).unwrap())
                } else {
                    0
                }
            })
            .collect();
        let exact = drawn(later + keys.len());
        let [rough, exact] = [&rough, &exact].map(|floats| gpu.upload(floats).unwrap());
        let keys = gpu.upload(&keys).unwrap();
        let picked = |clustered| {
            let picked = kernels.queue_candidate(clustered, &rough, &keys, &exact);
            picked.unwrap().read().unwrap().to_vec()
        };
        assert_eq!(picked(clustered), picked(None), "{later} ids after {n}");
    }
}

/// A token's `streams` of `n` floats, each times its float of `by`, added to `from` fused as the kernels do.
fn summed(streams: &[f32], by: &[f32], n: usize, from: impl Fn(usize) -> f32) -> Vec<f32> {
    let sum = |j| {
        let terms = by.iter().zip(streams.chunks_exact(n));
        terms.fold(from(j), |sum, (by, stream)| by.mul_add(stream[j], sum))
    };
    (0..n).map(sum).collect()
}

/// Floats that a card's norm factor may lie from the CPU's, as it sums squares in f32 and takes its own root.
const FACTORS_APART: i32 = 32;

/// Whether `row` is `sums` times one factor near that of their norm, each then times its `weight`.
fn normed_by_one_factor(row: &[f32], sums: &[f32], weight: &[f32], eps: f32) -> bool {
    let squares: f64 = sums.iter().map(|&sum| f64::from(sum).powi(2)).sum();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a row's floats count far below 2^52"
    )]
    let mean = squares / sums.len() as f64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the nearest float is wanted"
    )]
    let near = (1.0 / (mean + f64::from(eps)).sqrt()) as f32;
    let fits = |factor: f32| {
        let normed = (sums.iter().zip(weight)).map(|(sum, weight)| sum * factor * weight);
        normed
            .zip(row)
            .all(|(want, got)| want.to_bits() == got.to_bits())
    };
    let factor = |apart| f32::from_bits(near.to_bits().wrapping_add_signed(apart));
    (-FACTORS_APART..=FACTORS_APART).any(|apart| fits(factor(apart)))
}

/// Any of the forms in which products read rows.
fn forms() -> impl Strategy<Value = Forms> {
    let roundings = subsequence(vec![Rounding::Plain, Rounding::Rotated], 0..=2);
    let forms = (any::<bool>(), any::<bool>(), roundings);
    forms.prop_map(|(floats, halves, roundings)| Forms {
        floats,
        halves,
        int8: Roundings::among(roundings),
    })
}

/// `forms`, int8 rows only where rows of `width` values are whole runs of a rotation.
fn rounded_in_whole_runs(forms: Forms, width: usize) -> Forms {
    let int8 = if width.is_multiple_of(128) {
        forms.int8
    } else {
        Roundings::NONE
    };
    Forms { int8, ..forms }
}

/// The bits of `rows` in each form they are in: f32, f16, and int8 rounded plainly and rotated.
fn rows_in(gpu: &Gpu, rows: &Formed) -> [Option<Vec<u32>>; 4] {
    let floats = (rows.floats.as_ref()).map(|rows| bits(&gpu.download(rows).unwrap()));
    let halves = (rows.halves.as_ref()).map(|rows| {
        let halves = gpu.download(rows).unwrap();
        halves.iter().map(|v| v.to_bits().into()).collect()
    });
    let [plain, rotated] = [Rounding::Plain, Rounding::Rotated].map(|rounding| {
        let rows = gpu.download(rows.int8.find(rounding)?).unwrap();
        Some(rows.into_iter().map(u32::from).collect())
    });
    [floats, halves, plain, rotated]
}

/// The weights of outputs taken whole: a one for each token, uploaded again only for a pass of
/// more tokens than any before.
#[test]
fn ones_are_uploaded_for_the_longest_pass_alone() {
    for gpu in in_turn() {
        let kernels = RowKernels::new(gpu).unwrap();
        let ones = |tokens: usize| {
            let ones = kernels.ones(tokens).unwrap();
            let got = gpu.download(&ones).unwrap();
            assert!(
                got.len() >= tokens,
                "{} ones for {tokens} tokens",
                got.len()
            );
            assert_eq!(bits(&got[..tokens]), bits(&vec![1.0; tokens]));
            ones
        };
        let one = ones(1);
        assert!(
            Arc::ptr_eq(&one, &ones(1)),
            "uploaded again for as many tokens"
        );
        let five = ones(5);
        assert!(
            Arc::ptr_eq(&five, &ones(3)),
            "uploaded again for fewer tokens"
        );
        assert!(
            Arc::ptr_eq(&five, &ones(1)),
            "uploaded again for fewer tokens"
        );
    }
}

/// The tokens from which Mistral 5 Flash's streams get each count of blocks on an A40 and an RTX 2080 Ti, by the reads.
#[cfg(feature = "cuda")]
#[test]
fn flashs_streams_share_a_token_among_blocks_as_far_as_each_card_was_timed() {
    let (n, rotated) = (5632, Forms::int8(Rounding::Rotated));
    // One read gives rotated int8 rows; with two, rows lie beside the update and the other read gives floats.
    let counts = |backend: &dyn Backend, multiprocessors: usize, reads: &[Forms]| {
        let parts = |tokens: usize| {
            let rows = reads.iter().map(|forms| forms.bytes(tokens, n).0).sum();
            let touched = touched(3 * tokens * n, reads.len() * tokens * n, Bytes(rows));
            joined_parts(
                multiprocessors / tokens,
                6,
                touched,
                backend.joined_in_parts(),
            )
        };
        let changes = |&tokens: &usize| tokens == 1 || parts(tokens) != parts(tokens - 1);
        let from = (1..=128)
            .filter(changes)
            .map(|tokens| (tokens, parts(tokens)));
        from.collect::<Vec<_>>()
    };
    let two = [Forms::FLOATS, rotated];
    assert_eq!(
        counts(&Ampere, 84, &[rotated]),
        [(1, 6), (15, 3), (29, 2), (39, 1)]
    );
    assert_eq!(
        counts(&Ampere, 84, &two),
        [(1, 6), (15, 3), (29, 2), (30, 1)]
    );
    assert_eq!(
        counts(&Turing, 68, &[rotated]),
        [(1, 6), (12, 3), (23, 2), (32, 1)]
    );
    assert_eq!(
        counts(&Turing, 68, &two),
        [(1, 6), (12, 3), (23, 2), (25, 1)]
    );
}

proptest! {
    /// A row gets the fewest blocks that store as few steps each as all the idle ones would: each sums the whole row.
    #[test]
    fn a_row_gets_the_fewest_blocks_that_store_as_few_steps_each(idle in 0..=128_usize, steps in 1..=64_usize) {
        let (parts, most) = (fewest_parts(idle, steps), idle.clamp(1, steps));
        prop_assert!((1..=most).contains(&parts), "{parts} of {most}");
        prop_assert_eq!(steps.div_ceil(parts), steps.div_ceil(most));
        prop_assert!(parts == 1 || steps.div_ceil(parts - 1) > steps.div_ceil(parts), "{parts} blocks");
    }
}

/// A row whose mean square is the middle of two floats, or beside it by less than two floats hold
/// of the sum, is scaled by the float that the host's sum in double rounds to.
#[test]
fn means_between_two_floats_round_as_on_the_host() {
    for gpu in capturing_in_turn() {
        let kernels = kernels_of(gpu.architecture());
        for (n, root) in [(64_usize, 8.0_f32), (256, 16.0), (1024, 32.0), (4096, 64.0)] {
            // Beside the two and the ones, whose squares sum to `n`: half a float more of the mean.
            let half = root * 2.0_f32.powi(-12);
            let beside = [
                (half.next_down(), 0.0),
                (half, 0.0),
                (half, root * 2.0_f32.powi(-25)),
            ];
            let x: Vec<f32> = (beside.iter().enumerate())
                .flat_map(|(turn, &(half, more))| {
                    let mut row = vec![1.0; n];
                    row[..4].copy_from_slice(&[2.0, half, more, 0.0]);
                    row.rotate_right(turn * 21);
                    row
                })
                .collect();
            // With it the roots of the two floats differ.
            let eps = 2.0_f32.powi(-23);
            let weight = vec![1.0; n];
            let mut want = vec![0.0; x.len()];
            for (row, out) in x.chunks_exact(n).zip(want.chunks_exact_mut(n)) {
                rms_norm(row, &weight, eps, out);
            }
            assert_ne!(
                want[n - 1].to_bits(),
                want[3 * n - 1].to_bits(),
                "two floats"
            );
            let (x, weight) = (gpu.upload(&x).unwrap(), gpu.upload(&weight).unwrap());
            let norm = Norm::as_host(&weight, eps);
            let got = kernels.normed_rows(&x, &norm, false).unwrap();
            let got = gpu.download(got.floats()).unwrap();
            assert_eq!(bits(&got), bits(&want), "{n} floats a row");
        }
    }
}

/// Each group of rows pools into one as on the host, by its scores alone or with those of the places in a group.
#[test]
fn groups_pool_by_the_scores_of_their_rows_and_places() {
    let (width, ratio, groups) = (128, 4, 5);
    let len = groups * ratio * width;
    let (keys, scores) = (values(31, len, 2.0), values(32, len, 3.0));
    let places = values(33, ratio * width, 3.0);
    for gpu in in_turn() {
        let kernels = kernels_of(gpu.architecture());
        let on_gpu = [&keys, &scores, &places].map(|floats| gpu.upload(floats).unwrap());
        let [on_keys, on_scores, on_places] = &on_gpu;
        for placed in [false, true] {
            let scores: Vec<f32> = (scores.iter().zip(places.iter().cycle()))
                .map(|(score, place)| if placed { score + place } else { *score })
                .collect();
            let group = ratio * width;
            let want: Vec<f32> = (keys.chunks(group).zip(scores.chunks(group)))
                .flat_map(|(keys, scores)| pool(keys, scores, width))
                .collect();
            let (keys, scores) = (on_keys.slice(..), on_scores.slice(..));
            let places = placed.then_some(&**on_places);
            let got = kernels.pool_groups(&keys, &scores, places, width, ratio);
            let got = gpu.download(&got.unwrap()).unwrap();
            assert_close(&got, &want, 1e-5, "pooled groups");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Rows normalize by the weight's parts in turn, in place and into new rows, to the host's bits
    /// where asked, else to the same bits among any number of rows; with them come the int8 rows
    /// their products read, one for each turn through the weight.
    #[test]
    fn rows_normalize_by_the_weights_parts_in_turn(
        architecture in architecture(),
        ((n, groups), x, weight) in (select(vec![1_usize, 7, 64, 300, 1280, 4128]), 1_usize..4, 1_usize..4)
            .prop_flat_map(|(n, groups, tokens)| (
                Just((n, groups)),
                vec(-10.0_f32..10.0, tokens * groups * n),
                vec(-2.0_f32..2.0, groups * n),
            )),
        eps in select(vec![1e-6_f32, 1e-3]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut want = vec![0.0; x.len()];
        let parts = weight.chunks_exact(n).cycle();
        for ((row, part), out) in x.chunks_exact(n).zip(parts).zip(want.chunks_exact_mut(n)) {
            rms_norm(row, part, eps, out);
        }
        let (on_gpu, weight) = (gpu.upload(&x).unwrap(), gpu.upload(&weight).unwrap());
        let many = gpu.upload(&x.repeat(64)).unwrap();
        for squares in [Squares::AsHost, Squares::Floats] {
            let norm = Norm { weight: &weight, width: n, eps, squares };
            let new = kernels.normed_rows(&on_gpu, &norm, n % 32 == 0).unwrap();
            let mut inside = gpu.upload(&x).unwrap();
            kernels.norm_rows(&mut inside, &norm).unwrap();
            let among = kernels.normed_rows(&many, &norm, false).unwrap().into_floats();
            let got = gpu.download(new.floats()).unwrap();
            if squares == Squares::AsHost {
                prop_assert_eq!(bits(&got), bits(&want));
            } else {
                assert_close(&got, &want, 1e-5, "summed in f32");
            }
            prop_assert_eq!(bits(&got), bits(&gpu.download(&inside).unwrap()));
            prop_assert_eq!(bits(&got), bits(&gpu.download(&among).unwrap()[..x.len()]));
            if let Some(rounded) = &new.rounded {
                let after = gpu.rounded_to_int8(new.floats(), groups * n).unwrap();
                prop_assert_eq!(gpu.download(rounded).unwrap(), gpu.download(&after).unwrap());
            }
        }
    }

    /// Each token's rows add up from zero and normalize in one launch to the bits they give added and then normed, in
    /// each form that is asked for.
    #[test]
    fn sums_normalize_as_once_they_are_summed(
        architecture in architecture(),
        ((n, tokens, each), from, weight) in
            (select(vec![4_usize, 64, 300, 768, 1280, 4224]), 1_usize..9, 1_usize..12).prop_flat_map(|(n, tokens, each)| (
                Just((n, tokens, each)),
                vec(prop_oneof![9 => -10.0_f32..10.0, 1 => Just(-0.0)], tokens * each * n),
                vec(-2.0_f32..2.0, n),
            )),
        forms in forms(),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let (from, weight) = (gpu.upload(&from).unwrap(), gpu.upload(&weight).unwrap());
        let norm = Norm { weight: &weight, width: n, eps: 1e-6, squares: Squares::Floats };
        let order: Vec<u32> = (0..u32::try_from(tokens * each).unwrap()).collect();
        let order = gpu.upload(&order).unwrap();
        let mut summed = gpu.zeros(tokens * n).unwrap();
        kernels.add_picks(&from, &order.slice(..), &mut summed, each).unwrap();
        let want = kernels.normed_rows(&summed, &norm, false).unwrap().into_floats();
        let forms = rounded_in_whole_runs(forms, n);
        let got = kernels.normed_sums(&from, each, &norm, forms).unwrap();
        let rounded = |rounding| {
            let rows = gpu.rounded(rounding, &want, n).unwrap();
            gpu.download(&rows).unwrap().into_iter().map(u32::from).collect()
        };
        let halves = || {
            let halves = gpu.halved(&want.slice(..), tokens * n).unwrap();
            gpu.download(&halves).unwrap().iter().map(|v| v.to_bits().into()).collect()
        };
        let [plain, rotated] = [Rounding::Plain, Rounding::Rotated]
            .map(|rounding| forms.int8.find(rounding).map(|()| rounded(rounding)));
        let want = [
            forms.floats.then(|| bits(&gpu.download(&want).unwrap())),
            forms.halves.then(halves),
            plain,
            rotated,
        ];
        prop_assert_eq!(rows_in(gpu, &got), want, "{:?}", forms);
    }

    /// Rows move to a mean of zero and a variance of one before the weight and the bias, however far
    /// from zero they lie, to the same bits among any number of rows; with them come the int8 rows
    /// their products read.
    #[test]
    fn layer_normed_rows_match_the_host(
        architecture in architecture(),
        (n, x, weight, bias) in (select(vec![1_usize, 7, 128, 300, 3072]), 1_usize..4)
            .prop_flat_map(|(n, rows)| (
                Just(n),
                vec(-3.0_f32..3.0, rows * n),
                vec(-2.0_f32..2.0, n),
                vec(-1.0_f32..1.0, n),
            )),
        away in select(vec![0.0_f32, 5.0]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let x: Vec<f32> = x.iter().map(|v| v + away).collect();
        let want: Vec<f32> = x.chunks_exact(n).flat_map(|row| layer_norm(row, &weight, &bias, 1e-6)).collect();
        let [on_gpu, many] = [x.clone(), x.repeat(64)].map(|x| gpu.upload(&x).unwrap());
        let [weight, bias] = [&weight, &bias].map(|x| gpu.upload(x).unwrap());
        let norm = LayerNorm { weight: &weight, bias: &bias, eps: 1e-6 };
        let new = kernels.layer_normed_rows(&on_gpu, &norm, n % 32 == 0).unwrap();
        let got = gpu.download(new.floats()).unwrap();
        assert_close(&got, &want, 1e-4, "layer norm");
        let among = kernels.layer_normed_rows(&many, &norm, false).unwrap().into_floats();
        prop_assert_eq!(bits(&got), bits(&gpu.download(&among).unwrap()[..x.len()]));
        if let Some(rounded) = &new.rounded {
            let after = gpu.rounded_to_int8(new.floats(), n).unwrap();
            prop_assert_eq!(gpu.download(rounded).unwrap(), gpu.download(&after).unwrap());
        }
    }

    /// A read gives the CPU's sums times one factor a token and the norm, and a write the CPU's bits.
    #[test]
    fn streams_are_read_and_written_by_their_weights(
        architecture in architecture(),
        count in prop_oneof![4 => 1_usize..=4, 1 => 5..=MOST_STREAMS],
        (n, tokens) in (select(vec![4_usize, 128, 300, 3072, 5120, 5632, 7168]), 1_usize..4),
        forms in forms(),
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let drawn = |nth: u64, len, scale| values(seed.wrapping_add(nth), len, scale);
        let streams = drawn(0, tokens * count * n, 3.0);
        let (by, weight) = (drawn(1, count, 2.0), drawn(2, n, 1.5));
        let up = |x: &[f32]| gpu.upload(x).unwrap();
        let mut on_gpu = up(&streams);
        let (by_on_gpu, norm) = (up(&by), up(&weight));
        let reads = StreamRead { weights: &by_on_gpu, norm: &norm, eps: 1e-5 };
        let alone = kernels.read_streams(&on_gpu, &reads, Forms::FLOATS).unwrap().into_floats();
        let got = gpu.download(&alone).unwrap();
        for (nth, (row, token)) in got.chunks_exact(n).zip(streams.chunks_exact(count * n)).enumerate() {
            let sums = summed(token, &by, n, |_| 0.0);
            prop_assert!(normed_by_one_factor(row, &sums, &weight, 1e-5), "read of token {}", nth);
        }
        let among = kernels.read_streams(&up(&streams.repeat(64)), &reads, Forms::FLOATS).unwrap().into_floats();
        prop_assert_eq!(bits(&got), bits(&gpu.download(&among).unwrap()[..got.len()]));
        let forms = rounded_in_whole_runs(forms, n);
        for forms in [Forms::FLOATS, forms] {
            let by_step = kernels.read_streams_by(super::Way::StepByStep, (&on_gpu, tokens), &reads, forms).unwrap();
            let want = rows_in(gpu, &Formed::of(gpu, &alone, n, forms));
            prop_assert_eq!(rows_in(gpu, &by_step), want, "step by step, {:?}", forms);
        }
        let formed = kernels.read_streams(&on_gpu, &reads, forms).unwrap();
        prop_assert_eq!(rows_in(gpu, &formed), rows_in(gpu, &Formed::of(gpu, &alone, n, forms)), "{:?}", forms);
        let (update, weights) = (drawn(3, tokens * n, 3.0), drawn(4, count * (count + 1), 1.5));
        let written: Vec<f32> = (streams.chunks_exact(count * n).zip(update.chunks_exact(n)))
            .flat_map(|(token, update)| {
                let turned = |by: &[f32]| summed(token, &by[..count], n, |j| by[count] * update[j]);
                weights.chunks_exact(count + 1).flat_map(turned).collect::<Vec<_>>()
            })
            .collect();
        kernels.write_streams(&mut on_gpu, &up(&update), &up(&weights), n).unwrap();
        prop_assert_eq!(bits(&gpu.download(&on_gpu).unwrap()), bits(&written), "written");
    }

    /// A write joined with its reads gives the bits of an addition, a write and reads, in any count of blocks.
    #[test]
    fn streams_are_written_and_read_in_one_launch_as_in_several(
        architecture in architecture(),
        count in prop_oneof![4 => 1_usize..=4, 1 => 5..=MOST_STREAMS],
        n in select(vec![4_usize, 128, 300, 3072, 5120, 5632, 7168]),
        tokens in prop_oneof![3 => 1_usize..9, 1 => select(vec![30_usize, 96])],
        (forms, besides) in ([forms(), forms()], 0_usize..=9),
        parts in 1_usize..=6,
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let drawn = |nth: u64, len, scale| gpu.upload(&values(seed.wrapping_add(nth), len, scale)).unwrap();
        let parts = parts.min((n / READ_AT_ONCE).div_ceil(THREADS as usize));
        let streams = || drawn(0, tokens * count * n, 3.0);
        let mut update = drawn(1, tokens * n, 3.0);
        let beside = (besides > 0).then(|| drawn(2, tokens * besides * n, 3.0));
        let turns = drawn(3, count * (count + 1), 1.5);
        let (by, norm) = ([4, 5].map(|nth| drawn(nth, count, 2.0)), [6, 7].map(|nth| drawn(nth, n, 1.5)));
        let read = |nth: usize, eps| {
            let read = StreamRead { weights: &by[nth], norm: &norm[nth], eps };
            (read, rounded_in_whole_runs(forms[nth], n))
        };
        let reads = || [read(0, 1e-5), read(1, 1e-2)];
        let (mut apart, mut at_once, mut once) = (streams(), streams(), streams());
        let write = StreamWrite { update: &update, beside: beside.as_deref(), weights: &turns };
        let shared = SharedToken::Parts(parts);
        let got = kernels.write_and_read_streams(&mut at_once, &write, reads(), shared).unwrap();
        let [alone] = kernels.write_and_read_streams(&mut once, &write, [read(0, 1e-5)], shared).unwrap();
        if let Some(beside) = &beside {
            let mut sums = gpu.download(&update).unwrap();
            let more = gpu.download(beside).unwrap();
            for (sums, rows) in sums.chunks_exact_mut(n).zip(more.chunks_exact(besides * n)) {
                for row in rows.chunks_exact(n) {
                    sums.iter_mut().zip(row).for_each(|(sum, more)| *sum += more);
                }
            }
            kernels.add_rows(&mut update, beside, n).unwrap();
            prop_assert_eq!(bits(&gpu.download(&update).unwrap()), bits(&sums), "added");
        }
        kernels.write_streams(&mut apart, &update, &turns, n).unwrap();
        let want = reads().map(|(read, forms)| kernels.read_streams(&apart, &read, forms).unwrap());
        let [got, want] = [got, want].map(|rows| rows.map(|rows| rows_in(gpu, &rows)));
        prop_assert_eq!(&got, &want, "read, {:?}", forms);
        prop_assert_eq!(&rows_in(gpu, &alone), &want[0], "read once, {:?}", forms[0]);
        let written = [&at_once, &once, &apart].map(|streams| bits(&gpu.download(streams).unwrap()));
        prop_assert_eq!(&written[0], &written[2], "written");
        prop_assert_eq!(&written[1], &written[2], "written, read once");
    }

    /// A cluster that shares a token's write and reads gives the bits of a block that makes them alone.
    #[test]
    fn a_cluster_writes_and_reads_streams_as_a_block_does(
        count in prop_oneof![4 => 1_usize..=4, 1 => 5..=MOST_STREAMS],
        n in select(vec![1028_usize, 3072, 5120, 5632, 7168, 8192]),
        tokens in prop_oneof![3 => 1_usize..4, 1 => Just(30_usize)],
        (forms, besides) in ([forms(), forms()], 0_usize..=9),
        seed in any::<u64>(),
    ) {
        let Some(kernels) = &*IN_CLUSTERS else { return Ok(()) };
        let gpu = kernels.gpu;
        prop_assert!(kernels.writes_in_cluster(n));
        let drawn = |nth: u64, len, scale| gpu.upload(&values(seed.wrapping_add(nth), len, scale)).unwrap();
        let (update, turns) = (drawn(1, tokens * n, 3.0), drawn(3, count * (count + 1), 1.5));
        let beside = (besides > 0).then(|| drawn(2, tokens * besides * n, 3.0));
        let (by, norm) = ([4, 5].map(|nth| drawn(nth, count, 2.0)), [6, 7].map(|nth| drawn(nth, n, 1.5)));
        let write = StreamWrite { update: &update, beside: beside.as_deref(), weights: &turns };
        let read = |nth: usize, eps| {
            let read = StreamRead { weights: &by[nth], norm: &norm[nth], eps };
            (read, rounded_in_whole_runs(forms[nth], n))
        };
        let after = |shared| {
            let [mut twice, mut once] = [0, 0].map(|nth| drawn(nth, tokens * count * n, 3.0));
            let reads = [read(0, 1e-5), read(1, 1e-2)];
            let both = kernels.write_and_read_streams(&mut twice, &write, reads, shared).unwrap();
            let [alone] = kernels.write_and_read_streams(&mut once, &write, [read(0, 1e-5)], shared).unwrap();
            let streams = [&twice, &once].map(|streams| bits(&gpu.download(streams).unwrap()));
            (both.map(|rows| rows_in(gpu, &rows)), rows_in(gpu, &alone), streams)
        };
        let (want, got) = (after(SharedToken::Parts(1)), after(SharedToken::Cluster));
        prop_assert_eq!(&got.0, &want.0, "read twice, {:?}", forms);
        prop_assert_eq!(&got.1, &want.1, "read once, {:?}", forms[0]);
        prop_assert!(got.2 == want.2, "written");
    }

    /// A stream's input row pairs the normed embedding with the stream normed by its own part, and the
    /// int8 rows are those of its floats.
    #[test]
    fn next_rows_pair_the_normed_embedding_with_each_normed_stream(
        architecture in architecture(),
        (tokens, count, groups) in (1_usize..4, 1_usize..5, 1_usize..70),
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let (gpu, dim) = (kernels.gpu, 32 * groups);
        let embedded = values(seed, tokens * dim, 2.0);
        let streams = values(seed ^ 1, tokens * count * dim, 3.0);
        let (enorm, hnorm) = (values(seed ^ 2, dim, 1.5), values(seed ^ 3, count * dim, 1.5));
        let mut want = Vec::new();
        for (token, embedded) in streams.chunks_exact(count * dim).zip(embedded.chunks_exact(dim)) {
            for (stream, hnorm) in token.chunks_exact(dim).zip(hnorm.chunks_exact(dim)) {
                want.extend(norm(embedded, &enorm, 1e-6));
                want.extend(norm(stream, hnorm, 1e-6));
            }
        }
        let up = |v: &[f32]| gpu.upload(v).unwrap();
        let (embedded, streams, enorm, hnorm) = (up(&embedded), up(&streams), up(&enorm), up(&hnorm));
        let got = kernels.next_rows(&embedded, &streams.slice(..), [&enorm, &hnorm], 1e-6, true).unwrap();
        assert_close(&gpu.download(got.floats()).unwrap(), &want, 1e-5, "next rows");
        let after = gpu.rounded_to_int8(got.floats(), 2 * dim).unwrap();
        prop_assert_eq!(gpu.download(got.rounded.as_ref().unwrap()).unwrap(), gpu.download(&after).unwrap());
    }

    /// A convolved row is its values and the row before's, each times its weight and its group's gate
    /// together; the first row stands alone. It goes into the output or onto what that holds.
    #[test]
    fn rows_convolve_with_the_row_before(
        architecture in architecture(),
        (rows, group, groups) in (1_usize..10, 1_usize..9, 1_usize..80),
        which in 0_usize..2,
        adds in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let (gpu, group) = (kernels.gpu, 4 * group);
        let (dim, stride) = (group * groups, 4 * groups);
        let x = values(seed, rows * dim, 2.0);
        let base = values(seed ^ 1, 4 * dim, 1.0);
        let gates = values(seed ^ 2, rows * stride, 1.0);
        let held = values(seed ^ 3, rows * dim, 3.0);
        let mut want = if adds { held.clone() } else { vec![0.0; rows * dim] };
        for row in 0..rows {
            for back in 0..=row.min(1) {
                for i in 0..dim {
                    let gate = gates[row * stride + (2 * which + back) * groups + i / group];
                    let weight = base[(2 * which + back) * dim + i] + gate;
                    want[row * dim + i] = weight.mul_add(x[(row - back) * dim + i], want[row * dim + i]);
                }
            }
        }
        let [x, base, gates] = [x, base, gates].map(|v| gpu.upload(&v).unwrap());
        let mut out = gpu.upload(&held).unwrap();
        kernels.convolve_rows(&x, (&base, &gates), which, group, &mut out, adds).unwrap();
        assert_close(&gpu.download(&out).unwrap(), &want, 1e-6, "convolved rows");
    }

    /// A token's mean is that of its streams, in its row beside what the row holds besides.
    #[test]
    fn a_tokens_mean_goes_beside_what_its_row_holds(
        architecture in architecture(),
        (tokens, copies, dim) in (1_usize..6, 1_usize..5, 1_usize..600),
        (before, after) in (0_usize..40, 0_usize..40),
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let (gpu, stride) = (kernels.gpu, before + dim + after);
        let streams = values(seed, tokens * copies * dim, 2.0);
        let mut want = values(seed ^ 1, tokens * stride, 1.0);
        let mut out = gpu.upload(&want).unwrap();
        for (token, row) in streams.chunks_exact(copies * dim).zip(want.chunks_exact_mut(stride)) {
            for (i, mean) in row[before..before + dim].iter_mut().enumerate() {
                let sum = (1..copies).fold(token[i], |sum, copy| sum + token[copy * dim + i]);
                *mean = sum / f32::from(u8::try_from(copies).unwrap());
            }
        }
        let streams = gpu.upload(&streams).unwrap();
        {
            let mut to = out.slice_mut(before..);
            kernels.mean_streams(&streams.slice(..), copies, dim, &mut to, stride).unwrap();
        }
        assert_close(&gpu.download(&out).unwrap(), &want, 1e-6, "means");
    }

    /// Gathered rows are the rows the list names in its order, a row named twice copied twice; the
    /// list may be part of a longer one.
    #[test]
    fn rows_gather_in_the_lists_order(
        architecture in architecture(),
        (width, from, before, list) in (1_usize..80, 1_usize..20).prop_flat_map(|(width, rows)| (
            Just(width),
            vec(-1e3_f32..1e3, rows * width),
            vec(0..u32::try_from(rows).unwrap(), 0..4),
            vec(0..u32::try_from(rows).unwrap(), 0..30),
        )),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let want: Vec<f32> = list
            .iter()
            .flat_map(|&row| &from[row as usize * width..(row as usize + 1) * width])
            .copied()
            .collect();
        let lists = gpu.upload(&[before.as_slice(), &list].concat()).unwrap();
        let rows = lists.slice(before.len()..);
        let got = kernels.gather_rows(&gpu.upload(&from).unwrap(), &rows, width).unwrap();
        prop_assert_eq!(&gpu.download(&got).unwrap(), &want);
        // Two halves a float, so that a row of them is whole words.
        let halves = |x: &[f32]| x.iter().flat_map(|&x| [f16::from_f32(x); 2]).collect::<Vec<_>>();
        let got = kernels.gather_rows(&gpu.upload(&halves(&from)).unwrap(), &rows, 2 * width).unwrap();
        prop_assert_eq!(gpu.download(&got).unwrap(), halves(&want));
    }

    /// Picks, their weights and rows reach the host as they are, bit by bit, one after another.
    #[test]
    fn picks_and_rows_reach_the_host_together(
        architecture in architecture(),
        (picks, rows) in (vec((any::<u32>(), any::<u32>()), 1..70), vec(any::<u32>(), 0..3000)),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let (ids, weights): (Vec<u32>, Vec<u32>) = picks.into_iter().unzip();
        let floats = |bits: &[u32]| bits.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
        let [weights_there, rows_there] = [&weights, &rows].map(|bits| gpu.upload(&floats(bits)).unwrap());
        let sent = kernels.picks_and_rows(&gpu.upload(&ids).unwrap(), &weights_there, Some(&rows_there), ToldBy::Itself);
        prop_assert_eq!(bits(&sent.unwrap().values().unwrap()), [ids, weights, rows].concat());
    }

    /// Each row adds to the row its name gives, which no other row of the list names; the rows not
    /// named keep their values. Picked rows add to their token's row, or up from zero, in the order
    /// picked.
    #[test]
    fn rows_add_to_the_rows_they_name(
        architecture in architecture(),
        (width, to, list, from, owners) in (1_usize..80, 1_usize..20).prop_flat_map(|(width, rows)| (
            Just(width),
            vec(-1e3_f32..1e3, rows * width),
            subsequence((0..u32::try_from(rows).unwrap()).collect::<Vec<_>>(), 0..=rows)
                .prop_shuffle(),
        )).prop_flat_map(|(width, to, list)| {
            let (len, rows) = (list.len() * width, to.len() / width);
            let owners = vec(0..rows, list.len());
            // A sum from zero of nothing but -0.0 is 0.0.
            let value = prop_oneof![3 => -1e3_f32..1e3, 1 => Just(-0.0)];
            (Just(width), Just(to), Just(list), vec(value, len), owners)
        }),
        // Rows past the picks, which a pass leaves unwritten where the CPU runs some of its picks.
        spare in select(vec![0, 300]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut picks = vec![Vec::new(); to.len() / width];
        for (row, &owner) in owners.iter().enumerate() {
            picks[owner].push(u32::try_from(row).unwrap());
        }
        let summed = |mut to: Vec<f32>| {
            for (token, picks) in picks.iter().enumerate() {
                for &pick in picks {
                    let from = &from[pick as usize * width..][..width];
                    for (to, from) in to[token * width..].iter_mut().zip(from) {
                        *to += from;
                    }
                }
            }
            to
        };
        let most = picks.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let order: Vec<u32> = (picks.iter())
            .flat_map(|p| p.iter().copied().chain(std::iter::repeat(u32::MAX)).take(most))
            .collect();
        if !from.is_empty() {
            let room = [&from[..], &vec![f32::NAN; spare * width]].concat();
            let (from, padded) = (gpu.upload(&room).unwrap(), gpu.upload(&order).unwrap());
            let mut got = gpu.upload(&to).unwrap();
            kernels.add_picks(&from, &padded.slice(..), &mut got, most).unwrap();
            let want = bits(&summed(to.clone()));
            prop_assert_eq!(&bits(&gpu.download(&got).unwrap()), &want);
            if let Some(given) = GivenOrder::of(order.iter().copied()) {
                let mut got = gpu.upload(&to).unwrap();
                let given = PickOrder::Given(&given, order.len());
                kernels.add_picks(&from, given, &mut got, most).unwrap();
                prop_assert_eq!(&bits(&gpu.download(&got).unwrap()), &want, "given picks");
            }
        }

        let mut want = to.clone();
        for (&row, from) in list.iter().zip(from.chunks_exact(width)) {
            for (to, from) in want[row as usize * width..].iter_mut().zip(from) {
                *to += from;
            }
        }
        let mut got = gpu.upload(&to).unwrap();
        let list = gpu.upload(&list).unwrap();
        kernels.scatter_add_rows(&gpu.upload(&from).unwrap(), &list.slice(..), &mut got).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
    }

    /// The GPU activates an expert's hidden rows as the host does, with and without a limit or a
    /// gate, up to the rounding of `exp` and `tanh`.
    #[test]
    fn gates_activate_as_on_the_host(
        architecture in architecture(),
        (gate, up, weights) in (1_usize..400, 1_usize..6).prop_map(|(fours, rows)| (4 * fours, rows)).prop_flat_map(|(hidden, rows)| (
            vec(-30.0_f32..30.0, rows * hidden),
            vec(-30.0_f32..30.0, rows * hidden),
            vec(0.0_f32..2.0, rows),
        )),
        activation in select(vec![
            Activation::SwiGlu { limit: 0.0 },
            Activation::SwiGlu { limit: 7.0 },
            Activation::SquaredRelu { limit: 16.0 },
        ]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut want = gate.clone();
        activation.apply(&mut want, Some(&up), &weights);
        let mut got = gpu.upload(&gate).unwrap();
        let weights = gpu.upload(&weights).unwrap();
        let up = gpu.upload(&up).unwrap();
        kernels
            .activate(&mut got.slice_mut(..), Some(&up.slice(..)), &weights.slice(..), activation, Activated::InPlace)
            .unwrap();
        assert_close(&gpu.download(&got).unwrap(), &want, 1e-6, "activations");
    }

    /// Activated rows are written in each form as those converted from their floats: f16, and int8 by either
    /// rounding or each row by its own.
    #[test]
    fn activations_write_the_form_that_is_read(
        architecture in architecture(),
        (hidden, gate, up, weights, taken) in (1_usize..12, 1_usize..9).prop_flat_map(|(runs, rows)| (
            Just(128 * runs),
            vec(-30.0_f32..30.0, rows * 128 * runs),
            vec(-30.0_f32..30.0, rows * 128 * runs),
            vec(0.0_f32..2.0, rows),
            vec(0_u32..2, rows),
        )),
        activation in select(vec![
            Activation::SwiGlu { limit: 7.0 },
            Activation::SquaredRelu { limit: 16.0 },
        ]),
        forms in forms(),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let (up, weights_given) = (gpu.upload(&up).unwrap(), weights);
        let weights = gpu.upload(&weights_given).unwrap();
        let activated = |to: Activated| {
            let mut first = gpu.upload(&gate).unwrap();
            let up = up.slice(..);
            kernels.activate(&mut first.slice_mut(..), Some(&up), &weights.slice(..), activation, to).unwrap();
            first
        };
        let room = || gpu.zeroed::<u8>(taken.len() * int8_row_bytes(hidden));
        let floats = activated(Activated::InPlace);
        let [plain, rotated] = [Rounding::Plain, Rounding::Rotated]
            .map(|rounding| gpu.download(&gpu.rounded(rounding, &floats, hidden).unwrap()).unwrap());

        let mut halves = gpu.zeroed::<f16>(gate.len()).unwrap();
        activated(Activated::Half(&mut halves.slice_mut(..)));
        let converted = gpu.halved(&floats.slice(..), gate.len()).unwrap();
        let converted = gpu.download(&converted).unwrap();
        prop_assert_eq!(&gpu.download(&halves).unwrap(), &converted, "halves");

        let beside = Forms { floats: false, ..forms };
        // SAFETY: the activation below writes the rows.
        let mut to = unsafe { Formed::unwritten(gpu, taken.len(), hidden, beside) }.unwrap();
        let first = activated(Activated::Formed { to: &mut to, in_place: forms.floats });
        let bits_of = |v| bits(&gpu.download(v).unwrap());
        let want = if forms.floats { bits_of(&floats) } else { bits(&gate) };
        prop_assert_eq!(bits_of(&first), want, "the products' place, {:?}", forms);
        let halves = to.halves.map(|halves| gpu.download(&halves).unwrap());
        prop_assert_eq!(halves, forms.halves.then_some(converted), "halves, {:?}", forms);
        for (rounding, want) in [(Rounding::Plain, &plain), (Rounding::Rotated, &rotated)] {
            if let Some(rows) = to.int8.find(rounding) {
                prop_assert_eq!(&gpu.download(rows).unwrap(), want, "{:?} of {:?}", rounding, forms);
            }
        }

        let both = Roundings::among([Rounding::Plain, Rounding::Rotated]);
        let mut rows = both.each(|_| room()).unwrap();
        activated(Activated::Int8(&mut rows, None));
        prop_assert_eq!(&gpu.download(rows.get(Rounding::Plain)).unwrap(), &plain, "plain");
        prop_assert_eq!(&gpu.download(rows.get(Rounding::Rotated)).unwrap(), &rotated, "rotated");

        let mut rows = both.each(|_| room()).unwrap();
        let by_row = gpu.upload(&taken).unwrap();
        activated(Activated::Int8(&mut rows, Some(&by_row.slice(..))));
        let of = |rounding| gpu.download(rows.get(rounding)).unwrap();
        let (own_plain, own_rotated) = (of(Rounding::Plain), of(Rounding::Rotated));
        let bytes = int8_row_bytes(hidden);
        for (row, &rounding) in taken.iter().enumerate() {
            let at = row * bytes..(row + 1) * bytes;
            let (got, want) = if rounding == Rounding::Plain as u32 {
                (&own_plain, &plain)
            } else {
                (&own_rotated, &rotated)
            };
            prop_assert_eq!(&got[at.clone()], &want[at], "row {}", row);
        }

        // Given among the launch's arguments, the weights and roundings give those bits, and as many as it takes.
        let given = |roundings: &[Rounding]| {
            GivenRows::of(weights_given.iter().copied(), roundings.iter().copied()).unwrap()
        };
        let named = taken.iter().map(|&by| if by == 0 { Rounding::Plain } else { Rounding::Rotated });
        for roundings in [Vec::new(), named.collect::<Vec<_>>()] {
            let given = given(&roundings);
            let mut rows = both.each(|_| room()).unwrap();
            let mut first = gpu.upload(&gate).unwrap();
            let (weights, to) = (RowWeights::Given(&given, taken.len()), Activated::Int8(&mut rows, None));
            kernels.activate(&mut first.slice_mut(..), Some(&up.slice(..)), weights, activation, to).unwrap();
            for (rounding, every, own) in [
                (Rounding::Plain, &plain, &own_plain),
                (Rounding::Rotated, &rotated, &own_rotated),
            ] {
                let want = if roundings.is_empty() { every } else { own };
                let got = gpu.download(rows.get(rounding)).unwrap();
                prop_assert_eq!(&got, want, "given, {:?} of {:?}", rounding, roundings);
            }
        }

        let mut rows = both.each(|_| room()).unwrap();
        let named: Vec<u32> = (0_u32..).zip(&taken).filter(|&(_, &named)| named != 0).map(|(row, _)| row).collect();
        if !named.is_empty() {
            let mut first = gpu.upload(&gate).unwrap();
            let (up, weights, to) = (up.slice(..), weights.slice(..), Activated::Int8(&mut rows, None));
            let named = gpu.upload(&named).unwrap();
            let named = Some(named.slice(..));
            kernels.activate_named(&mut first.slice_mut(..), Some(&up), &weights, named.as_ref(), activation, to).unwrap();
        }
        for (rounding, want) in [(Rounding::Plain, &plain), (Rounding::Rotated, &rotated)] {
            let got = gpu.download(rows.get(rounding)).unwrap();
            for ((got, want), &named) in got.chunks(bytes).zip(want.chunks(bytes)).zip(&taken) {
                prop_assert!(if named != 0 { got == want } else { got.iter().all(|&byte| byte == 0) }, "named rows");
            }
        }
    }

    /// Sums add element by element in place.
    #[test]
    fn sums_add_in_place(
        architecture in architecture(),
        pairs in vec((-1e3_f32..1e3, -1e3_f32..1e3), 1..300),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let (to, from): (Vec<f32>, Vec<f32>) = pairs.into_iter().unzip();
        let want: Vec<f32> = to.iter().zip(&from).map(|(a, b)| a + b).collect();
        let mut got = gpu.upload(&to).unwrap();
        kernels.add(&mut got, &gpu.upload(&from).unwrap()).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
    }
}

proptest! {
    /// Each token's `used` picks are written, on the GPU and in host memory alike: as many distinct
    /// experts, with weights that sum to the scale once normalized.
    #[test]
    fn routes_write_each_tokens_picks(
        architecture in architecture(),
        (tokens, logits) in (1_usize..20)
            .prop_flat_map(|tokens| (Just(tokens), vec(-30.0_f32..30.0, tokens * 64))),
        used in 1_usize..8,
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let (logits, bias) = (gpu.upload(&logits).unwrap(), gpu.upload(&[0.0; 64]).unwrap());
        let (ids, weights) = kernels.route(&logits, (&bias, None), used, true, 1.5, Score::SqrtSoftplus).unwrap();
        let (ids, weights) = (gpu.download(&ids).unwrap(), gpu.download(&weights).unwrap());
        let by = [RoutedBy { tokens: 0..tokens, bias: &bias }];
        let on_host = kernels.route_to_host(&logits, &by, used, true, 1.5, Score::SqrtSoftplus).unwrap();
        prop_assert_eq!(on_host.values().unwrap(), [&ids[..], &bits(&weights)].concat());
        prop_assert_eq!(ids.len(), tokens * used);
        for (ids, weights) in ids.chunks_exact(used).zip(weights.chunks_exact(used)) {
            let mut distinct = ids.to_vec();
            distinct.sort_unstable();
            distinct.dedup();
            prop_assert!(distinct.len() == used && ids.iter().all(|&id| id < 64), "{ids:?}");
            prop_assert!(weights.iter().all(|w| w.is_finite() && *w > 0.0), "{weights:?}");
            let total: f32 = weights.iter().sum();
            prop_assert!(used == 1 || (total - 1.5).abs() <= 1e-5, "{total}");
        }
    }

    /// Softmax routes pick the experts of the highest logits, highest first, each weighed by its
    /// share of the softmax over all logits.
    #[test]
    fn softmax_routes_weigh_experts_by_their_share(
        architecture in architecture(),
        logits in vec(-8.0_f32..8.0, 64),
        used in 1_usize..9,
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut order: Vec<usize> = (0..64).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let most = logits[order[0]];
        let total: f32 = logits.iter().map(|l| (l - most).exp()).sum();
        let (on_gpu, bias) = (gpu.upload(&logits).unwrap(), gpu.upload(&[0.0; 64]).unwrap());
        let (ids, weights) =
            kernels.route(&on_gpu, (&bias, None), used, false, 1.0, Score::Softmax).unwrap();
        let (ids, weights) = (gpu.download(&ids).unwrap(), gpu.download(&weights).unwrap());
        let want: Vec<u32> = order[..used].iter().map(|&e| u32::try_from(e).unwrap()).collect();
        prop_assert_eq!(ids, want);
        let shares: Vec<f32> = order[..used].iter().map(|&e| (logits[e] - most).exp() / total).collect();
        assert_close(&weights, &shares, 1e-6, "shares");
    }
}

/// The experts OpenCL's `route_token` picks for each token of `logits`, 8 of 256, by each score: its
/// text as C, run by threads of the host.
#[cfg(feature = "arc")]
fn picked_on_host(tokens: &[(Score, Vec<f32>)]) -> Vec<u32> {
    let route = include_str!("../../kernels/opencl/route.h")
        .replace("#pragma once", "")
        .replace("#include \"common.h\"", "")
        .replace("(float2)(", "float2_of(");
    let source = include_str!("testdata/route.c").replace("#include \"route.h\"", &route);
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("route");
    let mut cc = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()));
    let options = [
        "-x",
        "c",
        "-O1",
        "-pthread",
        "-Dinline=static inline",
        "-",
        "-lm",
        "-o",
    ];
    fed(cc.args(options).arg(&program), source.as_bytes());
    let tokens = tokens.iter().flat_map(|(score, logits)| {
        let logits = logits.iter().map(|logit| logit.to_bits());
        iter::once(u32::try_from(score.number()).unwrap()).chain(logits)
    });
    let input: Vec<u8> = tokens.flat_map(u32::to_ne_bytes).collect();
    let picked = String::from_utf8(fed(&mut Command::new(&program), &input)).unwrap();
    picked.lines().map(|id| id.parse().unwrap()).collect()
}

/// What `command` prints for `input`.
#[cfg(feature = "arc")]
fn fed(command: &mut Command, input: &[u8]) -> Vec<u8> {
    let mut child = (command.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()).unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{command:?}");
    output.stdout
}

/// OpenCL's route picks experts whatever a read that gave up left as logits: a NaN ranks below every
/// number, and equals go to the lower index.
#[cfg(feature = "arc")]
#[test]
fn opencl_routes_nan_logits_to_experts() {
    let level = |e: u32| f32::from(i8::try_from(e * 37 % 64).unwrap()) / 8.0 - 4.0;
    let numbers: Vec<f32> = (0..256).map(level).collect();
    let nan_among = |every: usize| {
        let logits = numbers.iter().enumerate();
        logits
            .map(|(e, &l)| if e.is_multiple_of(every) { f32::NAN } else { l })
            .collect()
    };
    let scores = [
        Score::SqrtSoftplus,
        Score::Softmax,
        Score::Sigmoid(Biased::Score),
        Score::Sigmoid(Biased::Logit),
    ];
    let rows = [numbers.clone(), nan_among(3), nan_among(1)];
    let tokens: Vec<(Score, Vec<f32>)> = (scores.into_iter())
        .flat_map(|score| rows.iter().map(move |logits| (score, logits.clone())))
        .collect();
    let want = tokens.iter().flat_map(|(_, logits)| {
        let ranked = |e: &u32| logits[*e as usize].max(f32::MIN);
        let mut order: Vec<u32> = (0..256).collect();
        order.sort_by(|a, b| ranked(b).total_cmp(&ranked(a)).then(a.cmp(b)));
        order.truncate(8);
        order
    });
    assert_eq!(picked_on_host(&tokens), want.collect::<Vec<_>>());
}

proptest! {
    /// Routes pick the experts of the highest scores, a tie to the lower index, at any count of
    /// experts a block takes.
    #[test]
    fn routes_pick_the_highest_lower_index_first(
        architecture in architecture(),
        experts in select(vec![64_usize, 96, 256, 384]),
        (tokens, levels) in (1_usize..6).prop_flat_map(|tokens| (Just(tokens), vec(-3_i8..3, tokens * 384))),
        used in 1_usize..9,
        score in select(vec![
            Score::SqrtSoftplus,
            Score::Softmax,
            Score::Sigmoid(Biased::Score),
            Score::Sigmoid(Biased::Logit),
        ]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let logits: Vec<f32> = levels[..tokens * experts].iter().map(|&l| f32::from(l)).collect();
        let (on_gpu, bias) = (gpu.upload(&logits).unwrap(), gpu.upload(&vec![0.0; experts]).unwrap());
        let (ids, _) = kernels.route(&on_gpu, (&bias, None), used, true, 1.0, score).unwrap();
        let mut want = Vec::new();
        for row in logits.chunks_exact(experts) {
            let mut order: Vec<u32> = (0..u32::try_from(experts).unwrap()).collect();
            order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            want.extend_from_slice(&order[..used]);
        }
        prop_assert_eq!(gpu.download(&ids).unwrap(), want);
    }

    /// Each row of a part of a buffer takes its bias to the host's bits; its likeliest token is
    /// the host's greedy pick, with its share of the softmax over the finite logits as its chance;
    /// the rest of the buffer stays. Few values make ties, peaks put the largest anywhere.
    #[test]
    fn rows_take_their_bias_and_give_their_likeliest_tokens(
        architecture in architecture(),
        rows in 1_usize..4,
        (mut logits, bias, peaks) in select(vec![1_usize, 255, 1000, 4099, 20_000, 100_000])
            .prop_flat_map(|n| {
                let few = |of: [Vec<f32>; 4]| {
                    select(of.to_vec()).prop_flat_map(move |of| vec(select(of), n))
                };
                let (nan, starved) = (f32::NAN, f32::NEG_INFINITY);
                let logits = [vec![starved, nan], vec![-0.0, 0.0], vec![-1.5, 0.25, 2.0, nan],
                    vec![-30.0, 1.0, 2.0, starved]];
                let biases = [vec![-0.0], vec![-0.0, 0.0], vec![-0.5, 0.25, 1.75], vec![3.0, starved]];
                (few(logits), option::of(few(biases)), vec((0..n, 0.0_f32..50.0), 0..4))
            }),
        (before, after) in (0_usize..300, 0_usize..300),
    ) {
        let kernels = kernels_of(architecture);
        let (gpu, n) = (kernels.gpu, logits.len());
        logits = logits.repeat(rows);
        for (row, &(at, peak)) in (0..rows).cycle().zip(&peaks) {
            logits[row * n + at] = peak;
        }
        let sum: Vec<f32> = match &bias {
            Some(bias) => (logits.iter().zip(bias.iter().cycle())).map(|(l, b)| l + b).collect(),
            None => logits.clone(),
        };
        let around = |row: &[f32]| [vec![7.0; before], row.to_vec(), vec![-7.0; after]].concat();
        let on_gpu = || gpu.upload(&around(&logits)).unwrap();
        let bias = bias.map(|bias| gpu.upload(&bias).unwrap());
        let (mut alone, mut chanced) = (on_gpu(), on_gpu());
        let within = before..before + logits.len();
        let mut view = alone.slice_mut(within.clone());
        let tokens = kernels.likeliest(&mut view, rows, bias.as_deref()).unwrap();
        let want: Vec<TokenId> = sum.chunks_exact(n).map(greedy).collect();
        prop_assert_eq!(&tokens, &want);
        let mut view = chanced.slice_mut(within);
        let got = kernels.likeliest_with_chances(&mut view, rows, bias.as_deref()).unwrap();
        // A GPU's sums of no number have other bits than the host's.
        let settled = |row: &[f32]| {
            bits(&row.iter().map(|v| if v.is_nan() { f32::NAN } else { *v }).collect::<Vec<_>>())
        };
        for after in [&alone, &chanced] {
            let after = gpu.download(after).unwrap();
            prop_assert!(settled(&after) == settled(&around(&sum)), "the logits after");
        }
        prop_assert_eq!(got.iter().map(|l| l.token).collect::<Vec<_>>(), want);
        for (row, got) in sum.chunks_exact(n).zip(&got) {
            let top = row[got.token.0 as usize];
            let total: f64 = (row.iter().filter(|l| **l > f32::NEG_INFINITY))
                .map(|l| f64::from(l - top).exp())
                .sum();
            #[expect(clippy::cast_possible_truncation, reason = "a chance fits in f32")]
            let chance = if total > 0.0 { (1.0 / total) as f32 } else { 0.0 };
            let off = (got.chance - chance).abs();
            prop_assert!(off <= 1e-4 * chance.max(1e-3), "{} against {chance}", got.chance);
        }
    }

    /// The ids that lead a part of the rough logits bring their rows along; the likeliest is the host's
    /// greedy pick by the exact logits of those and of the later ids, its chance over all the ids.
    #[test]
    fn candidates_bring_their_rows_and_the_likeliest_wins_by_its_exact_logit(
        architecture in architecture(),
        n in select(vec![1_usize, 200, 4096, 4099, 32_768]),
        (later, room) in (0_usize..300, 0_usize..3),
        half in any::<bool>(),
        values in select(vec![
            vec![f32::NEG_INFINITY, f32::NAN],
            vec![0.0, f32::NEG_INFINITY],
            vec![-30.0, -1.5, 0.25, f32::NAN],
            (0..2000_u16).map(|v| f32::from(v) / 100.0 - 25.0).collect(),
        ]),
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut random = StdRng::seed_from_u64(seed);
        let mut drawn = |n| -> Vec<f32> {
            (0..n).map(|_| values[random.random_range(0..values.len())]).collect()
        };
        let (rough, exact, after) = (drawn(n), drawn(n), drawn(later));
        // A row's bytes tell whose it is; one of three f16 is no whole count of 32-bit words.
        let (kind, cols) = if half { (NumberFormat::F16, 3) } else { (NumberFormat::F32, 9) };
        let width = cols * if half { 2 } else { 4 };
        let of_row = |row: usize| u32::try_from(row).unwrap().to_le_bytes();
        let bytes: Vec<u8> = (0..n * width).map(|at| of_row(at / width)[at % width % 4]).collect();
        let dims = [cols as u64, n as u64];
        let from = gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap()).unwrap();
        let mut to = gpu.gathered_rows(&from, &vec![0; room], candidates(n)).unwrap();
        let on_gpu = gpu.upload(&rough).unwrap();
        let keys = kernels.candidate_rows(&on_gpu, &from, &mut to).unwrap();

        let blocks = n.div_ceil(LIKELIEST_PART);
        let mut named = Vec::new();
        for block in 0..blocks {
            let own = |id: &usize| id / THREADS as usize % blocks == block;
            let mut ids: Vec<usize> = (0..n).filter(own).filter(|&id| rough[id] > f32::NEG_INFINITY).collect();
            ids.sort_by(|&a, &b| rough[b].partial_cmp(&rough[a]).unwrap().then(a.cmp(&b)));
            named.extend((0..CANDIDATES).map(|at| ids.get(at).copied()));
        }
        let got: Vec<Option<usize>> = (gpu.download(&keys).unwrap().into_iter())
            .map(|key| (key != 0).then(|| token(key).0 as usize))
            .collect();
        prop_assert_eq!(&got, &named);
        let rows = gpu.download_view(&to.bytes()).unwrap();
        for (row, id) in rows[room * width..].chunks_exact(width).zip(&named) {
            let id = id.unwrap_or(0);
            prop_assert_eq!(row, &bytes[id * width..][..width]);
        }

        let mut all = [&rough[..], &after[..]].concat();
        let mut leading = vec![f32::NEG_INFINITY; n];
        for &id in named.iter().flatten() {
            all[id] = exact[id];
            leading[id] = exact[id];
        }
        leading.extend(&after);
        let of_named = named.iter().map(|id| id.map_or(50.0, |id| exact[id]));
        let exact: Vec<f32> = after.iter().copied().chain(of_named).collect();
        let exact = gpu.upload(&exact).unwrap();
        let got = kernels.likeliest_candidate(&on_gpu, &keys, &exact).unwrap();
        prop_assert_eq!(got.token, greedy(&leading));
        let top = leading[got.token.0 as usize];
        let total: f64 = (all.iter().filter(|logit| **logit > f32::NEG_INFINITY))
            .map(|logit| f64::from(logit - top).exp())
            .sum();
        #[expect(clippy::cast_possible_truncation, reason = "a chance fits in f32")]
        let chance = if top > f32::NEG_INFINITY { (1.0 / total) as f32 } else { 0.0 };
        let off = (got.chance - chance).abs();
        prop_assert!(off <= 1e-4 * chance.max(1e-3), "{} against {chance}", got.chance);
    }

    /// Each row comes to the host as far as it is needed: the logits that the host's scans find, however
    /// many are equal. Few values make ties, peaks put the largest anywhere. Only a greedy pick meets
    /// both zeros in a row, which are alike to it.
    #[test]
    fn rows_come_to_the_host_as_far_as_they_are_needed(
        architecture in architecture(),
        rows in select(vec![1_usize, 2, 4]),
        n in select(vec![1_usize, 200, 4096, 4099, 20_000]),
        zero in select(vec![-0.0_f32, 0.0]),
        values in select(vec![
            vec![f32::NEG_INFINITY, f32::NAN],
            vec![0.0, f32::NEG_INFINITY],
            vec![-1e-42, 0.0, 1e-42],
            vec![-30.0, -1.5, 0.25, f32::NAN],
            (0..2000_u16).map(|v| f32::from(v) / 100.0 - 25.0).collect(),
        ]),
        peaks in vec((any::<Index>(), prop_oneof![9 => 0.5_f32..50.0, 1 => Just(f32::INFINITY)]), 0..40),
        needs in prop_oneof![
            1 => Just(Needs::All),
            2 => Just(Needs::Greedy),
            4 => (1..=130_usize).prop_map(Needs::Likeliest),
            1 => Just(Needs::Likeliest(300_000)),
        ],
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let mut random = StdRng::seed_from_u64(seed);
        let mut all: Vec<f32> = (0..rows * n)
            .map(|_| match values[random.random_range(0..values.len())] {
                0.0 if needs == Needs::Greedy && random.random() => -zero,
                0.0 => zero,
                value => value,
            })
            .collect();
        for (row, (at, peak)) in (0..rows).cycle().zip(&peaks) {
            all[row * n + at.index(n)] = *peak;
        }
        let on_gpu = kernels.gpu.upload(&all).unwrap();
        let got = kernels.queue_logits(&on_gpu, rows, needs).unwrap().read().unwrap();
        prop_assert_eq!(got.len(), rows);
        for (row, got) in all.chunks_exact(n).zip(got) {
            let sent = matches!(needs, Needs::Likeliest(most) if most > n.min(128));
            let want = needed(row, if sent { Needs::All } else { needs });
            if let (Logits::All(got), Logits::All(want)) = (&got, &want) {
                prop_assert!(bits(got) == bits(want));
            } else {
                prop_assert_eq!(&got, &want, "{:?}", needs);
            }
        }
    }

    /// Each stream takes its token's value as far as it matches its key, as on the host, whichever
    /// way the two are weighed and however the keys and values lie; apart, the gated values come
    /// with those normed for what reads them.
    #[test]
    fn streams_take_their_ngrams_value_as_far_as_they_match(
        architecture in architecture(),
        (tokens, copies, dim) in (1_usize..6, 1_usize..5, select(vec![1_usize, 31, 256, 700])),
        (key_gap, value_gap) in (0_usize..40, 0_usize..40),
        normed in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut drawn = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.random_range(-2.0..2.0)).collect()
        };
        let width = copies * dim;
        let (key_stride, value_stride) = (width + key_gap, dim + value_gap);
        let (keys, values) = (drawn(tokens * key_stride), drawn(tokens * value_stride));
        let (streams, norm) = (drawn(tokens * width), drawn(width));
        let (weight, key_weight, scale) = (drawn(width), drawn(width), 0.125);
        let (mut added, mut gated, mut scaled) = (streams.clone(), Vec::new(), Vec::new());
        for (i, stream) in added.chunks_exact_mut(dim).enumerate() {
            let (token, at) = (i / copies, i % copies * dim);
            let key = &keys[token * key_stride + at..][..dim];
            let by = |x: &[f32], weight: &[f32]| {
                let mut out = vec![0.0; dim];
                rms_norm(x, weight, 1e-6, &mut out);
                out
            };
            let ones = vec![1.0; dim];
            let key = by(key, if normed { &key_weight[at..][..dim] } else { &ones });
            let matched: f32 = by(stream, &weight[at..][..dim]).iter().zip(&key).map(|(s, k)| s * k).sum();
            let root = f32::from(u16::try_from(dim).unwrap()).sqrt();
            let similarity = matched * if normed { root.recip() } else { scale };
            let gate = sigmoid(similarity.abs().max(1e-6).sqrt().copysign(similarity));
            let value: Vec<f32> = values[token * value_stride..][..dim].iter().map(|v| v * gate).collect();
            stream.iter_mut().zip(&value).for_each(|(x, v)| *x += v);
            scaled.extend(by(&value, &norm[at..][..dim]));
            gated.extend(value);
        }
        let up = |values: &[f32]| gpu.upload(values).unwrap();
        let (keys, values, mut on_gpu) = (up(&keys), up(&values), up(&streams));
        let (weight, key_weight) = (up(&weight), up(&key_weight));
        let ngrams = Ngrams {
            keys: keys.slice(..),
            key_stride,
            values: values.slice(..),
            value_stride,
        };
        let by = if normed {
            Match::Normed { key: &key_weight, stream: &weight }
        } else {
            Match::Weighed { weight: &weight, scale }
        };
        let apart = kernels.gated_ngrams(&ngrams, by, &on_gpu, &up(&norm), copies, 1e-6).unwrap();
        kernels.add_ngrams(&ngrams, by, &mut on_gpu, copies, 1e-6).unwrap();
        // The gate's square root magnifies rounding where a stream barely matches its key.
        let [got_gated, got_scaled] = apart.map(|values| gpu.download(&values).unwrap());
        assert_close(&got_gated, &gated, 2e-3, "gated");
        assert_close(&got_scaled, &scaled, 2e-3, "scaled");
        assert_close(&gpu.download(&on_gpu).unwrap(), &added, 2e-3, "added");
    }
}
