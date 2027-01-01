use super::activation::Activation;
use super::fixture::{
    EXPERTS, Laid, MEMORY, both, cards, copies_on, decoded, drawn, drawn_as, drawn_hidden,
    layer_in, layer_of, on, read_dense,
};
use super::places::Settings;
use super::{
    ADDED, Choice, Copies, Expert, ExpertBonus, ExpertId, Inputs, KEPT_PICKS, KEPT_PRODUCTS, List,
    Moe, Outputs, PRODUCTS, Pick, Picked, PickedIn, Picking, Picks, Router, Routes, RowChunks,
    Spread, Steps, Sums, added_at_once, adds_of, by_expert, each_pick, pass_beside, picked_of,
    picks_at_once, runs_of, sqrt_softplus, together_on, token_bytes,
};
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::load::Loader;
use crate::experts::limits::{DECODED, PREFETCH_TOKENS, SPARE, STEP_TOKENS};
use crate::experts::pictured::Pictured;
use crate::experts::placement::Seat;
use crate::gpu::{Each, Formed, Forms, Gpu, GpuError, Slice, Tokens, architecture};
use crate::matrix::{Matrix, Resident, Tasks};
use crate::model_files::{ModelFiles, NumberFormat};
use crate::ops::sigmoid;
use crate::pass::length::SLACK;
use crate::quant::WeightType;
use crate::quant::exl3::Bits;
use crate::quant::stq::Rate;
use crate::rows::{Biased, Lifted, RowKernels, Score};
use crate::threads::crew;
use crate::tokens::{TokenCount, TokenId};
use crate::weights::Weights;
use proptest::collection::{btree_set, vec};
use proptest::option;
use proptest::prelude::*;
use proptest::sample::{select, subsequence};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::BTreeSet;
use std::iter;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// The kernels on a GPU of each architecture.
static KERNELS: LazyLock<Each<RowKernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| RowKernels::new(gpu).unwrap()));

/// The tiny model.
static TINY: LazyLock<Reference> = LazyLock::new(|| Reference::open("tiny.gguf"));

/// The files of layers 64 wide with experts of floats, in int8 and some of either.
static LAYER_FILES: LazyLock<[&ModelFiles; 3]> = LazyLock::new(|| {
    let (floats, int8) = ([NumberFormat::BF16; 3], [NumberFormat::Q8_0; 3]);
    [
        drawn(26, 64, |_| floats),
        drawn(27, 64, |_| int8),
        drawn(28, 64, |e| [floats, int8][e % 2]),
    ]
});

/// The shared expert of `moe`.
fn shared_of<'m, 'a>(moe: &'m Moe<'a>) -> &'m Expert<'a> {
    moe.shared.as_ref().expect("a shared expert")
}

/// `count` values drawn evenly from -1 to 1.
fn evenly(count: usize, rng: &mut StdRng) -> Vec<f32> {
    (0..count).map(|_| rng.random_range(-1.0..1.0)).collect()
}

/// Layer `layer` of the tiny model on `cards`, or on the host without any, its experts where `seat`
/// says.
fn tiny_on(
    layer: usize,
    cards: impl IntoIterator<Item = &'static Gpu>,
    seat: impl Fn(usize) -> Seat,
) -> Laid<'static> {
    let moe = Loader::new(TINY.gguf(), TINY.config()).moe(layer).unwrap();
    Laid::new(TINY.gguf(), moe, cards, Settings::default(), seat)
}

/// The layer in `gguf`, whose tokens go to two experts each, on `cards` as [`tiny_on`].
fn drawn_on(
    gguf: &'static ModelFiles,
    cards: impl IntoIterator<Item = &'static Gpu>,
    seat: impl Fn(usize) -> Seat,
) -> Laid<'static> {
    activated_on(gguf, GATED, cards, seat)
}

/// As [`drawn_on`], the experts activated by `activation`.
fn activated_on(
    gguf: &'static ModelFiles,
    activation: Activation,
    cards: impl IntoIterator<Item = &'static Gpu>,
    seat: impl Fn(usize) -> Seat,
) -> Laid<'static> {
    let moe = layer_of(gguf, 2, activation);
    Laid::new(gguf, moe, cards, Settings::default(), seat)
}

/// Experts with a gate, unclamped.
const GATED: Activation = Activation::SwiGlu { limit: 0.0 };

/// Experts without one, whose drawn activations reach the bend of the clamp.
const SQUARED: Activation = Activation::SquaredRelu { limit: 0.2 };

/// The expert `id` of `moe` in memory of its own, for the host to run alone.
fn alone<'a>(moe: &Moe<'a>, id: ExpertId) -> Expert<'a> {
    let host = |matrix| Weights::Host(Resident::copy(matrix));
    Expert::new(moe.routed.file(id).map(host), moe.routed.activation(id))
}

/// The bits of `values`.
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// What a way for experts to lie is called, and the seat of each.
type Lie = (&'static str, fn(usize) -> Seat);

/// The ways experts lie among two cards and memory that a pass must run alike: all on the first
/// card; none on a card; on the first and in memory; on the second alone; on both cards; on all
/// three, some on the second card and in memory too.
const LIES: [Lie; 6] = [
    ("all on the first card", |_| on(0)),
    ("all in memory", |_| MEMORY),
    ("on the first card and in memory", |e| {
        [on(0), MEMORY, both(0)][e % 3]
    }),
    ("all on the second card", |_| on(1)),
    ("on both cards", |e| on(e % 2)),
    ("in every place", |e| [on(1), on(0), MEMORY, both(1)][e % 4]),
];

#[test]
fn the_loader_limits_routed_and_shared_experts_apart() {
    let mut config = TINY.config();
    let routed = config.layers[0].swiglu_limit;
    config.layers[0].shared_swiglu_limit = routed + 1.0;
    let moe = Loader::new(TINY.gguf(), config).moe(0).unwrap();
    for id in (0..moe.routed.count()).map(ExpertId) {
        let want = Activation::SwiGlu { limit: routed };
        assert_eq!(moe.routed.activation(id), want);
    }
    let want = Activation::SwiGlu {
        limit: routed + 1.0,
    };
    assert_eq!(shared_of(&moe).activation, want);
}

#[test]
fn routes_match_the_reference() {
    let reference = Reference::open("moe.gguf");
    for i in 0..TINY.config().layers.len() {
        let routes = tiny_on(i, [], |_| MEMORY).moe.router.route(
            &reference.floats(&format!("moe.{i}.input")),
            &Pictured::NONE,
        );
        let experts: Vec<ExpertId> = routes.iter().flatten().map(|c| c.expert).collect();
        let want: Vec<ExpertId> = reference
            .ints(&format!("moe.{i}.experts"))
            .into_iter()
            .map(|e| ExpertId(usize::try_from(e).unwrap()))
            .collect();
        assert_eq!(experts, want, "layer {i} experts");
        let weights: Vec<f32> = routes.iter().flatten().map(|c| c.weight).collect();
        let wanted = reference.floats(&format!("moe.{i}.weights"));
        assert_close(&weights, &wanted, 1e-6, "weights");
    }
}

#[test]
fn outputs_match_the_reference() {
    let reference = Reference::open("moe.gguf");
    for i in 0..TINY.config().layers.len() {
        let got = tiny_on(i, [], |_| MEMORY).run(&reference.floats(&format!("moe.{i}.input")));
        let want = reference.floats(&format!("moe.{i}.output"));
        assert_close(&got, &want, 2e-6, &format!("layer {i}"));
    }
}

/// On each architecture, a layer gives the reference's outputs wherever its experts lie, for a few
/// tokens, a chunk and each token alone.
#[test]
fn a_layer_gives_the_references_outputs_wherever_its_experts_lie() {
    let dim = TINY.config().dim;
    let reference = Reference::open("moe.gguf");
    for cards in cards() {
        for (i, (lie, seat)) in LIES.into_iter().enumerate() {
            let layer = tiny_on(i, cards, seat);
            let input = reference.floats(&format!("moe.{i}.input"));
            let want = reference.floats(&format!("moe.{i}.output"));
            let what = format!("layer {i} on {:?}, {lie}", cards[0]);
            assert_close(&layer.run(&input), &want, 2e-6, &what);
            let chunk = layer.run(&input.repeat(3));
            assert_close(&chunk, &want.repeat(3), 2e-6, &format!("{what}, a chunk"));
            for (input, want) in input.chunks_exact(dim).zip(want.chunks_exact(dim)) {
                assert_close(&layer.run(input), want, 2e-6, &format!("{what}, a token"));
            }
        }
    }
}

/// A layer whose router reads wider rows than its experts run gives the outputs of one whose router
/// reads the experts' rows and scores alike, wherever the experts lie.
#[test]
fn a_router_reads_rows_of_a_width_of_its_own() {
    let mut rng = StdRng::seed_from_u64(43);
    let (dim, beyond) = (128, 64);
    let file = drawn(43, dim, |_| [NumberFormat::Q8_0; 3]);
    let scores = file.tensor("router").unwrap();
    // Each row of scores, then zeros for the floats past the experts' width.
    let padded = |row: &[u8]| [row, &vec![0; beyond * 4]].concat();
    let wide: Vec<u8> = (scores.mapped().unwrap().chunks_exact(dim * 4))
        .flat_map(padded)
        .collect();
    let dims = [(dim + beyond) as u64, EXPERTS as u64];
    let wide = Matrix::new(NumberFormat::F32, &dims, wide.leak()).unwrap();
    for tokens in [1, 3, 40] {
        let x = evenly(tokens * dim, &mut rng);
        let by: Vec<f32> = (x.chunks_exact(dim))
            .flat_map(|row| [row, &evenly(beyond, &mut rng)].concat())
            .collect();
        for (what, seat) in LIES {
            for cards in cards() {
                let want = drawn_on(file, cards, seat).run(&x);
                let mut moe = layer_in(file, 2, 0.0);
                *moe.router_mut() = Weights::Mapped(wide);
                let layer = Laid::new(file, moe, cards, Settings::default(), seat);
                let what = format!("{tokens} tokens on {:?}, {what}", cards[0]);
                assert_close(&layer.run_by(&by, &x), &want, 1e-5, &what);
            }
        }
    }
}

/// On each architecture, the picks that the GPU runs by itself are the rows it gives them with the
/// whole layer there, bit for bit, where it holds their experts; the others' sum is in the row of
/// the token's first, and all of them together are the routed experts' outputs: within the order of
/// the sum on the cards, and where the host runs some within its own rounding to int8.
#[test]
fn picks_the_gpu_runs_by_itself_leave_gaps_for_experts_elsewhere() {
    let mut rng = StdRng::seed_from_u64(41);
    let (dim, used) = (256, 4);
    let files = [NumberFormat::Q8_0, NumberFormat::IQ1_M].map(|kind| drawn(42, dim, |_| [kind; 3]));
    let layers = [(files[0], GATED), (files[1], GATED), (files[1], SQUARED)];
    for ((file, activation), cards) in layers
        .into_iter()
        .flat_map(|layer| iter::repeat(layer).zip(cards()))
    {
        let laid = |seat: fn(usize) -> Seat| {
            let moe = layer_of(file, used, activation);
            Laid::new(file, moe, cards, Settings::default(), seat)
        };
        let whole = laid(LIES[0].1);
        for (lie, seat) in LIES {
            let here = |id: u32| seat(id as usize).card == Some(0);
            let hosted = (0..EXPERTS).any(|id| seat(id).card.is_none());
            let bound = if hosted { 0.03 } else { 1e-6 };
            for tokens in [1, 2, STEP_TOKENS] {
                let layer = laid(seat);
                let what = format!("{lie}, {tokens} tokens on {:?}", cards[0]);
                let x = evenly(tokens * dim, &mut rng);
                let got = layer.picked(&x);
                if !(0..8).any(here) {
                    assert!(got.is_none(), "{what}: the host picks");
                    continue;
                }
                let (ids, got) = got.expect("picks on the GPU");
                let (same, want) = whole.picked(&x).expect("picks on the GPU");
                assert_eq!(ids, same, "{what}");
                let rows = |products: &[f32]| -> Vec<Vec<f32>> {
                    products.chunks_exact(dim).map(<[f32]>::to_vec).collect()
                };
                let (got, want) = (rows(&got), rows(&want));
                for (p, id) in ids.iter().enumerate().filter(|(_, id)| here(**id)) {
                    assert_eq!(bits(&got[p]), bits(&want[p]), "{what}, pick {p} of {id}");
                }
                for token in 0..tokens {
                    let sum = |rows: &[Vec<f32>]| -> Vec<f32> {
                        let rows = &rows[token * used..(token + 1) * used];
                        (0..dim)
                            .map(|i| rows.iter().map(|row| row[i]).sum())
                            .collect()
                    };
                    let off = off_by(&sum(&got), &sum(&want));
                    assert!(off <= bound, "{what}, token {token} off by {off}");
                }
            }
        }
    }
}

/// A router that scores by softmax picks on the host the experts it picks on the GPU, each weighed
/// by its share of all the experts' scores.
#[test]
fn softmax_routes_are_the_gpus() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let mut rng = StdRng::seed_from_u64(17);
        let (experts, used) = (256, 8);
        let project = Matrix::new(NumberFormat::F32, &[1, 256], &[0; 4 * 256]).unwrap();
        let picking = Picking {
            score: Score::Softmax,
            used,
            scale: 1.0,
            normalize: false,
        };
        let project = Weights::Host(Resident::copy(project));
        let router = Router::new(project, vec![0.0; experts], picking);
        let logits: Vec<f32> = (0..3 * experts)
            .map(|_| rng.random_range(-12.0..12.0))
            .collect();
        let want = router.routes(&logits, &Pictured::NONE);
        let got = (router.routes_on_gpu(kernels, &gpu.upload(&logits).unwrap(), &Pictured::NONE))
            .and_then(|routes| choices(&routes))
            .unwrap();
        for ((got, want), logits) in got.iter().zip(&want).zip(logits.chunks_exact(experts)) {
            assert_eq!(ids(got), ids(want));
            let total: f64 = logits.iter().map(|l| f64::from(*l).exp()).sum();
            for (got, want) in got.iter().zip(want) {
                let share = f64::from(logits[want.expert.0]).exp() / total;
                assert!((f64::from(got.weight) - share).abs() < 1e-6);
                assert!((f64::from(want.weight) - share).abs() < 1e-6);
            }
        }
    }
}

/// On each architecture, experts without a shared one add their outputs to the output they are
/// given, a token's, a few tokens' and a chunk's, wherever they lie.
#[test]
fn experts_add_to_the_output_they_are_given() {
    let mut rng = StdRng::seed_from_u64(23);
    let file = drawn(5, 128, |_| [NumberFormat::Q8_0; 3]);
    for cards in cards() {
        let kernels = RowKernels::new(cards[0]).unwrap();
        for (lie, seat) in LIES {
            for tokens in [1, 3, 40] {
                // Both run alike: places that timed nothing yet share experts between card and host by their tokens.
                let with = drawn_on(file, cards, seat);
                let mut without = drawn_on(file, cards, seat);
                let shared = without.moe.shared.take().unwrap();
                let x = evenly(tokens * 128, &mut rng);
                let want = with.run(&x);
                let x = cards[0].upload(&x).unwrap();
                let (moe, places) = (&without.moe, &without.places);
                let mut held = places.pass(Some(cards[0]), 0..1, tokens, None).unwrap();
                let mut early = held.start(moe, (&x).into(), (&x).into()).unwrap();
                early.add_to(shared.alone_on_gpu(&kernels, (&x).into()).unwrap());
                let got = held.finish(moe, (&x).into(), early).unwrap();
                held.end().unwrap();
                let got = cards[0].download(&got).unwrap();
                assert_eq!(bits(&got), bits(&want), "{lie}, {tokens} tokens");
            }
        }
    }
}

proptest! {
    /// The picks that a card runs at once beside its tokens' rows fit in what it leaves free of experts, and one
    /// more would not.
    #[test]
    fn picks_run_at_once_as_far_as_the_spare_memory_goes(
        tokens in 1..16_384_usize,
        dim in (1..96_usize).prop_map(|n| 64 * n),
        hidden in (1..64_usize).prop_map(|n| 64 * n),
        in_stq in any::<bool>(),
    ) {
        let most = picks_at_once(tokens, (dim, hidden), in_stq);
        let rows = tokens * 3 * dim * size_of::<f32>();
        let takes = |picks| SLACK.0 + rows + picks * token_bytes(dim, hidden, 1, in_stq);
        prop_assert!(most == 0 || takes(most) <= SPARE.0);
        prop_assert!(takes(most + 1) > SPARE.0);
    }

    /// What a card keeps free beside its loan holds the rows of a pass and every pick of it, all at once.
    #[test]
    fn a_pass_beside_a_loan_has_room_for_all_its_picks(
        tokens in 1..PREFETCH_TOKENS,
        dim in (1..96_usize).prop_map(|n| 64 * n),
        hidden in (1..64_usize).prop_map(|n| 64 * n),
        used in 1..16_usize,
        in_stq in any::<bool>(),
    ) {
        let beside = pass_beside(tokens, (dim, hidden), used, in_stq);
        let rows = tokens * 3 * dim * size_of::<f32>();
        let picks = tokens * used;
        prop_assert!(SLACK.0 + rows + picks * token_bytes(dim, hidden, 1, in_stq) <= beside.0);
        prop_assert!(beside <= pass_beside(PREFETCH_TOKENS - 1, (dim, hidden), used, in_stq));
    }

    /// Runs of experts hold every expert's picks once, in order, each as many as may run at once: an expert that
    /// more tokens picked runs alone.
    #[test]
    fn runs_of_experts_hold_as_many_picks_as_may_run_at_once(
        picked in vec(1..9_usize, 0..20),
        most in 0..20_usize,
    ) {
        let picks = |(id, &count): (usize, &usize)| -> Vec<Pick> {
            (0..count).map(|token| (ExpertId(id), token, 1.0)).collect()
        };
        let picks: Vec<Vec<Pick>> = picked.iter().enumerate().map(picks).collect();
        let groups: Vec<&[Pick]> = picks.iter().map(Vec::as_slice).collect();
        let runs: Vec<&[&[Pick]]> = runs_of(&groups, most).collect();
        prop_assert_eq!(&runs.concat(), &groups);
        let count = |run: &[&[Pick]]| run.iter().map(|group| group.len()).sum::<usize>();
        prop_assert!(runs.iter().all(|run| run.len() == 1 || count(run) <= most));
        for pair in runs.windows(2) {
            prop_assert!(count(pair[0]) + pair[1][0].len() > most);
        }
    }
}

/// Grouped experts of a type the GPU multiplies a whole block at a time in int8 give the outputs
/// of their decoded matrices on the host, within the rounding of their tokens to int8: 2% of the
/// outputs' norm, where losing one token's outputs of the 40 leaves them 16% off.
#[test]
fn grouped_experts_in_int8_give_the_outputs_of_their_decoded_matrices() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        assert!(!gpu.halves(WeightType::IQ1_M), "IQ1_M multiplies in int8");
        let mut rng = StdRng::seed_from_u64(10);
        let (dim, tokens) = (256, 40);
        let x = evenly(tokens * dim, &mut rng);
        let kinds = |_| [NumberFormat::IQ1_M; 3];
        let exact = drawn_on(drawn_as(11, dim, kinds, decoded), [], |_| MEMORY);
        let layer = drawn_on(drawn(11, dim, kinds), [gpu], |_| on(0));
        // The routed experts' share: the outputs less the shared expert's, which runs alone.
        let mut shared = vec![0.0; x.len()];
        shared_of(&exact.moe).apply(&x, &vec![1.0; tokens], &mut shared);
        let want: Vec<f32> = exact
            .run(&x)
            .iter()
            .zip(&shared)
            .map(|(w, s)| w - s)
            .collect();
        let input = gpu.upload(&x).unwrap();
        let shared = (shared_of(&layer.moe).alone_on_gpu(kernels, (&input).into())).unwrap();
        let shared = gpu.download(&shared).unwrap();
        let got: Vec<f32> = layer
            .run(&x)
            .iter()
            .zip(&shared)
            .map(|(g, s)| g - s)
            .collect();
        let off = off_by(&got, &want);
        assert!(off <= 0.02, "routed experts off by {off} of their norm");
    }
}

/// How far `got` is from `want`, as a share of `want`'s norm.
fn off_by(got: &[f32], want: &[f32]) -> f64 {
    let norm = |values: &mut dyn Iterator<Item = f32>| {
        values.map(|v| f64::from(v).powi(2)).sum::<f64>().sqrt()
    };
    norm(&mut got.iter().zip(want).map(|(g, w)| g - w)) / norm(&mut want.iter().copied())
}

/// Types whose matrices round tokens to int8 plain and rotated, mixed among experts and within one.
fn of_both_roundings(expert: usize) -> [NumberFormat; 3] {
    let (one, two, three) = (
        NumberFormat::IQ1_M,
        NumberFormat::S2_E8P,
        NumberFormat::S3_K,
    );
    [[one; 3], [two, two, three], [NumberFormat::MXFP4, two, one]][expert % 3]
}

/// On each architecture, experts of any types and of a width that the int8 kernels leave columns of
/// give the outputs of their decoded matrices on the host for a token, a few, a chunk and a prompt whose
/// experts take tiles of 128 tokens, wherever they lie, within the rounding of their activations to int8.
#[test]
fn experts_of_any_type_and_width_give_the_hosts_outputs() {
    let mut rng = StdRng::seed_from_u64(13);
    let types = |e: usize| [[NumberFormat::Q8_0, NumberFormat::F32, NumberFormat::BF16][e % 3]; 3];
    let kinds: [fn(usize) -> [NumberFormat; 3]; 3] =
        [|_| [NumberFormat::Q8_0; 3], types, of_both_roundings];
    for (dim, kinds, activation) in [
        (160, kinds[0], GATED),
        (128, kinds[1], GATED),
        (128, kinds[1], SQUARED),
        (256, kinds[2], GATED),
        (256, kinds[2], SQUARED),
    ] {
        let (file, exact) = (drawn(14, dim, kinds), drawn_as(14, dim, kinds, decoded));
        let host = activated_on(exact, activation, [], |_| MEMORY);
        let each = [1, 3, 40, 240].map(|tokens| evenly(tokens * dim, &mut rng));
        let each = each.map(|x| (host.run(&x), x));
        for cards in cards() {
            for (lie, seat) in LIES {
                let layer = activated_on(file, activation, cards, seat);
                for (want, x) in &each {
                    let off = off_by(&layer.run(x), want);
                    let tokens = x.len() / dim;
                    let on = cards[0];
                    assert!(
                        off <= 0.02,
                        "{tokens} tokens off by {off} of their norm, {lie}, on {on:?}"
                    );
                }
            }
        }
    }
}

/// A layer whose experts the GPU holds copies of, its router and shared expert there too.
struct Copied {
    moe: Moe<'static>,
    copies: Copies<'static>,
}

impl Copied {
    /// The layer in `gguf`, with copies of the experts `there` names.
    fn new(gpu: &'static Gpu, gguf: &'static ModelFiles, there: impl Fn(usize) -> bool) -> Self {
        Self::activated(gpu, gguf, GATED, there)
    }

    /// As [`Copied::new`], the experts activated by `activation`.
    fn activated(
        gpu: &'static Gpu,
        gguf: &'static ModelFiles,
        activation: Activation,
        there: impl Fn(usize) -> bool,
    ) -> Self {
        let mut moe = layer_of(gguf, 2, activation);
        read_dense(&mut moe, Some(gpu));
        let copies = copies_on(&moe, gpu, there);
        Self { moe, copies }
    }

    /// The bits of `start` plus the weighted outputs of the experts of `groups` for the single token
    /// `x`: the experts run together, and each alone.
    fn together_and_alone(
        &self,
        kernels: &RowKernels<'static>,
        x: &[f32],
        start: &[f32],
        groups: &[&[Pick]],
    ) -> [Vec<u32>; 2] {
        let gpu = kernels.gpu;
        let x = gpu.upload(x).unwrap();
        let on = |id: ExpertId| self.copies.get(id);
        let mut together = Outputs::of(gpu.upload(start).unwrap());
        (self.moe)
            .single_grouped_on_gpu(kernels, (&x).into(), groups, on, &mut together)
            .unwrap();
        let mut alone = gpu.upload(start).unwrap();
        (self.moe)
            .each_on_gpu(kernels, &x, groups, on, &mut alone)
            .unwrap();
        [together.rows, alone].map(|out| bits(&gpu.download(&out).unwrap()))
    }
}

/// Each token's choices of `routes`, once they are on the host.
fn choices(routes: &Routes) -> Result<Vec<Vec<Choice>>, GpuError> {
    let picks: Vec<Pick> = routes.picks()?.collect();
    let choice = |&(expert, _, weight): &Pick| Choice { expert, weight };
    let tokens = picks.chunk_by(|a, b| a.1 == b.1);
    Ok(tokens.map(|its| its.iter().map(choice).collect()).collect())
}

/// Every token's picks of `routes`, of experts with ids below `experts`, by expert.
fn picks(routes: &[Vec<Choice>], experts: usize) -> List<Pick> {
    by_expert(each_pick(routes), experts)
}

/// A single token's picks of the experts of `picked` with their weights.
fn token_picks(picked: &[(usize, f32)]) -> Vec<Pick> {
    (picked.iter())
        .map(|&(e, weight)| (ExpertId(e), 0, weight))
        .collect()
}

/// A single token's experts on the GPU run together and add the floats each adds alone, with
/// matrices of one type, with a type for each step and with a type for each expert; beside one of
/// them that is not there they run alone.
#[test]
fn a_single_tokens_experts_together_add_the_floats_of_each_alone() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let mut rng = StdRng::seed_from_u64(16);
        let steps = |_| [NumberFormat::Q8_0, NumberFormat::Q8_0, NumberFormat::IQ1_M];
        let each = |e| [[NumberFormat::Q8_0, NumberFormat::IQ1_M, NumberFormat::IQ3_S][e % 3]; 3];
        let files = [
            (drawn(17, 128, |_| [NumberFormat::Q8_0; 3]), GATED),
            (drawn(17, 256, |_| [NumberFormat::IQ1_M; 3]), GATED),
            (drawn(17, 256, steps), GATED),
            (drawn(17, 256, each), GATED),
            (drawn(17, 256, each), SQUARED),
            (drawn(17, 256, of_both_roundings), GATED),
            (drawn(17, 256, of_both_roundings), SQUARED),
        ];
        let picks = token_picks(&[(0, 0.7), (2, 0.4), (3, 1.1), (7, 0.2)]);
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        for (l, (file, activation)) in files.into_iter().enumerate() {
            let layer = Copied::activated(gpu, file, activation, |e| e != 1);
            let dim = layer.moe.width();
            let [x, start] = [(); 2].map(|()| evenly(dim, &mut rng));
            let on = |id: ExpertId| layer.copies.get(id);
            assert!(together_on(gpu, &groups, on), "layer {l}");
            let [together, alone] = layer.together_and_alone(kernels, &x, &start, &groups);
            assert_eq!(together, alone, "layer {l}");
            let beside = token_picks(&[(0, 0.7), (1, 0.4)]);
            let beside: Vec<&[Pick]> = beside.chunk_by(|a, b| a.0 == b.0).collect();
            assert!(!together_on(gpu, &beside, on), "an expert off the GPU");
        }
    }
}

/// A few tokens' shared expert, its gate and up in one launch over the tokens' int8 rows, and the
/// routed experts reading those rows give the floats each gives with roundings of its own; a
/// shared expert whose gate and up differ in type gives those of its matrices one by one.
#[test]
fn a_few_tokens_experts_share_their_rounding_as_with_their_own() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let mut rng = StdRng::seed_from_u64(21);
        let bits = |out: &Slice<f32>| bits(&gpu.download(out).unwrap());
        for (kind, activation) in [
            (NumberFormat::Q8_0, GATED),
            (NumberFormat::IQ1_M, GATED),
            (NumberFormat::IQ1_M, SQUARED),
            (NumberFormat::S3_K, GATED),
            (NumberFormat::NVFP4, GATED),
        ] {
            let file = drawn(22, 256, |_| [kind; 3]);
            let Copied { moe, copies } = Copied::activated(gpu, file, activation, |_| true);
            assert!(shared_of(&moe).few_matrices(gpu, 3).is_some(), "{kind:?}");
            let dim = moe.width();
            let on = |id: ExpertId| copies.get(id);
            for tokens in [1, 3] {
                let x = gpu.upload(&evenly(tokens * dim, &mut rng)).unwrap();
                let rounded = gpu.rounded_to_int8(&x, dim).unwrap();
                let (with_rows, alone) = (Tokens::Rounded(&x, &rounded), Tokens::Floats(&x));
                let shared = |x| bits(&shared_of(&moe).alone_on_gpu(kernels, x).unwrap());
                assert_eq!(
                    shared(with_rows),
                    shared(alone),
                    "{kind:?} shared, {tokens}"
                );
                let picks = [
                    (1, 0, 0.6),
                    (1, 2, 0.2),
                    (4, 1, 0.9),
                    (4, 0, 0.1),
                    (5, 0, 0.3),
                ];
                let picks: Vec<Pick> = (picks.into_iter())
                    .filter(|&(_, token, _)| token < tokens)
                    .map(|(id, token, weight)| (ExpertId(id), token, weight))
                    .collect();
                let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
                let routed = |x: Tokens| {
                    let mut out = Outputs::of(gpu.zeros(tokens * dim).unwrap());
                    if tokens == 1 {
                        moe.single_grouped_on_gpu(kernels, x, &groups, on, &mut out)
                    } else {
                        moe.grouped_on_gpu(kernels, x, &groups, 5, on, &mut out)
                    }
                    .unwrap();
                    bits(&out.rows)
                };
                assert_eq!(
                    routed(with_rows),
                    routed(alone),
                    "{kind:?} routed, {tokens}"
                );
            }
        }
        let kinds = |e: usize| match e {
            EXPERTS => [NumberFormat::Q8_0, NumberFormat::IQ1_M, NumberFormat::Q8_0],
            _ => [NumberFormat::Q8_0; 3],
        };
        let mixed = Copied::new(gpu, drawn(23, 256, kinds), |_| false).moe;
        let x = gpu.upload(&evenly(3 * mixed.width(), &mut rng)).unwrap();
        let ones = kernels.ones(3).unwrap();
        let (shared, x) = (shared_of(&mixed), Tokens::Floats(&x));
        let alone = shared.apply_on_gpu(kernels, x, &ones.slice(..3)).unwrap();
        let together = shared.alone_on_gpu(kernels, x).unwrap();
        assert_eq!(bits(&together), bits(&alone), "mixed types");
    }
}

/// Which of some tokens are a picture's, by `is`.
fn pictured(is: impl Iterator<Item = bool>) -> Pictured {
    let tokens: Vec<TokenId> = is.map(|is| TokenId(u32::from(is))).collect();
    Pictured::among(&tokens, Some(TokenId(1)))
}

/// The GPU picks the host's experts, however many there are and a token uses, weighed to within the
/// rounding of `exp`, a picture's tokens by a bias of their own.
#[test]
fn routes_on_the_gpu_are_the_hosts() {
    let mut rng = StdRng::seed_from_u64(18);
    let (on_score, on_logit) = (Score::Sigmoid(Biased::Score), Score::Sigmoid(Biased::Logit));
    for (experts, used, normalize, score) in [
        (6, 3, true, Score::SqrtSoftplus),
        (8, 2, false, Score::SqrtSoftplus),
        (128, 8, true, Score::SqrtSoftplus),
        (384, 6, true, Score::SqrtSoftplus),
        (512, 10, true, on_score),
        (512, 10, true, on_logit),
    ] {
        let (bias, of_pictures) = (evenly(experts, &mut rng), evenly(experts, &mut rng));
        let logits: Vec<f32> = (0..37 * experts)
            .map(|_| rng.random_range(-10.0..10.0))
            .collect();
        let pictured = pictured((0..37).map(|token| (4..30).contains(&token) || token == 36));
        for kernels in KERNELS.each() {
            // A router keeps its bias on the GPU it routes on.
            let router = scoring(score, bias.clone(), used, normalize);
            let router = router.with_pictures(of_pictures.clone());
            let want = router.routes(&logits, &pictured);
            let logits = kernels.gpu.upload(&logits).unwrap();
            let got = (router.routes_on_gpu(kernels, &logits, &pictured))
                .and_then(|routes| choices(&routes))
                .unwrap();
            for (token, (got, want)) in got.iter().zip(&want).enumerate() {
                let what = format!("{used} of {experts} by {score:?}, token {token}");
                assert_eq!(ids(got), ids(want), "{what}");
                let weights =
                    |choices: &[Choice]| choices.iter().map(|c| c.weight).collect::<Vec<_>>();
                assert_close(&weights(got), &weights(want), 1e-6, &what);
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]

    /// Many tokens' routes from logits in f16 are those from their logits in f32 to the bit, with tokens
    /// that f16 holds roughly, well and not at all, experts that tie, tokens given in f16 too, and a picture's
    /// among them.
    #[test]
    fn many_tokens_route_from_f16_logits_as_from_f32_ones(
        kind in prop_oneof![5 => Just(NumberFormat::BF16), 1 => Just(NumberFormat::F32)],
        experts in select(vec![96_usize, 160, 384, 512]),
        cols in select(vec![128_usize, 1024, 3072]),
        used in 1_usize..=16,
        normalize in any::<bool>(),
        score in select(vec![
            Score::SqrtSoftplus,
            Score::Sigmoid(Biased::Score),
            Score::Sigmoid(Biased::Logit),
        ]),
        biased in any::<bool>(),
        shown in option::of((0_usize..1030, 1_usize..1030)),
        seed in any::<u64>(),
    ) {
        const TOKENS: usize = 1030;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut rows = crate::quant::fixture::drawn(kind, experts, cols, &mut rng);
        let row = rows.len() / experts;
        for expert in (5..experts).step_by(5) {
            rows.copy_within((expert - 1) * row..expert * row, expert * row);
        }
        let matrix = Matrix::new(kind, &[cols as u64, experts as u64], &rows).unwrap();
        let mut x = evenly(TOKENS * cols, &mut rng);
        for (token, x) in x.chunks_exact_mut(cols).enumerate() {
            let scale = [1.0, 1e-6, 0.03, 1e5][token % 4];
            for x in x {
                *x *= scale;
            }
        }
        let share = if biased { 0.1 } else { 0.0 };
        let bias: Vec<f32> = evenly(experts, &mut rng).iter().map(|bias| bias * share).collect();
        let of_pictures = evenly(experts, &mut rng);
        let picture = shown.map_or(0..0, |(start, long)| start..start + long);
        let pictured = pictured((0..TOKENS).map(|token| picture.contains(&token)));
        let picking = Picking { score, used, scale: 1.5, normalize };
        for kernels in KERNELS.each() {
            let gpu = kernels.gpu;
            let router = gpu.matrix(&matrix).unwrap();
            let near = kind == NumberFormat::BF16
                && router.takes_halves(gpu, TOKENS)
                && router.takes_tiles(gpu, TOKENS);
            let router = Router::new(Weights::Gpu(gpu, router), bias.clone(), picking);
            let router = router.with_pictures(of_pictures.clone());
            let x = gpu.upload(&x).unwrap();
            let both = Formed::of(gpu, &x, cols, Forms::FLOATS | Forms::HALVES);
            let logits = router.scores_on_gpu(gpu, (&x).into()).unwrap();
            let want = router.routes_on_gpu(kernels, &logits, &pictured).and_then(|routes| choices(&routes)).unwrap();
            for tokens in [Tokens::Floats(&x), both.tokens()] {
                let got = router.near_routes_on_gpu(kernels, tokens, &pictured).unwrap();
                prop_assert_eq!(got.is_some(), near, "a route from f16 logits");
                let Some(got) = got else { continue };
                for (token, (got, want)) in choices(&got).unwrap().iter().zip(&want).enumerate() {
                    prop_assert_eq!(ids(got), ids(want), "token {}", token);
                    let bits = |choices: &[Choice]| {
                        choices.iter().map(|c| c.weight.to_bits()).collect::<Vec<_>>()
                    };
                    prop_assert_eq!(bits(got), bits(want), "token {}", token);
                }
            }
        }
    }
}

/// A bias added to the logits ranks the experts by them, one added to the scores by those; either
/// way the weights are the sigmoids without it.
#[test]
fn a_bias_steers_what_it_is_added_to() {
    let (logits, bias) = ([3.0, 1.0, -4.0], vec![0.0, 0.0, 6.0]);
    for (biased, want) in [(Biased::Logit, [0, 2]), (Biased::Score, [2, 0])] {
        let router = scoring(Score::Sigmoid(biased), bias.clone(), 2, false);
        let choices = router.routes(&logits, &Pictured::NONE).remove(0);
        assert_eq!(ids(&choices), want, "{biased:?}");
        let weights: Vec<f32> = choices.iter().map(|c| c.weight).collect();
        assert_close(
            &weights,
            &want.map(|e| 1.5 * sigmoid(logits[e])),
            1e-6,
            "weights",
        );
    }
}

/// An expert on the GPU gives the outputs it gives on the host, its activations clamped or not, up
/// to the rounding of `exp`.
#[test]
fn an_expert_on_the_gpu_gives_the_hosts_outputs() {
    let mut rng = StdRng::seed_from_u64(19);
    let file = drawn(20, 128, |e| {
        [[NumberFormat::BF16, NumberFormat::F32][e % 2]; 3]
    });
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        for activation in [GATED, Activation::SwiGlu { limit: 0.05 }, SQUARED] {
            let moe = layer_of(file, 2, activation);
            let dim = moe.width();
            let copies = copies_on(&moe, gpu, |_| true);
            for id in (0..3).map(ExpertId) {
                for tokens in [1, 5] {
                    let x = evenly(tokens * dim, &mut rng);
                    let weights = evenly(tokens, &mut rng);
                    let mut want = vec![0.0; x.len()];
                    alone(&moe, id).apply(&x, &weights, &mut want);
                    let (x, weights) = (gpu.upload(&x).unwrap(), gpu.upload(&weights).unwrap());
                    let got = (copies.get(id).unwrap())
                        .apply_on_gpu(kernels, &x, &weights.slice(..))
                        .unwrap();
                    let what = format!("expert {id:?} by {activation:?}, {tokens} tokens");
                    assert_close(&gpu.download(&got).unwrap(), &want, 1e-6, &what);
                }
            }
        }
    }
}

/// An expert without a gate gives its down matrix the squares of its positive products, clamped
/// smoothly.
#[test]
fn an_expert_without_a_gate_squares_its_clamped_products() {
    let dim = 64;
    let moe = layer_of(drawn(44, dim, |_| [NumberFormat::F32; 3]), 2, SQUARED);
    let x = evenly(dim, &mut StdRng::seed_from_u64(45));
    let file = moe.routed.file(ExpertId(0));
    let times = |matrix: &Matrix, x: &[f32]| -> Vec<f32> {
        let mut row = vec![0.0; matrix.cols()];
        (0..matrix.rows())
            .map(|r| {
                matrix.row(r, &mut row);
                row.iter().zip(x).map(|(a, b)| a * b).sum()
            })
            .collect()
    };
    let activated: Vec<f32> = (times(&file.inner()[0], &x).into_iter())
        .map(|v| 0.7 * (0.2 * (v / 0.2).tanh()).max(0.0).powi(2))
        .collect();
    let mut got = vec![0.0; dim];
    alone(&moe, ExpertId(0)).apply(&x, &[0.7], &mut got);
    assert_close(&got, &times(&file.down, &activated), 1e-6, "outputs");
}

/// A step waiting on a value that a failed step never sets fails too, so the job ends.
#[test]
fn a_failed_step_fails_the_steps_waiting_on_it() {
    let steps = Steps::default();
    let value: OnceLock<u32> = OnceLock::new();
    let job = catch_unwind(AssertUnwindSafe(|| {
        crew().for_each(vec![0, 1], |step| {
            steps.run(|| {
                assert!(step != 0, "the first step fails");
                steps.wait(&value, thread::yield_now);
            });
        });
    }));
    assert!(job.is_err());
}

/// Runs every expert of a layer in memory for `tokens` tokens; how many products' memory it leaves.
fn kept_after(tokens: usize) -> usize {
    IN_MEMORY.with(|Laid { moe, .. }| {
        let every = (0..8).map(|expert| Choice {
            expert: ExpertId(expert),
            weight: 1.0,
        });
        let picks = picks(&vec![every.collect(); tokens], 8);
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        let x = vec![0.5; tokens * moe.width()];
        let (rows, mut sums) = (Inputs::There(&x), vec![0.0; x.len()]);
        let (out, spread) = (Sums::Over(&mut sums), Spread::default());
        moe.add_routed(&groups, rows, |t| t, out, &spread, || Ok(()))
            .unwrap();
    });
    let kept = PRODUCTS.take();
    let len = kept.len();
    PRODUCTS.set(kept);
    len
}

/// A read's smaller layers leave the memory of its largest, which goes with the first step after it.
#[test]
fn a_reads_products_stay_until_its_steps() {
    let read = kept_after(300);
    assert!(read > KEPT_PRODUCTS, "{read} products of a read");
    assert_eq!(kept_after(100), read, "after a smaller layer");
    assert_eq!(kept_after(1), 0, "after a step");
    assert_ne!(kept_after(1), 0, "a step's own");
}

proptest! {
    /// The sums make at most a step a token more than they are to, none too small to be worth one.
    #[test]
    fn sums_make_about_as_many_steps_as_the_crew_shares(
        dim in 1_usize..8192,
        tokens in 1_u32..8192,
        tasks in 1_usize..2048,
    ) {
        let at_once = added_at_once(dim, TokenCount(tokens), Tasks(tasks));
        prop_assert!(at_once >= ADDED);
        let tokens = tokens as usize;
        prop_assert!(tokens * dim.div_ceil(at_once) < tasks + tokens);
    }

    /// The steps cover each token's floats once, each step from its own place in the token's row.
    #[test]
    fn steps_of_sums_cover_each_float_at_its_place(dim in 1_usize..8192, tokens in 1_usize..64) {
        let mut out: Vec<f32> = (0..).take(dim * tokens).map(f32::from_bits).collect();
        let mut next = 0;
        for add in adds_of(&[], &|token| token, dim, &mut out, false) {
            let (first, count) = (add.first, add.out.len());
            prop_assert_eq!(first, next % dim);
            prop_assert!(first + count <= dim, "{count} floats from {first} on of {dim}");
            let covered = add.out.iter().map(|float| float.to_bits() as usize);
            prop_assert!(covered.eq(next..next + count), "{count} floats from {next} on");
            next += count;
        }
        prop_assert_eq!(next, dim * tokens);
    }
}

/// Two tokens' picks of the experts of a layer in memory, two of them shared.
fn shared_picks() -> List<Pick> {
    let choice = |(expert, weight)| Choice {
        expert: ExpertId(expert),
        weight,
    };
    let routes = [[(0, 0.5), (3, -1.0)], [(3, 0.25), (5, 2.0)]];
    picks(&routes.map(|route| route.map(choice).to_vec()), 8)
}

/// Waits until `flag` is set, for as long as a loaded machine may take.
fn wait_for(flag: &AtomicBool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !flag.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline, "the flag is set");
        thread::yield_now();
    }
}

/// Runs the picks of [`shared_picks`] on their rows of `x`, beside the work `beside`; gives their sums.
fn summed_beside(x: Inputs, beside: impl FnOnce()) -> Result<Vec<f32>, GpuError> {
    IN_MEMORY.with(|Laid { moe, .. }| {
        let picks = shared_picks();
        let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        let mut sums = vec![0.0; 2 * moe.width()];
        let beside = || {
            beside();
            Ok(())
        };
        let (out, spread) = (Sums::Over(&mut sums), Spread::default());
        moe.add_routed(&groups, x, |t| t, out, &spread, beside)?;
        Ok(sums)
    })
}

/// The work beside the experts is done while their rows are on their way, and their floats stay the same.
#[test]
fn work_beside_experts_does_not_wait_for_their_rows() {
    let rows = evenly(2 * 256, &mut StdRng::seed_from_u64(46));
    let queued = AtomicBool::new(false);
    let read = || {
        wait_for(&queued);
        Ok(&rows[..])
    };
    let late = summed_beside(Inputs::Coming(&read), || {
        queued.store(true, Ordering::SeqCst);
    });
    let there = summed_beside(Inputs::There(&rows), || ());
    assert_eq!(bits(&late.unwrap()), bits(&there.unwrap()));
}

/// The crew takes in the rows of the host's experts while the work beside them still goes on.
#[test]
fn experts_take_their_rows_in_before_the_work_beside_is_done() {
    if crew().threads() == 1 {
        return;
    }
    let rows = evenly(2 * 256, &mut StdRng::seed_from_u64(47));
    let taken = AtomicBool::new(false);
    let read = || {
        taken.store(true, Ordering::SeqCst);
        Ok(&rows[..])
    };
    summed_beside(Inputs::Coming(&read), || wait_for(&taken)).unwrap();
}

/// Rows that do not arrive fail the layer with their error, and the crew takes the next job.
#[test]
fn rows_that_fail_to_land_fail_their_layer() {
    let lost = summed_beside(Inputs::Coming(&|| Err(GpuError::GaveUp)), || ());
    assert!(matches!(lost, Err(GpuError::GaveUp)), "{lost:?}");
    assert_eq!(crew().map(vec![1, 2], |i: u32| i * 2), [2, 4]);
}

/// Without a limit the activations pass unclamped, as with an infinite one.
#[test]
fn a_zero_limit_clamps_nothing() {
    let dim = 128;
    let file = drawn(24, dim, |_| [NumberFormat::BF16; 3]);
    let x = evenly(dim, &mut StdRng::seed_from_u64(25));
    let outputs = |limit| {
        let mut outputs = vec![0.0; dim];
        alone(&layer_in(file, 2, limit), ExpertId(0)).apply(&x, &[1.0], &mut outputs);
        outputs
    };
    assert_eq!(outputs(0.0), outputs(f32::INFINITY));
    assert_ne!(outputs(0.0), outputs(0.01), "a limit that clamps");
}

#[test]
fn large_logits_score_their_square_root() {
    assert_eq!(sqrt_softplus(100.0).to_bits(), 10_f32.to_bits());
    assert_eq!(sqrt_softplus(1e30).to_bits(), 1e15_f32.to_bits());
    assert!(sqrt_softplus(-100.0) > 0.0);
}

proptest! {
    /// The bias picks the experts; the weights come from the unbiased scores, scaled to sum to
    /// `scale` when a token uses more than one expert.
    #[test]
    fn choices_take_the_highest_biased_scores(
        (scores, bias) in (2_usize..40).prop_flat_map(|n| (vec(0.0_f32..5.0, n), vec(-1.0_f32..1.0, n))),
        used in 1_usize..8,
        normalize: bool,
    ) {
        let experts = scores.len();
        let used = used.min(experts);
        let biased: Vec<f32> = scores.iter().zip(&bias).map(|(s, b)| s + b).collect();
        let mut ranked = biased.clone();
        ranked.sort_by(|a, b| b.total_cmp(a));
        prop_assume!(ranked.windows(2).all(|w| w[0] > w[1]));
        let picking = Picking { score: Score::SqrtSoftplus, used, scale: 1.5, normalize };
        let bytes = vec![0; experts * 4];
        let project = Matrix::new(NumberFormat::F32, &[1, experts as u64], &bytes).unwrap();
        let router = Router::new(Weights::Host(Resident::copy(project)), bias, picking);
        let choices = router.choose(&scores, &router.biased(&router.bias, &[], &scores));
        let picked: Vec<f32> = choices.iter().map(|c| biased[c.expert.0]).collect();
        prop_assert_eq!(&picked, &ranked[..used]);
        let total: f32 = choices.iter().map(|c| scores[c.expert.0]).sum();
        for c in &choices {
            let share = if normalize && used > 1 { scores[c.expert.0] / total } else { scores[c.expert.0] };
            prop_assert!((c.weight - 1.5 * share).abs() <= 1e-6 * c.weight.abs().max(1.0));
        }
    }
}

proptest! {
    /// Each token goes where a router with but the bias for its kind sends it, whatever tokens stand around it.
    #[test]
    fn a_pictures_tokens_are_ranked_by_a_bias_of_their_own(
        (logits, text, picture) in (2_usize..40).prop_flat_map(|n| {
            (vec(-8.0_f32..8.0, 12 * n), vec(-1.0_f32..1.0, n), vec(-1.0_f32..1.0, n))
        }),
        is in vec(any::<bool>(), 12),
    ) {
        let by = |bias: &[f32]| router(bias.to_vec(), 2, true);
        let [of_text, of_pictures] =
            [&text, &picture].map(|bias| by(bias).routes(&logits, &Pictured::NONE));
        let both = by(&text).with_pictures(picture.clone());
        let got = both.routes(&logits, &pictured(is.iter().copied()));
        for (token, &is) in is.iter().enumerate() {
            let want = if is { &of_pictures } else { &of_text };
            prop_assert_eq!(&got[token], &want[token], "token {}", token);
        }
        // Without a bias of their own they go by the one for text.
        prop_assert_eq!(by(&text).routes(&logits, &pictured(is.into_iter())), of_text);
    }
}

/// A router that scores an expert for each of `bias`, of which a token uses `used`, weighed to
/// sum to 1.5 when `normalize`.
fn router(bias: Vec<f32>, used: usize, normalize: bool) -> Router<'static> {
    scoring(Score::SqrtSoftplus, bias, used, normalize)
}

/// As [`router`], scoring by `score`.
fn scoring(score: Score, bias: Vec<f32>, used: usize, normalize: bool) -> Router<'static> {
    let experts = bias.len();
    let picking = Picking {
        score,
        used,
        scale: 1.5,
        normalize,
    };
    let bytes = vec![0; experts * 4];
    let project = Matrix::new(NumberFormat::F32, &[1, experts as u64], &bytes).unwrap();
    Router::new(Weights::Host(Resident::copy(project)), bias, picking)
}

/// The experts of `choices`, in their order.
fn ids(choices: &[Choice]) -> Vec<usize> {
    choices.iter().map(|c| c.expert.0).collect()
}

/// A bonus is a share from 0 to 1, as a float or as text.
#[test]
fn a_bonus_is_a_share_from_0_to_1() {
    for share in ["0", "0.2", "1"] {
        let bonus: ExpertBonus = share.parse().unwrap();
        let float: f32 = share.parse().unwrap();
        assert_eq!(bonus, ExpertBonus::try_from(float).unwrap());
    }
    for other in ["-0.1", "1.5", "NaN", "inf", "a fifth", ""] {
        assert!(other.parse::<ExpertBonus>().is_err(), "{other:?}");
    }
}

/// A bonus swaps a token's lowest picks for experts on the GPU, the more the higher it is, keeps
/// its two highest picks, and weighs the picks by their shares.
#[test]
fn a_bonus_swaps_the_lowest_picks_for_experts_on_the_gpu() {
    let scores = [10.0_f32, 9.0, 8.0, 7.0, 6.0, 5.5, 5.0, 4.5];
    let logits = scores.map(|score| score * score);
    let router = router(vec![0.0; 8], 4, true);
    let on = |id: ExpertId| [4, 6].contains(&id.0);
    let steered = |share: f32| {
        let bonus = ExpertBonus::try_from(share).unwrap();
        router.steered(&logits, &router.bias, bonus, on)
    };
    assert_eq!(
        ids(&router.routes(&logits, &Pictured::NONE)[0]),
        [0, 1, 2, 3]
    );
    assert_eq!(ids(&steered(0.0)), [0, 1, 2, 3]);
    assert_eq!(ids(&steered(0.2)), [0, 1, 2, 4]);
    assert_eq!(ids(&steered(1.0)), [0, 1, 4, 6]);
    let half = steered(0.5);
    assert_eq!(ids(&half), [0, 1, 4, 2]);
    let weights: Vec<f32> = half.iter().map(|c| c.weight).collect();
    let shares = [10.0_f32, 9.0, 6.0, 8.0].map(|score| score / 33.0 * 1.5);
    assert_close(&weights, &shares, 1e-6, "weights");
}

/// Two experts on the GPU whose scores the bonus rounds to one float are picked by their scores,
/// whichever comes first.
#[test]
fn scores_a_bonus_rounds_together_are_picked_by_the_scores() {
    let logits = [100.0; 5];
    let (next, whole) = (2.0_f32.powi(-20), ExpertBonus::try_from(1.0).unwrap());
    assert_eq!(10.0 + next + 8.5, 18.5_f32, "scores rounded together");
    for bias in [[2.0, 1.0, next, 0.0, -6.5], [2.0, 1.0, 0.0, next, -6.5]] {
        let router = router(bias.to_vec(), 3, true);
        let plain = router.routes(&logits, &Pictured::NONE).swap_remove(0);
        assert_eq!(
            router.steered(&logits, &router.bias, whole, |_| true),
            plain
        );
    }
}

proptest! {
    /// Steering keeps a token's highest picks and swaps others only for experts on the GPU, the
    /// one change an answer pays for; a zero bonus, or a GPU with every expert or none, swaps none.
    #[test]
    fn steered_picks_keep_the_highest_and_change_only_to_experts_on_the_gpu(
        (logits, bias, held) in (8_usize..48).prop_flat_map(|n| {
            (vec(-8.0_f32..8.0, n), vec(-1.0_f32..1.0, n), vec(any::<bool>(), n))
        }),
        used in 1_usize..8,
        share in 0.0_f32..=1.0,
        normalize: bool,
    ) {
        let biased: Vec<f32> = logits.iter().zip(&bias).map(|(l, b)| sqrt_softplus(*l) + b).collect();
        let mut ranked = biased.clone();
        ranked.sort_by(|a, b| b.total_cmp(a));
        prop_assume!(ranked.windows(2).all(|w| w[0] > w[1]));
        let router = router(bias, used, normalize);
        let bonus = ExpertBonus::try_from(share).unwrap();
        let plain = router.routes(&logits, &Pictured::NONE).swap_remove(0);
        let steered = router.steered(&logits, &router.bias, bonus, |id| held[id.0]);
        let (plain_ids, steered_ids) = (ids(&plain), ids(&steered));
        let kept = KEPT_PICKS.min(used);
        prop_assert_eq!(&steered_ids[..kept], &plain_ids[..kept]);
        let mut distinct = steered_ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        prop_assert_eq!(distinct.len(), used);
        for e in &steered_ids {
            prop_assert!(plain_ids.contains(e) || held[*e], "expert {} off the GPU came in", e);
        }
        for e in &plain_ids {
            prop_assert!(steered_ids.contains(e) || !held[*e], "expert {} on the GPU went out", e);
        }
        let none = ExpertBonus::try_from(0.0).unwrap();
        prop_assert_eq!(&router.steered(&logits, &router.bias, none, |id| held[id.0]), &plain);
        prop_assert_eq!(&router.steered(&logits, &router.bias, bonus, |_| true), &plain);
        prop_assert_eq!(&router.steered(&logits, &router.bias, bonus, |_| false), &plain);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Under a bonus the GPU picks the host's experts, ties and all, weighed to within the rounding of `exp`; where the
    /// bonus is none, those it picks without one, whatever scores them.
    #[test]
    fn steered_picks_on_the_gpu_are_the_hosts(
        experts in select(vec![8_usize, 48, 256, 384, 1024]),
        tokens in 1..=STEP_TOKENS,
        used in 1_usize..9,
        share in select(vec![0.1_f32, 0.3, 1.0]),
        held in 0.0..1.0_f64,
        normalize: bool,
        other in select(vec![Score::SqrtSoftplus, Score::Softmax, Score::Sigmoid(Biased::Score)]),
        seed: u64,
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        // A few levels, for ties.
        let mut levels = |of: usize, step: f32| -> Vec<f32> {
            (0..of).map(|_| f32::from(rng.random_range(-9_i8..9)) * step).collect()
        };
        let (logits, bias) = (levels(tokens * experts, 0.5), levels(experts, 0.25));
        let on: Vec<bool> = (0..experts).map(|_| rng.random_bool(held)).collect();
        let lifted = |share| {
            Lifted::of(share, on.iter().enumerate().filter(|(_, on)| **on).map(|(id, _)| ExpertId(id)))
        };
        let bonus = ExpertBonus::try_from(share).unwrap();
        for kernels in KERNELS.each() {
            let router = scoring(Score::Sigmoid(Biased::Logit), bias.clone(), used, normalize);
            let on_gpu = kernels.gpu.upload(&logits).unwrap();
            let (ids, weights) = router.pick_by(kernels, &on_gpu, Some(&lifted(share))).unwrap();
            let want: Vec<Choice> = logits
                .chunks_exact(experts)
                .flat_map(|row| router.steered(row, &router.bias, bonus, |id| on[id.0]))
                .collect();
            let ids: Vec<usize> = kernels.gpu.download(&ids).unwrap().iter().map(|id| *id as usize).collect();
            prop_assert_eq!(ids, self::ids(&want));
            let want: Vec<f32> = want.iter().map(|choice| choice.weight).collect();
            assert_close(&kernels.gpu.download(&weights).unwrap(), &want, 1e-6, "weights");
            let router = scoring(other, bias.clone(), used, normalize);
            let picks = |lifted: Option<&Lifted>| {
                let (ids, weights) = router.pick_by(kernels, &on_gpu, lifted).unwrap();
                (kernels.gpu.download(&ids).unwrap(), kernels.gpu.download(&weights).unwrap())
            };
            prop_assert_eq!(picks(Some(&lifted(0.0))), picks(None));
        }
    }
}

/// On each architecture, a steered layer runs a token's and a step's picks as its router steers them
/// to the experts on its card, and a longer chunk's tokens as routed; with every expert on the card
/// none is steered.
#[test]
fn a_steered_layer_runs_the_picks_steered_to_its_card() {
    let mut rng = StdRng::seed_from_u64(31);
    let (dim, file) = (256, drawn(32, 256, of_both_roundings));
    let x = evenly((STEP_TOKENS + 1) * dim, &mut rng);
    let bonus = ExpertBonus::try_from(1.0).unwrap();
    let host = drawn_on(file, [], |_| MEMORY).moe;
    let mut four = layer_in(file, 4, 0.0);
    read_dense(&mut four, None);
    let router = four.router;
    // The experts the first token picks after its highest are off the card, every other on it.
    let off = ids(&router.route(&x[..dim], &Pictured::NONE)[0])[KEPT_PICKS..].to_vec();
    let here = |id: ExpertId| !off.contains(&id.0);
    let counted = |routes: &[Vec<Choice>]| {
        let mut counts = vec![0; EXPERTS];
        for choice in routes.iter().flatten() {
            counts[choice.expert.0] += 1;
        }
        counts
    };
    for cards in cards() {
        let settings = Settings {
            bonus: Some(bonus),
            ..Settings::default()
        };
        let laid = |seat: &dyn Fn(usize) -> Seat| {
            Laid::new(file, layer_in(file, 4, 0.0), cards, settings, seat)
        };
        let parted = laid(&|e| if off.contains(&e) { MEMORY } else { on(0) });
        let whole = laid(&|_| on(0));
        let picks_taken = |layer: &Laid, each: u32| -> Vec<u32> {
            let picks = layer.places.take_picks().swap_remove(0);
            picks.iter().map(|picks| picks.0 / each).collect()
        };
        let run = |layer: &Laid, x: &[f32], each: u32| {
            let out = layer.run(x);
            (out, picks_taken(layer, each))
        };
        for tokens in [1, 2, STEP_TOKENS] {
            let x = &x[..tokens * dim];
            let mut logits = vec![0.0; tokens * EXPERTS];
            router.project.apply(x, &mut logits);
            let steered: Vec<Vec<Choice>> = (logits.as_chunks::<EXPERTS>().0.iter())
                .map(|row| router.steered(row, &router.bias, bonus, here))
                .collect();
            assert_ne!(
                steered,
                router.routes(&logits, &Pictured::NONE),
                "picks to steer"
            );
            let mut want = vec![0.0; x.len()];
            shared_of(&host).apply(x, &vec![1.0; tokens], &mut want);
            let rows = x.chunks_exact(dim).zip(want.chunks_exact_mut(dim));
            for ((x, want), choices) in rows.zip(&steered) {
                for choice in choices {
                    let mut output = vec![0.0; dim];
                    alone(&host, choice.expert).apply(x, &[choice.weight], &mut output);
                    want.iter_mut().zip(&output).for_each(|(sum, y)| *sum += y);
                }
            }
            let (got, picks) = run(&parted, x, DECODED.0);
            assert_eq!(
                picks,
                counted(&steered),
                "{tokens} tokens on {:?}",
                cards[0]
            );
            let off = off_by(&got, &want);
            assert!(
                off <= 0.03,
                "{tokens} tokens off by {off} on {:?}",
                cards[0]
            );
            let (picked, _) = parted.picked(x).expect("a layer that the card picks for");
            assert_eq!(picks_taken(&parted, DECODED.0), counted(&steered));
            let steered = steered.iter().flatten().map(|choice| choice.expert.0);
            assert!(
                picked.iter().map(|id| *id as usize).eq(steered),
                "{tokens} tokens' picks made on {:?}",
                cards[0]
            );
            let (_, picks) = run(&whole, x, DECODED.0);
            assert_eq!(
                picks,
                counted(&router.routes(&logits, &Pictured::NONE)),
                "{tokens} tokens, whole"
            );
        }
        let (_, picks) = run(&parted, &x, 1);
        assert_eq!(
            picks,
            counted(&router.route(&x, &Pictured::NONE)),
            "a chunk's picks"
        );
    }
}

proptest! {
    /// Tasks that write rows in any order complete each chunk once, with the last of its rows.
    #[test]
    fn each_chunk_is_completed_by_the_last_of_its_rows(
        (rows, chunk, tasks) in (1_usize..2000, 1_usize..600, 1_usize..300).prop_flat_map(|(rows, chunk, task)| {
            let tasks: Vec<_> = (0..rows).step_by(task).map(|first| first..(first + task).min(rows)).collect();
            (Just(rows), Just(chunk), Just(tasks).prop_shuffle())
        }),
    ) {
        let chunks = RowChunks::new(rows, chunk);
        let (mut written, mut completed) = (vec![false; rows], vec![false; rows]);
        for task in tasks {
            written[task.clone()].fill(true);
            chunks.written(task, |whole| {
                assert!(whole.start.is_multiple_of(chunk) && whole.end == (whole.start + chunk).min(rows));
                assert!(!completed[whole.start], "{whole:?} again");
                completed[whole].fill(true);
            });
            for (written, completed) in written.chunks(chunk).zip(completed.chunks(chunk)) {
                let whole = written.iter().all(|written| *written);
                prop_assert!(completed.iter().all(|completed| *completed == whole));
            }
        }
    }
}

thread_local! {
    /// A layer of experts [`of_both_roundings`], all on a GPU of each architecture.
    static ON_GPU: Each<Copied> =
        Each::new(|gpu| Copied::new(gpu, drawn(20, 256, of_both_roundings), |_| true));

    /// A layer of experts in memory of the types the host multiplies, gate and up of one type or
    /// of two, their activations clamped.
    static IN_MEMORY: Laid<'static> = {
        let (xxs, xs, m) = (NumberFormat::IQ2_XXS, NumberFormat::IQ2_XS, NumberFormat::IQ1_M);
        let mixes = [[xxs; 3], [m; 3], [xs; 3], [xxs, xxs, m], [xxs, xs, m]];
        let file = drawn(22, 256, |e| mixes[e % mixes.len()]);
        Laid::new(file, layer_in(file, 2, 0.5), [], Settings::default(), |_| MEMORY)
    };

    /// As [`IN_MEMORY`], the downs' inputs of several blocks: plain, rotated, with sums and as floats.
    static BLOCKS_IN_MEMORY: Laid<'static> = {
        let kinds = [NumberFormat::IQ2_XXS, NumberFormat::S8_K, NumberFormat::Q4_1, NumberFormat::BF16];
        let kinds = |e: usize| [NumberFormat::IQ2_XXS, NumberFormat::IQ2_XXS, kinds[e % kinds.len()]];
        let file = drawn_hidden(23, [256, 1024], kinds);
        Laid::new(file, layer_in(file, 2, 0.5), [], Settings::default(), |_| MEMORY)
    };

    /// As [`IN_MEMORY`], in STQ and EXL3 at several rates, whose sums are finished in runs of several tasks, or some of
    /// each.
    static STQ_IN_MEMORY: Laid<'static> = {
        let kind = |words: usize| NumberFormat::STQ(Rate::new(u8::try_from(words).unwrap()).unwrap());
        let file = drawn_hidden(24, [256, 512], |e| {
            let [gate, up, down] = [24 + 2 * e, 40, 64 - 2 * e].map(kind);
            let rows = NumberFormat::IQ2_XXS;
            let [k4, k6] = [8, 12].map(|bits| NumberFormat::EXL3(Bits::new(bits).unwrap()));
            [[gate, up, down], [gate, rows, k6], [rows, up, rows], [k6, k4, k6], [k4, rows, down]][e % 5]
        });
        Laid::new(file, layer_in(file, 2, 0.5), [], Settings::default(), |_| MEMORY)
    };

    /// Layers in memory, their experts of floats, in int8 and some of either.
    static LAYERS: [Laid<'static>; 3] = LAYER_FILES.map(|file| drawn_on(file, [], |_| MEMORY));
}

proptest! {
    // Each case runs a crew job of up to eight small experts.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Experts in memory, run together over the crew for up to three tokens, add into each
    /// token's row the floats each adds alone, in the order of their picks.
    #[test]
    fn experts_in_memory_add_the_floats_of_each_alone(
        picked in vec(subsequence((0..8).collect::<Vec<usize>>(), 0..=4), 1..=3),
        weights in vec(-2.0_f32..2.0, 3 * 8),
        x in vec(-1.0_f32..1.0, 3 * 256),
        start in vec(-1.0_f32..1.0, 3 * 256),
        layer in select(vec![&IN_MEMORY, &BLOCKS_IN_MEMORY, &STQ_IN_MEMORY]),
    ) {
        layer.with(|Laid { moe, .. }| {
            let routes: Vec<Vec<Choice>> = (picked.iter().enumerate())
                .map(|(t, experts)| {
                    (experts.iter())
                        .map(|&e| Choice { expert: ExpertId(e), weight: weights[8 * t + e] })
                        .collect()
                })
                .collect();
            let rows = routes.len() * 256;
            let (x, start) = (&x[..rows], &start[..rows]);
            let picks = picks(&routes, 8);
            let mut together = start.to_vec();
            let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
            let spread = Spread::default();
            let rows = Inputs::There(x);
            moe.add_routed(&groups, rows, |t| t, Sums::Onto(&mut together), &spread, || Ok(()))
                .unwrap();
            let [mut from_zero, mut over] = [vec![0.0; start.len()], start.to_vec()];
            for sums in [Sums::Onto(&mut from_zero), Sums::Over(&mut over)] {
                moe.add_routed(&groups, rows, |t| t, sums, &spread, || Ok(())).unwrap();
            }
            prop_assert_eq!(bits(&over), bits(&from_zero), "whatever the rows held");
            let mut each = start.to_vec();
            for group in groups {
                let inputs: Vec<f32> = (group.iter())
                    .flat_map(|(_, t, _)| &x[t * 256..(t + 1) * 256])
                    .copied()
                    .collect();
                let weights: Vec<f32> = group.iter().map(|(_, _, w)| *w).collect();
                let mut outputs = vec![0.0; inputs.len()];
                alone(moe, group[0].0).apply(&inputs, &weights, &mut outputs);
                for ((_, t, _), y) in group.iter().zip(outputs.as_chunks::<256>().0) {
                    for (out, y) in each[t * 256..(t + 1) * 256].iter_mut().zip(y) {
                        *out += y;
                    }
                }
            }
            prop_assert_eq!(bits(&together), bits(&each));
            Ok(())
        })?;
    }
}

proptest! {
    // Each case runs a dozen launches on small matrices.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Whichever experts a single token picks, with whatever weights, together they add the floats
    /// each adds alone: the picks set each matrix's place in the launches, each row's weight and
    /// the order of the sum.
    #[test]
    fn picked_experts_together_add_the_floats_of_each_alone(
        picked in subsequence((0..8).collect::<Vec<usize>>(), 1..=8),
        weights in vec(-2.0_f32..2.0, 8),
        x in vec(-1.0_f32..1.0, 256),
        start in vec(-1.0_f32..1.0, 256),
        architecture in architecture(),
    ) {
        let kernels = KERNELS.of(architecture);
        ON_GPU.with(|layers| {
            let layer = layers.of(architecture);
            let picked: Vec<(usize, f32)> = picked.iter().map(|&e| (e, weights[e])).collect();
            let picks = token_picks(&picked);
            let groups: Vec<&[Pick]> = picks.chunk_by(|a, b| a.0 == b.0).collect();
            let [together, alone] = layer.together_and_alone(kernels, &x, &start, &groups);
            prop_assert_eq!(together, alone);
            Ok(())
        })?;
    }
}

proptest! {
    // Each case runs dozens of parallel products on tiny matrices.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// A batch gives each token what it gets alone, however the tokens share experts.
    #[test]
    fn batches_match_single_tokens(x in vec(-3.0_f32..3.0, 64..=6 * 64), i in 0_usize..3) {
        LAYERS.with(|layers| {
            let x = &x[..x.len() / 64 * 64];
            let batch = layers[i].run(x);
            for (x, batch) in x.as_chunks::<64>().0.iter().zip(batch.as_chunks::<64>().0) {
                prop_assert_eq!(bits(batch), bits(&layers[i].run(x)));
            }
            Ok(())
        })?;
    }

    /// A layer counts how often its router picks each expert, over all its passes, until the
    /// counts are taken, a pick in a pass of a few tokens as `DECODED` picks; its shares of its picks
    /// since the load are those of all of them, and those of its steps' picks and of its longer
    /// passes' picks are those of each alone.
    #[test]
    fn picks_are_counted_until_taken(
        passes in vec(vec(-3.0_f32..3.0, 64..=12 * 64), 1..4),
        i in 0_usize..3,
    ) {
        let layer = drawn_on(LAYER_FILES[i], [], |_| MEMORY);
        let experts = layer.moe.routed.count();
        prop_assert_eq!(layer.places.picked(), [vec![0.0; experts]]);
        let mut all = vec![0_u32; experts];
        let mut apart = [vec![0_u32; experts], vec![0_u32; experts]];
        for x in &passes {
            let x = &x[..x.len() / 64 * 64];
            let pass = PickedIn::of(x.len() / 64);
            let each = if pass == PickedIn::Steps { DECODED.0 } else { 1 };
            let mut twice = vec![Picks(0); experts];
            for choice in layer.moe.router.route(x, &Pictured::NONE).iter().flatten() {
                twice[choice.expert.0].0 += 2 * each;
                apart[pass as usize][choice.expert.0] += 2;
            }
            layer.run(x);
            layer.run(x);
            prop_assert_eq!(layer.places.take_picks(), [twice.clone()]);
            prop_assert_eq!(layer.places.take_picks(), [vec![Picks(0); experts]]);
            all.iter_mut().zip(twice).for_each(|(all, picks)| *all += picks.0);
        }
        let shares = |counts: &[u32]| -> Vec<f64> {
            let total: u32 = counts.iter().sum();
            let share = |count: &u32| if total == 0 { 0.0 } else { f64::from(*count) / f64::from(total) };
            counts.iter().map(share).collect()
        };
        prop_assert_eq!(layer.places.picked(), [shares(&all)]);
        for pass in [PickedIn::Steps, PickedIn::Passes] {
            prop_assert_eq!(layer.places.picked_in(pass), [shares(&apart[pass as usize])]);
        }
    }
}

proptest! {
    /// Each picked expert tells which of a pass's first 64 tokens picked it, and how many did in all.
    #[test]
    fn picked_experts_tell_which_tokens_picked_them(
        routes in vec(btree_set(0..8_usize, 1..4), 1..80),
    ) {
        let choices: Vec<Vec<Choice>> = (routes.iter())
            .map(|experts| {
                let choice = |expert: &usize| Choice { expert: ExpertId(*expert), weight: 1.0 };
                experts.iter().map(choice).collect()
            })
            .collect();
        let picks = picks(&choices, 8);
        let groups: Vec<_> = picks.chunk_by(|a, b| a.0 == b.0).collect();
        for Picked { expert, tokens, first } in picked_of(&groups) {
            let picked = |route: &BTreeSet<usize>| route.contains(&expert.0);
            let count = routes.iter().filter(|route| picked(route)).count();
            prop_assert_eq!(tokens.0 as usize, count);
            for (token, route) in routes.iter().enumerate().take(64) {
                prop_assert_eq!(first.0 >> token & 1 == 1, picked(route));
            }
        }
    }
}
