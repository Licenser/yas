#[cfg(feature = "arc")]
use super::NORM_WARPS;
use super::{
    BlockOutput, Kernels, LongRead, MOST_COPIES, MoeParts, PERSIST_TOKENS, Persistent, Projections,
    ROUTE_SHAPE, ReadShape, Reading, Route, RouteShape, RoutedRead, SharedGates, Sharing, Source,
    Write, Written,
};
use crate::fixture::{assert_close, halves, norm, sigmoid, values};
#[cfg(feature = "arc")]
use crate::gpu::{Architecture, GpuError, LaunchConfig};
use crate::gpu::{
    Buffer, Each, Forms, Gpu, GpuMatrix, Slice, TokenFloats, Tokens, Way, architecture,
    int8_row_bytes, opened, own_blackwell, own_with_stand_ins, spreads_all,
};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::{self, Rounding, WeightType};
#[cfg(feature = "arc")]
use crate::rows::int;
use crate::rows::{Match, Ngrams, Norm, Score, Squares};
use crate::tokens::TokenCount;
use half::{bf16, f16};
use proptest::prelude::*;
use proptest::sample::{select, subsequence};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::LazyLock;
#[cfg(feature = "arc")]
use std::sync::atomic::Ordering;

/// The ways of a mix of streams.
const MIXES: [Way; 2] = [Way::StreamsAhead, Way::StreamsInTurn];

/// The kernels on a GPU of each architecture.
static KERNELS: LazyLock<Each<Kernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| Kernels::new(gpu).unwrap()));

/// The kernels on the GPU of [`own_blackwell`].
static IN_CLUSTERS: LazyLock<Option<Kernels<'static>>> =
    LazyLock::new(|| own_blackwell().map(|gpu| Kernels::new(gpu).unwrap()));

/// Those of GPUs that no other test launches on, for one that times launches.
static OWN: LazyLock<Vec<Kernels<'static>>> = LazyLock::new(|| {
    static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(opened);
    let kernels = GPUS.iter().map(|gpu| Kernels::new(gpu).unwrap());
    kernels.collect()
});

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn floats(gpu: &'static Gpu, buffer: &Slice<f32>) -> Vec<f32> {
    gpu.download(buffer).unwrap()
}

/// A hyper-connection's read normalizes each stream by its own part of the weight, squeezes the
/// bottleneck through silu over the copies, and averages the gated streams; its write adds the
/// output to each stream weighted by twice the sigmoid of the stream's injection over the copies.
#[test]
fn hyper_connections_read_and_write_as_on_the_host() {
    for (kernels, copies) in
        (KERNELS.each()).flat_map(|kernels| [3, 4, 5].map(|copies| (kernels, copies)))
    {
        let gpu = kernels.gpu;
        let (tokens, dim, rank) = (3, 64, 8);
        let stride = rank + copies;
        let streams = values(1, tokens * copies * dim, 3.0);
        let weight = values(2, copies * dim, 1.5);
        let projected = values(3, tokens * stride, 6.0);
        let gates = values(4, tokens * copies * dim, 4.0);
        let out = values(5, tokens * dim, 2.0);

        let mut normed = Vec::new();
        for (row, stream) in streams.chunks_exact(dim).enumerate() {
            normed.extend(norm(stream, &weight[row % copies * dim..][..dim], 1e-6));
        }
        let weight_on = gpu.upload(&weight).unwrap();
        let got = normed_rows(
            kernels,
            &gpu.upload(&streams).unwrap(),
            &weight_on,
            dim,
            false,
        );
        assert_close(&floats(gpu, got.floats()), &normed, 1e-5, "normed streams");

        #[allow(clippy::cast_precision_loss)]
        let low: Vec<f32> = (0..tokens * rank)
            .map(|i| silu(projected[i / rank * stride + i % rank] / copies as f32))
            .collect();
        let projected_on = gpu.upload(&projected).unwrap();
        let got = kernels
            .hyper_low(&projected_on, stride, rank, copies, None)
            .unwrap();
        assert_close(&floats(gpu, &got), &low, 1e-5, "bottleneck");

        let mut mixed = vec![0.0; tokens * dim];
        for t in 0..tokens {
            for j in 0..dim {
                let sum: f32 = (0..copies)
                    .map(|c| {
                        let at = (t * copies + c) * dim + j;
                        normed[at] * sigmoid(gates[at])
                    })
                    .sum();
                #[allow(clippy::cast_precision_loss)]
                let mean = sum / copies as f32;
                mixed[t * dim + j] = mean;
            }
        }
        let normed_on = gpu.upload(&normed).unwrap();
        let gates_on = gpu.upload(&gates).unwrap();
        for way in MIXES {
            let got = kernels
                .hyper_mix_by(way, &normed_on, &gates_on, dim, copies, None)
                .unwrap();
            assert_close(&floats(gpu, &got), &mixed, 1e-5, "mixed");
        }

        let mut written = streams.clone();
        for (i, value) in written.iter_mut().enumerate() {
            let (t, c) = (i / (copies * dim), i / dim % copies);
            #[allow(clippy::cast_precision_loss)]
            let weight = 2.0 * sigmoid(projected[t * stride + rank + c] / copies as f32);
            *value += out[t * dim + i % dim] * weight;
        }
        let mut got = gpu.upload(&streams).unwrap();
        let out_on = gpu.upload(&out).unwrap();
        kernels
            .hyper_write(&mut got, &out_on, &projected_on, rank, copies)
            .unwrap();
        assert_close(&floats(gpu, &got), &written, 1e-5, "written");
    }
}

/// The rows of `x`, `dim` values each, normed by the parts of `weight` in turn as the streams are.
fn normed_rows(
    kernels: &'static Kernels<'static>,
    x: &Slice<f32>,
    weight: &Slice<f32>,
    dim: usize,
    rounded: bool,
) -> TokenFloats {
    let norm = Norm {
        weight,
        width: dim,
        eps: 1e-6,
        squares: Squares::Floats,
    };
    kernels.rows.normed_rows(x, &norm, rounded).unwrap()
}

/// Room for the int8 rows of the tokens of `floats`, `cols` values each.
fn int8_rows(gpu: &'static Gpu, floats: usize, cols: usize) -> Buffer<u8> {
    gpu.zeroed::<u8>(floats / cols * int8_row_bytes(cols))
        .unwrap()
}

/// What `out` and its int8 `rows` hold, beside what `round_to_int8` makes of `out`'s floats.
fn rows_and_rounded(
    gpu: &'static Gpu,
    out: &Slice<f32>,
    rows: &Slice<u8>,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    let rounded = gpu.rounded_to_int8(out, cols).unwrap();
    (gpu.download(rows).unwrap(), gpu.download(&rounded).unwrap())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Each stream norms as on the host, up to twice the width a block's threads load at once.
    #[test]
    fn streams_norm_as_on_the_host(
        architecture in architecture(),
        tokens in 1_usize..3,
        copies in 1_usize..5,
        dim in (1_usize..129).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let streams = values(seed, tokens * copies * dim, 3.0);
        let weight = values(seed ^ 1, copies * dim, 1.5);
        let mut want = Vec::new();
        for (row, stream) in streams.chunks_exact(dim).enumerate() {
            want.extend(norm(stream, &weight[row % copies * dim..][..dim], 1e-6));
        }
        let (on, weight) = (gpu.upload(&streams).unwrap(), gpu.upload(&weight).unwrap());
        let got = normed_rows(kernels, &on, &weight, dim, false);
        assert_close(&floats(gpu, got.floats()), &want, 1e-5, "normed streams");
    }

    /// A token's streams norm to the same bits and int8 row alone, where a row spreads over
    /// blocks, as among enough tokens to take a block a row.
    #[test]
    fn few_rows_norm_as_in_a_batch(
        architecture in architecture(),
        copies in 1_usize..5,
        dim in (1_usize..65).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let tokens = 64;
        let streams = values(seed, tokens * copies * dim, 3.0);
        let weight = gpu.upload(&values(seed ^ 1, copies * dim, 1.5)).unwrap();
        let normed = |streams: &[f32]| {
            let out = normed_rows(kernels, &gpu.upload(streams).unwrap(), &weight, dim, true);
            let bits: Vec<u32> = floats(gpu, out.floats()).iter().map(|f| f.to_bits()).collect();
            (bits, gpu.download(out.rounded.as_ref().unwrap()).unwrap())
        };
        let (all, all_rows) = normed(&streams);
        let (one, one_rows) = normed(&streams[..copies * dim]);
        prop_assert_eq!(&one[..], &all[..copies * dim], "floats");
        prop_assert_eq!(&one_rows[..], &all_rows[..int8_row_bytes(copies * dim)], "int8 row");
    }

    /// A hyper read's kernels write the int8 rows of the floats they write, as `round_to_int8`
    /// rounds them, and the same floats as without the rows.
    #[test]
    fn hyper_reads_round_what_they_write(
        architecture in architecture(),
        tokens in 1_usize..5,
        copies in 1_usize..5,
        dim in (1_usize..5).prop_map(|n| 32 * n),
        rank in (1_usize..9).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let streams = gpu.upload(&values(seed, tokens * copies * dim, 3.0)).unwrap();
        let weight = gpu.upload(&values(seed ^ 1, copies * dim, 1.5)).unwrap();
        let normed = normed_rows(kernels, &streams, &weight, dim, true);
        let alone = normed_rows(kernels, &streams, &weight, dim, false);
        prop_assert_eq!(bits(normed.floats()), bits(alone.floats()), "normed floats");
        let rows = normed.rounded.as_ref().unwrap();
        let (got, want) = rows_and_rounded(gpu, normed.floats(), rows, copies * dim);
        prop_assert_eq!(got, want, "normed rows");

        let stride = rank + copies;
        let projected = gpu.upload(&values(seed ^ 2, tokens * stride, 6.0)).unwrap();
        let mut rows = int8_rows(gpu, tokens * rank, rank);
        let low = kernels.hyper_low(&projected, stride, rank, copies, Some(&mut *rows)).unwrap();
        let alone = kernels.hyper_low(&projected, stride, rank, copies, None).unwrap();
        prop_assert_eq!(bits(&low), bits(&alone), "bottleneck floats");
        let (got, want) = rows_and_rounded(gpu, &low, &rows, rank);
        prop_assert_eq!(got, want, "bottleneck rows");

        let gates = gpu.upload(&values(seed ^ 3, tokens * copies * dim, 4.0)).unwrap();
        let mix = |way, rows: Option<&mut Slice<u8>>| kernels.hyper_mix_by(way, normed.floats(), &gates, dim, copies, rows).unwrap();
        let alone = mix(Way::StreamsInTurn, None);
        prop_assert_eq!(bits(&mix(Way::StreamsAhead, None)), bits(&alone), "mixed ahead");
        for way in MIXES {
            let mut rows = int8_rows(gpu, tokens * dim, dim);
            let mixed = mix(way, Some(&mut *rows));
            prop_assert_eq!(bits(&mixed), bits(&alone), "mixed floats, {:?}", way);
            let (got, want) = rows_and_rounded(gpu, &mixed, &rows, dim);
            prop_assert_eq!(got, want, "mixed rows, {:?}", way);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Each token's MoE output written in its parts, its gate made ahead or by the write, adds to its
    /// streams the bits that `add_gated`, `add_picks` and `hyper_write` add, one after another.
    #[test]
    fn moe_parts_write_as_their_sum(
        architecture in architecture(),
        tokens in 1..=PERSIST_TOKENS,
        copies in 1_usize..5,
        dim in 1_usize..2600,
        count in 1_usize..13,
        rank in 1_usize..40,
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let up = |s: u64, n, scale| gpu.upload(&values(seed ^ s, n, scale)).unwrap();
        let (shared, x, gate) = (up(1, tokens * dim, 2.0), up(2, tokens * dim, 1.0), up(3, dim, 0.1));
        let picked = up(4, tokens * count * dim, 1.0);
        let projected = up(5, tokens * (rank + copies), 3.0);
        let streams = values(seed ^ 6, tokens * copies * dim, 4.0);

        let mut want = gpu.upload(&streams).unwrap();
        let mut out = gpu.zeros(tokens * dim).unwrap();
        kernels.add_gated(&mut out, &shared, &x, &gate).unwrap();
        let order: Vec<u32> = (0..u32::try_from(tokens * count).unwrap()).collect();
        let order = gpu.upload(&order).unwrap();
        kernels.rows.add_picks(&picked, &order.slice(..), &mut out, count).unwrap();
        kernels.hyper_write(&mut want, &out, &projected, rank, copies).unwrap();

        let made = kernels.shared_gates(&x, &gate).unwrap();
        for gates in [SharedGates::Made(&made), SharedGates::Of { x: &x, weight: &gate }] {
            let mut got = gpu.upload(&streams).unwrap();
            let parts = MoeParts { shared: &shared, gates, picked: &picked };
            kernels.hyper_write_parts(&mut got, &parts, &projected, rank, copies).unwrap();
            prop_assert_eq!(bits(&got), bits(&want));
        }
    }
}

/// A GPU matrix of `rows` rows of `cols` values of `kind`, random blocks whose scales lie within ±1.
fn drawn(gpu: &'static Gpu, kind: NumberFormat, rows: usize, cols: usize, seed: u64) -> GpuMatrix {
    let bytes = quant::fixture::drawn(kind, rows, cols, &mut StdRng::seed_from_u64(seed));
    matrix_of(gpu, kind, [rows, cols], &bytes)
}

/// [`drawn`] of a size that gives products with values near 1 values near 1.
fn drawn_to_size(gpu: &Gpu, kind: NumberFormat, rows: usize, cols: usize, seed: u64) -> GpuMatrix {
    let bytes = quant::fixture::drawn_to_size(kind, rows, cols, &mut StdRng::seed_from_u64(seed));
    matrix_of(gpu, kind, [rows, cols], &bytes)
}

/// The GPU matrix of the `bytes` of rows and columns `shape`.
fn matrix_of(gpu: &Gpu, kind: NumberFormat, shape: [usize; 2], bytes: &[u8]) -> GpuMatrix {
    let dims = [shape[1], shape[0]].map(|n| u64::try_from(n).unwrap());
    gpu.matrix(&Matrix::new(kind, &dims, bytes).unwrap())
        .unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A single token's bottleneck, gates and mix in one launch give the bits and int8 row that
    /// `hyper_low`, the up projection's product and `hyper_mix` give one after another.
    #[test]
    fn a_tokens_read_through_up_in_one_launch_as_in_three(
        architecture in architecture(),
        (kind, rank) in prop_oneof![
            (Just(NumberFormat::Q8_0), prop_oneof![Just(128_usize), Just(256), Just(512)]),
            (Just(NumberFormat::Q4_K), prop_oneof![Just(256_usize), Just(512)]),
            (Just(NumberFormat::Q6_K), prop_oneof![Just(256_usize), Just(512)]),
        ],
        copies in 1_usize..5,
        dim in (1_usize..9).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let copies = copies.min(16 / (rank / 64));
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let up = drawn(gpu, kind, copies * dim, rank, seed);
        prop_assert!(kernels.reads_up(&up, dim, copies));
        let projected = gpu.upload(&values(seed ^ 2, rank + copies, 6.0)).unwrap();
        let normed = gpu.upload(&values(seed ^ 3, copies * dim, 2.0)).unwrap();

        let mut low_rows = int8_rows(gpu, rank, rank);
        let low = kernels.hyper_low(&projected, rank + copies, rank, copies, Some(&mut *low_rows)).unwrap();
        let mut gates = gpu.zeros(copies * dim).unwrap();
        up.apply(gpu, Tokens::Rounded(&low, &low_rows), &mut gates).unwrap();
        let mut want_rows = int8_rows(gpu, dim, dim);
        let want = kernels.hyper_mix(&normed, &gates, dim, copies, Some(&mut *want_rows)).unwrap();

        let mut got_rows = int8_rows(gpu, dim, dim);
        let got = kernels
            .hyper_read_up(&projected, &up, &normed, dim, copies, Some(&mut *got_rows))
            .unwrap();
        prop_assert_eq!(bits(&got), bits(&want), "mixed");
        prop_assert_eq!(gpu.download(&got_rows).unwrap(), gpu.download(&want_rows).unwrap(), "int8 row");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A single token's products with an out projection, added to its streams in one launch, give
    /// the bits of the single-token product and then `hyper_write`.
    #[test]
    fn a_tokens_out_products_write_the_streams_as_hyper_write(
        architecture in architecture(),
        kind in select(&[NumberFormat::Q8_0, NumberFormat::Q6_K, NumberFormat::Q5_K, NumberFormat::Q4_K][..]),
        dim in 1_usize..300,
        cols in (1_usize..17).prop_map(|n| 256 * n),
        copies in 1..=MOST_COPIES,
        rank in 1_usize..40,
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let out = drawn(gpu, kind, dim, cols, seed);
        prop_assert!(kernels.writes_out(&out, copies));
        let y = gpu.upload(&values(seed ^ 1, cols, 1.0)).unwrap();
        let rows = gpu.rounded_to_int8(&y, cols).unwrap();
        let projected = gpu.upload(&values(seed ^ 2, rank + copies, 3.0)).unwrap();
        let streams = values(seed ^ 3, copies * dim, 4.0);

        let mut products = gpu.zeros(dim).unwrap();
        out.apply(gpu, Tokens::Rounded(&y, &rows), &mut products).unwrap();
        let mut want = gpu.upload(&streams).unwrap();
        kernels.hyper_write(&mut want, &products, &projected, rank, copies).unwrap();
        let mut got = gpu.upload(&streams).unwrap();
        kernels.hyper_write_out(&mut got, &out, &rows, &projected, rank, copies).unwrap();
        prop_assert_eq!(bits(&got), bits(&want));
    }
}

/// The types of matrices whose rows CUDA's architectures spread for a few tokens.
const SPREAD: [NumberFormat; 8] = [
    NumberFormat::Q8_0,
    NumberFormat::Q6_K,
    NumberFormat::Q5_K,
    NumberFormat::Q4_K,
    NumberFormat::Q3_K,
    NumberFormat::Q2_K,
    NumberFormat::IQ4_XS,
    NumberFormat::IQ4_NL,
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// A few tokens' products with an out projection, added to their streams in one launch, give the bits
    /// of the products and then `hyper_write`, whatever share of a warp a token's streams take.
    #[test]
    fn a_few_tokens_out_products_write_the_streams_as_hyper_write(
        architecture in architecture(),
        kind in select(SPREAD.to_vec()),
        tokens in 2_usize..9,
        dim in 1_usize..300,
        cols in (1_usize..17).prop_map(|n| 256 * n),
        copies in 1_usize..9,
        rank in 1_usize..40,
        first in select(vec![Way::TokensFirst, Way::ChunkFirst, Way::PlainChunkFirst]),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let out = drawn(gpu, kind, dim, cols, seed);
        gpu.first_chunk_in(first, &out, dim, tokens);
        if !kernels.writes_few_out(&out, tokens, copies) {
            prop_assert!(!spreads_all(gpu, &[kind]));
            return Ok(());
        }
        let y = gpu.upload(&values(seed ^ 1, tokens * cols, 1.0)).unwrap();
        let rows = gpu.rounded(out.rounding().unwrap(), &y, cols).unwrap();
        let projected = gpu.upload(&values(seed ^ 2, tokens * (rank + copies), 3.0)).unwrap();
        let streams = values(seed ^ 3, tokens * copies * dim, 4.0);

        let mut products = gpu.zeros(tokens * dim).unwrap();
        out.apply(gpu, &y, &mut products).unwrap();
        let mut want = gpu.upload(&streams).unwrap();
        kernels.hyper_write(&mut want, &products, &projected, rank, copies).unwrap();
        let mut got = gpu.upload(&streams).unwrap();
        kernels.hyper_write_few_out(&mut got, &out, &rows, &projected, rank, copies).unwrap();
        prop_assert_eq!(bits(&got), bits(&want));
    }
}

/// The read through the up projection in one launch takes only the shapes and types its kernels
/// multiply in a block, and leaves the rest to the three kernels.
#[test]
fn a_read_through_up_in_one_launch_takes_what_a_block_holds() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (dim, rank) = (64, 256);
        assert!(kernels.reads_up(&drawn(gpu, NumberFormat::Q8_0, 4 * dim, rank, 1), dim, 4));
        assert!(!kernels.reads_up(&drawn(gpu, NumberFormat::Q8_0, 8 * dim, rank, 2), dim, 8));
        assert!(!kernels.reads_up(&drawn(gpu, NumberFormat::Q8_0, 2 * dim, 4096, 3), dim, 2));
        assert!(!kernels.reads_up(&drawn(gpu, NumberFormat::Q8_0, 4 * 48, rank, 4), 48, 4));
        assert!(!kernels.reads_up(&drawn(gpu, NumberFormat::Q8_0, 4 * dim, 64, 5), dim, 4));
    }
}

/// The types of up projections that a launch reads a few tokens through on every architecture.
const UPS: [NumberFormat; 3] = [NumberFormat::Q4_K, NumberFormat::Q6_K, NumberFormat::Q8_0];

/// Qwen3.8-Flash-Next's streams, their injections among the rows of the down projection.
const FLASH_NEXT: ReadShape = ReadShape {
    down: WeightType::Q8_0,
    copies: 4,
    dim: 2560,
    rank: 320,
    apart: false,
};

/// [`FLASH_NEXT`] with the injections by a matrix of their own.
const FLASH_NEXT_APART: ReadShape = ReadShape {
    apart: true,
    ..FLASH_NEXT
};

/// Both models' streams through [`WeightType::BF16`] and [`WeightType::HC8`] matrices.
const FLOATS: [ReadShape; 4] = [
    ReadShape {
        down: WeightType::BF16,
        ..ROUTE_SHAPE.read
    },
    ReadShape {
        down: WeightType::BF16,
        ..FLASH_NEXT
    },
    ReadShape {
        down: WeightType::HC8,
        ..ROUTE_SHAPE.read
    },
    ReadShape {
        down: WeightType::HC8,
        ..FLASH_NEXT
    },
];

/// Qwen4-35B-A3B's streams through a down projection of `down`.
const fn through_down(down: WeightType) -> ReadShape {
    ReadShape {
        down,
        ..ROUTE_SHAPE.read
    }
}

/// The types of down projections that a launch reads Qwen4-35B-A3B's streams through on every architecture, each with
/// those of [`UPS`] that it reads them through behind it.
const DOWNS: [(WeightType, &[NumberFormat]); 3] = [
    (WeightType::Q8_0, &UPS),
    (WeightType::Q4_K, &[NumberFormat::Q4_K]),
    (WeightType::Q6_K, &[NumberFormat::Q4_K, NumberFormat::Q6_K]),
];

/// The shapes of streams that a launch reads a few tokens of on every architecture.
const SHAPES: [ReadShape; 5] = [
    through_down(WeightType::Q8_0),
    through_down(WeightType::Q4_K),
    through_down(WeightType::Q6_K),
    FLASH_NEXT,
    FLASH_NEXT_APART,
];

/// Every kernel that reads streams of `shape` through an up projection of `kind`, after `write` where one waits, of
/// `tokens` tokens at once.
fn at_once<'k>(
    kernels: &'k Kernels,
    shape: ReadShape,
    kind: NumberFormat,
    write: Option<Written>,
    tokens: usize,
) -> impl Iterator<Item = Persistent<'k>> {
    let reading = WeightType::of(kind).map(|up| Reading {
        shape,
        up,
        write,
        router: None,
    });
    ([Sharing::Rows, Sharing::RowsInTwos, Sharing::Columns].into_iter())
        .filter_map(move |sharing| kernels.at_once(reading?, tokens, sharing))
}

/// Whether a row of `cols` values of `kind`, one of [`UPS`], is whole blocks.
fn whole_blocks(kind: NumberFormat, cols: usize) -> bool {
    kind == NumberFormat::Q8_0 || cols.is_multiple_of(256)
}

/// A token's product with `matrix`.
fn product_of(gpu: &'static Gpu, matrix: &GpuMatrix, token: Tokens) -> Buffer<f32> {
    let mut out = gpu.zeros(matrix.rows()).unwrap();
    matrix.apply(gpu, token, &mut out).unwrap();
    out
}

/// The products of the rows of `x` with `matrix`.
fn product(gpu: &'static Gpu, matrix: &GpuMatrix, x: &Slice<f32>) -> Buffer<f32> {
    let mut out = gpu.zeros(x.len() / matrix.cols() * matrix.rows()).unwrap();
    matrix.apply(gpu, x, &mut out).unwrap();
    out
}

/// The mix of a token's `normed` streams through `up` after the bottleneck of `projected`, whose
/// int8 row `up` multiplies, and the mix's int8 row.
fn mixed_through(
    kernels: &Kernels<'static>,
    (projected, stride): (&Slice<f32>, usize),
    up: &GpuMatrix,
    normed: &Slice<f32>,
    ReadShape {
        copies, dim, rank, ..
    }: ReadShape,
) -> (Vec<f32>, Vec<u8>) {
    let gpu = kernels.gpu;
    let mut row = int8_rows(gpu, rank, rank);
    (kernels.hyper_low(projected, stride, rank, copies, Some(&mut *row))).unwrap();
    let row = gpu.download(&row).unwrap();
    let (levels, scales) = row.split_at(rank);
    let scale = |col: usize| f32::from_le_bytes(*scales[col / 32 * 4..].first_chunk().unwrap());
    let low: Vec<f32> = (levels.iter().enumerate())
        .map(|(col, &level)| f32::from(level.cast_signed()) * scale(col))
        .collect();
    let mut gates = gpu.zeros(copies * dim).unwrap();
    up.apply(gpu, Tokens::Floats(&gpu.upload(&low).unwrap()), &mut gates)
        .unwrap();
    let mut rows = int8_rows(gpu, dim, dim);
    let mixed = (kernels.hyper_mix(normed, &gates, dim, copies, Some(&mut *rows))).unwrap();
    (floats(gpu, &mixed), gpu.download(&rows).unwrap())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Each kernel of a persistent launch gives each token of each count it reads the bits of the norm and the down
    /// projection's product, its injections and its mix through the bottleneck's int8 row, for each shape and
    /// type of up it has a kernel for; the bits and int8 row of its read alone or through up alone, where a
    /// launch does either.
    #[test]
    fn a_few_tokens_read_in_one_persistent_launch_as_in_three(
        architecture in architecture(),
        shape in any::<prop::sample::Index>(),
        injects in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let ups = |shape: ReadShape| {
            let whole = UPS.into_iter().filter(move |&kind| whole_blocks(kind, shape.rank));
            whole.filter(move |&kind| {
                at_once(kernels, shape, kind, None, PERSIST_TOKENS).next().is_some()
            })
        };
        let down_rows = |shape: ReadShape| {
            shape.rank + if injects && !shape.apart { shape.copies } else { 0 }
        };
        let shapes = (SHAPES.into_iter())
            .filter(|&shape| ups(shape).next().is_some())
            .filter(|&shape| runs_at_once(kernels, shape, down_rows(shape)))
            .collect::<Vec<_>>();
        if shapes.is_empty() {
            return Ok(());
        }
        let shape = *shape.get(&shapes);
        let ReadShape { copies, dim, rank, apart, .. } = shape;
        let (width, rows, row_bytes) = (copies * dim, down_rows(shape), int8_row_bytes(dim));
        let down = drawn_to_size(gpu, shape.down.format(), rows, width, seed);
        let apart = apart.then(|| drawn_to_size(gpu, NumberFormat::BF16, copies, width, seed ^ 4));
        let all = values(seed ^ 2, PERSIST_TOKENS * width, 3.0);
        let weight = gpu.upload(&values(seed ^ 3, width, 1.5)).unwrap();
        let parts = (all.chunks_exact(width))
            .map(|stream| {
                let streams = gpu.upload(stream).unwrap();
                let normed = normed_rows(kernels, &streams, &weight, dim, true);
                let mut projected = gpu.zeros(down.rows()).unwrap();
                down.apply(gpu, normed.tokens(), &mut projected).unwrap();
                let injected = apart.as_ref().map(|inject| {
                    let mut injected = gpu.zeros(copies).unwrap();
                    inject.apply(gpu, normed.tokens(), &mut injected).unwrap();
                    floats(gpu, &injected)
                });
                (normed, projected, injected)
            })
            .collect::<Vec<_>>();

        for kind in ups(shape) {
            let up = drawn_to_size(gpu, kind, width, rank, seed ^ 1);
            let by = Projections { down: &down, up: &up, inject: apart.as_ref() };
            // The projections, the mixes, their int8 rows and the injections that `kernel` gives of the streams `of`
            // tokens.
            let read = |kernel: Persistent, of: &[f32]| {
                let (streams, tokens) = (gpu.upload(of).unwrap(), of.len() / width);
                let mut rows = int8_rows(gpu, tokens * dim, dim);
                let source = Source::Settled(&streams);
                let read = kernels
                    .read_by(kernel, source, &weight, by, 1e-6, Some(&mut *rows))
                    .unwrap();
                let injected = read.injected.as_ref().map(|injected| floats(gpu, injected));
                let rows = gpu.download(&rows).unwrap();
                (bits_of(gpu, &read.projected), floats(gpu, &read.mixed), rows, injected)
            };
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let through = (parts.iter())
                .map(|(normed, projected, _)| {
                    mixed_through(kernels, (projected, rows), &up, normed.floats(), shape)
                })
                .collect::<Vec<_>>();
            // Each token's mix and int8 row to the bit, by a kernel of its own.
            let exact = (all.chunks_exact(width).zip(&parts))
                .map(|(stream, (normed, projected, _))| {
                    if kernels.reads_up(&up, dim, copies) {
                        let mut row = int8_rows(gpu, dim, dim);
                        let mixed = kernels
                            .hyper_read_up(projected, &up, normed.floats(), dim, copies, Some(&mut *row))
                            .unwrap();
                        return Some((bits_of(gpu, &mixed), gpu.download(&row).unwrap()));
                    }
                    at_once(kernels, shape, kind, None, 1).next().map(|one| {
                        let (_, mixed, row, _) = read(one, stream);
                        (bits(&mixed), row)
                    })
                })
                .collect::<Vec<_>>();
            for tokens in 2..=PERSIST_TOKENS {
                prop_assert!(kernels.reads_persistent(by, dim, copies, tokens), "{tokens} tokens");
            }
            let reads = (1..=PERSIST_TOKENS)
                .flat_map(|tokens| at_once(kernels, shape, kind, None, tokens).map(move |read| (tokens, read)));
            for (tokens, kernel) in reads {
                let sharing = kernel.sharing;
                let (projected, mixed, got_rows, injected) = read(kernel, &all[..tokens * width]);
                for (t, (_, its, its_injected)) in parts[..tokens].iter().enumerate() {
                    let what = format!("token {t} of {tokens} through {kind:?} by {sharing:?}");
                    prop_assert_eq!(&projected[t * rows..][..rows], bits_of(gpu, its), "projected, {}", what);
                    let (mix, row) = (&mixed[t * dim..][..dim], &got_rows[t * row_bytes..][..row_bytes]);
                    let (want, want_row) = &through[t];
                    assert_close(mix, want, 1e-5, &what);
                    let off = (row[..dim].iter().zip(&want_row[..dim]))
                        .map(|(a, b)| a.cast_signed().abs_diff(b.cast_signed()));
                    prop_assert!(off.max().unwrap() <= 1, "int8 row, {}", what);
                    if let Some((want, want_row)) = &exact[t] {
                        prop_assert_eq!(&bits(mix), want, "mixed, {}", what);
                        prop_assert_eq!(row, &want_row[..], "int8 row, {}", what);
                    }
                    if let Some(want) = its_injected {
                        let got = &injected.as_ref().unwrap()[t * copies..][..copies];
                        assert_close(got, want, 1e-4, "injections");
                    }
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Every read that adds the write that waits for it leaves the streams, and gives the projections, the
    /// injections, the mix and its int8 rows, with the bits of the write and then the read.
    #[test]
    fn a_read_adds_the_write_before_it_as_the_write_by_itself(
        architecture in architecture(),
        read in any::<prop::sample::Index>(),
        tokens in 1..=PERSIST_TOKENS,
        in_parts in any::<bool>(),
        rank in prop_oneof![Just(0_usize), Just(64)],
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let down_rows = |shape: ReadShape| shape.rank + if shape.apart { 0 } else { shape.copies };
        let reads = (SHAPES.into_iter())
            .flat_map(|shape| UPS.map(|kind| (shape, kind)))
            .flat_map(|(shape, kind)| {
                at_once(kernels, shape, kind, Some(Written::Summed), tokens).map(move |read| (read, kind))
            })
            .filter(|(read, _)| fits(kernels, *read, down_rows(read.shape)))
            .collect::<Vec<_>>();
        if reads.is_empty() {
            return Ok(());
        }
        let (joined, kind) = *read.get(&reads);
        let shape = joined.shape;
        let up = WeightType::of(kind).unwrap();
        let picks = kernels.write_reads_through(up, shape).unwrap().picks;
        let ReadShape { copies, dim, apart, .. } = shape;
        let (width, rows) = (copies * dim, down_rows(shape));
        let picks = in_parts.then_some(picks);
        let down = drawn_to_size(gpu, shape.down.format(), rows, width, seed);
        let up = drawn_to_size(gpu, kind, width, shape.rank, seed ^ 1);
        let inject = apart.then(|| drawn_to_size(gpu, NumberFormat::BF16, copies, width, seed ^ 2));
        let by = Projections { inject: inject.as_ref(), ..through(&down, &up) };
        let sent = |n: u64, len, size| gpu.upload(&values(seed ^ n, len, size)).unwrap();
        let weight = sent(3, width, 1.5);
        let (out, projected) = (sent(4, tokens * dim, 2.0), sent(5, tokens * (rank + copies), 4.0));
        let gates = sent(6, tokens, 1.0);
        let picked = picks.map(|picks| sent(7, tokens * picks * dim, 1.0));
        let parts = picked.as_ref().map(|picked| MoeParts { shared: &out, gates: SharedGates::Made(&gates), picked });
        // What the read of `count` tokens' streams by `kernel` gives of the first `tokens`.
        let read = |kernel: Persistent, streams: Source, count: usize| {
            let mut rows = int8_rows(gpu, count * dim, dim);
            let read = kernels
                .read_by(kernel, streams, &weight, by, 1e-6, Some(&mut *rows))
                .unwrap();
            let floats = [Some(read.projected), Some(read.mixed), read.injected];
            let bits = floats.map(|part| {
                let part = part?;
                let bits = bits_of(gpu, &part);
                Some(bits[..bits.len() / count * tokens].to_vec())
            });
            let rows = gpu.download(&rows).unwrap();
            (bits, rows[..rows.len() / count * tokens].to_vec())
        };

        let mut apart = sent(8, tokens * width, 3.0);
        match &parts {
            Some(parts) => kernels.hyper_write_parts(&mut apart, parts, &projected, rank, copies),
            None => kernels.hyper_write(&mut apart, &out, &projected, rank, copies),
        }
        .unwrap();
        // Where no launch reads so few settled streams, it reads one token's more.
        let count = if kernels.reads_persistent(by, dim, copies, tokens) { tokens } else { tokens + 1 };
        let mut settled = floats(gpu, &apart);
        settled.resize(count * width, 1.0);
        let settling = at_once(kernels, shape, kind, None, count).next().unwrap();
        let want = read(settling, Source::Settled(&gpu.upload(&settled).unwrap()), count);

        let mut together = sent(8, tokens * width, 3.0);
        let out = parts.map_or(BlockOutput::Summed(&out), BlockOutput::Parts);
        let waiting = Source::Writing(&mut together, Write { out, projected: &projected, rank });
        let got = read(joined, waiting, tokens);
        prop_assert!(bits_of(gpu, &together) == bits_of(gpu, &apart), "streams of {tokens}");
        prop_assert!(got == want, "a read of {tokens}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// A read in clusters leaves the streams, and gives the projections, the mixes, their int8 rows and the injections,
    /// with the bits of the write that waits for it, if any, and then the read of each token by itself.
    #[test]
    fn a_cluster_reads_streams_as_each_tokens_own_read_does(
        read in any::<prop::sample::Index>(),
        tokens in 1..=PERSIST_TOKENS,
        (writes, in_parts) in any::<(bool, bool)>(),
        injects in any::<bool>(),
        rank in prop_oneof![Just(0_usize), Just(64)],
        seed in any::<u64>(),
    ) {
        let Some(kernels) = &*IN_CLUSTERS else { return Ok(()) };
        let gpu = kernels.gpu;
        let (shape, up, reads) = read.get(&kernels.cluster_reads);
        let ReadShape { copies, dim, apart, .. } = *shape;
        let (width, rows) = (copies * dim, shape.rank + if injects && !apart { copies } else { 0 });
        let down = drawn_to_size(gpu, shape.down.format(), rows, width, seed);
        let up = drawn_to_size(gpu, up.format(), width, shape.rank, seed ^ 1);
        if !kernels.reads_up(&up, dim, copies) && !runs_at_once(kernels, *shape, rows) {
            return Ok(());
        }
        let inject = apart.then(|| drawn_to_size(gpu, NumberFormat::BF16, copies, width, seed ^ 2));
        let by = Projections { inject: inject.as_ref(), ..through(&down, &up) };
        let sent = |n: u64, len, size| gpu.upload(&values(seed ^ n, len, size)).unwrap();
        let weight = sent(3, width, 1.5);
        let (out, projected) = (sent(4, tokens * dim, 2.0), sent(5, tokens * (rank + copies), 4.0));
        let gates = sent(6, tokens, 1.0);
        let picked = in_parts.then(|| sent(7, tokens * reads.picks * dim, 1.0));
        let parts = picked.as_ref().map(|picked| MoeParts { shared: &out, gates: SharedGates::Made(&gates), picked });
        let mut apart = sent(8, tokens * width, 3.0);
        if writes {
            match &parts {
                Some(parts) => kernels.hyper_write_parts(&mut apart, parts, &projected, rank, copies),
                None => kernels.hyper_write(&mut apart, &out, &projected, rank, copies),
            }
            .unwrap();
        }
        let want = read_by_themselves(kernels, &apart, &weight, by, (dim, copies));

        let mut together = sent(8, tokens * width, 3.0);
        let out = parts.map_or(BlockOutput::Summed(&out), BlockOutput::Parts);
        let streams = if writes {
            Source::Writing(&mut together, Write { out, projected: &projected, rank })
        } else {
            Source::Settled(&together)
        };
        let mut got_rows = int8_rows(gpu, tokens * dim, dim);
        let got = kernels
            .hyper_read_persistent(
                streams, &weight, by, dim, copies, 1e-6, Some(&mut *got_rows), Way::InCluster,
            )
            .unwrap();
        prop_assert!(bits_of(gpu, &together) == bits_of(gpu, &apart), "streams of {tokens}");
        prop_assert!(bits_of(gpu, &got.projected) == want.projected, "projections of {tokens}");
        prop_assert!(bits_of(gpu, &got.mixed) == want.mixed, "mixes of {tokens}");
        prop_assert!(gpu.download(&got_rows).unwrap() == want.rows, "int8 rows of {tokens}");
        let injected = got.injected.map_or_else(Vec::new, |injected| bits_of(gpu, &injected));
        prop_assert!(injected == want.injected, "injections of {tokens}");
    }
}

/// Reads in clusters that each add what the read before them made to the streams, whose kernels in clusters start beside
/// those before them where the card lets them, give the bits of reads whose kernels start one after another.
#[test]
fn reads_in_clusters_that_start_early_see_what_the_reads_before_them_made() {
    for gpu in own_with_stand_ins().filter(|gpu| gpu.backend().clustered().is_some()) {
        let gpu = &*gpu;
        let kernels = Kernels::new(gpu).unwrap();
        let (dim, copies, rank, tokens) = (2048, 4, 256, 3);
        let width = copies * dim;
        let down = drawn_to_size(gpu, NumberFormat::Q8_0, rank + copies, width, 1);
        let up = drawn_to_size(gpu, NumberFormat::Q4_K, width, rank, 2);
        let by = through(&down, &up);
        let weight = gpu.upload(&values(3, width, 1.5)).unwrap();
        let start = values(4, tokens * width, 3.0);
        let (first_out, first_projected) = (
            gpu.upload(&values(5, tokens * dim, 2.0)).unwrap(),
            gpu.upload(&values(6, tokens * (rank + copies), 4.0))
                .unwrap(),
        );
        let reads = || {
            let mut streams = gpu.upload(&start).unwrap();
            let mut last: Option<(Buffer<f32>, Buffer<f32>)> = None;
            for _ in 0..6 {
                let (out, projected) = (last.as_ref())
                    .map_or((&first_out, &first_projected), |(mixed, projected)| {
                        (mixed, projected)
                    });
                let write = Write {
                    out: BlockOutput::Summed(out),
                    projected,
                    rank,
                };
                let source = Source::Writing(&mut streams, write);
                let read = kernels
                    .hyper_read_persistent(
                        source,
                        &weight,
                        by,
                        dim,
                        copies,
                        1e-6,
                        None,
                        Way::InCluster,
                    )
                    .unwrap();
                last = Some((read.mixed, read.projected));
            }
            (streams, last.expect("reads"))
        };
        let bits = |(streams, (mixed, projected)): (Buffer<f32>, (Buffer<f32>, Buffer<f32>))| {
            [streams, mixed, projected].map(|made| {
                let made = gpu.download(&made).unwrap();
                made.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            })
        };
        let want = bits(reads());
        // SAFETY: the reads' work is on the work's queue alone.
        let untracked = unsafe { gpu.untracked() };
        let early = reads();
        drop(untracked);
        assert_eq!(bits(early), want);
    }
}

/// The bits that a read of a few tokens' streams gives, and the int8 rows of its mixes.
#[derive(Default)]
struct ReadBits {
    projected: Vec<u32>,
    mixed: Vec<u32>,
    rows: Vec<u8>,
    /// Those by a matrix of their own.
    injected: Vec<u32>,
}

/// The read of each token of `streams`, `copies` of `dim` values, by itself: its norms, its product and its mix in a
/// launch each, or all in one where none does the mix alone.
fn read_by_themselves(
    kernels: &'static Kernels<'static>,
    streams: &Slice<f32>,
    weight: &Slice<f32>,
    by: Projections,
    (dim, copies): (usize, usize),
) -> ReadBits {
    let gpu = kernels.gpu;
    let mut read = ReadBits::default();
    for stream in floats(gpu, streams).chunks_exact(copies * dim) {
        let stream = gpu.upload(stream).unwrap();
        let mut row = int8_rows(gpu, dim, dim);
        let its_row = Some(&mut *row);
        let (projected, mixed) = if kernels.reads_up(by.up, dim, copies) {
            let normed = normed_rows(kernels, &stream, weight, dim, true);
            let projected = product_of(gpu, by.down, normed.tokens());
            let mixed = kernels
                .hyper_read_up(&projected, by.up, normed.floats(), dim, copies, its_row)
                .unwrap();
            (projected, mixed)
        } else {
            let its = Source::Settled(&stream);
            let own = kernels
                .hyper_read_persistent(its, weight, by, dim, copies, 1e-6, its_row, Way::ByRows)
                .unwrap();
            let injected = own.injected.iter();
            (read.injected).extend(injected.flat_map(|injected| bits_of(gpu, injected)));
            (own.projected, own.mixed)
        };
        read.projected.extend(bits_of(gpu, &projected));
        read.mixed.extend(bits_of(gpu, &mixed));
        read.rows.extend(gpu.download(&row).unwrap());
    }
    read
}

/// The bits of the floats of `v`.
fn bits_of(gpu: &'static Gpu, v: &Slice<f32>) -> Vec<u32> {
    floats(gpu, v).iter().map(|f| f.to_bits()).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// The hyper reads of 1 to 8 tokens through BF16 or HC8 projections in one persistent launch give the bits
    /// and int8 rows of the norm, the down projection, the bottleneck, the up projection and the mix one
    /// after another.
    #[test]
    fn a_few_tokens_read_through_floats_in_one_launch_as_in_five(
        architecture in architecture(),
        shape in prop::sample::select(FLOATS.as_slice()),
        injects in any::<bool>(),
        rounds in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let ReadShape { copies, dim, rank, .. } = shape;
        let (width, kind) = (copies * dim, shape.down.format());
        let drawn = |rows, cols, n| drawn_to_size(gpu, kind, rows, cols, seed ^ n);
        let down = drawn(if injects { rank + copies } else { rank }, width, 1);
        let up = drawn(width, rank, 2);
        let by = through(&down, &up);
        let weight = gpu.upload(&values(seed ^ 4, width, 1.5)).unwrap();
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for tokens in 1..=PERSIST_TOKENS {
            let read = at_once(kernels, shape, kind, None, tokens).next();
            if !read.is_some_and(|read| fits(kernels, read, down.rows())) {
                continue;
            }
            prop_assert!(kernels.reads_persistent(by, dim, copies, tokens));
            let streams = gpu.upload(&values(seed ^ 3, tokens * width, 3.0)).unwrap();
            let [mut want_rows, mut got_rows] = [(); 2].map(|()| int8_rows(gpu, tokens * dim, dim));

            let normed = normed_rows(kernels, &streams, &weight, dim, false).into_floats();
            let projected = product(gpu, &down, &normed);
            let low = kernels.hyper_low(&projected, down.rows(), rank, copies, None).unwrap();
            let gates = product(gpu, &up, &low);
            let rows = rounds.then_some(&mut *want_rows);
            let mixed = kernels.hyper_mix(&normed, &gates, dim, copies, rows).unwrap();

            let rows = rounds.then_some(&mut *got_rows);
            let got = kernels
                .hyper_read_persistent(Source::Settled(&streams), &weight, by, dim, copies, 1e-6, rows, Way::ByRows)
                .unwrap();
            prop_assert!(bits(&got.projected) == bits(&projected), "projected of {tokens}");
            prop_assert!(bits(&got.mixed) == bits(&mixed), "mixed of {tokens}");
            prop_assert!(got.injected.is_none());
            let [got_rows, want_rows] =
                [&got_rows, &want_rows].map(|rows| gpu.download(rows).unwrap());
            prop_assert!(got_rows == want_rows, "int8 rows of {tokens}");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(3))]

    /// Many tokens' read in f16 gives the bits of the kernels it merges in the forms that delta nets, a shared expert
    /// and routed ones read and in any others, with the injections in rows of the down projection or of a matrix of
    /// their own, and leaves the streams as the write before it does by itself.
    #[test]
    fn many_tokens_read_in_f16_as_kernel_by_kernel(
        tokens in 1024_usize..1200,
        dim in (1_usize..9).prop_map(|n| 32 * n),
        rank in (1_usize..3).prop_map(|n| 64 * n),
        apart in any::<bool>(),
        written in proptest::option::of(prop_oneof![Just(0_usize), Just(64)]),
        drawn_forms in forms(),
        seed in any::<u64>(),
    ) {
        let reading = |kernels: &&Kernels| !kernels.gpu.backend().many_reads().is_empty();
        for kernels in OWN.iter().filter(reading) {
            let (gpu, copies) = (kernels.gpu, 4);
            let width = copies * dim;
            let drawn = |rows, cols, n| drawn_to_size(gpu, NumberFormat::Q8_0, rows, cols, seed ^ n);
            let down = drawn(if apart { rank } else { rank + copies }, width, 2);
            let (up, own) = (drawn(width, rank, 3), drawn(copies, width, 4));
            let by = Projections { inject: apart.then_some(&own), ..through(&down, &up) };
            prop_assert!(kernels.reads_many(by, dim, copies, tokens));
            let start = values(seed, tokens * width, 3.0);
            let mut streams = gpu.upload(&start).unwrap();
            let weight = gpu.upload(&values(seed ^ 1, width, 1.5)).unwrap();
            let written = written.map(|rank| {
                let out = gpu.upload(&values(seed ^ 5, tokens * dim, 2.0)).unwrap();
                let projected = gpu.upload(&values(seed ^ 6, tokens * (rank + copies), 4.0)).unwrap();
                kernels.hyper_write(&mut streams, &out, &projected, rank, copies).unwrap();
                (out, projected, rank)
            });
            let write = written.as_ref().map(|(out, projected, rank)| Write { out: &**out, projected, rank: *rank });

            let normed = normed_rows(kernels, &streams, &weight, dim, false).into_floats();
            let projected = product(gpu, &down, &normed);
            let low = kernels.hyper_low(&projected, down.rows(), rank, copies, None).unwrap();
            let mixed = kernels.hyper_mix(&normed, &product(gpu, &up, &low), dim, copies, None).unwrap();
            let injected = if apart { product(gpu, &own, &normed) } else { projected };

            let rounded = gpu.download(&gpu.rounded_to_int8(&mixed, dim).unwrap()).unwrap();
            let (mixed, streams) = (floats(gpu, &mixed), floats(gpu, &streams));
            let both = Forms::FLOATS | Forms::HALVES;
            let all = [Forms::HALVES, both, both | Forms::int8(Rounding::Plain), drawn_forms];
            // Whatever number of tokens the read takes at once, as passes time each in turn.
            for pass in 0..64 {
                gpu.begin_pass();
                for &forms in if pass == 0 { &all[..] } else { &all[2..3] } {
                    let mut together = gpu.upload(&start).unwrap();
                    let read = kernels
                        .hyper_read_many(&mut together, write, &weight, by, dim, copies, 1e-6, forms)
                        .unwrap();
                    prop_assert!(floats(gpu, &together) == streams, "streams of {forms:?}");
                    let (f32s, f16s) = (&read.mixed.floats, &read.mixed.halves);
                    let int8 = read.mixed.int8.find(Rounding::Plain);
                    prop_assert!(f32s.is_some() || !forms.floats && forms.int8.find(Rounding::Rotated).is_none());
                    prop_assert!(f16s.is_some() || !forms.halves);
                    prop_assert!(int8.is_some() || !forms.plain());
                    if let Some(rows) = f32s {
                        prop_assert!(floats(gpu, rows) == mixed, "f32 of {forms:?}");
                    }
                    if let Some(rows) = f16s {
                        prop_assert!(gpu.download(rows).unwrap() == halves(&mixed), "f16 of {forms:?}");
                    }
                    if let Some(rows) = int8 {
                        prop_assert!(gpu.download(rows).unwrap() == rounded, "int8 of {forms:?}");
                    }
                    let injections = |rows: &[f32]| -> Vec<f32> {
                        let rows = rows.chunks_exact(rows.len() / tokens);
                        rows.flat_map(|row| row[row.len() - copies..].to_vec()).collect()
                    };
                    prop_assert_eq!(
                        injections(&floats(gpu, &read.projected)),
                        injections(&floats(gpu, &injected))
                    );
                }
                if gpu.end_pass(true).unwrap() == 0 {
                    break;
                }
            }
            gpu.end_trial();
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A long read's norms have the bits of `norm_rows` in f16 whether a thread loads its weights before the sum or
    /// after, for streams of which it holds all weights and for longer ones, and leave the streams as `hyper_write` does.
    #[test]
    fn a_long_reads_norms_are_those_of_norm_rows_either_way(
        tokens in 1_usize..6,
        dim in prop_oneof![(1_usize..9).prop_map(|n| 32 * n), (60_usize..100).prop_map(|n| 32 * n)],
        written in any::<bool>(),
        seed in any::<u64>(),
    ) {
        for kernels in KERNELS.each() {
            let (gpu, rank) = (kernels.gpu, 64);
            for many in &kernels.many {
                let copies = many.copies;
                let start = values(seed, tokens * copies * dim, 3.0);
                let weight = gpu.upload(&values(seed ^ 1, copies * dim, 1.5)).unwrap();
                let out = gpu.upload(&values(seed ^ 2, tokens * dim, 2.0)).unwrap();
                let projected = gpu.upload(&values(seed ^ 3, tokens * (rank + copies), 4.0)).unwrap();
                let mut streams = gpu.upload(&start).unwrap();
                if written {
                    kernels.hyper_write(&mut streams, &out, &projected, rank, copies).unwrap();
                }
                let normed = floats(gpu, &normed_rows(kernels, &streams, &weight, dim, false).into_floats());
                let write = written.then_some(Write { out: &*out, projected: &projected, rank });
                let read = LongRead { many, weight: &weight, dim, copies, rank, eps: 1e-6 };
                for way in [Way::WeightsFirst, Way::WeightsAfter] {
                    let mut own = gpu.upload(&start).unwrap();
                    let (got, _) = kernels.norm_in_half_by(way, &read, &mut own, write, &(0..tokens)).unwrap();
                    prop_assert!(gpu.download(&got).unwrap() == halves(&normed), "normed, {way:?}");
                    prop_assert!(bits_of(gpu, &own) == bits_of(gpu, &streams), "streams, {way:?}");
                }
            }
        }
    }
}

/// Any set of forms, int8 rows rounded either way among them.
fn forms() -> impl Strategy<Value = Forms> {
    let one = [
        Forms::FLOATS,
        Forms::HALVES,
        Forms::int8(Rounding::Plain),
        Forms::int8(Rounding::Rotated),
    ];
    subsequence(one.to_vec(), 1..=one.len())
        .prop_map(|some| some.into_iter().fold(Forms::NONE, |all, own| all | own))
}

/// A read through `down`, which holds the injections too, and `up`.
fn through<'m>(down: &'m GpuMatrix, up: &'m GpuMatrix) -> Projections<'m> {
    Projections {
        down,
        up,
        inject: None,
    }
}

/// The persistent read takes the projections of the shapes and pairs of types it has a kernel for, where
/// the GPU runs its blocks at once, and leaves the rest to the kernels of each step.
#[test]
fn a_persistent_read_takes_the_shapes_it_has_kernels_for() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let q8 = |rows, cols, seed| drawn(gpu, NumberFormat::Q8_0, rows, cols, seed);
        let down = q8(260, 8192, 1);
        let fits = |shape, kind, rows| {
            at_once(kernels, shape, kind, None, PERSIST_TOKENS)
                .any(|read| fits(kernels, read, rows))
        };
        let reads = |down: &GpuMatrix, up: &GpuMatrix, dim, copies| {
            kernels.reads_persistent(through(down, up), dim, copies, PERSIST_TOKENS)
        };
        let named =
            |down: &GpuMatrix, up: &GpuMatrix| kernels.general_read(through(down, up), 2048, 4);
        for (of, ups) in DOWNS {
            let down = drawn(gpu, of.format(), 260, 8192, 1);
            for &kind in ups {
                let up = drawn(gpu, kind, 8192, 256, 2);
                let by = through(&down, &up);
                assert!(
                    kernels
                        .reads_through(up.kind().unwrap(), through_down(of))
                        .is_some()
                );
                let fits = fits(through_down(of), kind, down.rows());
                assert_eq!(reads(&down, &up, 2048, 4), fits, "{of:?} {kind:?}");
                assert_eq!(named(&down, &up).is_none(), fits, "{of:?} {kind:?}");
                assert!(!kernels.reads_persistent(by, 2048, 4, PERSIST_TOKENS + 1));
            }
        }
        let q5 = |rows, cols| drawn(gpu, NumberFormat::Q5_K, rows, cols, 3);
        assert!(!reads(&down, &q5(8192, 256), 2048, 4));
        assert!(
            named(&down, &q5(8192, 256))
                .unwrap()
                .contains("[Q8_0, Q5_K]")
        );
        assert!(!reads(&q5(260, 8192), &q8(8192, 256, 2), 2048, 4));
        assert!(!reads(&q8(258, 4096, 4), &q8(4096, 256, 5), 2048, 2));
        assert!(!reads(&q8(132, 8192, 6), &q8(8192, 128, 7), 2048, 4));
        let (down, up) = (q8(320, 10_240, 8), q8(10_240, 320, 9));
        let fits = fits(FLASH_NEXT_APART, NumberFormat::Q8_0, down.rows());
        assert_eq!(reads(&down, &up, 2560, 4), fits);
        for (kind, rows, takes) in [
            (NumberFormat::BF16, 4, fits),
            (NumberFormat::F16, 4, false),
            (NumberFormat::BF16, 2, false),
        ] {
            let by = Projections {
                inject: Some(&drawn(gpu, kind, rows, 10_240, 10)),
                ..through(&down, &up)
            };
            let read = kernels.reads_persistent(by, 2560, 4, PERSIST_TOKENS);
            assert_eq!(read, takes, "{rows} injections of {kind:?}");
        }
    }
}

/// A persistent read whose blocks all run passes the check. One whose blocks do not ends and fails
/// the check, once, and reads are no longer persistent.
#[cfg(feature = "arc")]
#[test]
fn a_read_short_of_a_block_gives_up_waiting() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        if !matches!(gpu.architecture(), Architecture::OpenCl | Architecture::Xe2) {
            continue;
        }
        let kernels = Kernels::new(gpu).unwrap();
        let shape = ROUTE_SHAPE.read;
        let ReadShape {
            copies, dim, rank, ..
        } = shape;
        let (width, rows) = (copies * dim, rank + copies);
        let matrices = [(rows, width), (width, rank)]
            .map(|(rows, cols)| drawn(gpu, NumberFormat::Q8_0, rows, cols, 1));
        let weights = matrices.each_ref().map(GpuMatrix::bytes);
        let [streams, norm] = [2, 3].map(|seed| gpu.upload(&values(seed, width, 1.5)).unwrap());
        let [down, up] = &matrices;
        let persistent = || kernels.reads_persistent(through(down, up), dim, copies, 1);
        let fits = runs_at_once(&kernels, shape, rows);
        if fits {
            kernels
                .hyper_read_persistent(
                    Source::Settled(&streams),
                    &norm,
                    through(down, up),
                    dim,
                    copies,
                    1e-6,
                    None,
                    Way::ByRows,
                )
                .unwrap();
        }
        kernels.check_reads().unwrap();
        assert_eq!(persistent(), fits);
        let [mut projected, mut mixed, mut sums] =
            [rows, dim, copies * NORM_WARPS].map(|len| gpu.zeros(len).unwrap());
        let mut x_row = int8_rows(gpu, width, width);
        let blocks = shape.blocks(rows);
        let (sizes, eps, count, null) = ([rows, blocks].map(int), 1e-6_f32, int(1), 0_u64);
        let mut launch = gpu.launcher(
            at_once(&kernels, shape, NumberFormat::Q8_0, None, 1)
                .next()
                .unwrap()
                .function,
        );
        launch
            .arg(&*streams)
            .arg(&*norm)
            .arg(&weights[0])
            .arg(&weights[1]);
        launch.arg(&null);
        launch.arg(&mut *projected).arg(&mut *mixed);
        launch.arg(&null).arg(&null);
        launch
            .arg(&mut *x_row)
            .arg(&mut *sums)
            .arg(&*kernels.arrived);
        launch.arg(&sizes[0]).arg(&sizes[1]).arg(&eps).arg(&count);
        launch.arg(&count);
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks - 1).unwrap(), 1, 1),
            block_dim: (shape.threads(), 1, 1),
            shared_mem_bytes: 0,
        };
        // Launched as every read, so that a read of the card's other queue starts after its blocks ended.
        // SAFETY: the arguments are those of the read for a token, its outputs the test's own.
        unsafe { launch.launch_cooperative(config) }.unwrap();
        kernels.unchecked.store(true, Ordering::Relaxed);
        assert!(matches!(kernels.check_reads(), Err(GpuError::GaveUp)));
        assert!(!persistent());
        kernels.check_reads().unwrap();
    }
}

/// Whether `kernels`' GPU runs at once every block that `read` through `down_rows` rows waits for at its barriers.
fn fits(kernels: &Kernels, read: Persistent, down_rows: usize) -> bool {
    read.blocks(down_rows) <= kernels.resident(read)
}

/// Whether every persistent and routed read of `shape` through `down_rows` rows [`fits`].
fn runs_at_once(kernels: &Kernels, shape: ReadShape, down_rows: usize) -> bool {
    let reads = kernels.reads.iter().filter(|(read, ..)| *read == shape);
    reads
        .flat_map(|(_, up, reads)| {
            let routed = move |tokens| {
                let by = |kind| reads.routed.as_ref()?.by(kind, TokenCount::of(tokens));
                (ROUTERS.map(by).into_iter().flatten())
                    .map(move |function| Persistent::by_rows(function, shape))
            };
            let up = up.format();
            (1..=PERSIST_TOKENS).flat_map(move |tokens| {
                at_once(kernels, shape, up, None, tokens).chain(routed(tokens))
            })
        })
        .all(|read| fits(kernels, read, down_rows))
}

/// The types of router the routed read has kernels for.
const ROUTERS: [WeightType; 2] = [WeightType::F32, WeightType::BF16];

/// A GPU matrix of `rows` rows of `values`, in the type `kind` of [`ROUTERS`], as a router loads.
fn router_matrix(gpu: &'static Gpu, kind: WeightType, values: &[f32], rows: usize) -> GpuMatrix {
    let (kind, bytes): (_, Vec<u8>) = if kind == WeightType::BF16 {
        let halves = values.iter().map(|v| bf16::from_f32(*v));
        (
            NumberFormat::BF16,
            halves.flat_map(bf16::to_le_bytes).collect(),
        )
    } else {
        (
            NumberFormat::F32,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    };
    let dims = [values.len() / rows, rows].map(|n| u64::try_from(n).unwrap());
    gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
        .unwrap()
}

/// The values of a router of `shape` and its biases, all zero unless `biased`: the last `twins` experts copy the first
/// ones, so their logits tie across warps.
fn tied_router(shape: RouteShape, twins: usize, biased: bool, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let (dim, experts) = (shape.read.dim, shape.experts);
    let mut router = values(seed, experts * dim, 0.05);
    let mut bias = if biased {
        values(seed ^ 1, experts, 0.01)
    } else {
        vec![0.0; experts]
    };
    for twin in 0..twins.min(experts / 2) {
        router.copy_within(twin * dim..(twin + 1) * dim, (experts - 1 - twin) * dim);
        bias[experts - 1 - twin] = bias[twin];
    }
    (router, bias)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// The routed read gives a token the bits of the read, the router and the route, ties included,
    /// through each type of up projection and router it has a kernel for with a type of down projection.
    #[test]
    fn a_tokens_routed_read_picks_as_the_router_and_route(
        architecture in architecture(),
        (down, ups) in select(DOWNS.as_slice()),
        twins in 0..=128_usize,
        biased in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let shape = RouteShape { read: through_down(down), ..ROUTE_SHAPE };
        let RouteShape { read: ReadShape { copies, dim, rank, .. }, experts, used } = shape;
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let width = copies * dim;
        let down = drawn(gpu, down.format(), rank + copies, width, seed);
        let streams = gpu.upload(&values(seed ^ 2, width, 3.0)).unwrap();
        let weight = gpu.upload(&values(seed ^ 3, width, 1.5)).unwrap();
        let (router, bias) = tied_router(shape, twins, biased, seed ^ 4);
        let routers = ROUTERS.map(|kind| router_matrix(gpu, kind, &router, experts));
        let bias = gpu.upload(&bias).unwrap();
        if !runs_at_once(kernels, shape.read, down.rows()) {
            return Ok(());
        }
        for (&kind, router) in ups.iter().flat_map(|up| routers.iter().map(move |router| (up, router))) {
            let up = drawn(gpu, kind, width, rank, seed ^ 1);
            let by = (kind, router.kind());
            if kernels.routed_read(up.kind(), router.kind(), 1, shape).is_none() {
                continue;
            }
            prop_assert!(kernels.routes_in_read(through(&down, &up), router, dim, copies, 1, used));
            let mut want_rows = int8_rows(gpu, dim, dim);
            let want = kernels
                .hyper_read_persistent(Source::Settled(&streams), &weight, through(&down, &up), dim, copies, 1e-6, Some(&mut *want_rows), Way::ByRows)
                .unwrap();
            let mut logits = gpu.zeros(experts).unwrap();
            router.apply(gpu, Tokens::Floats(&want.mixed), &mut logits).unwrap();
            let (ids, weights) = kernels.rows.route(&logits, (&bias, None), used, true, 1.0, Score::Softmax).unwrap();

            let mut got_rows = int8_rows(gpu, dim, dim);
            let got = kernels
                .hyper_read_routed(&streams, &weight, through(&down, &up), router, &bias, used, 1e-6, Some(&mut *got_rows))
                .unwrap();
            let Route { ids: got_ids, weights: got_weights } = &got.route;
            prop_assert_eq!(bits(&got.read.projected), bits(&want.projected), "projected before {:?}", by);
            prop_assert_eq!(bits(&got.read.mixed), bits(&want.mixed), "mixed through {:?}", by);
            let [got_rows, want_rows] = [&got_rows, &want_rows].map(|rows| gpu.download(rows).unwrap());
            prop_assert_eq!(got_rows, want_rows, "int8 row of {:?}", by);
            prop_assert_eq!(gpu.download(got_ids).unwrap(), gpu.download(&ids).unwrap(), "ids of {:?}", by);
            prop_assert_eq!(bits(got_weights), bits(&weights), "weights of {:?}", by);
        }
    }

    /// The routed read of a few tokens gives each the bits of its own, ties included, through all types of
    /// projections and router and for all counts of tokens that it has a kernel for.
    #[test]
    fn a_few_tokens_routed_read_gives_each_what_its_own_does(
        architecture in architecture(),
        twins in 0..=128_usize,
        biased in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let RouteShape { read: ReadShape { copies, dim, rank, .. }, experts, used } = ROUTE_SHAPE;
        let width = copies * dim;
        let all = values(seed ^ 2, PERSIST_TOKENS * width, 3.0);
        let weight = gpu.upload(&values(seed ^ 3, width, 1.5)).unwrap();
        let (router, bias) = tied_router(ROUTE_SHAPE, twins, biased, seed ^ 4);
        let bias = gpu.upload(&bias).unwrap();
        let types = DOWNS.into_iter().flat_map(|(down, ups)| {
            ups.iter().flat_map(move |&up| ROUTERS.map(|router| (down, up, router)))
        });
        for by in types {
            let (down, up, kind) = by;
            let shape = RouteShape { read: through_down(down), ..ROUTE_SHAPE };
            let counts = (2..=PERSIST_TOKENS).filter(|&tokens| {
                (kernels.routed_read(WeightType::of(up), Some(kind), tokens, shape)).is_some()
            });
            let counts: Vec<_> = counts.collect();
            let down = drawn(gpu, down.format(), rank + copies, width, seed);
            let Some(&most) = counts.last().filter(|_| runs_at_once(kernels, shape.read, down.rows())) else {
                continue;
            };
            let up = drawn(gpu, up, width, rank, seed ^ 1);
            let router = router_matrix(gpu, kind, &router, experts);
            // The projections, mixes, picks and weights of the tokens with the streams `of`, and their int8 rows.
            let read = |of: &[f32]| {
                let streams = gpu.upload(of).unwrap();
                let mut rows = int8_rows(gpu, of.len() / copies, dim);
                let RoutedRead { read, route } = kernels
                    .hyper_read_routed(&streams, &weight, through(&down, &up), &router, &bias, used, 1e-6, Some(&mut *rows))
                    .unwrap();
                let ids = gpu.download(&route.ids).unwrap();
                let floats = [&read.projected, &read.mixed, &route.weights].map(|floats| bits_of(gpu, floats));
                (floats, ids, gpu.download(&rows).unwrap())
            };
            let own: Vec<_> = all.chunks_exact(width).take(most).map(read).collect();
            for tokens in counts {
                let (floats, ids, rows) = read(&all[..tokens * width]);
                let own = &own[..tokens];
                for (at, of) in ["projected", "mixed", "weights"].into_iter().enumerate() {
                    let want: Vec<_> = own.iter().flat_map(|own| own.0[at].clone()).collect();
                    prop_assert_eq!(&floats[at], &want, "{} of {} tokens by {:?}", of, tokens, by);
                }
                let want: Vec<_> = own.iter().flat_map(|own| own.1.clone()).collect();
                prop_assert_eq!(ids, want, "ids of {} tokens by {:?}", tokens, by);
                let want: Vec<_> = own.iter().flat_map(|own| own.2.clone()).collect();
                prop_assert_eq!(rows, want, "int8 rows of {} tokens by {:?}", tokens, by);
            }
        }
    }
}

/// The routed read takes a read the persistent read takes and a router it has a kernel for, f32 or BF16,
/// where the GPU runs its blocks at once. A single token is read in one launch wherever a kernel does so, routed or not.
#[test]
fn a_routed_read_takes_the_routers_it_has_kernels_for() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let q8 = |rows, cols, seed| drawn(gpu, NumberFormat::Q8_0, rows, cols, seed);
        let (down, up) = (q8(260, 8192, 1), q8(8192, 256, 2));
        let scores = values(3, 256 * 2048, 0.05);
        let [router, halved] = ROUTERS.map(|kind| router_matrix(gpu, kind, &scores, 256));
        let at_once = runs_at_once(kernels, ROUTE_SHAPE.read, down.rows());
        let fits = at_once
            && kernels
                .routed_read(up.kind(), router.kind(), 1, ROUTE_SHAPE)
                .is_some();
        let alone = up
            .kind()
            .and_then(|up| kernels.reads_through(up, ROUTE_SHAPE.read));
        let alone = at_once && alone.is_some_and(|reads| reads.one.is_some());
        for router in [&router, &halved] {
            assert_eq!(
                kernels.routes_in_read(through(&down, &up), router, 2048, 4, 1, 8),
                fits
            );
        }
        assert_eq!(
            kernels.reads_persistent(through(&down, &up), 2048, 4, 1),
            alone
        );
        assert!(
            kernels
                .general_route(through(&down, &up), &router, 4, 8)
                .is_none()
        );
        assert!(!kernels.routes_in_read(through(&down, &up), &router, 2048, 4, 1, 6));
        assert!(!kernels.routes_in_read(through(&down, &up), &router, 2048, 4, 3, 8));
        let fewer = router_matrix(gpu, WeightType::F32, &scores[..128 * 2048], 128);
        assert!(!kernels.routes_in_read(through(&down, &up), &fewer, 2048, 4, 1, 8));
        assert!(!kernels.routes_in_read(through(&down, &up), &q8(256, 2048, 5), 2048, 4, 1, 8));
        let q5_up = drawn(gpu, NumberFormat::Q5_K, 8192, 256, 6);
        assert!(!kernels.routes_in_read(through(&down, &q5_up), &router, 2048, 4, 1, 8));
    }
}

/// A launch makes the gate of each of up to 8 tokens: the sigmoid of its row dotted with the weight.
#[test]
fn a_launch_makes_a_gate_a_token() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        for (tokens, dim) in [(1, 300), (3, 2048), (PERSIST_TOKENS, 2560)] {
            let (x, weight) = (values(16, tokens * dim, 1.0), values(17, dim, 0.2));
            let dots =
                (x.chunks_exact(dim)).map(|row| row.iter().zip(&weight).map(|(a, b)| a * b).sum());
            let want = dots.map(sigmoid).collect::<Vec<_>>();
            let [x, weight] = [&x, &weight].map(|v| gpu.upload(v).unwrap());
            let got = kernels.shared_gates(&x, &weight).unwrap();
            assert_close(&floats(gpu, &got), &want, 1e-5, "gates");
        }
    }
}

/// The shared expert's output adds gated by the sigmoid of the token's product with the weight.
#[test]
fn the_shared_expert_adds_by_its_gate() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (tokens, dim) = (3, 300);
        let (out, shared, x, weight) = (
            values(12, tokens * dim, 1.0),
            values(13, tokens * dim, 1.0),
            values(14, tokens * dim, 1.0),
            values(15, dim, 0.2),
        );
        let mut want = out.clone();
        for t in 0..tokens {
            let dot: f32 = x[t * dim..][..dim]
                .iter()
                .zip(&weight)
                .map(|(a, b)| a * b)
                .sum();
            for j in 0..dim {
                want[t * dim + j] += sigmoid(dot) * shared[t * dim + j];
            }
        }
        let mut got = gpu.upload(&out).unwrap();
        let [shared, x, weight] = [&shared, &x, &weight].map(|v| gpu.upload(v).unwrap());
        kernels.add_gated(&mut got, &shared, &x, &weight).unwrap();
        assert_close(&floats(gpu, &got), &want, 1e-5, "gated sum");
    }
}

/// The host's per-layer embedding over `tokens` tokens after `history`: returns the streams it
/// leaves and the history after them.
#[allow(clippy::too_many_arguments)]
fn ple_on_host(
    streams: &[f32],
    keys: &[f32],
    values: &[f32],
    norms: [&[f32]; 3],
    conv: &[f32],
    history: &[f32],
    (copies, dim, taps, dilation): (usize, usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let width = copies * dim;
    let tokens = streams.len() / width;
    let (mut gated, mut normed) = (Vec::new(), Vec::new());
    for t in 0..tokens {
        let value = &values[t * dim..][..dim];
        for c in 0..copies {
            let at = (t * copies + c) * dim;
            let key = norm(&keys[at..][..dim], &norms[0][c * dim..][..dim], 1e-6);
            let query = norm(&streams[at..][..dim], &norms[1][c * dim..][..dim], 1e-6);
            #[allow(clippy::cast_precision_loss)]
            let s = key.iter().zip(&query).map(|(k, q)| k * q).sum::<f32>() / (dim as f32).sqrt();
            let gate = sigmoid(s.signum() * s.abs().max(1e-6).sqrt());
            let row: Vec<f32> = value.iter().map(|v| v * gate).collect();
            normed.extend(norm(&row, &norms[2][c * dim..][..dim], 1e-6));
            gated.extend(row);
        }
    }
    let rows: Vec<&[f32]> = history
        .chunks_exact(width)
        .chain(normed.chunks_exact(width))
        .collect();
    let held = history.len() / width;
    let mut out = streams.to_vec();
    for t in 0..tokens {
        for ch in 0..width {
            let sum: f32 = (0..taps)
                .map(|k| conv[ch * taps + k] * rows[held + t - (taps - 1 - k) * dilation][ch])
                .sum();
            out[t * width + ch] += gated[t * width + ch] + silu(sum);
        }
    }
    let after = rows[rows.len() - held..].concat();
    (out, after)
}

/// The per-layer embedding gates each stream by how far its normed key matches the normed stream,
/// and adds the gated value and the silu of a dilated convolution over the normed gated rows; two
/// chunks give what one gives, the history carrying the rows between them.
#[test]
fn the_per_layer_embedding_adds_as_on_the_host_across_chunks() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (copies, dim, taps, dilation, tokens) = (2, 64, 4, 3, 7);
        let width = copies * dim;
        let held = (taps - 1) * dilation;
        let streams = values(16, tokens * width, 2.0);
        let keys = values(17, tokens * width, 2.0);
        let ple_values = values(18, tokens * dim, 1.0);
        let norms = [
            values(19, width, 1.5),
            values(20, width, 1.5),
            values(21, width, 1.5),
        ];
        let conv: Vec<f32> = values(22, width * taps, 1.0)
            .iter()
            .map(|&w| f16::from_f32(w).to_f32())
            .collect();
        let history = values(23, held * width, 1.0);
        let sizes = (copies, dim, taps, dilation);
        let norm_refs = [norms[0].as_slice(), &norms[1], &norms[2]];
        let (want, want_history) = ple_on_host(
            &streams,
            &keys,
            &ple_values,
            norm_refs,
            &conv,
            &history,
            sizes,
        );

        let norms_on = norms.each_ref().map(|n| gpu.upload(n).unwrap());
        let conv_on = gpu
            .upload(&conv.iter().map(|&w| f16::from_f32(w)).collect::<Vec<_>>())
            .unwrap();
        let mut history_on = gpu.upload(&history).unwrap();
        let mut got = Vec::new();
        for (from, to) in [(0, 2), (2, tokens)] {
            let mut chunk = gpu.upload(&streams[from * width..to * width]).unwrap();
            let chunk_keys = gpu.upload(&keys[from * width..to * width]).unwrap();
            let chunk_values = gpu.upload(&ple_values[from * dim..to * dim]).unwrap();
            let [key, stream, conv_norm] = norms_on.each_ref().map(|n| &**n);
            let ngrams = Ngrams {
                keys: chunk_keys.slice(..),
                key_stride: width,
                values: chunk_values.slice(..),
                value_stride: dim,
            };
            let by = Match::Normed { key, stream };
            let gated = kernels
                .rows
                .gated_ngrams(&ngrams, by, &chunk, conv_norm, copies, 1e-6);
            let [gated, normed] = gated.unwrap();
            kernels
                .ple_conv(
                    &mut chunk,
                    &gated,
                    &normed,
                    &history_on,
                    &conv_on,
                    taps,
                    dilation,
                )
                .unwrap();
            kernels
                .ple_history(&mut history_on, &normed.slice(..), width)
                .unwrap();
            got.extend(floats(gpu, &chunk));
        }
        assert_close(&got, &want, 2e-5, "streams");
        assert_close(&floats(gpu, &history_on), &want_history, 2e-5, "history");
    }
}
