#[cfg(feature = "arc")]
use super::NORM_WARPS;
use super::{
    GROUP_KEYS, HeadsIn, Kernels, MASK_BLOCK, Mask, MoeParts, PERSIST_TOKENS, Picks, Prepare,
    Projections, ROUTE_SHAPE, ReadShape, Route, RouteShape, Write,
};
use crate::fixture::assert_close;
use crate::gguf::GgmlType;
#[cfg(feature = "arc")]
use crate::gpu::{Architecture, GpuError, LaunchConfig};
use crate::gpu::{
    Buffer, Each, Gpu, GpuMatrix, Slice, TokenFloats, Tokens, architecture, int8_row_bytes,
};
use crate::matrix::Matrix;
use crate::quant::{self, WeightType};
#[cfg(feature = "arc")]
use crate::rows::int;
use crate::rows::{Match, Ngrams, Norm, Score, Squares};
use half::{bf16, f16};
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::LazyLock;
#[cfg(feature = "arc")]
use std::sync::atomic::Ordering;

/// The kernels on a GPU of each architecture.
static KERNELS: LazyLock<Each<Kernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| Kernels::new(gpu).unwrap()));

/// `n` values in [-scale, scale) from `seed`, the same every run.
fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * unit - 1.0) * scale
        })
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `x` scaled to a root mean square of one, then by `weight`.
fn norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

fn floats(gpu: &'static Gpu, buffer: &Slice<f32>) -> Vec<f32> {
    gpu.download(buffer).unwrap()
}

fn halves(values: &[f32]) -> Vec<f16> {
    values.iter().copied().map(f16::from_f32).collect()
}

/// `values` as the f16 the kernels read them in.
fn rounded(values: &[f32]) -> Vec<f32> {
    values.iter().map(|&v| f16::from_f32(v).to_f32()).collect()
}

/// A hyper-connection's read normalizes each stream by its own part of the weight, squeezes the
/// bottleneck through silu over the copies, and averages the gated streams; its write adds the
/// output to each stream weighted by twice the sigmoid of the stream's injection over the copies.
#[test]
fn hyper_connections_read_and_write_as_on_the_host() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (tokens, copies, dim, rank) = (3, 4, 64, 8);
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
        let got = kernels
            .hyper_mix(&normed_on, &gpu.upload(&gates).unwrap(), dim, copies, None)
            .unwrap();
        assert_close(&floats(gpu, &got), &mixed, 1e-5, "mixed");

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
        let mut rows = int8_rows(gpu, tokens * dim, dim);
        let mixed = kernels.hyper_mix(normed.floats(), &gates, dim, copies, Some(&mut *rows)).unwrap();
        let alone = kernels.hyper_mix(normed.floats(), &gates, dim, copies, None).unwrap();
        prop_assert_eq!(bits(&mixed), bits(&alone), "mixed floats");
        let (got, want) = rows_and_rounded(gpu, &mixed, &rows, dim);
        prop_assert_eq!(got, want, "mixed rows");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Each token's MoE output written in its parts adds to its streams the bits that
    /// `add_gated`, `add_picks` and `hyper_write` add, one after another.
    #[test]
    fn moe_parts_write_as_their_sum(
        architecture in architecture(),
        tokens in 1_usize..4,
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

        let mut got = gpu.upload(&streams).unwrap();
        let parts = MoeParts { shared: &shared, x: &x, gate: &gate, picked: &picked };
        kernels.hyper_write_parts(&mut got, &parts, &projected, rank, copies).unwrap();
        prop_assert_eq!(bits(&got), bits(&want));
    }
}

/// A GPU matrix of `rows` rows of `cols` values of `kind`, random blocks whose scales lie within ±1.
fn drawn(gpu: &'static Gpu, kind: GgmlType, rows: usize, cols: usize, seed: u64) -> GpuMatrix {
    let bytes = quant::fixture::drawn(kind, rows, cols, &mut StdRng::seed_from_u64(seed));
    matrix_of(gpu, kind, [rows, cols], &bytes)
}

/// [`drawn`] of a size that gives products with values near 1 values near 1.
fn drawn_to_size(
    gpu: &'static Gpu,
    kind: GgmlType,
    rows: usize,
    cols: usize,
    seed: u64,
) -> GpuMatrix {
    let bytes = quant::fixture::drawn_to_size(kind, rows, cols, &mut StdRng::seed_from_u64(seed));
    matrix_of(gpu, kind, [rows, cols], &bytes)
}

/// The GPU matrix of the `bytes` of rows and columns `shape`.
fn matrix_of(gpu: &'static Gpu, kind: GgmlType, shape: [usize; 2], bytes: &[u8]) -> GpuMatrix {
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
            (Just(GgmlType::Q8_0), prop_oneof![Just(128_usize), Just(256), Just(512)]),
            (Just(GgmlType::Q4_K), prop_oneof![Just(256_usize), Just(512)]),
            (Just(GgmlType::Q6_K), prop_oneof![Just(256_usize), Just(512)]),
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
        kind in prop_oneof![Just(GgmlType::Q8_0), Just(GgmlType::Q4_K)],
        dim in 1_usize..300,
        cols in (1_usize..17).prop_map(|n| 256 * n),
        copies in 1_usize..5,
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

/// The read through the up projection in one launch takes only the shapes and types its kernels
/// multiply in a block, and leaves the rest to the three kernels.
#[test]
fn a_read_through_up_in_one_launch_takes_what_a_block_holds() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (dim, rank) = (64, 256);
        assert!(kernels.reads_up(&drawn(gpu, GgmlType::Q8_0, 4 * dim, rank, 1), dim, 4));
        assert!(!kernels.reads_up(&drawn(gpu, GgmlType::Q8_0, 8 * dim, rank, 2), dim, 8));
        assert!(!kernels.reads_up(&drawn(gpu, GgmlType::Q8_0, 2 * dim, 4096, 3), dim, 2));
        assert!(!kernels.reads_up(&drawn(gpu, GgmlType::Q8_0, 4 * 48, rank, 4), 48, 4));
        assert!(!kernels.reads_up(&drawn(gpu, GgmlType::Q8_0, 4 * dim, 64, 5), dim, 4));
    }
}

/// The types of up projections that a launch reads a few tokens through on every architecture.
const UPS: [GgmlType; 3] = [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0];

/// Qwen3.8-Flash-Next's streams, their injections among the rows of the down projection.
const FLASH_NEXT: ReadShape = ReadShape {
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

/// The shapes of streams that a launch reads a few tokens of on every architecture.
const SHAPES: [ReadShape; 3] = [ROUTE_SHAPE.read, FLASH_NEXT, FLASH_NEXT_APART];

/// Whether a row of `cols` values of `kind`, one of [`UPS`], is whole blocks.
fn whole_blocks(kind: GgmlType, cols: usize) -> bool {
    kind == GgmlType::Q8_0 || cols.is_multiple_of(256)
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

    /// A few tokens' hyper reads in one persistent launch give each token the bits of the norm and
    /// the down projection's product, its injections and its mix through the bottleneck's int8 row,
    /// for each shape and type of up it has a kernel for; where a launch reads through up alone, the
    /// bits and int8 row of that.
    #[test]
    fn a_few_tokens_read_in_one_persistent_launch_as_in_three(
        architecture in architecture(),
        tokens in 1..=PERSIST_TOKENS,
        shape in prop::sample::select(SHAPES.as_slice()),
        injects in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let ReadShape { copies, dim, rank, apart } = shape;
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let width = copies * dim;
        let rows = if injects && !apart { rank + copies } else { rank };
        let down = drawn_to_size(gpu, GgmlType::Q8_0, rows, width, seed);
        let apart = apart.then(|| drawn_to_size(gpu, GgmlType::BF16, copies, width, seed ^ 4));
        if !runs_at_once(kernels, shape, down.rows()) {
            return Ok(());
        }
        let all = values(seed ^ 2, tokens * width, 3.0);
        let weight = gpu.upload(&values(seed ^ 3, width, 1.5)).unwrap();
        let parts = (all.chunks_exact(width))
            .map(|stream| {
                let streams = gpu.upload(stream).unwrap();
                let normed = normed_rows(kernels, &streams, &weight, dim, true);
                let mut projected = gpu.zeros(down.rows()).unwrap();
                down.apply(gpu, normed.tokens(), &mut projected).unwrap();
                (normed, projected)
            })
            .collect::<Vec<_>>();
        let streams = gpu.upload(&all).unwrap();

        for kind in UPS.into_iter().filter(|&kind| whole_blocks(kind, rank)) {
            let up = drawn_to_size(gpu, kind, width, rank, seed ^ 1);
            if kernels.persistent_read(up.kind(), shape, tokens).is_none() {
                continue;
            }
            let by = Projections { down: &down, up: &up, inject: apart.as_ref() };
            prop_assert!(kernels.reads_persistent(by, dim, copies, tokens));
            let mut got_rows = int8_rows(gpu, tokens * dim, dim);
            let got = kernels
                .hyper_read_persistent(&streams, &weight, by, dim, copies, 1e-6, Some(&mut *got_rows))
                .unwrap();
            let got_rows = gpu.download(&got_rows).unwrap();
            let (projected, mixed) = (bits(&got.projected), floats(gpu, &got.mixed));
            for (t, (normed, its)) in parts.iter().enumerate() {
                let (from, row) = (t * rows, t * int8_row_bytes(dim));
                prop_assert_eq!(&projected[from..from + rows], bits(its), "projected before {:?}", kind);
                let (got_mix, got_row) = (&mixed[t * dim..][..dim], &got_rows[row..][..int8_row_bytes(dim)]);
                let (want, want_row) =
                    mixed_through(kernels, (its, rows), &up, normed.floats(), shape);
                assert_close(got_mix, &want, 1e-5, "mixed through the bottleneck's int8 row");
                if kernels.reads_up(&up, dim, copies) {
                    let mut want_row = int8_rows(gpu, dim, dim);
                    let want = kernels
                        .hyper_read_up(its, &up, normed.floats(), dim, copies, Some(&mut *want_row))
                        .unwrap();
                    let got_bits: Vec<u32> = got_mix.iter().map(|v| v.to_bits()).collect();
                    prop_assert_eq!(got_bits, bits(&want), "mixed through {:?}", kind);
                    prop_assert_eq!(got_row, gpu.download(&want_row).unwrap(), "int8 row of {:?}", kind);
                } else {
                    let off = got_row[..dim].iter().zip(&want_row[..dim])
                        .map(|(a, b)| a.cast_signed().abs_diff(b.cast_signed()));
                    prop_assert!(off.max().unwrap() <= 1, "int8 row of {:?}", kind);
                }
                if let Some(inject) = &apart {
                    let mut want = gpu.zeros(copies).unwrap();
                    inject.apply(gpu, normed.tokens(), &mut want).unwrap();
                    let got = floats(gpu, got.injected.as_ref().unwrap());
                    assert_close(&got[t * copies..][..copies], &floats(gpu, &want), 1e-4, "injections");
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4))]

    /// Many tokens' read in f16 gives the bits of the kernels it merges, with the injections in rows of the down
    /// projection or of a matrix of their own, and leaves the streams as the write before it does by itself.
    #[test]
    fn many_tokens_read_in_f16_as_kernel_by_kernel(
        architecture in architecture(),
        tokens in 1024_usize..1200,
        dim in (1_usize..5).prop_map(|n| 64 * n),
        rank in (1_usize..3).prop_map(|n| 64 * n),
        apart in any::<bool>(),
        written in proptest::option::of(prop_oneof![Just(0_usize), Just(64)]),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let (gpu, copies) = (kernels.gpu, 4);
        if gpu.backend().many_reads().is_empty() {
            return Ok(());
        }
        let width = copies * dim;
        let drawn = |rows, cols, n| drawn_to_size(gpu, GgmlType::Q8_0, rows, cols, seed ^ n);
        let down = drawn(if apart { rank } else { rank + copies }, width, 2);
        let (up, own) = (drawn(width, rank, 3), drawn(copies, width, 4));
        let by = Projections { inject: apart.then_some(&own), ..through(&down, &up) };
        prop_assert!(kernels.reads_many(by, dim, copies, tokens));
        let mut streams = gpu.upload(&values(seed, tokens * width, 3.0)).unwrap();
        let mut together = gpu.upload(&values(seed, tokens * width, 3.0)).unwrap();
        let weight = gpu.upload(&values(seed ^ 1, width, 1.5)).unwrap();
        let written = written.map(|rank| {
            let out = gpu.upload(&values(seed ^ 5, tokens * dim, 2.0)).unwrap();
            let projected = gpu.upload(&values(seed ^ 6, tokens * (rank + copies), 4.0)).unwrap();
            kernels.hyper_write(&mut streams, &out, &projected, rank, copies).unwrap();
            (out, projected, rank)
        });
        let write = written.as_ref().map(|(out, projected, rank)| Write { out, projected, rank: *rank });

        let normed = normed_rows(kernels, &streams, &weight, dim, false).into_floats();
        let product = |matrix: &GpuMatrix, x: &Slice<f32>| {
            let mut out = gpu.zeros(x.len() / matrix.cols() * matrix.rows()).unwrap();
            matrix.apply(gpu, x, &mut out).unwrap();
            out
        };
        let projected = product(&down, &normed);
        let low = kernels.hyper_low(&projected, down.rows(), rank, copies, None).unwrap();
        let mixed = kernels.hyper_mix(&normed, &product(&up, &low), dim, copies, None).unwrap();
        let injected = if apart { product(&own, &normed) } else { projected };

        let read = kernels
            .hyper_read_many(&mut together, write, &weight, by, dim, copies, 1e-6)
            .unwrap();
        prop_assert_eq!(floats(gpu, &together), floats(gpu, &streams));
        let mixed = floats(gpu, &mixed);
        prop_assert_eq!(gpu.download(&read.halves).unwrap(), halves(&mixed));
        prop_assert_eq!(floats(gpu, &read.mixed), mixed);
        let injections = |rows: &[f32]| -> Vec<f32> {
            let rows = rows.chunks_exact(rows.len() / tokens);
            rows.flat_map(|row| row[row.len() - copies..].to_vec()).collect()
        };
        prop_assert_eq!(
            injections(&floats(gpu, &read.projected)),
            injections(&floats(gpu, &injected))
        );
    }
}

/// A read through `down`, which holds the injections too, and `up`.
fn through<'m>(down: &'m GpuMatrix, up: &'m GpuMatrix) -> Projections<'m> {
    Projections {
        down,
        up,
        inject: None,
    }
}

/// The persistent read takes a [`GgmlType::Q8_0`] down projection and the up projections of the
/// shapes and types it has a kernel for, where the GPU runs its blocks at once, and leaves the
/// rest to the three kernels.
#[test]
fn a_persistent_read_takes_the_shapes_it_has_kernels_for() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let q8 = |rows, cols, seed| drawn(gpu, GgmlType::Q8_0, rows, cols, seed);
        let down = q8(260, 8192, 1);
        let fits = runs_at_once(kernels, ROUTE_SHAPE.read, down.rows());
        let reads = |down: &GpuMatrix, up: &GpuMatrix, dim, copies| {
            kernels.reads_persistent(through(down, up), dim, copies, PERSIST_TOKENS)
        };
        let named =
            |down: &GpuMatrix, up: &GpuMatrix| kernels.general_read(through(down, up), 2048, 4);
        for kind in UPS {
            let up = drawn(gpu, kind, 8192, 256, 2);
            assert_eq!(reads(&down, &up, 2048, 4), fits, "{kind:?}");
            assert_eq!(named(&down, &up).is_none(), fits, "{kind:?}");
            assert!(!kernels.reads_persistent(through(&down, &up), 2048, 4, PERSIST_TOKENS + 1));
        }
        let q5 = |rows, cols| drawn(gpu, GgmlType::Q5_K, rows, cols, 3);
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
        let fits = runs_at_once(kernels, FLASH_NEXT_APART, down.rows());
        assert_eq!(reads(&down, &up, 2560, 4), fits);
        for (kind, rows, takes) in [
            (GgmlType::BF16, 4, fits),
            (GgmlType::F16, 4, false),
            (GgmlType::BF16, 2, false),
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
            .map(|(rows, cols)| drawn(gpu, GgmlType::Q8_0, rows, cols, 1));
        let weights = matrices.each_ref().map(GpuMatrix::bytes);
        let [streams, norm] = [2, 3].map(|seed| gpu.upload(&values(seed, width, 1.5)).unwrap());
        let [down, up] = &matrices;
        let persistent = || kernels.reads_persistent(through(down, up), dim, copies, 1);
        let fits = runs_at_once(&kernels, shape, rows);
        if fits {
            kernels
                .hyper_read_persistent(&streams, &norm, through(down, up), dim, copies, 1e-6, None)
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
            kernels
                .persistent_read(matrices[1].kind(), shape, 1)
                .unwrap(),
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
        let config = LaunchConfig {
            grid_dim: (u32::try_from(blocks - 1).unwrap(), 1, 1),
            block_dim: (shape.threads(), 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments are those of the read for a token, its outputs the test's own.
        unsafe { launch.launch(config) }.unwrap();
        kernels.unchecked.store(true, Ordering::Relaxed);
        assert!(matches!(kernels.check_reads(), Err(GpuError::GaveUp)));
        assert!(!persistent());
        kernels.check_reads().unwrap();
    }
}

/// Whether `kernels`' GPU runs at once every block that the persistent and routed reads of `shape`
/// through `down_rows` rows wait for at their barriers.
fn runs_at_once(kernels: &Kernels, shape: ReadShape, down_rows: usize) -> bool {
    let reads = kernels.reads.iter().filter(|(read, ..)| *read == shape);
    reads
        .flat_map(|(.., reads)| {
            let routed = ROUTERS.map(|kind| reads.routed.as_ref()?.by(kind));
            [reads.one.as_ref(), Some(&reads.few)]
                .into_iter()
                .chain(routed)
        })
        .flatten()
        .all(|function| shape.blocks(down_rows) <= kernels.resident(function, shape))
}

/// The types of router the routed read has kernels for.
const ROUTERS: [WeightType; 2] = [WeightType::F32, WeightType::BF16];

/// A GPU matrix of `rows` rows of `values`, in the type `kind` of [`ROUTERS`], as a router loads.
fn router_matrix(gpu: &'static Gpu, kind: WeightType, values: &[f32], rows: usize) -> GpuMatrix {
    let (kind, bytes): (_, Vec<u8>) = if kind == WeightType::BF16 {
        let halves = values.iter().map(|v| bf16::from_f32(*v));
        (GgmlType::BF16, halves.flat_map(bf16::to_le_bytes).collect())
    } else {
        (
            GgmlType::F32,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    };
    let dims = [values.len() / rows, rows].map(|n| u64::try_from(n).unwrap());
    gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
        .unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// The routed read gives a token the bits of the read, the router and the route, ties included,
    /// through each type of up projection and router it has a kernel for.
    #[test]
    fn a_tokens_routed_read_picks_as_the_router_and_route(
        architecture in architecture(),
        twins in 0..=128_usize,
        biased in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let RouteShape { read: ReadShape { copies, dim, rank, .. }, experts, used } = ROUTE_SHAPE;
        let bits = |v: &Slice<f32>| floats(gpu, v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let width = copies * dim;
        let down = drawn(gpu, GgmlType::Q8_0, rank + copies, width, seed);
        let streams = gpu.upload(&values(seed ^ 2, width, 3.0)).unwrap();
        let weight = gpu.upload(&values(seed ^ 3, width, 1.5)).unwrap();
        let mut router = values(seed ^ 4, experts * dim, 0.05);
        let mut bias = if biased { values(seed ^ 5, experts, 0.01) } else { vec![0.0; experts] };
        // The last `twins` experts copy the first ones, so their logits tie across warps.
        for twin in 0..twins.min(experts / 2) {
            router.copy_within(twin * dim..(twin + 1) * dim, (experts - 1 - twin) * dim);
            bias[experts - 1 - twin] = bias[twin];
        }
        let routers = ROUTERS.map(|kind| router_matrix(gpu, kind, &router, experts));
        let bias = gpu.upload(&bias).unwrap();
        if !runs_at_once(kernels, ROUTE_SHAPE.read, down.rows()) {
            return Ok(());
        }
        for (kind, router) in UPS.into_iter().flat_map(|up| routers.iter().map(move |router| (up, router))) {
            let up = drawn(gpu, kind, width, rank, seed ^ 1);
            let by = (kind, router.kind());
            if kernels.routed_read(up.kind(), router.kind(), ROUTE_SHAPE).is_none() {
                continue;
            }
            prop_assert!(kernels.routes_in_read(through(&down, &up), router, dim, copies, used));
            let mut want_rows = int8_rows(gpu, dim, dim);
            let want = kernels
                .hyper_read_persistent(&streams, &weight, through(&down, &up), dim, copies, 1e-6, Some(&mut *want_rows))
                .unwrap();
            let mut logits = gpu.zeros(experts).unwrap();
            router.apply(gpu, Tokens::Floats(&want.mixed), &mut logits).unwrap();
            let (ids, weights) = kernels.rows.route(&logits, &bias, used, true, 1.0, Score::Softmax).unwrap();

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
}

/// The routed read takes a read the persistent read takes and a router it has a kernel for, f32 or BF16,
/// where the GPU runs its blocks at once. Where none is, separate launches read a single token.
#[test]
fn a_routed_read_takes_the_routers_it_has_kernels_for() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let q8 = |rows, cols, seed| drawn(gpu, GgmlType::Q8_0, rows, cols, seed);
        let (down, up) = (q8(260, 8192, 1), q8(8192, 256, 2));
        let scores = values(3, 256 * 2048, 0.05);
        let [router, halved] = ROUTERS.map(|kind| router_matrix(gpu, kind, &scores, 256));
        let fits = runs_at_once(kernels, ROUTE_SHAPE.read, down.rows())
            && kernels
                .routed_read(up.kind(), router.kind(), ROUTE_SHAPE)
                .is_some();
        for router in [&router, &halved] {
            assert_eq!(
                kernels.routes_in_read(through(&down, &up), router, 2048, 4, 8),
                fits
            );
        }
        assert_eq!(
            kernels.reads_persistent(through(&down, &up), 2048, 4, 1),
            fits
        );
        assert!(
            kernels
                .general_route(through(&down, &up), &router, 4, 8)
                .is_none()
        );
        assert!(!kernels.routes_in_read(through(&down, &up), &router, 2048, 4, 6));
        let fewer = router_matrix(gpu, WeightType::F32, &scores[..128 * 2048], 128);
        assert!(!kernels.routes_in_read(through(&down, &up), &fewer, 2048, 4, 8));
        assert!(!kernels.routes_in_read(through(&down, &up), &q8(256, 2048, 5), 2048, 4, 8));
        let q5_up = drawn(gpu, GgmlType::Q5_K, 8192, 256, 6);
        assert!(!kernels.routes_in_read(through(&down, &q5_up), &router, 2048, 4, 8));
    }
}

/// The host's query or key head: normed, then its first `rope_dim` values turned as halves apart
/// by `position` with the angles of `base`.
fn prepared(head: &[f32], weight: &[f32], rope_dim: usize, base: f32, position: usize) -> Vec<f32> {
    let mut out = norm(head, weight, 1e-6);
    let half = rope_dim / 2;
    for i in 0..half {
        #[allow(clippy::cast_precision_loss)]
        let theta = position as f64 * f64::from(base).powf(-2.0 * i as f64 / rope_dim as f64);
        let (sin, cos) = theta.sin_cos();
        let (a, b) = (f64::from(out[i]), f64::from(out[i + half]));
        #[allow(clippy::cast_possible_truncation)]
        let turned = [(a * cos - b * sin) as f32, (a * sin + b * cos) as f32];
        [out[i], out[i + half]] = turned;
    }
    out
}

/// Heads taken from a strided layout are normed and turned by their positions into their rows.
#[test]
fn heads_are_normed_and_turned_into_their_rows() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (tokens, heads, dim, rope_dim, start) = (3, 4, 64, 16, 5);
        let from = values(6, tokens * heads * 2 * dim, 2.0);
        let weight = values(7, dim, 1.5);
        let mut want = vec![0.0; (start + tokens) * heads * dim];
        for t in 0..tokens {
            for h in 0..heads {
                let head = &from[(t * heads + h) * 2 * dim..][..dim];
                let row = prepared(head, &weight, rope_dim, 1e4, start + t);
                want[((start + t) * heads + h) * dim..][..dim].copy_from_slice(&row);
            }
        }
        let mut got = gpu.upload(&vec![f16::ZERO; want.len()]).unwrap();
        let weight_on = gpu.upload(&weight).unwrap();
        let prepare = Prepare {
            norm: Some(&weight_on),
            rope_dim,
            rope_base: 1e4,
            eps: 1e-6,
        };
        let layout = HeadsIn {
            stride: 2 * dim,
            offset: 0,
            heads,
        };
        kernels
            .prepare_heads(
                &gpu.upload(&from).unwrap(),
                layout,
                prepare,
                &mut got,
                dim,
                start,
                start,
                tokens,
            )
            .unwrap();
        let got: Vec<f32> = (gpu.download(&got).unwrap().iter())
            .map(|v| v.to_f32())
            .collect();
        assert_close(&got, &rounded(&want), 2e-3, "prepared heads");
        let mut got = gpu.zeros(want.len()).unwrap();
        kernels
            .prepare_heads_f32(
                &gpu.upload(&from).unwrap(),
                layout,
                prepare,
                &mut got,
                dim,
                start,
                start,
                tokens,
            )
            .unwrap();
        assert_close(&floats(gpu, &got), &want, 1e-4, "prepared heads in f32");
    }
}

/// The pooled key of each block a pass completes: the mean of its rows' index keys, normed and
/// turned by the block's first position.
#[test]
fn blocks_pool_their_rows_normed_and_turned() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let (dim, rope_dim, ratio, rows) = (128, 64, 4, 43);
        let raw = rounded(&values(12, rows * dim, 2.0));
        let weight = values(13, dim, 1.5);
        let (first, count) = (3, 7);
        let mut want = vec![0.0; (first + count) * dim];
        for b in first..first + count {
            let mut mean = vec![0.0_f32; dim];
            for r in b * ratio..(b + 1) * ratio {
                for (m, v) in mean.iter_mut().zip(&raw[r * dim..][..dim]) {
                    *m += v;
                }
            }
            for m in &mut mean {
                #[allow(clippy::cast_precision_loss)]
                let share = *m / ratio as f32;
                *m = share;
            }
            let key = prepared(&mean, &weight, rope_dim, 1e4, b * ratio);
            want[b * dim..][..dim].copy_from_slice(&key);
        }
        let weight_on = gpu.upload(&weight).unwrap();
        let prepare = Prepare {
            norm: Some(&weight_on),
            rope_dim,
            rope_base: 1e4,
            eps: 1e-6,
        };
        let mut got = gpu.zeros(want.len()).unwrap();
        let raw_on = gpu.upload(&halves(&raw)).unwrap();
        let raw_on = raw_on.slice(first * ratio * dim..);
        (kernels.pool_blocks(&raw_on, prepare, &mut got, dim, ratio, first, count)).unwrap();
        let got = floats(gpu, &got);
        assert_close(
            &got[first * dim..],
            &want[first * dim..],
            1e-4,
            "pooled keys",
        );
    }
}

/// The host's mask bytes, a byte a tile of rows and token: a token's bits are the rows of its
/// picked blocks of `ratio` rows and of every block from the first it does not see whole on.
fn mask_on_host(
    picks: &[Vec<u32>],
    rows: usize,
    start: usize,
    stride: usize,
    ratio: usize,
) -> Vec<u8> {
    let tiles = rows.div_ceil(GROUP_KEYS);
    let per = GROUP_KEYS / MASK_BLOCK;
    let mut bytes = vec![0_u8; tiles * stride];
    for slot in 0..stride {
        let t = slot.min(picks.len() - 1);
        let open = (start + t + 1) / ratio;
        for bit in 0..tiles * per {
            let block = bit * MASK_BLOCK / ratio;
            if block >= open || picks[t].contains(&u32::try_from(block).unwrap()) {
                bytes[bit / per * stride + slot] |= 1 << (bit % per);
            }
        }
    }
    bytes
}

/// Each token's picks, in key order, set its bits of the mask, and so do the blocks from its own
/// unfinished one on; the slots past the tokens take the last token's bits. A block takes one bit,
/// several, or those of more than a tile.
#[test]
fn picks_set_their_tokens_bits() {
    for kernels in KERNELS.each() {
        for ratio in [MASK_BLOCK, 2 * MASK_BLOCK, 3 * MASK_BLOCK, 10 * MASK_BLOCK] {
            picks_of_blocks_set_their_bits(kernels, ratio);
        }
    }
}

/// [`picks_set_their_tokens_bits`] for blocks of `ratio` rows.
fn picks_of_blocks_set_their_bits(kernels: &'static Kernels<'static>, ratio: usize) {
    let gpu = kernels.gpu;
    let (tokens, start, k) = (11, 300, 20);
    let rows = start + tokens;
    let picks: Vec<Vec<u32>> = (0..tokens)
        .map(|t| {
            let open = u32::try_from((start + t + 1) / ratio).unwrap();
            let step = u32::try_from(3 + t % 4).unwrap();
            (0..open).step_by(step as usize).take(k).collect()
        })
        .collect();
    let mut flat = vec![0_u32; tokens * k];
    for (t, row) in picks.iter().enumerate() {
        flat[t * k..][..row.len()].copy_from_slice(row);
    }
    let counts: Vec<i32> = picks
        .iter()
        .map(|row| i32::try_from(row.len()).unwrap())
        .collect();
    let (flat, counts) = (gpu.upload(&flat).unwrap(), gpu.upload(&counts).unwrap());
    let mask = kernels
        .pick_mask(&flat, &counts, k, tokens, rows, start, ratio)
        .unwrap();
    let got = gpu.download(&mask.bytes).unwrap();
    let want = mask_on_host(&picks, rows, start, mask.stride, ratio);
    assert_eq!(got, want, "blocks of {ratio} rows");
}

/// Whether token `t` of a masked test attends over the rows of `block`, of `ratio` rows: its own
/// block, and a fifth of the blocks in the first of every three runs of eight, so that whole tiles
/// go unpicked.
fn picked(t: usize, block: usize, start: usize, ratio: usize) -> bool {
    let per = GROUP_KEYS / MASK_BLOCK;
    block == (start + t) / ratio
        || (block % (3 * per) < per && (block * 7 + t * 3).is_multiple_of(5))
}

/// The rows the tokens of a test attend over: every row, or the blocks [`picked`] gives them in a
/// mask, or a single token's blocks, of as many rows as it says, gathered.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Over {
    All,
    Masked,
    Gathered(usize),
}

/// The attention of `tokens` tokens after `start` rows, its rows split in parts of `part`, against
/// the host's: each query attends over the rows up to its own position, of the blocks [`picked`]
/// gives it but for [`Over::All`], its group's key head, and its output is gated by the sigmoid of
/// its gate.
fn attends_as_the_host(
    kernels: &'static Kernels<'static>,
    tokens: usize,
    start: usize,
    part: Option<usize>,
    over: Over,
) {
    attends_in_groups(kernels, 8, tokens, start, part, over);
}

/// [`attends_as_the_host`] with `group` query heads to each key head.
fn attends_in_groups(
    kernels: &'static Kernels<'static>,
    group: usize,
    tokens: usize,
    start: usize,
    part: Option<usize>,
    over: Over,
) {
    let gpu = kernels.gpu;
    let ratio = match over {
        Over::All | Over::Masked => MASK_BLOCK,
        Over::Gathered(ratio) => ratio,
    };
    let masked = over != Over::All;
    let (heads, kv_heads, dim) = (2 * group, 2, 256);
    let rows = start + tokens;
    let queries = rounded(&values(8, tokens * heads * dim, 3.0));
    let keys = rounded(&values(9, rows * kv_heads * dim, 1.0));
    let cache = rounded(&values(10, rows * kv_heads * dim, 1.0));
    let gates = values(11, tokens * heads * 2 * dim, 3.0);
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (dim as f32).sqrt();
    let mut want = vec![0.0; tokens * heads * dim];
    for t in 0..tokens {
        for h in 0..heads {
            let kv = h / group;
            let query = &queries[(t * heads + h) * dim..][..dim];
            let seen = |r: usize| r <= start + t && (!masked || picked(t, r / ratio, start, ratio));
            let scores: Vec<f32> = (0..rows)
                .map(|r| {
                    let key = &keys[(r * kv_heads + kv) * dim..][..dim];
                    let score = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale;
                    if seen(r) { score } else { f32::NEG_INFINITY }
                })
                .collect();
            let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
            let total: f32 = weights.iter().sum();
            for d in 0..dim {
                let sum: f32 = (weights.iter().enumerate())
                    .map(|(r, w)| w * cache[(r * kv_heads + kv) * dim + d])
                    .sum();
                let gate = gates[(t * heads + h) * 2 * dim + dim + d];
                want[(t * heads + h) * dim + d] = sum / total * sigmoid(gate);
            }
        }
    }
    let layout = HeadsIn {
        stride: 2 * dim,
        offset: dim,
        heads,
    };
    let [queries, keys, cache] = [queries, keys, cache].map(|x| gpu.upload(&halves(&x)).unwrap());
    // A single token's blocks before its unfinished one, in key order.
    let gathered = (0..(start + 1) / ratio)
        .filter(|&block| picked(0, block, start, ratio))
        .map(|block| u32::try_from(block).unwrap())
        .collect::<Vec<_>>();
    let (gathered, mask) = (gpu.upload(&gathered).unwrap(), mask_of(gpu, tokens, start));
    let picks = match over {
        Over::All => None,
        Over::Gathered(ratio) => Some(Picks::Blocks {
            list: gathered.slice(..),
            ratio,
        }),
        Over::Masked => Some(Picks::Mask(&mask)),
    };
    let gates = gpu.upload(&gates).unwrap();
    let attended = |in_halves| {
        kernels
            .attend_split(
                (&queries.slice(..), [&keys, &cache]),
                &gates.slice(..),
                layout,
                kv_heads,
                dim,
                start,
                part,
                picks.as_ref(),
                in_halves,
            )
            .unwrap()
    };
    let what = format!(
        "{group} heads a key head, {tokens} tokens after {start} rows in parts of {part:?}, over {over:?}"
    );
    let floats = |x: &Buffer<f32>| gpu.download(x).unwrap();
    let (got, rounded) = (floats(&attended(false).into_floats()), attended(true));
    assert_close(&got, &want, 2e-3, &what);
    let rounded = rounded.tokens().halves().unwrap();
    let own = gpu.download(rounded).unwrap();
    assert!(own == halves(&got), "{what}, in f16");
}

/// The mask of the blocks [`picked`] gives `tokens` tokens after `start` rows.
fn mask_of(gpu: &Gpu, tokens: usize, start: usize) -> Mask {
    let rows = start + tokens;
    let stride = tokens.next_multiple_of(8);
    let per = GROUP_KEYS / MASK_BLOCK;
    let mut bytes = vec![0_u8; rows.div_ceil(GROUP_KEYS) * stride];
    for (i, byte) in bytes.iter_mut().enumerate() {
        let (tile, t) = (i / stride, (i % stride).min(tokens - 1));
        for bit in 0..per {
            if picked(t, tile * per + bit, start, MASK_BLOCK) {
                *byte |= 1 << bit;
            }
        }
    }
    Mask {
        bytes: gpu.upload(&bytes).unwrap(),
        stride,
    }
}

/// One token over one row, and over rows that end mid-tile, whole and split at tile edges and
/// between them.
#[test]
fn a_token_attends_over_its_rows_whole_or_split() {
    for kernels in KERNELS.each() {
        attends_as_the_host(kernels, 1, 0, None, Over::All);
        attends_as_the_host(kernels, 1, 300, None, Over::All);
        attends_as_the_host(kernels, 1, 300, Some(32), Over::All);
        attends_as_the_host(kernels, 1, 300, Some(96), Over::All);
    }
}

/// Tokens that fill no whole block, starting mid-tile, see only the rows up to their own, whole
/// and split; a split can hold no row a token sees.
#[test]
fn tokens_attend_over_the_rows_up_to_their_own() {
    for kernels in KERNELS.each() {
        attends_as_the_host(kernels, 13, 21, None, Over::All);
        attends_as_the_host(kernels, 13, 21, Some(32), Over::All);
        attends_as_the_host(kernels, 19, 45, Some(64), Over::All);
    }
}

/// Tokens attend over the rows of the blocks their masks pick alone, whole and split, past tiles
/// that no token of a block picks; a split can hold no row a token picks.
#[test]
fn tokens_attend_over_the_blocks_they_pick() {
    for kernels in KERNELS.each() {
        attends_as_the_host(kernels, 1, 600, None, Over::Masked);
        attends_as_the_host(kernels, 1, 600, Some(96), Over::Masked);
        attends_as_the_host(kernels, 9, 600, None, Over::Masked);
        attends_as_the_host(kernels, 9, 600, Some(128), Over::Masked);
    }
}

/// A single token attends over its picked blocks gathered and its unfinished block's rows, whole
/// and split, its own block one to three rows in or just done.
#[test]
fn a_token_attends_over_the_blocks_it_picks_gathered() {
    for kernels in KERNELS.each() {
        for start in 600..604 {
            attends_as_the_host(kernels, 1, start, None, Over::Gathered(4));
            attends_as_the_host(kernels, 1, start, Some(32), Over::Gathered(4));
        }
    }
}

/// On each architecture, a single token's gathered blocks hold as many rows as the model's file
/// pools into one, within a tile of keys, across two, or more than a tile.
#[test]
fn a_gathered_block_holds_the_models_rows() {
    for kernels in KERNELS.each() {
        for ratio in [1, 3, 8, 40] {
            attends_as_the_host(kernels, 1, 603, None, Over::Gathered(ratio));
            attends_as_the_host(kernels, 1, 603, Some(32), Over::Gathered(ratio));
        }
    }
}

/// Any number of query heads share a key head: one, so that a block's queries are of more tokens than
/// a mask's word holds, numbers that leave a token's queries in two blocks, and more than a block
/// holds.
#[test]
fn any_number_of_query_heads_share_a_key_head() {
    for kernels in KERNELS.each() {
        for (group, tokens) in [(1, 70), (3, 23), (12, 13), (70, 2)] {
            attends_in_groups(kernels, group, tokens, 45, Some(64), Over::All);
            attends_in_groups(kernels, group, tokens, 130, None, Over::Masked);
        }
        attends_in_groups(kernels, 12, 1, 603, Some(96), Over::Gathered(4));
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A stream's input row pairs the normed embedding with the stream normed by its own part.
    #[test]
    fn next_rows_pair_the_normed_embedding_with_each_normed_stream(
        architecture in architecture(),
        tokens in 1_usize..4,
        copies in 1_usize..5,
        groups in 1_usize..70,
        seed in any::<u64>(),
    ) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let dim = 32 * groups;
        let embedded = values(seed, tokens * dim, 2.0);
        let streams = values(seed ^ 1, tokens * copies * dim, 3.0);
        let (enorm, hnorm) = (values(seed ^ 2, dim, 1.5), values(seed ^ 3, copies * dim, 1.5));
        let mut want = Vec::new();
        for (t, token) in streams.chunks_exact(copies * dim).enumerate() {
            for (c, stream) in token.chunks_exact(dim).enumerate() {
                want.extend(norm(&embedded[t * dim..][..dim], &enorm, 1e-6));
                want.extend(norm(stream, &hnorm[c * dim..][..dim], 1e-6));
            }
        }
        let up = |v: &[f32]| gpu.upload(v).unwrap();
        let mut rows = int8_rows(gpu, tokens * copies * 2 * dim, 2 * dim);
        let got = kernels
            .next_rows(&up(&embedded), &up(&streams).slice(..), [&up(&enorm), &up(&hnorm)], 1e-6, Some(&mut *rows))
            .unwrap();
        assert_close(&floats(gpu, &got), &want, 1e-5, "next rows");
        let (got_rows, want_rows) = rows_and_rounded(gpu, &got, &rows, 2 * dim);
        prop_assert_eq!(got_rows, want_rows);
    }
}
