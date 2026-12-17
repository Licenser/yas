use super::{
    GROUP_KEYS, HeadsIn, Kernels, MASK_BLOCK, Mask, MoeParts, PERSIST_TOKENS, Picks, Prepare,
    READ_SHAPE, ROUTE_SHAPE, ReadShape, Route, RouteShape,
};
use crate::deepseek41::fixture::assert_close;
use crate::gguf::GgmlType;
use crate::gpu::{Buffer, Gpu, GpuMatrix, Tokens, int8_row_bytes};
use crate::matrix::Matrix;
use crate::rows::Score;
use crate::tokens::TokenId;
use cudarc::driver::CudaSlice;
use half::f16;
use proptest::prelude::*;
use std::sync::LazyLock;

static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());
static KERNELS: LazyLock<Kernels<'static>> = LazyLock::new(|| Kernels::new(&GPU).unwrap());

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

fn floats(buffer: &cudarc::driver::CudaSlice<f32>) -> Vec<f32> {
    GPU.download(buffer).unwrap()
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
    let got = KERNELS
        .group_norm(
            &GPU.upload(&streams).unwrap(),
            &GPU.upload(&weight).unwrap(),
            dim,
            1e-6,
            None,
        )
        .unwrap();
    assert_close(&floats(&got), &normed, 1e-5, "normed streams");

    #[allow(clippy::cast_precision_loss)]
    let low: Vec<f32> = (0..tokens * rank)
        .map(|i| silu(projected[i / rank * stride + i % rank] / copies as f32))
        .collect();
    let projected_on = GPU.upload(&projected).unwrap();
    let got = KERNELS
        .hyper_low(&projected_on, stride, rank, copies, None)
        .unwrap();
    assert_close(&floats(&got), &low, 1e-5, "bottleneck");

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
    let normed_on = GPU.upload(&normed).unwrap();
    let got = KERNELS
        .hyper_mix(&normed_on, &GPU.upload(&gates).unwrap(), dim, copies, None)
        .unwrap();
    assert_close(&floats(&got), &mixed, 1e-5, "mixed");

    let mut written = streams.clone();
    for (i, value) in written.iter_mut().enumerate() {
        let (t, c) = (i / (copies * dim), i / dim % copies);
        #[allow(clippy::cast_precision_loss)]
        let weight = 2.0 * sigmoid(projected[t * stride + rank + c] / copies as f32);
        *value += out[t * dim + i % dim] * weight;
    }
    let mut got = GPU.upload(&streams).unwrap();
    let out_on = GPU.upload(&out).unwrap();
    KERNELS
        .hyper_write(&mut got, &out_on, &projected_on, rank, copies)
        .unwrap();
    assert_close(&floats(&got), &written, 1e-5, "written");
}

/// Room for the int8 rows of the tokens of `floats`, `cols` values each.
fn int8_rows(floats: usize, cols: usize) -> Buffer<u8> {
    GPU.zeroed::<u8>(floats / cols * int8_row_bytes(cols))
        .unwrap()
}

/// What `out` and its int8 `rows` hold, beside what `round_to_int8` makes of `out`'s floats.
fn rows_and_rounded(out: &CudaSlice<f32>, rows: &CudaSlice<u8>, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let rounded = GPU.rounded_to_int8(out, cols).unwrap();
    (GPU.download(rows).unwrap(), GPU.download(&rounded).unwrap())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Each stream norms as on the host, up to twice the width a block's threads load at once.
    #[test]
    fn streams_norm_as_on_the_host(
        tokens in 1_usize..3,
        copies in 1_usize..5,
        dim in (1_usize..129).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let streams = values(seed, tokens * copies * dim, 3.0);
        let weight = values(seed ^ 1, copies * dim, 1.5);
        let mut want = Vec::new();
        for (row, stream) in streams.chunks_exact(dim).enumerate() {
            want.extend(norm(stream, &weight[row % copies * dim..][..dim], 1e-6));
        }
        let (on, weight) = (GPU.upload(&streams).unwrap(), GPU.upload(&weight).unwrap());
        let got = KERNELS.group_norm(&on, &weight, dim, 1e-6, None).unwrap();
        assert_close(&floats(&got), &want, 1e-5, "normed streams");
    }

    /// A token's streams norm to the same bits and int8 row alone, where a row spreads over
    /// blocks, as among enough tokens to take a block a row.
    #[test]
    fn few_rows_norm_as_in_a_batch(
        copies in 1_usize..5,
        dim in (1_usize..65).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let tokens = 64;
        let streams = values(seed, tokens * copies * dim, 3.0);
        let weight = GPU.upload(&values(seed ^ 1, copies * dim, 1.5)).unwrap();
        let normed = |streams: &[f32]| {
            let mut rows = int8_rows(streams.len(), copies * dim);
            let streams = GPU.upload(streams).unwrap();
            let out = KERNELS.group_norm(&streams, &weight, dim, 1e-6, Some(&mut *rows)).unwrap();
            let bits: Vec<u32> = floats(&out).iter().map(|f| f.to_bits()).collect();
            (bits, GPU.download(&rows).unwrap())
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
        tokens in 1_usize..5,
        copies in 1_usize..5,
        dim in (1_usize..5).prop_map(|n| 32 * n),
        rank in (1_usize..9).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let bits = |v: &CudaSlice<f32>| floats(v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let streams = GPU.upload(&values(seed, tokens * copies * dim, 3.0)).unwrap();
        let weight = GPU.upload(&values(seed ^ 1, copies * dim, 1.5)).unwrap();
        let mut rows = int8_rows(streams.len(), copies * dim);
        let normed = KERNELS.group_norm(&streams, &weight, dim, 1e-6, Some(&mut *rows)).unwrap();
        let alone = KERNELS.group_norm(&streams, &weight, dim, 1e-6, None).unwrap();
        prop_assert_eq!(bits(&normed), bits(&alone), "normed floats");
        let (got, want) = rows_and_rounded(&normed, &rows, copies * dim);
        prop_assert_eq!(got, want, "normed rows");

        let stride = rank + copies;
        let projected = GPU.upload(&values(seed ^ 2, tokens * stride, 6.0)).unwrap();
        let mut rows = int8_rows(tokens * rank, rank);
        let low = KERNELS.hyper_low(&projected, stride, rank, copies, Some(&mut *rows)).unwrap();
        let alone = KERNELS.hyper_low(&projected, stride, rank, copies, None).unwrap();
        prop_assert_eq!(bits(&low), bits(&alone), "bottleneck floats");
        let (got, want) = rows_and_rounded(&low, &rows, rank);
        prop_assert_eq!(got, want, "bottleneck rows");

        let gates = GPU.upload(&values(seed ^ 3, tokens * copies * dim, 4.0)).unwrap();
        let mut rows = int8_rows(tokens * dim, dim);
        let mixed = KERNELS.hyper_mix(&normed, &gates, dim, copies, Some(&mut *rows)).unwrap();
        let alone = KERNELS.hyper_mix(&normed, &gates, dim, copies, None).unwrap();
        prop_assert_eq!(bits(&mixed), bits(&alone), "mixed floats");
        let (got, want) = rows_and_rounded(&mixed, &rows, dim);
        prop_assert_eq!(got, want, "mixed rows");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Each token's MoE output written in its parts adds to its streams the bits that
    /// `add_gated`, `add_picks` and `hyper_write` add, one after another.
    #[test]
    fn moe_parts_write_as_their_sum(
        tokens in 1_usize..4,
        copies in 1_usize..5,
        dim in 1_usize..2600,
        count in 1_usize..13,
        rank in 1_usize..40,
        seed in any::<u64>(),
    ) {
        let bits = |v: &CudaSlice<f32>| floats(v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let up = |s: u64, n, scale| GPU.upload(&values(seed ^ s, n, scale)).unwrap();
        let (shared, x, gate) = (up(1, tokens * dim, 2.0), up(2, tokens * dim, 1.0), up(3, dim, 0.1));
        let picked = up(4, tokens * count * dim, 1.0);
        let projected = up(5, tokens * (rank + copies), 3.0);
        let streams = values(seed ^ 6, tokens * copies * dim, 4.0);

        let mut want = GPU.upload(&streams).unwrap();
        let mut out = GPU.zeros(tokens * dim).unwrap();
        KERNELS.add_gated(&mut out, &shared, &x, &gate).unwrap();
        let order: Vec<u32> = (0..u32::try_from(tokens * count).unwrap()).collect();
        let order = GPU.upload(&order).unwrap();
        KERNELS.rows.add_picks(&picked, &order.slice(..), &mut out, count).unwrap();
        KERNELS.hyper_write(&mut want, &out, &projected, rank, copies).unwrap();

        let mut got = GPU.upload(&streams).unwrap();
        let parts = MoeParts { shared: &shared, x: &x, gate: &gate, picked: &picked };
        KERNELS.hyper_write_parts(&mut got, &parts, &projected, rank, copies).unwrap();
        prop_assert_eq!(bits(&got), bits(&want));
    }
}

/// A GPU matrix of `rows` rows of `cols` values of `kind`, random blocks whose scales lie within ±1.
fn drawn(kind: GgmlType, rows: usize, cols: usize, seed: u64) -> GpuMatrix {
    let layout = kind.layout().unwrap();
    let scales: &[usize] = match kind {
        GgmlType::Q8_0 => &[0],
        GgmlType::Q4_K => &[0, 2],
        _ => unreachable!("a type the property draws"),
    };
    let count = rows * cols / layout.block * layout.bytes;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut bytes: Vec<u8> = (values(seed, count, 1.0).iter())
        .map(|v| ((v + 1.0) * 127.5) as u8)
        .collect();
    let scale_values = values(seed ^ 1, bytes.len() / layout.bytes * scales.len(), 1.0);
    let mut scale_values = scale_values.into_iter();
    for block in bytes.chunks_exact_mut(layout.bytes) {
        for &at in scales {
            let scale = f16::from_f32(scale_values.next().unwrap());
            block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
    GPU.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
        .unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A single token's bottleneck, gates and mix in one launch give the bits and int8 row that
    /// `hyper_low`, the up projection's product and `hyper_mix` give one after another.
    #[test]
    fn a_tokens_read_through_up_in_one_launch_as_in_three(
        (kind, rank) in prop_oneof![
            (Just(GgmlType::Q8_0), prop_oneof![Just(128_usize), Just(256), Just(512)]),
            (Just(GgmlType::Q4_K), prop_oneof![Just(256_usize), Just(512)]),
        ],
        copies in 1_usize..5,
        dim in (1_usize..9).prop_map(|n| 32 * n),
        seed in any::<u64>(),
    ) {
        let copies = copies.min(16 / (rank / 64));
        let bits = |v: &CudaSlice<f32>| floats(v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let up = drawn(kind, copies * dim, rank, seed);
        prop_assert!(KERNELS.reads_up(&up, dim, copies));
        let projected = GPU.upload(&values(seed ^ 2, rank + copies, 6.0)).unwrap();
        let normed = GPU.upload(&values(seed ^ 3, copies * dim, 2.0)).unwrap();

        let mut low_rows = int8_rows(rank, rank);
        let low = KERNELS.hyper_low(&projected, rank + copies, rank, copies, Some(&mut *low_rows)).unwrap();
        let mut gates = GPU.zeros(copies * dim).unwrap();
        up.apply(&GPU, Tokens::Rounded(&low, &low_rows), &mut gates).unwrap();
        let mut want_rows = int8_rows(dim, dim);
        let want = KERNELS.hyper_mix(&normed, &gates, dim, copies, Some(&mut *want_rows)).unwrap();

        let mut got_rows = int8_rows(dim, dim);
        let got = KERNELS
            .hyper_read_up(&projected, &up, &normed, dim, copies, Some(&mut *got_rows))
            .unwrap();
        prop_assert_eq!(bits(&got), bits(&want), "mixed");
        prop_assert_eq!(GPU.download(&got_rows).unwrap(), GPU.download(&want_rows).unwrap(), "int8 row");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A single token's products with an out projection, added to its streams in one launch, give
    /// the bits of the single-token product and then `hyper_write`.
    #[test]
    fn a_tokens_out_products_write_the_streams_as_hyper_write(
        kind in prop_oneof![Just(GgmlType::Q8_0), Just(GgmlType::Q4_K)],
        dim in 1_usize..300,
        cols in (1_usize..17).prop_map(|n| 256 * n),
        copies in 1_usize..5,
        rank in 1_usize..40,
        seed in any::<u64>(),
    ) {
        let bits = |v: &CudaSlice<f32>| floats(v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let out = drawn(kind, dim, cols, seed);
        prop_assert!(KERNELS.writes_out(&out, copies));
        let y = GPU.upload(&values(seed ^ 1, cols, 1.0)).unwrap();
        let rows = GPU.rounded_to_int8(&y, cols).unwrap();
        let projected = GPU.upload(&values(seed ^ 2, rank + copies, 3.0)).unwrap();
        let streams = values(seed ^ 3, copies * dim, 4.0);

        let mut products = GPU.zeros(dim).unwrap();
        out.apply(&GPU, Tokens::Rounded(&y, &rows), &mut products).unwrap();
        let mut want = GPU.upload(&streams).unwrap();
        KERNELS.hyper_write(&mut want, &products, &projected, rank, copies).unwrap();
        let mut got = GPU.upload(&streams).unwrap();
        KERNELS.hyper_write_out(&mut got, &out, &rows, &projected, rank, copies).unwrap();
        prop_assert_eq!(bits(&got), bits(&want));
    }
}

/// The read through the up projection in one launch takes only the shapes and types its kernels
/// multiply in a block, and leaves the rest to the three kernels.
#[test]
fn a_read_through_up_in_one_launch_takes_what_a_block_holds() {
    let (dim, rank) = (64, 256);
    assert!(KERNELS.reads_up(&drawn(GgmlType::Q8_0, 4 * dim, rank, 1), dim, 4));
    assert!(!KERNELS.reads_up(&drawn(GgmlType::Q8_0, 8 * dim, rank, 2), dim, 8));
    assert!(!KERNELS.reads_up(&drawn(GgmlType::Q8_0, 2 * dim, 4096, 3), dim, 2));
    assert!(!KERNELS.reads_up(&drawn(GgmlType::Q8_0, 4 * 48, rank, 4), 48, 4));
    assert!(!KERNELS.reads_up(&drawn(GgmlType::Q8_0, 4 * dim, 64, 5), dim, 4));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A few tokens' hyper reads in one persistent launch give each token the bits of the norm,
    /// the down projection's product and the read through up one after another, at each shape it
    /// has a kernel for: the projection with its injections where it has them, the mix and its
    /// int8 row.
    #[test]
    fn a_few_tokens_read_in_one_persistent_launch_as_in_three(
        tokens in 1..=PERSIST_TOKENS,
        injects in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let ReadShape { copies, dim, rank } = READ_SHAPE;
        let bits = |v: &CudaSlice<f32>| floats(v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let width = copies * dim;
        let down = drawn(GgmlType::Q8_0, rank + if injects { copies } else { 0 }, width, seed);
        let up = drawn(GgmlType::Q8_0, width, rank, seed ^ 1);
        prop_assert!(KERNELS.reads_persistent(&down, &up, dim, copies));
        let all = values(seed ^ 2, tokens * width, 3.0);
        let weight = GPU.upload(&values(seed ^ 3, width, 1.5)).unwrap();

        let (mut projected, mut want, mut want_rows) = (Vec::new(), Vec::new(), Vec::new());
        for stream in all.chunks_exact(width) {
            let streams = GPU.upload(stream).unwrap();
            let mut x_rows = int8_rows(width, width);
            let normed = KERNELS.group_norm(&streams, &weight, dim, 1e-6, Some(&mut *x_rows)).unwrap();
            let mut its = GPU.zeros(down.rows()).unwrap();
            down.apply(&GPU, Tokens::Rounded(&normed, &x_rows), &mut its).unwrap();
            let mut rows = int8_rows(dim, dim);
            let mixed = KERNELS
                .hyper_read_up(&its, &up, &normed, dim, copies, Some(&mut *rows))
                .unwrap();
            projected.extend(bits(&its));
            want.extend(bits(&mixed));
            want_rows.extend(GPU.download(&rows).unwrap());
        }

        let streams = GPU.upload(&all).unwrap();
        let mut got_rows = int8_rows(tokens * dim, dim);
        let got = KERNELS
            .hyper_read_persistent(&streams, &weight, [&down, &up], dim, copies, 1e-6, Some(&mut *got_rows))
            .unwrap();
        prop_assert_eq!(bits(&got.projected), projected, "projected");
        prop_assert_eq!(bits(&got.mixed), want, "mixed");
        prop_assert_eq!(GPU.download(&got_rows).unwrap(), want_rows, "int8 row");
    }
}

/// The persistent read takes [`GgmlType::Q8_0`] projections of the shapes it has a kernel for and
/// leaves the rest to the three kernels.
#[test]
fn a_persistent_read_takes_the_shapes_it_has_kernels_for() {
    let q8 = |rows, cols, seed| drawn(GgmlType::Q8_0, rows, cols, seed);
    let (down, up) = (q8(260, 8192, 1), q8(8192, 256, 2));
    assert!(KERNELS.reads_persistent(&down, &up, 2048, 4));
    let q4_up = drawn(GgmlType::Q4_K, 8192, 256, 3);
    assert!(!KERNELS.reads_persistent(&down, &q4_up, 2048, 4));
    let named = |up| KERNELS.general_read([&down, up], 2048, 4);
    assert_eq!(named(&up), None);
    assert!(named(&q4_up).unwrap().contains("[Q8_0, Q4_K]"));
    assert!(!KERNELS.reads_persistent(&q8(258, 4096, 4), &q8(4096, 256, 5), 2048, 2));
    assert!(!KERNELS.reads_persistent(&q8(132, 8192, 6), &q8(8192, 128, 7), 2048, 4));
}

/// An f32 GPU matrix of `rows` rows of `values`, as a router loads.
fn f32_matrix(values: &[f32], rows: usize) -> GpuMatrix {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dims = [values.len() / rows, rows].map(|n| u64::try_from(n).unwrap());
    GPU.matrix(&Matrix::new(GgmlType::F32, &dims, &bytes).unwrap())
        .unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// The routed read gives a token the bits of the read, the router and the route, ties included.
    #[test]
    fn a_tokens_routed_read_picks_as_the_router_and_route(
        twins in 0..=128_usize,
        biased in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let RouteShape { read: ReadShape { copies, dim, rank }, experts, used } = ROUTE_SHAPE;
        let bits = |v: &CudaSlice<f32>| floats(v).iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let width = copies * dim;
        let down = drawn(GgmlType::Q8_0, rank + copies, width, seed);
        let up = drawn(GgmlType::Q8_0, width, rank, seed ^ 1);
        let streams = GPU.upload(&values(seed ^ 2, width, 3.0)).unwrap();
        let weight = GPU.upload(&values(seed ^ 3, width, 1.5)).unwrap();
        let mut router = values(seed ^ 4, experts * dim, 0.05);
        let mut bias = if biased { values(seed ^ 5, experts, 0.01) } else { vec![0.0; experts] };
        // The last `twins` experts copy the first ones, so their logits tie across warps.
        for twin in 0..twins.min(experts / 2) {
            router.copy_within(twin * dim..(twin + 1) * dim, (experts - 1 - twin) * dim);
            bias[experts - 1 - twin] = bias[twin];
        }
        let router = f32_matrix(&router, experts);
        let bias = GPU.upload(&bias).unwrap();
        prop_assert!(KERNELS.routes_in_read(&down, &up, &router, dim, copies, used));

        let mut want_rows = int8_rows(dim, dim);
        let want = KERNELS
            .hyper_read_persistent(&streams, &weight, [&down, &up], dim, copies, 1e-6, Some(&mut *want_rows))
            .unwrap();
        let mut logits = GPU.zeros(experts).unwrap();
        router.apply(&GPU, Tokens::Floats(&want.mixed), &mut logits).unwrap();
        let (ids, weights) = KERNELS.rows.route(&logits, &bias, used, true, 1.0, Score::Softmax).unwrap();

        let mut got_rows = int8_rows(dim, dim);
        let got = KERNELS
            .hyper_read_routed(&streams, &weight, [&down, &up], &router, &bias, used, 1e-6, Some(&mut *got_rows))
            .unwrap();
        let Route { ids: got_ids, weights: got_weights } = &got.route;
        prop_assert_eq!(bits(&got.read.projected), bits(&want.projected), "projected");
        prop_assert_eq!(bits(&got.read.mixed), bits(&want.mixed), "mixed");
        prop_assert_eq!(GPU.download(&got_rows).unwrap(), GPU.download(&want_rows).unwrap(), "int8 row");
        prop_assert_eq!(GPU.download(got_ids).unwrap(), GPU.download(&ids).unwrap(), "ids");
        prop_assert_eq!(bits(got_weights), bits(&weights), "weights");
    }
}

/// The routed read takes a read the persistent read takes and an f32 router it has a kernel for.
#[test]
fn a_routed_read_takes_the_routers_it_has_kernels_for() {
    let q8 = |rows, cols, seed| drawn(GgmlType::Q8_0, rows, cols, seed);
    let (down, up) = (q8(260, 8192, 1), q8(8192, 256, 2));
    let router = f32_matrix(&values(3, 256 * 2048, 0.05), 256);
    assert!(KERNELS.routes_in_read(&down, &up, &router, 2048, 4, 8));
    assert!(!KERNELS.routes_in_read(&down, &up, &router, 2048, 4, 6));
    let fewer = f32_matrix(&values(4, 128 * 2048, 0.05), 128);
    assert!(!KERNELS.routes_in_read(&down, &up, &fewer, 2048, 4, 8));
    assert!(!KERNELS.routes_in_read(&down, &up, &q8(256, 2048, 5), 2048, 4, 8));
    let q4_up = drawn(GgmlType::Q4_K, 8192, 256, 6);
    assert!(!KERNELS.routes_in_read(&down, &q4_up, &router, 2048, 4, 8));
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
    let mut got = GPU.upload(&vec![f16::ZERO; want.len()]).unwrap();
    let weight_on = GPU.upload(&weight).unwrap();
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
    KERNELS
        .prepare_heads(
            &GPU.upload(&from).unwrap(),
            layout,
            prepare,
            &mut got,
            dim,
            start,
            start,
            tokens,
        )
        .unwrap();
    let got: Vec<f32> = (GPU.download(&got).unwrap().iter())
        .map(|v| v.to_f32())
        .collect();
    assert_close(&got, &rounded(&want), 2e-3, "prepared heads");
    let mut got = GPU.zeros(want.len()).unwrap();
    KERNELS
        .prepare_heads_f32(
            &GPU.upload(&from).unwrap(),
            layout,
            prepare,
            &mut got,
            dim,
            start,
            start,
            tokens,
        )
        .unwrap();
    assert_close(&floats(&got), &want, 1e-4, "prepared heads in f32");
}

/// The pooled key of each block a pass completes: the mean of its rows' index keys, normed and
/// turned by the block's first position.
#[test]
fn blocks_pool_their_rows_normed_and_turned() {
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
    let weight_on = GPU.upload(&weight).unwrap();
    let prepare = Prepare {
        norm: Some(&weight_on),
        rope_dim,
        rope_base: 1e4,
        eps: 1e-6,
    };
    let mut got = GPU.zeros(want.len()).unwrap();
    let raw_on = GPU.upload(&halves(&raw)).unwrap();
    (KERNELS.pool_blocks(&raw_on, prepare, &mut got, dim, ratio, first, count)).unwrap();
    let got = floats(&got);
    assert_close(
        &got[first * dim..],
        &want[first * dim..],
        1e-4,
        "pooled keys",
    );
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
    for ratio in [MASK_BLOCK, 2 * MASK_BLOCK, 3 * MASK_BLOCK, 10 * MASK_BLOCK] {
        picks_of_blocks_set_their_bits(ratio);
    }
}

/// [`picks_set_their_tokens_bits`] for blocks of `ratio` rows.
fn picks_of_blocks_set_their_bits(ratio: usize) {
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
    let (flat, counts) = (GPU.upload(&flat).unwrap(), GPU.upload(&counts).unwrap());
    let mask = KERNELS
        .pick_mask(&flat, &counts, k, tokens, rows, start, ratio)
        .unwrap();
    let got = GPU.download(&mask.bytes).unwrap();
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
fn attends_as_the_host(tokens: usize, start: usize, part: Option<usize>, over: Over) {
    attends_on(&KERNELS, tokens, start, part, over);
}

/// [`attends_as_the_host`] with `kernels`.
fn attends_on(kernels: &Kernels, tokens: usize, start: usize, part: Option<usize>, over: Over) {
    let gpu = kernels.gpu;
    let ratio = match over {
        Over::All | Over::Masked => MASK_BLOCK,
        Over::Gathered(ratio) => ratio,
    };
    let masked = over != Over::All;
    let (heads, kv_heads, dim) = (16, 2, 256);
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
            let kv = h / (heads / kv_heads);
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
    let got = kernels
        .attend_split(
            (&queries.slice(..), [&keys, &cache]),
            &gpu.upload(&gates).unwrap().slice(..),
            layout,
            kv_heads,
            dim,
            start,
            part,
            picks.as_ref(),
        )
        .unwrap();
    let what = format!("{tokens} tokens after {start} rows in parts of {part:?}, over {over:?}");
    let got = gpu.download(&got).unwrap();
    assert_close(&got, &want, 2e-3, &what);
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
    attends_as_the_host(1, 0, None, Over::All);
    attends_as_the_host(1, 300, None, Over::All);
    attends_as_the_host(1, 300, Some(32), Over::All);
    attends_as_the_host(1, 300, Some(96), Over::All);
}

/// Tokens that fill no whole block, starting mid-tile, see only the rows up to their own, whole
/// and split; a split can hold no row a token sees.
#[test]
fn tokens_attend_over_the_rows_up_to_their_own() {
    attends_as_the_host(13, 21, None, Over::All);
    attends_as_the_host(13, 21, Some(32), Over::All);
    attends_as_the_host(19, 45, Some(64), Over::All);
}

/// Tokens attend over the rows of the blocks their masks pick alone, whole and split, past tiles
/// that no token of a block picks; a split can hold no row a token picks.
#[test]
fn tokens_attend_over_the_blocks_they_pick() {
    attends_as_the_host(1, 600, None, Over::Masked);
    attends_as_the_host(1, 600, Some(96), Over::Masked);
    attends_as_the_host(9, 600, None, Over::Masked);
    attends_as_the_host(9, 600, Some(128), Over::Masked);
}

/// A single token attends over its picked blocks gathered and its unfinished block's rows, whole
/// and split, its own block one to three rows in or just done.
#[test]
fn a_token_attends_over_the_blocks_it_picks_gathered() {
    for start in 600..604 {
        attends_as_the_host(1, start, None, Over::Gathered(4));
        attends_as_the_host(1, start, Some(32), Over::Gathered(4));
    }
}

/// On each architecture, a single token's gathered blocks hold as many rows as the model's file
/// pools into one, within a tile of keys, across two, or more than a tile.
#[test]
fn a_gathered_block_holds_the_models_rows() {
    for ordinal in Gpu::roomiest_of_each_architecture().unwrap() {
        let gpu = Gpu::new(ordinal).unwrap();
        let kernels = Kernels::new(&gpu).unwrap();
        for ratio in [1, 3, 8, 40] {
            attends_on(&kernels, 1, 603, None, Over::Gathered(ratio));
            attends_on(&kernels, 1, 603, Some(32), Over::Gathered(ratio));
        }
    }
}

/// The shared expert's output adds gated by the sigmoid of the token's product with the weight.
#[test]
fn the_shared_expert_adds_by_its_gate() {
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
    let mut got = GPU.upload(&out).unwrap();
    let [shared, x, weight] = [&shared, &x, &weight].map(|v| GPU.upload(v).unwrap());
    KERNELS.add_gated(&mut got, &shared, &x, &weight).unwrap();
    assert_close(&floats(&got), &want, 1e-5, "gated sum");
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

    let norms_on = norms.each_ref().map(|n| GPU.upload(n).unwrap());
    let conv_on = GPU
        .upload(&conv.iter().map(|&w| f16::from_f32(w)).collect::<Vec<_>>())
        .unwrap();
    let mut history_on = GPU.upload(&history).unwrap();
    let mut got = Vec::new();
    for (from, to) in [(0, 2), (2, tokens)] {
        let mut chunk = GPU.upload(&streams[from * width..to * width]).unwrap();
        let chunk_keys = GPU.upload(&keys[from * width..to * width]).unwrap();
        let chunk_values = GPU.upload(&ple_values[from * dim..to * dim]).unwrap();
        let [gated, normed] = KERNELS
            .ple_gate(
                &chunk_keys,
                &chunk,
                &chunk_values,
                norms_on.each_ref().map(|n| &**n),
                copies,
                1e-6,
            )
            .unwrap();
        KERNELS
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
        KERNELS
            .ple_history(&mut history_on, &normed.slice(..), width)
            .unwrap();
        got.extend(floats(&chunk));
    }
    assert_close(&got, &want, 2e-5, "streams");
    assert_close(&floats(&history_on), &want_history, 2e-5, "history");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A stream's input row pairs the normed embedding with the stream normed by its own part.
    #[test]
    fn next_rows_pair_the_normed_embedding_with_each_normed_stream(
        tokens in 1_usize..4,
        copies in 1_usize..5,
        groups in 1_usize..70,
        seed in any::<u64>(),
    ) {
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
        let up = |v: &[f32]| GPU.upload(v).unwrap();
        let mut rows = int8_rows(tokens * copies * 2 * dim, 2 * dim);
        let got = KERNELS
            .next_rows(&up(&embedded), &up(&streams).slice(..), [&up(&enorm), &up(&hnorm)], 1e-6, Some(&mut *rows))
            .unwrap();
        assert_close(&floats(&got), &want, 1e-5, "next rows");
        let (got_rows, want_rows) = rows_and_rounded(&got, &rows, 2 * dim);
        prop_assert_eq!(got_rows, want_rows);
    }

    /// Each row's likeliest token is the host's greedy pick, its chance its share of the softmax.
    #[test]
    fn the_likeliest_of_each_row_is_the_greedy_pick_with_its_chance(
        rows in 1_usize..4,
        n in 1_usize..300_000,
        ties in proptest::collection::vec((any::<proptest::sample::Index>(), any::<proptest::sample::Index>()), 0..4),
        nans in proptest::collection::vec(any::<proptest::sample::Index>(), 0..4),
        starved in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let mut logits = values(seed, rows * n, 20.0);
        let total = logits.len();
        for (from, to) in &ties {
            logits[to.index(total)] = logits[from.index(total)];
        }
        for at in &nans {
            logits[at.index(total)] = f32::NAN;
        }
        if starved {
            logits[..n].fill(f32::NEG_INFINITY);
            logits[n / 2] = f32::NAN;
        }
        let want: Vec<TokenId> = logits.chunks_exact(n).map(crate::sampler::greedy).collect();
        let got = KERNELS.likeliest(&GPU.upload(&logits).unwrap(), rows).unwrap();
        prop_assert_eq!(got.iter().map(|l| l.token).collect::<Vec<_>>(), want);
        // The chance is the likeliest's share of the softmax over the row's finite logits.
        for (row, got) in logits.chunks_exact(n).zip(&got) {
            let top = row[got.token.0 as usize];
            let sum: f64 = (row.iter().filter(|l| **l > f32::NEG_INFINITY))
                .map(|l| f64::from(l - top).exp())
                .sum();
            #[allow(clippy::cast_possible_truncation)]
            let chance = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
            prop_assert!((got.chance - chance).abs() <= 1e-4 * chance.max(1e-3), "{} against {}", got.chance, chance);
        }
    }
}
