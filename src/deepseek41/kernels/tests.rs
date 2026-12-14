use super::{
    Attended, Columns, CompressedRows, Heads, IndexHeads, Kernels, KeyRows, Picked, Seen, Split,
    Turn,
};
use crate::deepseek41::attention::attend;
use crate::deepseek41::fixture::assert_close;
use crate::deepseek41::moe::activate;
use crate::deepseek41::rope::Rope;
use crate::deepseek41::rounding;
use crate::gpu::{Architecture, Gpu};
use crate::ops::{dot, rms_norm};
use crate::tokens::Position;
use cudarc::driver::CudaSlice;
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::{select, subsequence};
use std::sync::{Arc, LazyLock};

/// The roomiest GPU of each architecture the machine has, the roomiest of all first, shared by the
/// tests of this process: the tests run each architecture's module.
static GPUS: LazyLock<Vec<Gpu>> = LazyLock::new(|| {
    let ordinals = Gpu::roomiest_of_each_architecture().unwrap();
    ordinals
        .into_iter()
        .map(|ordinal| Gpu::new(ordinal).unwrap())
        .collect()
});

/// The model's own kernels on each of [`GPUS`].
static KERNELS: LazyLock<Vec<Kernels<'static>>> =
    LazyLock::new(|| GPUS.iter().map(|gpu| Kernels::new(gpu).unwrap()).collect());

/// The architecture of one of [`GPUS`], each as likely.
fn architecture() -> impl Strategy<Value = Architecture> {
    select(GPUS.iter().map(Gpu::architecture).collect::<Vec<_>>())
}

/// The kernels on the one of [`GPUS`] of `architecture`.
fn kernels_of(architecture: Architecture) -> &'static Kernels<'static> {
    KERNELS
        .iter()
        .find(|kernels| kernels.gpu.architecture() == architecture)
        .unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A small count as a float.
fn float(n: usize) -> f32 {
    f32::from(u16::try_from(n).unwrap())
}

/// Values of every magnitude e4m3 rounds differently: normal, subnormal and saturated codes.
fn spread_values(blocks: std::ops::Range<usize>) -> impl Strategy<Value = Vec<f32>> {
    blocks.prop_flat_map(|blocks| {
        let value = (-1.0_f32..1.0, -40_i32..12).prop_map(|(m, e)| m * 2.0_f32.powi(e));
        vec(value, blocks * 32)
    })
}

/// Head shapes with a rotated tail: the tiny model's, the real model's, and others.
fn head_shapes() -> impl Strategy<Value = (usize, usize)> {
    select(vec![(32, 16), (64, 16), (64, 64), (512, 64), (96, 2)])
}

/// A chunk's attention: its queries, the ring, the chunk's keys, compressed rows and each token's
/// list of rows, with the sizes they come in.
#[derive(Debug)]
struct Case {
    heads: usize,
    head_dim: usize,
    rope: usize,
    window: usize,
    start: u32,
    queries: Vec<f32>,
    ring: Vec<f32>,
    chunk: Vec<f32>,
    compressed: Vec<f32>,
    lists: Vec<Vec<u32>>,
    sinks: Vec<f32>,
}

fn cases() -> impl Strategy<Value = Case> {
    cases_of(select(vec![1_usize, 4, 9, 64]), head_shapes(), 0..10)
}

/// Cases `attend_tiles` takes: heads 512 wide, 32 to a block, with lists past a tile of 16 keys.
fn tile_cases() -> impl Strategy<Value = Case> {
    cases_of(select(vec![32_usize, 64]), Just((512, 64)), 0..40)
}

/// Cases of `heads` heads of `shapes`, with `compressed` compressed rows.
fn cases_of(
    heads: impl Strategy<Value = usize>,
    shapes: impl Strategy<Value = (usize, usize)>,
    compressed: std::ops::Range<usize>,
) -> impl Strategy<Value = Case> {
    let sizes = (
        heads,
        shapes,
        1_usize..6,
        1_usize..4,
        compressed,
        0_u32..1000,
    );
    sizes.prop_flat_map(
        |(heads, (head_dim, rope), window, tokens, compressed, start)| {
            let rows = window + tokens + compressed;
            let list = vec(0..u32::try_from(rows).unwrap(), 1..=rows);
            (
                vec(-1.0_f32..1.0, tokens * heads * head_dim),
                vec(-1.0_f32..1.0, window * head_dim),
                vec(-1.0_f32..1.0, tokens * head_dim),
                vec(-1.0_f32..1.0, compressed * head_dim),
                vec(list, tokens),
                vec(-2.0_f32..2.0, heads),
            )
                .prop_map(move |(queries, ring, chunk, compressed, lists, sinks)| {
                    Case {
                        heads,
                        head_dim,
                        rope,
                        window,
                        start,
                        queries,
                        ring,
                        chunk,
                        compressed,
                        lists,
                        sinks,
                    }
                })
        },
    )
}

/// How far attention in f16 lands from the host's: its queries, keys, values and softmax are
/// rounded to f16, with 11 bits.
const F16_ERROR: f32 = 4e-3;

impl Case {
    fn tokens(&self) -> usize {
        self.lists.len()
    }

    /// The split the model's attention in f32 takes for the case.
    fn model_split(&self) -> Split {
        let stride = self.lists.iter().map(Vec::len).max().unwrap();
        Split::of(stride, self.heads, self.head_dim)
    }

    fn rope(&self) -> Rope {
        Rope::new(self.rope, 10_000.0, None)
    }

    /// Row `row` of the keys, numbered across the ring, the chunk and the compressed rows.
    fn row(&self, row: u32) -> &[f32] {
        let row = usize::try_from(row).unwrap();
        let (window, tokens) = (self.window, self.tokens());
        let (from, at) = if row < window {
            (&self.ring, row)
        } else if row < window + tokens {
            (&self.chunk, row - window)
        } else {
            (&self.compressed, row - window - tokens)
        };
        &from[at * self.head_dim..(at + 1) * self.head_dim]
    }

    /// What the host makes of the case: each token's heads attended, turned back, and rounded when
    /// `round`.
    fn on_host(&self, round: bool) -> Vec<f32> {
        let width = self.heads * self.head_dim;
        let scale = 1.0 / float(self.head_dim).sqrt();
        let mut out = vec![0.0; self.queries.len()];
        for (t, (list, out)) in self
            .lists
            .iter()
            .zip(out.chunks_exact_mut(width))
            .enumerate()
        {
            let keys: Vec<&[f32]> = list.iter().map(|row| self.row(*row)).collect();
            let query = &self.queries[t * width..(t + 1) * width];
            attend(query, &keys, &self.sinks, scale, out);
            let rotation = self
                .rope()
                .at(Position(self.start + u32::try_from(t).unwrap()));
            for head in out.chunks_exact_mut(self.head_dim) {
                rotation.undo(&mut head[self.head_dim - self.rope..]);
            }
            if round {
                rounding::fp8(out);
            }
        }
        out
    }

    /// What the GPU makes of the case in f32, its work split as `split` gives or as the model's
    /// is; without a split, as the model attends.
    fn on_gpu(&self, kernels: &Kernels, round: bool, split: Option<Split>) -> Vec<f32> {
        let halves = split.is_none() && kernels.in_tiles(self.shape());
        self.attended(kernels, halves, |keys, queries, sinks, rotations, heads| {
            let out = match split {
                Some(split) => {
                    kernels.attend_split(queries, keys, sinks, rotations, heads, round, split)
                }
                None => kernels.attend(queries, keys, sinks, rotations, heads, round),
            };
            kernels.gpu.download(&out.unwrap()).unwrap()
        })
    }

    /// What the GPU makes of the case with the heads in `groups` groups, put back by token.
    fn on_gpu_in_groups(&self, kernels: &Kernels, round: bool, groups: usize) -> Vec<f32> {
        let halves = kernels.in_tiles(self.shape());
        self.attended(kernels, halves, |keys, queries, sinks, rotations, heads| {
            let parts = kernels
                .attend_grouped(queries, keys, sinks, rotations, heads, round, groups, false)
                .unwrap();
            self.by_token(kernels.gpu, &parts, groups)
        })
    }

    /// What the tensor cores make of the case with the heads in `groups` groups, each token's keys
    /// split over blocks of `split` keys or all in one block, put back by token; written in f16
    /// where `halves`.
    fn on_tiles(
        &self,
        kernels: &Kernels,
        round: bool,
        groups: usize,
        split: Option<usize>,
        halves: bool,
    ) -> Vec<f32> {
        self.attended(kernels, true, |keys, queries, sinks, rotations, heads| {
            let parts = kernels
                .attend_in_tiles(
                    queries, keys, sinks, rotations, heads, round, groups, split, halves,
                )
                .unwrap();
            self.by_token(kernels.gpu, &parts, groups)
        })
    }

    /// The heads of `groups`, a buffer each on `gpu`, put back by token, those in f16 widened.
    fn by_token(&self, gpu: &Gpu, groups: &[Attended], count: usize) -> Vec<f32> {
        let download = |group: &Attended| match group {
            Attended::Floats(floats) => gpu.download(floats).unwrap(),
            Attended::Halves(halves) => {
                let halves = gpu.download(halves).unwrap();
                halves.into_iter().map(f16::to_f32).collect()
            }
        };
        let groups: Vec<Vec<f32>> = groups.iter().map(download).collect();
        let width = self.heads * self.head_dim / count;
        (0..self.tokens())
            .flat_map(|t| {
                groups
                    .iter()
                    .flat_map(move |g| &g[t * width..(t + 1) * width])
            })
            .copied()
            .collect()
    }

    /// The case's heads, scaled by their width.
    fn shape(&self) -> Heads {
        Heads {
            count: self.heads,
            dim: self.head_dim,
            rope: self.rope,
            scale: 1.0 / float(self.head_dim).sqrt(),
        }
    }

    /// What `attend` makes of the case's buffers on the GPU of `kernels`, the compressed rows in
    /// f16 when `halves`, else in f32.
    fn attended(
        &self,
        kernels: &Kernels,
        halves: bool,
        attend: impl FnOnce(
            &KeyRows,
            &CudaSlice<f32>,
            &CudaSlice<f32>,
            &CudaSlice<f32>,
            Heads,
        ) -> Vec<f32>,
    ) -> Vec<f32> {
        let stride = self.lists.iter().map(Vec::len).max().unwrap();
        let mut lists = vec![0_u32; self.tokens() * stride];
        for (list, row) in self.lists.iter().zip(lists.chunks_exact_mut(stride)) {
            row[..list.len()].copy_from_slice(list);
        }
        let counts: Vec<i32> = self
            .lists
            .iter()
            .map(|l| i32::try_from(l.len()).unwrap())
            .collect();
        let floats =
            (!self.compressed.is_empty()).then(|| kernels.gpu.upload(&self.compressed).unwrap());
        let halves = floats.as_ref().filter(|_| halves).map(|floats| {
            let mut halves = kernels.gpu.zeroed::<u16>(floats.len()).unwrap();
            kernels
                .halves(&floats.slice(..), &mut halves.slice_mut(..))
                .unwrap();
            halves
        });
        let compressed = match (&floats, &halves) {
            (_, Some(halves)) => Some(CompressedRows::Halves(halves)),
            (Some(floats), None) => Some(CompressedRows::Floats(floats)),
            (None, None) => None,
        };
        let (ring, chunk) = (
            kernels.gpu.upload(&self.ring).unwrap(),
            kernels.gpu.upload(&self.chunk).unwrap(),
        );
        let (lists, counts) = (
            kernels.gpu.upload(&lists).unwrap(),
            kernels.gpu.upload(&counts).unwrap(),
        );
        let keys = KeyRows {
            ring: &ring,
            window: self.window,
            chunk: &chunk,
            compressed,
            lists: &lists,
            counts: &counts,
            stride,
        };
        let heads = self.shape();
        let rotations = self.rope().table(Position(self.start), self.tokens());
        let (queries, sinks) = (
            kernels.gpu.upload(&self.queries).unwrap(),
            kernels.gpu.upload(&self.sinks).unwrap(),
        );
        let rotations = kernels.gpu.upload(&rotations).unwrap();
        attend(&keys, &queries, &sinks, &rotations, heads)
    }
}

/// The largest distance between neighbouring e4m3 values in a block whose largest magnitude is
/// `amax`, around `value`.
fn e4m3_step(value: f32, amax: f32) -> f32 {
    let scale = 2.0_f32.powf((amax.max(1e-4) / 448.0).log2().ceil());
    (value.abs() / 8.0).max(scale / 512.0) * 1.001
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Rows normalize on the GPU to the host's bits.
    #[test]
    fn rows_normalize_as_on_the_host(
        architecture in architecture(),
        (n, x, weight) in (select(vec![1_usize, 7, 64, 300, 1280]), 1_usize..4)
            .prop_flat_map(|(n, rows)| (Just(n), vec(-10.0_f32..10.0, rows * n), vec(-2.0_f32..2.0, n))),
        eps in select(vec![1e-6_f32, 1e-3]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut want = vec![0.0; x.len()];
        for (row, out) in x.chunks_exact(n).zip(want.chunks_exact_mut(n)) {
            rms_norm(row, &weight, eps, out);
        }
        let mut got = gpu.upload(&x).unwrap();
        kernels.norm_rows(&mut got, &gpu.upload(&weight).unwrap(), eps).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
    }

    /// Each head's tail turns on the GPU by the rope's table as the host's rotations turn it, to
    /// the bit, forward and back.
    #[test]
    fn heads_turn_as_on_the_host(
        architecture in architecture(),
        ((head_dim, rope), rows, heads) in (head_shapes(), 1_usize..4, 1_usize..5),
        start in 0_u32..100_000,
        back in any::<bool>(),
        seed in vec(-4.0_f32..4.0, 512 * 4 * 3),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let x = &seed[..rows * heads * head_dim];
        let table = Rope::new(rope, 10_000.0, None);
        let mut want = x.to_vec();
        for (r, row) in want.chunks_exact_mut(heads * head_dim).enumerate() {
            let rotation = table.at(Position(start + u32::try_from(r).unwrap()));
            for head in row.chunks_exact_mut(head_dim) {
                let tail = &mut head[head_dim - rope..];
                if back { rotation.undo(tail) } else { rotation.apply(tail) }
            }
        }
        let mut got = gpu.upload(x).unwrap();
        let rotations = gpu.upload(&table.table(Position(start), rows)).unwrap();
        let turn = if back { Turn::Back } else { Turn::Forward };
        kernels.rope_rows(&mut got, &rotations, head_dim, rope, turn).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
    }

    /// Blocks of 32 round to e4m3 on the GPU to the host's bits.
    #[test]
    fn blocks_round_to_fp8_as_on_the_host(
        architecture in architecture(),
        x in spread_values(1..8),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut want = x.clone();
        rounding::fp8(&mut want);
        let mut got = gpu.upload(&x).unwrap();
        kernels.fp8_rows(&mut got).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
    }

    /// A row of a buffer takes its bias to the host's bits, its pick is the first of its largest,
    /// and the rest of the buffer stays; values from a few make ties.
    #[test]
    fn a_row_takes_its_bias_and_picks_its_first_largest(
        architecture in architecture(),
        (row, bias) in select(vec![1_usize, 255, 256, 1000, 4099]).prop_flat_map(|n| {
            let few = || vec(select(vec![-1.5_f32, 0.25, 0.5, 2.0, 3.75]), n);
            (few(), few())
        }),
        (before, after) in (0_usize..300, 0_usize..300),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let sum: Vec<f32> = row.iter().zip(&bias).map(|(r, b)| r + b).collect();
        let first_largest = (0..sum.len()).fold(0, |best, i| if sum[i] > sum[best] { i } else { best });
        let around = |row: &[f32]| [vec![7.0; before], row.to_vec(), vec![-7.0; after]].concat();
        let mut got = gpu.upload(&around(&row)).unwrap();
        let mut best = gpu.upload(&[u32::MAX]).unwrap();
        let mut view = got.slice_mut(before..before + row.len());
        let bias = gpu.upload(&bias).unwrap();
        kernels.add_likeliest(&mut view, &bias, &mut best).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&around(&sum)));
        prop_assert_eq!(gpu.download(&best).unwrap(), vec![u32::try_from(first_largest).unwrap()]);
    }

    /// Columns land where they are sent, and the rest of the rows stay.
    #[test]
    fn columns_copy_to_their_places(
        architecture in architecture(),
        rows in 1_usize..5,
        (from_width, from_offset, to_width, to_offset, width) in (1_usize..40, 1_usize..40, 0_usize..20)
            .prop_flat_map(|(from_width, to_width, width)| {
                let width = width % from_width.min(to_width) + 1;
                (Just(from_width), 0..=from_width - width, Just(to_width), 0..=to_width - width, Just(width))
            }),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let from: Vec<f32> = (0..rows * from_width).map(float).collect();
        let mut want = vec![-1.0; rows * to_width];
        for r in 0..rows {
            let to = r * to_width + to_offset;
            let at = r * from_width + from_offset;
            want[to..to + width].copy_from_slice(&from[at..at + width]);
        }
        let mut got = gpu.upload(&vec![-1.0; rows * to_width]).unwrap();
        let from_at = Columns { width: from_width, offset: from_offset };
        let to_at = Columns { width: to_width, offset: to_offset };
        kernels.copy_columns(&gpu.upload(&from).unwrap(), from_at, &mut got, to_at, width).unwrap();
        prop_assert_eq!(gpu.download(&got).unwrap(), want);
    }

    /// Grouped, the GPU attends as it does in one buffer, each group a run of a token's heads.
    #[test]
    fn groups_hold_the_heads_in_order(
        architecture in architecture(),
        case in cases(),
        groups in select(vec![1_usize, 2, 4]),
    ) {
        let kernels = kernels_of(architecture);
        prop_assume!(case.heads.is_multiple_of(groups));
        let grouped = case.on_gpu_in_groups(kernels, true, groups);
        prop_assert_eq!(bits(&grouped), bits(&case.on_gpu(kernels, true, None)));
    }

    /// The GPU attends over each token's listed rows as the host does, however its work is split
    /// into parts of keys and launches of tokens: within float error before rounding, and once
    /// rounded, almost every value equal and none more than a step of e4m3 off.
    #[test]
    fn tokens_attend_as_on_the_host(
        architecture in architecture(),
        case in cases(),
        split in (1_usize..6, 1_usize..4).prop_map(|(keys, tokens)| Split { keys, tokens }),
    ) {
        let kernels = kernels_of(architecture);
        for split in [case.model_split(), split].map(Some) {
            let got = case.on_gpu(kernels, false, split);
            assert_close(&got, &case.on_host(false), 1e-5, "attended");
            let (got, want) = (case.on_gpu(kernels, true, split), case.on_host(true));
            let mut equal = 0;
            for (got, want) in got.as_chunks::<32>().0.iter().zip(want.as_chunks::<32>().0) {
                let amax = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                for (g, w) in got.iter().zip(want) {
                    prop_assert!((g - w).abs() <= e4m3_step(*w, amax), "{g} against {w}");
                    equal += usize::from(g.to_bits() == w.to_bits());
                }
            }
            prop_assert!(equal * 100 >= got.len() * 99, "{equal} of {} equal", got.len());
        }
    }

    /// On the tensor cores in f16 the GPU attends as the host does within f16's error, and its
    /// rounded outputs are its own outputs rounded to e4m3.
    #[test]
    fn tiles_attend_as_on_the_host(case in tile_cases(), groups in select(vec![1_usize, 2, 8])) {
        let kernels = kernels_of(Architecture::Ampere);
        let got = case.on_gpu(kernels, false, None);
        assert_close(&got, &case.on_host(false), F16_ERROR, "attended");
        prop_assert_eq!(bits(&case.on_gpu_in_groups(kernels, false, groups)), bits(&got));
        let mut rounded = got;
        rounding::fp8(&mut rounded);
        prop_assert_eq!(bits(&case.on_gpu(kernels, true, None)), bits(&rounded));
    }

    /// Each token's keys split over blocks of a few keys and merged, or all in one block, the
    /// tensor cores attend as the host does within f16's error, the same in groups as in one
    /// buffer, and round their own outputs to e4m3.
    #[test]
    fn tiles_attend_as_on_the_host_however_split(
        case in tile_cases(),
        split in select(vec![None, Some(16_usize), Some(32), Some(64)]),
        groups in select(vec![1_usize, 2, 8]),
    ) {
        let kernels = kernels_of(Architecture::Ampere);
        let got = case.on_tiles(kernels, false, 1, split, false);
        assert_close(&got, &case.on_host(false), F16_ERROR, "attended");
        prop_assert_eq!(bits(&case.on_tiles(kernels, false, groups, split, false)), bits(&got));
        let mut rounded = got;
        rounding::fp8(&mut rounded);
        prop_assert_eq!(bits(&case.on_tiles(kernels, true, 1, split, false)), bits(&rounded));
    }

    /// Written in f16, the tensor cores' groups hold their f32 outputs each rounded to the nearest
    /// f16, split or not, rounded to e4m3 or not.
    #[test]
    fn tiles_write_their_groups_in_f16_as_the_nearest(
        case in tile_cases(),
        split in select(vec![None, Some(32_usize)]),
        groups in select(vec![1_usize, 8]),
        round in any::<bool>(),
    ) {
        let kernels = kernels_of(Architecture::Ampere);
        let mut want = case.on_tiles(kernels, round, groups, split, false);
        for value in &mut want {
            *value = f16::from_f32(*value).to_f32();
        }
        prop_assert_eq!(bits(&case.on_tiles(kernels, round, groups, split, true)), bits(&want));
    }

    /// The GPU scores 128-wide index heads as the host does, up to the order of its f32 sums, for
    /// every key each token sees, on the tensor cores where its module has them.
    #[test]
    fn index_tiles_score_as_on_the_host(
        architecture in architecture(),
        (heads, tokens, keys, queries, weights, rows) in (1_usize..6, 1_usize..40, 1_usize..300)
            .prop_flat_map(|(heads, tokens, keys)| {
                // Multiples of 1/64, which f16 holds exactly, as it does e2m1 times powers of two.
                let value = (-128_i16..128).prop_map(|v| f32::from(v) / 64.0);
                (
                    Just(heads),
                    Just(tokens),
                    Just(keys),
                    vec(value.clone(), tokens * heads * 128),
                    vec(0.0_f32..1.0, tokens * heads),
                    vec(value, keys * 128),
                )
            }),
        start in 0_usize..600,
        ratio in 1_usize..3,
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let seen = Seen {
            start: Position(u32::try_from(start).unwrap()),
            tokens,
            ratio,
            keys,
        };
        let shape = IndexHeads { count: heads, dim: 128, scale: 0.5 };
        let on_gpu = (gpu.upload(&queries).unwrap(), gpu.upload(&weights).unwrap());
        let (heads_on, weights_on) = (on_gpu.0.slice(..), on_gpu.1.slice(..));
        let rows_on = gpu.upload(&rows).unwrap();
        let scores = kernels.index_scores(&heads_on, &weights_on, &rows_on, shape, seen).unwrap();
        let scores = gpu.download(&scores).unwrap();
        for token in 0..tokens {
            let visible = ((start + token + 1) / ratio).min(keys);
            for (key, row) in rows.as_chunks::<128>().0.iter().take(visible).enumerate() {
                let heads_of = queries[token * heads * 128..].as_chunks::<128>().0.iter();
                let want: f32 = heads_of
                    .zip(&weights[token * heads..(token + 1) * heads])
                    .map(|(head, weight)| dot(head, row).max(0.0) * weight * 0.5)
                    .sum();
                let got = scores[token * keys + key];
                prop_assert!(
                    (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "token {token} key {key}: {got} for {want}"
                );
            }
        }
    }

    /// The ring keeps each slot's latest key: the chunk's last `window` keys land in the slots of
    /// their positions, and the other slots keep theirs.
    #[test]
    fn rings_keep_the_last_window_of_keys(
        architecture in architecture(),
        window in 1_usize..8,
        tokens in 1_usize..12,
        start in 0_u32..100,
        head_dim in select(vec![32_usize, 64]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let ring: Vec<f32> = (0..window * head_dim).map(|i| -float(i)).collect();
        let chunk: Vec<f32> = (0..tokens * head_dim).map(|i| float(i) + 1.0).collect();
        let mut want = ring.clone();
        for t in tokens.saturating_sub(window)..tokens {
            let slot = (usize::try_from(start).unwrap() + t) % window;
            want[slot * head_dim..(slot + 1) * head_dim]
                .copy_from_slice(&chunk[t * head_dim..(t + 1) * head_dim]);
        }
        let mut got = gpu.upload(&ring).unwrap();
        kernels.store_window(&mut got, &gpu.upload(&chunk).unwrap(), Position(start), window).unwrap();
        prop_assert_eq!(gpu.download(&got).unwrap(), want);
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
        prop_assert_eq!(gpu.download(&got).unwrap(), want);
    }

    /// Each row adds to the row its name gives, which no other row of the list names; the rows not
    /// named keep their values. Picked rows add to their token's row in the order picked.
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
            (Just(width), Just(to), Just(list), vec(-1e3_f32..1e3, len), owners)
        }),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut picks = vec![Vec::new(); to.len() / width];
        for (row, &owner) in owners.iter().enumerate() {
            picks[owner].push(u32::try_from(row).unwrap());
        }
        let mut want = to.clone();
        for (token, picks) in picks.iter().enumerate() {
            for &pick in picks {
                let from = &from[pick as usize * width..][..width];
                for (to, from) in want[token * width..].iter_mut().zip(from) {
                    *to += from;
                }
            }
        }
        let most = picks.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let padded: Vec<u32> = (picks.iter())
            .flat_map(|p| p.iter().copied().chain(std::iter::repeat(u32::MAX)).take(most))
            .collect();
        let mut got = gpu.upload(&to).unwrap();
        if !from.is_empty() {
            let (from, padded) = (gpu.upload(&from).unwrap(), gpu.upload(&padded).unwrap());
            kernels.add_picks(&from, &padded, &mut got, most).unwrap();
        }
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));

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

    /// The GPU activates an expert's hidden rows as the host does, with and without a limit, up to
    /// the rounding of `exp`.
    #[test]
    fn gates_activate_as_on_the_host(
        architecture in architecture(),
        (gate, up, weights) in (1_usize..50, 1_usize..6).prop_flat_map(|(hidden, rows)| (
            vec(-30.0_f32..30.0, rows * hidden),
            vec(-30.0_f32..30.0, rows * hidden),
            vec(0.0_f32..2.0, rows),
        )),
        limit in select(vec![0.0, 7.0, 10.0]),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let mut want = gate.clone();
        activate(&mut want, &up, &weights, limit);
        let mut got = gpu.upload(&gate).unwrap();
        let weights = gpu.upload(&weights).unwrap();
        let up = gpu.upload(&up).unwrap();
        kernels.activate(&mut got.slice_mut(..), &up.slice(..), &weights.slice(..), limit).unwrap();
        assert_close(&gpu.download(&got).unwrap(), &want, 1e-6, "activations");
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

/// The weights of outputs taken whole: a one for each token, uploaded again only for a pass of
/// more tokens than any before.
#[test]
fn ones_are_uploaded_for_the_longest_pass_alone() {
    let gpu = &GPUS[0];
    let kernels = Kernels::new(gpu).unwrap();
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

proptest! {
    /// Every count and every entry of each token's list is written, those past its count naming
    /// row 0: the lists take no fill.
    #[test]
    fn key_lists_write_every_entry(
        architecture in architecture(),
        start in 0_usize..300,
        tokens in 1_usize..20,
        window in 1_usize..10,
        picks in proptest::option::of(vec(0_i32..4, 20)),
    ) {
        let kernels = kernels_of(architecture);
        let gpu = kernels.gpu;
        let per_token = 4;
        let rows: Vec<u32> = (0..tokens * per_token).map(|r| u32::try_from(r).unwrap()).collect();
        let held = picks.as_ref().map(|counts| {
            (gpu.upload(&rows).unwrap(), gpu.upload(&counts[..tokens]).unwrap())
        });
        let picked = held.as_ref().map(|(rows, counts)| Picked { rows, counts, per_token });
        let position = Position(u32::try_from(start).unwrap());
        let (lists, counts, stride) = kernels.key_lists(picked, position, tokens, window).unwrap();
        let (lists, counts) = (gpu.download(&lists).unwrap(), gpu.download(&counts).unwrap());
        prop_assert_eq!(lists.len(), tokens * stride);
        for t in 0..tokens {
            let in_window = (start + t).min(window - 1) + 1;
            let picked = picks.as_ref().map_or(0, |p| usize::try_from(p[t]).unwrap());
            let count = in_window + picked;
            prop_assert_eq!(counts[t], i32::try_from(count).unwrap());
            let past = &lists[t * stride + count..(t + 1) * stride];
            prop_assert!(past.iter().all(|&row| row == 0), "token {t}: {past:?}");
        }
    }

    /// Each token's `used` picks are written: as many distinct experts, with weights that sum to
    /// the scale once normalized.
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
        let (ids, weights) = kernels.route(&logits, &bias, used, true, 1.5).unwrap();
        let (ids, weights) = (gpu.download(&ids).unwrap(), gpu.download(&weights).unwrap());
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
}
