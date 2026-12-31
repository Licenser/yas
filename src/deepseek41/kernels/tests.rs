use super::{
    APART_KEYS, AtOnce, Blocks, COPIES, Columns, HeadRows, Heads, HeadsTo, Kernels, KeyRows,
    Launches, PART_KEYS, Picked, Ring, Split, Turn, averaged,
};
use crate::attention::fours;
use crate::attention::latent::attend;
use crate::backend::AttendWide;
use crate::deepseek41::fixture::assert_close;
use crate::deepseek41::rope::Rope;
use crate::deepseek41::rounding;
use crate::gpu::{Buffer, Gpu, Slice, each_architecture, own_ada, own_blackwell};
use crate::index::Seen;
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::ops::rms_norm;
use crate::products::Written;
use crate::rows::{Norm, int};
use crate::tokens::{Position, TokenCount};
use crate::weights::Weights;
use half::{bf16, f16};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use proptest::strategy::ValueTree;
use proptest::test_runner::TestRunner;
use std::ops::Range;
use std::sync::LazyLock;

/// The model's own kernels on each of [`each_architecture`] and of [`own_ada`].
static KERNELS: LazyLock<Vec<Kernels<'static>>> = LazyLock::new(|| {
    let gpus = each_architecture().iter().chain(own_ada());
    gpus.map(|gpu| Kernels::new(gpu).unwrap()).collect()
});

/// The kernels on the GPU of [`own_blackwell`].
static IN_CLUSTERS: LazyLock<Option<Kernels<'static>>> =
    LazyLock::new(|| own_blackwell().map(|gpu| Kernels::new(gpu).unwrap()));

/// One of [`KERNELS`], each as likely.
fn each_kernels() -> impl Strategy<Value = &'static Kernels<'static>> {
    select(KERNELS.iter().collect::<Vec<_>>())
}

/// One of [`KERNELS`] that attends on the tensor cores, each as likely, where some do.
fn kernels_in_tiles() -> impl Strategy<Value = Option<&'static Kernels<'static>>> {
    let tiled = |kernels: &&Kernels| matches!(kernels.attend_wide, AttendWide::Tiles { .. });
    let mut drawn: Vec<_> = KERNELS.iter().filter(tiled).map(Some).collect();
    if drawn.is_empty() {
        drawn.push(None);
    }
    select(drawn)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A small count as a float.
fn float(n: usize) -> f32 {
    f32::from(u16::try_from(n).unwrap())
}

/// Values of every magnitude e4m3 rounds differently: normal, subnormal and saturated codes.
fn spread_values(blocks: Range<usize>) -> impl Strategy<Value = Vec<f32>> {
    blocks.prop_flat_map(|blocks| {
        let value = (-1.0_f32..1.0, -40_i32..12).prop_map(|(m, e)| m * 2.0_f32.powi(e));
        vec(value, blocks * 32)
    })
}

/// Head shapes with a rotated tail: the tiny model's, the real model's, and others.
fn head_shapes() -> impl Strategy<Value = (usize, usize)> {
    select(vec![(32, 16), (64, 16), (64, 64), (512, 64), (96, 2)])
}

/// The real model's heads.
const REAL: Heads = Heads {
    count: 64,
    dim: 512,
    rope: 64,
    scale: 1.0,
};

/// A chunk's attention: its queries, the ring, the chunk's keys, compressed rows and each token's
/// list of rows, with the sizes they come in.
#[derive(Clone, Debug)]
struct Case {
    heads: usize,
    head_dim: usize,
    rope: usize,
    window: usize,
    start: u32,
    queries: Vec<f32>,
    ring: Vec<f32>,
    chunk: Vec<f32>,
    /// The compressed rows before their rounding, and as it leaves them.
    compressed: Vec<f32>,
    rounded: Vec<f32>,
    lists: Vec<Vec<u32>>,
    sinks: Vec<f32>,
}

fn cases() -> impl Strategy<Value = Case> {
    let heads = select(vec![1_usize, 4, 9, 64]);
    cases_of(heads, head_shapes(), 1..4, 0..10, None)
}

/// Head shapes `attend_tiles` takes: the real model's, and with fewer values that turn.
fn tile_shapes() -> impl Strategy<Value = (usize, usize)> {
    select(vec![(512, 64), (512, 32), (512, 4)])
}

/// Cases `attend_tiles` takes: heads 512 wide, 32 to a block, with lists past a tile of 16 keys.
fn tile_cases() -> impl Strategy<Value = Case> {
    let heads = select(vec![32_usize, 64]);
    cases_of(heads, tile_shapes(), 1..4, 0..40, None)
}

/// Cases of `tokens` tokens that `attend_scores` and `attend_sums` take, with lists as long as they
/// take.
fn long_cases(tokens: Range<usize>) -> impl Strategy<Value = Case> {
    let heads = select(vec![32_usize, 64]);
    cases_of(heads, tile_shapes(), tokens, 0..40, Some(APART_KEYS))
}

/// Cases of `tokens` tokens with `heads` heads of `shapes`, with `compressed` compressed rows and
/// lists of up to `keys` keys, or of each row once at most.
fn cases_of(
    heads: impl Strategy<Value = usize>,
    shapes: impl Strategy<Value = (usize, usize)>,
    tokens: Range<usize>,
    compressed: Range<usize>,
    keys: Option<usize>,
) -> impl Strategy<Value = Case> {
    let sizes = (heads, shapes, 1_usize..6, tokens, compressed, 0_u32..1000);
    sizes.prop_flat_map(
        move |(heads, (head_dim, rope), window, tokens, compressed, start)| {
            let rows = window + tokens + compressed;
            let list = vec(0..u32::try_from(rows).unwrap(), 1..=keys.unwrap_or(rows));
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
                        rounded: compressed
                            .chunks_exact(head_dim)
                            .flat_map(fours::fixture::kept)
                            .collect(),
                        compressed,
                        lists,
                        sinks,
                    }
                })
        },
    )
}

/// The rows of `values`, `width` each, as the GPU of `kernels` writes them in 4 bits.
fn in_fours(kernels: &Kernels, values: &[f32], width: usize) -> Buffer<u8> {
    let gpu = kernels.gpu;
    let bytes = values.len() / width * fours::row_bytes(width);
    let mut rows = gpu.zeroed(bytes).unwrap();
    let from = gpu.upload(values).unwrap();
    (kernels.write_fours(&from, &mut rows.slice_mut(..), width)).unwrap();
    rows
}

/// How far attention in f16 lands from the host's: its queries, keys, values and softmax are
/// rounded to f16, with 11 bits.
const F16_ERROR: f32 = 4e-3;

impl Case {
    fn tokens(&self) -> usize {
        self.lists.len()
    }

    /// The case with each token reading every compressed row after its own list.
    fn reading_compressed(mut self) -> Self {
        let first = self.window + self.tokens();
        let rows = first..first + self.rounded.len() / self.head_dim;
        for list in &mut self.lists {
            list.extend(rows.clone().map(|row| u32::try_from(row).unwrap()));
        }
        self
    }

    /// The case with the rounded values of its compressed rows as further slots of the ring.
    fn with_values_in_the_ring(&self) -> Self {
        let mut case = self.clone();
        let (own, rows) = (self.window, self.rounded.len() / self.head_dim);
        case.ring.extend(&self.rounded);
        case.window += rows;
        (case.compressed, case.rounded) = (Vec::new(), Vec::new());
        let end = own + self.tokens();
        for row in case.lists.iter_mut().flatten() {
            let at = usize::try_from(*row).unwrap();
            let moved = match at {
                _ if at < own => at,
                _ if at < end => at + rows,
                _ => at - self.tokens(),
            };
            *row = u32::try_from(moved).unwrap();
        }
        case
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
            (&self.rounded, row - window - tokens)
        };
        &from[at * self.head_dim..(at + 1) * self.head_dim]
    }

    /// What the host makes of the case: each token's queries turned, its heads attended, turned
    /// back, and rounded when `round`.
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
            let rotation = self
                .rope()
                .at(Position(self.start + u32::try_from(t).unwrap()));
            let mut query = self.queries[t * width..(t + 1) * width].to_vec();
            for head in query.chunks_exact_mut(self.head_dim) {
                rotation.apply(&mut head[self.head_dim - self.rope..]);
            }
            attend(&query, &keys, &self.sinks, scale, out);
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
        self.attended(kernels, |keys, queries, sinks, rotations, heads| {
            let out = match split {
                Some(split) => {
                    let (dim, rope) = (heads.dim, heads.rope);
                    (kernels.rope_rows(queries, rotations, dim, rope, Turn::Forward)).unwrap();
                    kernels.attend_split(queries, keys, sinks, rotations, heads, round, split)
                }
                None => kernels.attend(queries, keys, sinks, rotations, heads, round),
            };
            kernels.gpu.download(&out.unwrap()).unwrap()
        })
    }

    /// What the GPU makes of the case with the heads in `groups` groups, put back by token.
    fn on_gpu_in_groups(&self, kernels: &Kernels, round: bool, groups: usize) -> Vec<f32> {
        self.attended(kernels, |keys, queries, sinks, rotations, heads| {
            let to = HeadsTo::Groups {
                count: groups,
                halves: false,
            };
            let parts = kernels.attend_to(queries, keys, sinks, rotations, heads, round, to);
            self.by_token(kernels.gpu, &parts.unwrap(), groups)
        })
    }

    /// The int8 rows, `width` values each, that the GPU makes of the case's heads as the model
    /// attends.
    fn on_gpu_in_int8(&self, kernels: &Kernels, width: usize) -> Vec<u8> {
        let mut rows = Vec::new();
        self.attended(kernels, |keys, queries, sinks, rotations, heads| {
            let to = HeadsTo::Int8 { width };
            let out = kernels.attend_to(queries, keys, sinks, rotations, heads, true, to);
            let HeadRows::Int8 { rows: out, .. } = out.unwrap() else {
                panic!("int8 rows");
            };
            rows = kernels.gpu.download(&out).unwrap();
            Vec::new()
        });
        rows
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
        self.attended(kernels, |keys, queries, sinks, rotations, heads| {
            let to = HeadsTo::Groups {
                count: groups,
                halves,
            };
            let parts =
                kernels.attend_in_tiles(queries, keys, sinks, rotations, heads, round, to, split);
            self.by_token(kernels.gpu, &parts.unwrap(), groups)
        })
    }

    /// What the tensor cores make of the case in two launches.
    fn on_tiles_apart(&self, kernels: &Kernels) -> Vec<f32> {
        self.attended(kernels, |keys, queries, sinks, rotations, heads| {
            let to = HeadsTo::Groups {
                count: 1,
                halves: false,
            };
            let out = kernels.attend_apart(queries, keys, sinks, rotations, heads, false, to);
            self.by_token(kernels.gpu, &out.unwrap(), 1)
        })
    }

    /// The heads of `groups`, a buffer each on `gpu`, put back by token, those in f16 widened.
    fn by_token(&self, gpu: &Gpu, groups: &HeadRows, count: usize) -> Vec<f32> {
        let HeadRows::Groups(groups) = groups else {
            panic!("groups of heads");
        };
        let download = |group: &Written| match group {
            Written::Floats(floats) | Written::Rounded(floats, _) => gpu.download(floats).unwrap(),
            Written::Halves(halves) => {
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

    /// What `attend` makes of the case's buffers on the GPU of `kernels`.
    fn attended(
        &self,
        kernels: &Kernels,
        attend: impl FnOnce(&KeyRows, &mut Slice<f32>, &Slice<f32>, &Slice<f32>, Heads) -> Vec<f32>,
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
        let compressed = (!self.compressed.is_empty())
            .then(|| in_fours(kernels, &self.compressed, self.head_dim));
        let (ring, chunk) = (
            kernels.gpu.upload(&self.ring).unwrap(),
            kernels.gpu.upload(&self.chunk).unwrap(),
        );
        let (lists, counts) = (
            kernels.gpu.upload(&lists).unwrap(),
            kernels.gpu.upload(&counts).unwrap(),
        );
        let halves = kernels.own_halves(&ring, self.window, &chunk, self.shape());
        let keys = KeyRows {
            ring: &ring,
            slots: self.window,
            chunk: &chunk,
            halves: halves.as_deref(),
            compressed: compressed.as_deref(),
            lists: &lists,
            counts: &counts,
            stride,
        };
        let heads = self.shape();
        let rotations = self.rope().table(Position(self.start), self.tokens());
        let (mut queries, sinks) = (
            kernels.gpu.upload(&self.queries).unwrap(),
            kernels.gpu.upload(&self.sinks).unwrap(),
        );
        let rotations = kernels.gpu.upload(&rotations).unwrap();
        attend(&keys, &mut queries, &sinks, &rotations, heads)
    }
}

/// Lists longer than a part go in parts while each has room of its own on the GPU, then in two
/// launches while all blocks of each have it and the lists are no longer than those take, else in
/// one.
#[test]
fn launches_follow_the_blocks_a_gpu_runs_at_once() {
    // As an A40 runs them, then as an RTX 2080 Ti.
    let (ampere, turing) = ((84, 168), (68, 68));
    // The most tokens in parts and the most in two launches, no more than those where none are.
    for ((tiles, sums), keys, parts, two) in [
        (ampere, 64, 0, 0),
        (ampere, 65, 21, 21),
        (ampere, 300, 8, 10),
        (ampere, 640, 4, 8),
        (ampere, 641, 3, 3),
        (turing, 64, 0, 0),
        (turing, 65, 17, 17),
        (turing, 640, 3, 4),
        (turing, 641, 3, 3),
    ] {
        for tokens in 1..=40 {
            let want = match tokens {
                _ if tokens <= parts => Launches::Parts,
                _ if tokens <= two => Launches::Two,
                _ => Launches::One,
            };
            let got = Launches::of(TokenCount(tokens), REAL, keys, AtOnce { tiles, sums });
            assert_eq!(got, want, "{tokens} tokens, {keys} keys, {tiles} blocks");
        }
    }
}

/// Over 640 keys the fewest tokens that take each form of attention's launches attend as on the
/// host within f16's error, and their int8 rows are those heads rounded.
#[test]
fn each_form_of_launches_attends_as_on_the_host() {
    let mut runner = TestRunner::deterministic();
    let tiled = |kernels: &&Kernels| matches!(kernels.attend_wide, AttendWide::Tiles { .. });
    for kernels in KERNELS.iter().filter(tiled) {
        let drawn = |tokens: usize| {
            let (heads, shape) = (Just(REAL.count), Just((REAL.dim, REAL.rope)));
            let cases = cases_of(heads, shape, tokens..tokens + 1, 1..40, Some(40));
            cases.new_tree(&mut runner).unwrap().current()
        };
        let at_once = kernels.at_once();
        let form = |tokens| Launches::of(TokenCount::of(tokens), REAL, APART_KEYS, at_once);
        let mut counts: Vec<usize> = (1..100).collect();
        counts.dedup_by_key(|tokens| form(*tokens));
        for mut case in counts.into_iter().map(drawn) {
            // The first token reads its keys again and again, up to the longest list.
            let list = case.lists[0].clone();
            case.lists[0] = list.into_iter().cycle().take(APART_KEYS).collect();
            let what = format!("{:?}", form(case.tokens()));
            let got = case.on_gpu(kernels, false, None);
            assert_close(&got, &case.on_host(false), F16_ERROR, &what);
            let (gpu, rounded) = (kernels.gpu, case.on_gpu(kernels, true, None));
            let rounded = gpu.upload(&rounded).unwrap();
            let want = gpu.rounded_to_int8(&rounded, 4096).unwrap();
            let want = gpu.download(&want).unwrap();
            assert!(case.on_gpu_in_int8(kernels, 4096) == want, "int8: {what}");
        }
    }
}

/// The largest distance between neighbouring e4m3 values in a block whose largest magnitude is
/// `amax` before it is rounded, around `value`.
fn e4m3_step(value: f32, amax: f32) -> f32 {
    let scale = 2.0_f32.powf((amax.max(1e-4) / 448.0).log2().ceil());
    (value.abs() / 8.0).max(scale / 512.0) * 1.001
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Each head's tail turns on the GPU by the rope's table as the host's rotations turn it, to
    /// the bit, forward and back.
    #[test]
    fn heads_turn_as_on_the_host(
        kernels in each_kernels(),
        ((head_dim, rope), rows, heads) in (head_shapes(), 1_usize..4, 1_usize..5),
        start in 0_u32..100_000,
        back in any::<bool>(),
        seed in vec(-4.0_f32..4.0, 512 * 4 * 3),
    ) {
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

    /// Keys are normed, turned and rounded on the GPU to the host's bits, and their f16 follow the
    /// window's rows.
    #[test]
    fn keys_finish_as_on_the_host(
        kernels in each_kernels(),
        ((n, rope), rows) in (select(vec![(64_usize, 32_usize), (256, 64), (480, 480), (512, 64)]), 1_usize..4),
        start in 0_u32..100_000,
        eps in select(vec![1e-20_f32, 1e-6]),
        seed in vec(-4.0_f32..4.0, 512 * 4),
    ) {
        let gpu = kernels.gpu;
        let (x, weight) = (&seed[..rows * n], &seed[seed.len() - n..]);
        let table = Rope::new(rope, 10_000.0, None);
        let mut want = vec![0.0; x.len()];
        for (r, (row, out)) in x.chunks_exact(n).zip(want.chunks_exact_mut(n)).enumerate() {
            rms_norm(row, weight, eps, out);
            table.at(Position(start + u32::try_from(r).unwrap())).apply(&mut out[n - rope..]);
            rounding::fp8(out);
        }
        let mut got = gpu.upload(x).unwrap();
        let rotations = gpu.upload(&table.table(Position(start), rows)).unwrap();
        let mut halves = gpu.zeroed::<u16>(3 + x.len()).unwrap();
        let weight = gpu.upload(weight).unwrap();
        kernels.finish_keys(&mut got, &weight, eps, (&rotations, rope), Some(&mut halves)).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
        let nearest = want.iter().map(|v| f16::from_f32(*v).to_bits());
        let after: Vec<u16> = [0; 3].into_iter().chain(nearest).collect();
        prop_assert_eq!(gpu.download(&halves).unwrap(), after);
    }

    /// Blocks of 32 round to e4m3 on the GPU to the host's bits.
    #[test]
    fn blocks_round_to_fp8_as_on_the_host(
        kernels in each_kernels(),
        x in spread_values(1..8),
    ) {
        let gpu = kernels.gpu;
        let mut want = x.clone();
        rounding::fp8(&mut want);
        let mut got = gpu.upload(&x).unwrap();
        kernels.fp8_rows(&mut got).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
    }

    /// Rows written in 4 bits are the bytes the host writes, so that each reads the other's.
    #[test]
    fn rows_in_4_bits_are_the_hosts(
        kernels in each_kernels(),
        width in select(vec![32_usize, 64, 96, 512]),
        values in spread_values(48..49),
    ) {
        let mut want = vec![0; values.len() / width * fours::row_bytes(width)];
        for (row, bytes) in values.chunks_exact(width).zip(want.chunks_exact_mut(fours::row_bytes(width))) {
            fours::write(row, bytes);
        }
        let got = kernels.gpu.download(&in_fours(kernels, &values, width)).unwrap();
        prop_assert_eq!(got, want);
    }

    /// Columns land where they are sent, and the rest of the rows stay.
    #[test]
    fn columns_copy_to_their_places(
        kernels in each_kernels(),
        rows in 1_usize..5,
        (from_width, from_offset, to_width, to_offset, width) in (1_usize..40, 1_usize..40, 0_usize..20)
            .prop_flat_map(|(from_width, to_width, width)| {
                let width = width % from_width.min(to_width) + 1;
                (Just(from_width), 0..=from_width - width, Just(to_width), 0..=to_width - width, Just(width))
            }),
    ) {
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
        kernels in each_kernels(),
        case in cases(),
        groups in select(vec![1_usize, 2, 4]),
    ) {
        prop_assume!(case.heads.is_multiple_of(groups));
        let grouped = case.on_gpu_in_groups(kernels, true, groups);
        prop_assert_eq!(bits(&grouped), bits(&case.on_gpu(kernels, true, None)));
    }

    /// Heads written as int8 rows are the rows a rounding makes of the same heads in f32, whether
    /// the tensor cores take them or not, and merged from one part of their keys or from several.
    #[test]
    fn heads_in_int8_are_the_heads_rounded(
        kernels in each_kernels(),
        case in prop_oneof![cases(), tile_cases(), long_cases(1..4)],
        groups in select(vec![1_usize, 2, 4]),
    ) {
        prop_assume!(case.heads.is_multiple_of(groups));
        let width = case.heads / groups * case.head_dim;
        let heads = case.on_gpu(kernels, true, None);
        let floats = kernels.gpu.upload(&heads).unwrap();
        let want = kernels.gpu.rounded_to_int8(&floats, width).unwrap();
        prop_assert_eq!(case.on_gpu_in_int8(kernels, width), kernels.gpu.download(&want).unwrap());
    }

    /// The GPU attends over each token's listed rows as the host does, however its work is split
    /// into parts of keys and launches of tokens: within float error before rounding, and once
    /// rounded, almost every value equal and none more than a step of e4m3 off.
    #[test]
    fn tokens_attend_as_on_the_host(
        kernels in each_kernels(),
        case in cases(),
        split in (1_usize..6, 1_usize..4).prop_map(|(keys, tokens)| Split { keys, tokens }),
    ) {
        for split in [case.model_split(), split].map(Some) {
            let got = case.on_gpu(kernels, false, split);
            let exact = case.on_host(false);
            assert_close(&got, &exact, 1e-5, "attended");
            let (got, want) = (case.on_gpu(kernels, true, split), case.on_host(true));
            let mut equal = 0;
            let blocks = got.as_chunks::<32>().0.iter().zip(want.as_chunks::<32>().0);
            for ((got, want), exact) in blocks.zip(exact.as_chunks::<32>().0) {
                let amax = exact.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                for (g, w) in got.iter().zip(want) {
                    prop_assert!((g - w).abs() <= e4m3_step(*w, amax), "{g} against {w}");
                    equal += usize::from(g.to_bits() == w.to_bits());
                }
            }
            prop_assert!(equal * 100 >= got.len() * 99, "{equal} of {} equal", got.len());
        }
    }

    /// Compressed rows attend as rows of the chunk with the same values do, bit for bit: their 4 bits
    /// lose nothing of what the model's rounding leaves.
    #[test]
    fn rows_in_4_bits_attend_as_their_values(
        kernels in each_kernels(),
        case in prop_oneof![cases(), tile_cases()],
    ) {
        let case = case.reading_compressed();
        let split = Some(case.model_split());
        for split in [None, split] {
            let want = case.with_values_in_the_ring().on_gpu(kernels, false, split);
            prop_assert_eq!(bits(&case.on_gpu(kernels, false, split)), bits(&want));
        }
    }

    /// On the tensor cores in f16 the GPU attends as the host does within f16's error, and its
    /// rounded outputs are its own outputs rounded to e4m3.
    #[test]
    fn tiles_attend_as_on_the_host(
        kernels in kernels_in_tiles(),
        case in tile_cases(),
        groups in select(vec![1_usize, 2, 8]),
    ) {
        let Some(kernels) = kernels else { return Ok(()) };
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
        kernels in kernels_in_tiles(),
        case in tile_cases(),
        split in select(vec![None, Some(16_usize), Some(32), Some(64)]),
        groups in select(vec![1_usize, 2, 8]),
    ) {
        let Some(kernels) = kernels else { return Ok(()) };
        let got = case.on_tiles(kernels, false, 1, split, false);
        assert_close(&got, &case.on_host(false), F16_ERROR, "attended");
        prop_assert_eq!(bits(&case.on_tiles(kernels, false, groups, split, false)), bits(&got));
        let mut rounded = got;
        rounding::fp8(&mut rounded);
        prop_assert_eq!(bits(&case.on_tiles(kernels, true, 1, split, false)), bits(&rounded));
    }

    /// In two launches, the scores and then the sums, the tensor cores give the bits they give in
    /// one, in groups, in f16 and as int8 rows.
    #[test]
    fn tiles_attend_in_two_launches_as_in_one(
        kernels in kernels_in_tiles(),
        case in long_cases(1..4),
        to in prop_oneof![
            (select(vec![1_usize, 2, 8]), any::<bool>())
                .prop_map(|(count, halves)| HeadsTo::Groups { count, halves }),
            select(vec![512_usize, 4096]).prop_map(|width| HeadsTo::Int8 { width }),
        ],
        round in any::<bool>(),
    ) {
        let Some(kernels) = kernels else { return Ok(()) };
        let bytes = |out: HeadRows| match out {
            HeadRows::Int8 { rows, .. } => vec![kernels.gpu.download(&rows).unwrap()],
            HeadRows::Groups(groups) => groups.iter().map(|group| match group {
                Written::Halves(halves) => {
                    let halves = kernels.gpu.download(halves).unwrap();
                    halves.iter().flat_map(|v| v.to_le_bytes()).collect()
                }
                Written::Floats(floats) | Written::Rounded(floats, _) => {
                    let floats = kernels.gpu.download(floats).unwrap();
                    floats.iter().flat_map(|v| v.to_le_bytes()).collect()
                }
            }).collect(),
        };
        case.attended(kernels, |keys, queries, sinks, rotations, heads| {
            let one = kernels.attend_in_tiles(queries, keys, sinks, rotations, heads, round, to, None);
            let two = kernels.attend_apart(queries, keys, sinks, rotations, heads, round, to);
            assert!(bytes(one.unwrap()) == bytes(two.unwrap()), "the same bits in {to:?}");
            Vec::new()
        });
    }

    /// Written in f16, the tensor cores' groups hold their f32 outputs each rounded to the nearest
    /// f16, split or not, rounded to e4m3 or not.
    #[test]
    fn tiles_write_their_groups_in_f16_as_the_nearest(
        kernels in kernels_in_tiles(),
        case in tile_cases(),
        split in select(vec![None, Some(32_usize)]),
        groups in select(vec![1_usize, 8]),
        round in any::<bool>(),
    ) {
        let Some(kernels) = kernels else { return Ok(()) };
        let mut want = case.on_tiles(kernels, round, groups, split, false);
        for value in &mut want {
            *value = f16::from_f32(*value).to_f32();
        }
        prop_assert_eq!(bits(&case.on_tiles(kernels, round, groups, split, true)), bits(&want));
    }

    /// The copies of tokens' streams average on the GPU to the host's bits, into the columns named
    /// and no others.
    #[test]
    fn streams_average_as_on_the_host(
        kernels in each_kernels(),
        tokens in 1_usize..5,
        dim in select(vec![32_usize, 96, 256]),
        (before, after) in (0_usize..3, 0_usize..3),
        seed in vec(-4.0_f32..4.0, 4 * 4 * 256),
    ) {
        let gpu = kernels.gpu;
        let streams = &seed[..tokens * COPIES * dim];
        let at = Columns { width: (before + 1 + after) * dim, offset: before * dim };
        let mut want = vec![-0.5; tokens * at.width];
        let rows = averaged(streams, COPIES, dim);
        for (row, out) in rows.chunks_exact(dim).zip(want.chunks_exact_mut(at.width)) {
            out[at.offset..at.offset + dim].copy_from_slice(row);
        }
        let mut got = gpu.upload(&vec![-0.5; tokens * at.width]).unwrap();
        let streams = gpu.upload(streams).unwrap();
        kernels.average_streams(&streams.slice(..), dim, &mut got, at).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&want));
    }

    /// A cluster gives the index keys of a launch for each step, bit for bit.
    #[test]
    fn a_cluster_makes_the_index_keys_of_a_launch_a_step(
        (n, cols, rope) in (select(vec![64_usize, 128, 256]), select(vec![256_usize, 512, 528]), 1_usize..=32),
        groups in 1_usize..5,
        seed in any::<u64>(),
    ) {
        let Some(kernels) = &*IN_CLUSTERS else { return Ok(()) };
        let gpu = kernels.gpu;
        let drawn = |nth: u64, len, scale| crate::fixture::values(seed.wrapping_add(nth), len, scale);
        let bytes: Vec<u8> = drawn(0, n * cols, 0.1).iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
        let dims = [cols as u64, n as u64];
        let matrix = Matrix::new(NumberFormat::BF16, &dims, &bytes).unwrap();
        let project = Weights::Gpu(gpu, gpu.matrix(&matrix).unwrap());
        let up = |values: &[f32]| gpu.upload(values).unwrap();
        let (latents, weight) = (up(&drawn(1, groups * cols, 2.0)), up(&drawn(2, n, 1.5)));
        let rope = 2 * rope;
        let angles = drawn(3, groups * rope / 2, 3.0);
        let turns = up(&angles.iter().flat_map(|angle| [angle.cos(), angle.sin()]).collect::<Vec<_>>());
        let norm = Norm::as_host(&weight, 1e-6);
        let function = kernels.index_keys_in_cluster.as_ref().expect("a kernel in clusters");
        let by = (function, project.matrix_on(gpu).unwrap());
        let got = kernels.index_keys_in_cluster(by, &latents, &norm, (&turns, rope)).unwrap();
        let want = kernels.index_keys_in_turn(&project, &latents, &norm, (&turns, rope)).unwrap();
        prop_assert_eq!(bits(&gpu.download(&got).unwrap()), bits(&gpu.download(&want).unwrap()));
    }

    /// A cluster picks among the rows of a token's candidate blocks the ones that a block picks.
    #[test]
    fn a_cluster_picks_among_blocks_as_a_block_does(
        (held, block, last) in (17_usize..40, select(vec![128_usize, 256])).prop_flat_map(|(held, block)| (
            Just(held),
            Just(block),
            1..=block,
        )),
        apart in 1_usize..4,
        k in 1_usize..600,
        seed in any::<u64>(),
    ) {
        let Some(clustered) = &*IN_CLUSTERS else { return Ok(()) };
        // Every `apart`-th block, the last one with `last` rows in sight.
        let blocks: Vec<u32> = (0..held).map(|nth| u32::try_from(nth * apart).unwrap()).collect();
        let keys = (held - 1) * apart * block + last;
        let scores = crate::fixture::values(seed, keys, 100.0);
        let seen = Seen { start: Position(u32::try_from(keys - 1).unwrap()), tokens: 1, ratio: 1, keys };
        let picked = |kernels: &Kernels| {
            let gpu = kernels.gpu;
            let (list, counts) = (gpu.upload(&blocks).unwrap(), gpu.upload(&[int(held)]).unwrap());
            let (list, counts) = (list.slice(..), counts.slice(..));
            let among = Blocks { list: &list, counts: &counts, keep: held, block };
            let mut picks = gpu.zeroed::<u32>(k).unwrap();
            let mut count = gpu.zeroed::<i32>(1).unwrap();
            let on_gpu = gpu.upload(&scores).unwrap();
            let (to, of) = (&mut picks.slice_mut(..), &mut count.slice_mut(..));
            kernels.index_pick(&on_gpu, seen, Some(among), k, to, of).unwrap();
            (gpu.download(&picks).unwrap(), gpu.download(&count).unwrap())
        };
        prop_assert!(picked(clustered) == picked(&KERNELS[0]));
    }

    /// A cluster keeps for each token the candidate blocks that a block keeps, all of them or the best.
    #[test]
    fn a_cluster_keeps_the_blocks_that_a_block_keeps(
        (blocks, block, unseen) in (2100_usize..6000, 1_usize..4, 0_usize..3),
        tokens in 1_usize..4,
        keep in prop_oneof![1_usize..600, 6000_usize..7000],
        seed in any::<u64>(),
    ) {
        let Some(clustered) = &*IN_CLUSTERS else { return Ok(()) };
        let keys = blocks * block;
        let scores = crate::fixture::values(seed, tokens * keys, 100.0);
        let start = Position(u32::try_from(keys - unseen - 1).unwrap());
        let seen = Seen { start, tokens, ratio: 1, keys };
        let kept = |kernels: &Kernels| {
            let gpu = kernels.gpu;
            let mut list = gpu.zeroed::<u32>(tokens * keep).unwrap();
            let mut counts = gpu.zeroed::<i32>(tokens).unwrap();
            let on_gpu = gpu.upload(&scores).unwrap();
            let (to, of) = (&mut list.slice_mut(..), &mut counts.slice_mut(..));
            kernels.candidate_blocks(&on_gpu, seen, block, keep, to, of).unwrap();
            (gpu.download(&list).unwrap(), gpu.download(&counts).unwrap())
        };
        prop_assert!(kept(clustered) == kept(&KERNELS[0]));
    }

    /// The ring keeps each slot's latest key: the chunk's last `slots` keys land in the slots of
    /// their positions, and the other slots keep theirs.
    #[test]
    fn rings_keep_the_last_keys(
        kernels in each_kernels(),
        slots in 1_usize..8,
        tokens in 1_usize..12,
        start in 0_u32..100,
        head_dim in select(vec![32_usize, 64]),
    ) {
        let gpu = kernels.gpu;
        let ring: Vec<f32> = (0..slots * head_dim).map(|i| -float(i)).collect();
        let chunk: Vec<f32> = (0..tokens * head_dim).map(|i| float(i) + 1.0).collect();
        let mut want = ring.clone();
        for t in tokens.saturating_sub(slots)..tokens {
            let slot = (usize::try_from(start).unwrap() + t) % slots;
            want[slot * head_dim..(slot + 1) * head_dim]
                .copy_from_slice(&chunk[t * head_dim..(t + 1) * head_dim]);
        }
        let mut got = gpu.upload(&ring).unwrap();
        let chunk = gpu.upload(&chunk).unwrap();
        kernels.store_window(&mut got, &chunk.slice(..), Position(start), slots).unwrap();
        prop_assert_eq!(gpu.download(&got).unwrap(), want);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Over lists of up to 640 keys the tensor cores attend as the host does within f16's error, in
    /// one launch, in parts and in two launches.
    #[test]
    fn tiles_attend_over_long_lists_as_on_the_host(
        kernels in kernels_in_tiles(),
        case in long_cases(1..3),
    ) {
        let Some(kernels) = kernels else { return Ok(()) };
        let want = case.on_host(false);
        for split in [None, Some(PART_KEYS)] {
            let got = case.on_tiles(kernels, false, 1, split, false);
            assert_close(&got, &want, F16_ERROR, &format!("a block {split:?} keys"));
        }
        assert_close(&case.on_tiles_apart(kernels), &want, F16_ERROR, "two launches");
    }
}

proptest! {
    /// Every count and every entry of each token's list is written, those past its count naming
    /// row 0: the lists take no fill.
    #[test]
    fn key_lists_write_every_entry(
        kernels in each_kernels(),
        start in 0_usize..300,
        tokens in 1_usize..20,
        window in 1_usize..10,
        room in 0_usize..4,
        picks in proptest::option::of(vec(0_i32..4, 20)),
    ) {
        let gpu = kernels.gpu;
        let per_token = 4;
        let rows: Vec<u32> = (0..tokens * per_token).map(|r| u32::try_from(r).unwrap()).collect();
        let held = picks.as_ref().map(|counts| {
            (gpu.upload(&rows).unwrap(), gpu.upload(&counts[..tokens]).unwrap())
        });
        let picked = held.as_ref().map(|(rows, counts)| Picked { rows, counts, per_token });
        let position = Position(u32::try_from(start).unwrap());
        let [slots, reach] = [window + room, window].map(TokenCount::of);
        let ring = Ring { slots, reach };
        let (lists, counts, stride) = kernels.key_lists(picked, position, tokens, ring).unwrap();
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
}
