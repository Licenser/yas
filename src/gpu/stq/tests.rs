use super::{CHUNK, MOST_PARTS, StqKernels};
use crate::gpu::fixture::each_architecture;
use crate::gpu::{FEW_TOKENS, GpuMatrix, TokenPicks};
use crate::matrix::Matrix;
use crate::quant::TURNED;
use crate::quant::fixture::drawn_stq;
use crate::quant::stq::{Rate, Stq};
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand::{RngExt, SeedableRng};

/// What a row of products that no matrix gives holds before and after.
const LEFT: f32 = 7.0;

fn rate() -> impl Strategy<Value = Rate> {
    select((0..=u8::MAX).filter_map(Rate::new).collect::<Vec<_>>())
}

/// The weights of a matrix of `rows` rows of `cols` whose `scales` are those of its columns, then of its rows.
fn decoded(rate: Rate, [rows, cols]: [usize; 2], [tiles, scales]: &[Vec<u8>; 2]) -> Vec<f32> {
    let (of_cols, of_rows) = scales.split_at(cols * size_of::<f16>());
    let mut weights = vec![0.0; rows * cols];
    let matrix = Stq::new(rate, [rows, cols], tiles, [of_rows, of_cols]).unwrap();
    matrix.decode(&mut weights);
    weights
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Matrices of any rates give the tokens listed for them, or else those at their own rows, the products of
    /// their decoded weights, but for the rounding of tokens and weights to f16, however their columns are split,
    /// and leave the rows of others alone.
    #[test]
    fn products_are_those_of_the_decoded_weights(
        sides in [1_usize..4, 1_usize..4],
        its in vec((rate(), 0_usize..3, 0_usize..45), 1..5),
        few in prop::option::of(1_usize..9),
        parts in 1..=MOST_PARTS,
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
        for &(rate, gap, tokens) in &its {
            let parts = drawn_stq(1.0, rate, [cols, rows], rng);
            let weights = decoded(rate, [rows, cols], &parts);
            for row in end + gap..end + gap + tokens {
                let token = listed.as_ref().map_or(row, |listed| listed[row] as usize);
                let token = &x[token * cols..][..cols];
                for (out, weights) in want[row * rows..][..rows].iter_mut().zip(weights.chunks_exact(cols)) {
                    *out = weights.iter().zip(token).map(|(w, x)| w * x).sum();
                }
            }
            drawn.push((rate, parts));
            spans.push((end + gap, tokens));
            end += gap + tokens;
        }
        for gpu in each_architecture() {
            let matrices: Vec<GpuMatrix> = (drawn.iter())
                .map(|(rate, [tiles, scales])| Matrix::stq(*rate, [cols, rows], tiles, scales).unwrap())
                .map(|matrix| gpu.matrix(&matrix).unwrap())
                .collect();
            let matrices: Vec<_> = matrices.iter().zip(spans.iter().copied()).collect();
            let mut out = gpu.upload(&vec![LEFT; count * rows]).unwrap();
            let on_gpu = gpu.upload(&x).unwrap();
            let kernels = StqKernels { gpu, functions: gpu.stq_kernels().unwrap() };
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
                    prop_assert!(off.sqrt() < 1e-3 * all.sqrt(), "token {row}: off by {off} of {all}");
                }
                end = first + tokens;
            }
        }
    }
    /// The matrices of any rates that a few tokens' picks name in each run of a table give the picks' rows, one a
    /// token or one a pick, the very products they give by themselves, and zeros where a place has none.
    #[test]
    fn picked_products_are_those_of_the_matrices_named(
        sides in [1_usize..4, 1_usize..4],
        places in vec(prop::option::weighted(0.8, rate()), 4..12),
        (runs, tokens, used) in (1_usize..3, 1..=FEW_TOKENS, 1_usize..5),
        one_row: bool,
        parts in 1..=MOST_PARTS,
        seed: u64,
    ) {
        let [rows, cols] = sides.map(|runs| runs * TURNED);
        let rng = &mut StdRng::seed_from_u64(seed);
        let (span, count) = (places.len(), tokens * used);
        // One place always has a matrix, as a table holds one at least.
        let first = Rate::new(48);
        let rates = (0..runs * span).map(|place| if place == 0 { first } else { places[place % span] });
        let drawn: Vec<_> = rates.map(|rate| Some((rate?, drawn_stq(1.0, rate?, [cols, rows], rng)))).collect();
        let picks: Vec<usize> = (0..tokens).flat_map(|_| sample(rng, span, used).into_vec()).collect();
        let ids: Vec<u32> = picks.iter().map(|&pick| u32::try_from(pick).unwrap()).collect();
        let per_row = if one_row { used } else { 1 };
        let x: Vec<f32> = (0..count / per_row * cols).map(|_| rng.random_range(-1.0..1.0)).collect();
        let listed: Vec<u32> = (0..runs * count).map(|at| u32::try_from(at % count / per_row).unwrap()).collect();
        let parts = Some(parts.min(cols / CHUNK));
        for gpu in each_architecture() {
            let matrix = |(rate, [tiles, scales]): &(Rate, [Vec<u8>; 2])| {
                gpu.matrix(&Matrix::stq(*rate, [cols, rows], tiles, scales).unwrap()).unwrap()
            };
            let matrices: Vec<Option<GpuMatrix>> = drawn.iter().map(|drawn| drawn.as_ref().map(matrix)).collect();
            let matrices: Vec<Option<&GpuMatrix>> = matrices.iter().map(Option::as_ref).collect();
            let table = gpu.matrix_table(&matrices, None).unwrap();
            let kernels = StqKernels { gpu, functions: gpu.stq_kernels().unwrap() };
            let (ids, x) = (&gpu.upload(&ids).unwrap(), &gpu.upload(&x).unwrap());
            let named = TokenPicks { ids, tokens, per_row, awaited: false };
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

/// The kernels launched as dependents of the kernel before them.
#[cfg(feature = "blackwell")]
mod dependents {
    use super::super::{BUSY, BUSY_MANY, CHUNK, MANY, ROWS, Spanned, StqKernels};
    use crate::gpu::fixture::own_with_stand_ins;
    use crate::gpu::{Buffer, Graph, Slice};
    use crate::matrix::Matrix;
    use crate::quant::TURNED;
    use crate::quant::fixture::drawn_stq;
    use crate::quant::stq::Rate;
    use cudarc::driver::sys;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::{iter, ptr};

    /// How many edges of `graph` let a kernel start as a dependent of the kernel before it.
    fn dependents(graph: sys::CUgraph) -> usize {
        let mut count = 0;
        // SAFETY: without places for the edges of the live graph the driver writes their number alone.
        let counted = unsafe {
            let (nodes, edges) = (ptr::null_mut(), ptr::null_mut());
            sys::cuGraphGetEdges_v2(graph, nodes, nodes, edges, &raw mut count)
        };
        counted.result().unwrap();
        let (mut from, mut to) = (vec![ptr::null_mut(); count], vec![ptr::null_mut(); count]);
        let plain = sys::CUgraphEdgeData {
            from_port: 0,
            to_port: 0,
            type_: 0,
            reserved: [0; 5],
        };
        let mut edges = vec![plain; count];
        // SAFETY: the driver writes `count` edges of the live graph.
        let written = unsafe {
            let (from, to, edges) = (from.as_mut_ptr(), to.as_mut_ptr(), edges.as_mut_ptr());
            sys::cuGraphGetEdges_v2(graph, from, to, edges, &raw mut count)
        };
        written.result().unwrap();
        let dependent = sys::CUgraphDependencyType::CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC as u32;
        let dependents = edges
            .iter()
            .filter(|edge| u32::from(edge.type_) == dependent);
        dependents.count()
    }

    /// Where a GPU's kernels start early as dependents, products queued so give the bits of plain launches, from
    /// the queue and from a graph, whatever the kinds of the launches captured before, and a capture makes a
    /// dependent of each kernel that sums with blocks to fill the GPU and of the kernel after the sums.
    #[test]
    fn products_are_those_of_plain_launches() {
        for gpu in own_with_stand_ins().filter(|gpu| gpu.backend().starts_dependents()) {
            let (gpu, [rows, cols]) = (&*gpu, [3 * TURNED; 2]);
            let rng = &mut StdRng::seed_from_u64(1);
            let rate = Rate::new(48).unwrap();
            let [tiles, scales] = drawn_stq(1.0, rate, [cols, rows], rng);
            let matrix = Matrix::stq(rate, [cols, rows], &tiles, &scales).unwrap();
            let matrix = &gpu.matrix(&matrix).unwrap();
            let parts = cols / CHUNK;
            // The pieces of a kernel whose blocks fill the GPU when each part of the columns has its own.
            let filling =
                |busy: usize| (gpu.multiprocessors() as usize * busy).div_ceil(rows / ROWS * parts);
            let (few, many) = (filling(BUSY), filling(BUSY_MANY) * MANY);
            let count = many + few;
            // A span of tokens in pieces of `MANY`, then a token a piece.
            let spans = iter::once((0, many)).chain((many..count).map(|row| (row, 1)));
            let matrices: Vec<Spanned> = spans.map(|span| (matrix, span)).collect();
            let x: Vec<f32> = (0..count * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let x = &gpu.upload(&x).unwrap();
            let kernels = StqKernels {
                gpu,
                functions: gpu.stq_kernels().unwrap(),
            };
            let products = |parts: usize, out: &mut Slice<f32>| {
                kernels.products(Some(parts), &matrices, (x, None), out)
            };
            let bits = |out: &Buffer<f32>| {
                let out = gpu.download(out).unwrap();
                out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            // With one part for all columns neither kernel that sums has blocks to fill the GPU.
            let plain = [parts, 1].map(|parts| {
                let mut out = gpu.zeros(count * rows).unwrap();
                products(parts, &mut out).unwrap();
                bits(&out)
            });
            // SAFETY: the test's work is on the work's queue alone.
            let _untracked = unsafe { gpu.untracked() };
            let mut queued = gpu.zeros(count * rows).unwrap();
            for (parts, plain) in [(parts, &plain[0]), (1, &plain[1])] {
                products(parts, &mut queued).unwrap();
                assert_eq!(&bits(&queued), plain, "from the queue, {parts} parts");
            }
            let mut graph = Graph::default();
            for (parts, plain) in [(parts, &plain[0]), (1, &plain[1]), (parts, &plain[0])] {
                let mut launched = gpu.zeros(count * rows).unwrap();
                gpu.capture(&mut graph, || products(parts, &mut launched))
                    .unwrap();
                gpu.launch(&mut graph).unwrap();
                assert_eq!(&bits(&launched), plain, "from a graph, {parts} parts");
            }
            for (parts, dependent) in [(parts, 3), (1, 1)] {
                let captured = (gpu.stream.cuda()).captured(|| products(parts, &mut queued));
                let ((), captured) = captured.unwrap();
                assert_eq!(dependents(captured.0), dependent, "{parts} parts");
            }
        }
    }
}
