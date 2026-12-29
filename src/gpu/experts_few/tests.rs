use super::super::tests::off_from_decoded;
use super::{FewWays, Launch, Sums, Tile, WARP_TOKENS, in_pieces, rows_of};
#[cfg(feature = "cuda")]
use crate::backend::{Ampere, Backend, Turing};
#[cfg(feature = "cuda")]
use crate::gpu::Bytes;
use crate::gpu::fixture::in_turn;
use crate::gpu::{Choice, Form, Gpu, GpuMatrix, Kind, Ranked, Roundings, TokenRows, Way};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use crate::quant::fixture::drawn;
use crate::tokens::TokenCount;
use half::f16;
use proptest::collection::vec;
use proptest::option::of;
use proptest::prelude::*;
use proptest::sample::{Index, select};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, BTreeSet};

/// Tokens of a matrix that the tiles multiply.
const TILED: usize = 40;

proptest! {
    /// A launch keeps each matrix with its place among the products and names its tokens' rows once,
    /// matrices of the most tokens first.
    #[test]
    fn launches_name_each_tokens_row_once(tokens in vec(1..40_u32, 1..200), step in 1..5_usize) {
        let mut to = 0;
        let tiles: Vec<Tile> = (0..)
            .zip(&tokens)
            .map(|(matrix, &tokens)| {
                to += tokens;
                Tile { matrix, x: 0, to: to - tokens, first: 0, tokens, kind: 0 }
            })
            .collect();
        let launch = Launch::of(tiles.clone(), |row| row * step);
        prop_assert!(launch.tiles.is_sorted_by_key(|tile| std::cmp::Reverse(tile.tokens)));
        let mut named = vec![0; launch.rows.len()];
        for tile in &launch.tiles {
            let given = tiles[usize::try_from(tile.matrix).unwrap()];
            prop_assert_eq!(Tile { first: 0, ..*tile }, given);
            for i in 0..tile.tokens {
                let at = (tile.first + i) as usize;
                prop_assert_eq!(launch.rows[at] as usize, (tile.to + i) as usize * step);
                named[at] += 1;
            }
        }
        prop_assert!(named.iter().all(|&times| times == 1));
    }
}

proptest! {
    /// The pieces of each span are its tokens in order beside its own matrix, as few as hold them, and only the last one
    /// of a span ends within tokens that a warp multiplies together.
    #[test]
    fn pieces_are_their_spans_tokens_in_order(
        counts in vec(0..600_usize, 0..20),
        most in select(vec![8_u32, 16, 32, 64]),
    ) {
        let spans: Vec<(usize, usize)> = (counts.iter())
            .scan(0, |next, &count| {
                *next += count;
                Some((*next - count, count))
            })
            .collect();
        let matrices: Vec<usize> = (0..spans.len()).collect();
        let (of, pieces) = in_pieces(&matrices, &spans, TokenCount(most));
        prop_assert_eq!(of.len(), pieces.len());
        for (matrix, &(first, count)) in spans.iter().enumerate() {
            let its: Vec<(usize, usize)> = (of.iter().zip(&pieces))
                .filter(|&(&of, _)| of == matrix)
                .map(|(_, &piece)| piece)
                .collect();
            prop_assert_eq!(its.len(), count.div_ceil(most as usize));
            let mut next = first;
            for (i, &(at, tokens)) in its.iter().enumerate() {
                prop_assert_eq!(at, next);
                prop_assert!((1..=most as usize).contains(&tokens));
                prop_assert!(i + 1 == its.len() || tokens.is_multiple_of(WARP_TOKENS));
                next += tokens;
            }
            prop_assert_eq!(next, first + count);
        }
    }
}

/// Every backend's blocks are those of a way, and the blocks of each way have its warps and columns, a kernel that takes
/// as many columns and the threads that fill their tables.
#[cfg(feature = "cuda")]
#[test]
fn blocks_of_every_way_have_a_kernel_for_their_columns() {
    let backends: [&dyn Backend; 2] = [&Ampere, &Turing];
    for (backend, kind) in backends
        .into_iter()
        .flat_map(|backend| WeightType::ALL.iter().map(move |&kind| (backend, kind)))
    {
        let few = [backend.experts_few(kind), backend.experts_few_halves(kind)];
        for blocks in few
            .into_iter()
            .flatten()
            .flat_map(|few| [few.narrow, few.wide])
        {
            let begun = Way::of_block(blocks.warps, blocks.at_a_time());
            let mut kernels = BTreeMap::new();
            for way in Way::BLOCKS {
                let (warps, columns) = way.block().unwrap();
                let Some(of) = blocks.of(warps, columns) else {
                    assert_ne!(way, begun, "{kind:?}");
                    continue;
                };
                assert_eq!((of.warps, of.at_a_time()), (warps, columns), "{kind:?}");
                assert!(of.tables == Bytes(0) || warps.threads() >= 256, "{kind:?}");
                let name = kernels.entry(columns).or_insert(of.kernel.name);
                assert_eq!(*name, of.kernel.name, "{kind:?}");
            }
            let names: BTreeSet<_> = kernels.values().collect();
            assert_eq!(names.len(), kernels.len(), "{kind:?}");
        }
    }
}

/// The types of which `gpu` multiplies some experts' `sums` in these launches.
fn taken(gpu: &Gpu, sums: Sums) -> Vec<NumberFormat> {
    let kernels = match sums {
        Sums::Halves => &gpu.experts_few.halves,
        Sums::Single | Sums::Grouped => &gpu.experts_few.int8,
    };
    (WeightType::ALL.iter().zip(kernels))
        .filter(|(_, few)| few.is_some())
        .map(|(kind, _)| kind.format())
        .collect()
}

/// [`taken`] where a row of `cols` columns is whole blocks.
fn taken_at(gpu: &Gpu, sums: Sums, cols: usize) -> Vec<NumberFormat> {
    let mut kinds = taken(gpu, sums);
    kinds.retain(|kind| cols.is_multiple_of(kind.layout().block));
    kinds
}

/// The most tokens of its own that these launches give `matrix`.
fn most(gpu: &Gpu, sums: Sums, matrix: &GpuMatrix) -> usize {
    (1..TILED)
        .rfind(|&tokens| (gpu.few_of(sums, matrix, tokens, FewWays::default())).is_some())
        .unwrap_or(0)
}

/// The rows of `x`, tokens of `cols` values, in the form that `sums` of `matrices` take.
fn rows(
    gpu: &Gpu,
    sums: Sums,
    matrices: &[&GpuMatrix],
    x: &[f32],
    cols: usize,
) -> TokenRows<'static> {
    let form = match sums {
        Sums::Halves => Form::Half,
        Sums::Single | Sums::Grouped => Form::Int8(Roundings::taken_by(matrices.iter().copied())),
    };
    let on = gpu.upload(x).unwrap();
    gpu.token_rows(&on.slice(..), cols, x.len() / cols, form)
        .unwrap()
}

/// `values` as little-endian floats.
fn floats(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

/// `value` rounded to f16.
fn halved(value: f32) -> f32 {
    f16::from_f32(value).to_f32()
}

/// Every type that a backend lists, in one call with a matrix for each count of tokens, gives the CPU's
/// products of the decoded rows: from one token to one more than the launches take, on both sides of the
/// width where the blocks change, and where the columns end within a step.
#[test]
fn every_listed_type_multiplies_its_decoded_rows() {
    let mut rng = StdRng::seed_from_u64(21);
    for (gpu, sums) in in_turn().flat_map(|gpu| [(gpu, Sums::Grouped), (gpu, Sums::Halves)]) {
        let mut multiplied = Vec::new();
        for (rows, cols) in [(130, 512), (18, 768), (18, 1024), (18, 1152), (18, 5120)] {
            let mut held = Vec::new();
            for kind in taken_at(gpu, sums, cols) {
                let bytes = drawn(kind, rows, cols, &mut rng);
                let dims = [cols as u64, rows as u64];
                let on = gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap());
                let on = on.unwrap();
                let most = most(gpu, sums, &on);
                let mut counts = vec![1, 8, 9, 16, 17, most, most + 1];
                counts.retain(|&count| (1..=most + 1).contains(&count));
                counts.sort_unstable();
                counts.dedup();
                multiplied.extend((most > 0).then_some(kind));
                held.push((kind, bytes, on, counts));
            }
            if held.is_empty() {
                continue;
            }
            let x: Vec<f32> = (0..TILED * cols)
                .map(|_| rng.random_range(-1.0..1.0))
                .collect();
            let of_each = held.iter().enumerate();
            let (which, spans): (Vec<usize>, Vec<(usize, usize)>) = of_each
                .flat_map(|(i, (.., counts))| counts.iter().map(move |&count| (i, count)))
                .scan(0, |next, (i, count)| {
                    *next += count;
                    Some((i, (*next - count, count)))
                })
                .unzip();
            // Each matrix reads the tokens from one of its own on.
            let listed: Vec<usize> = (spans.iter().enumerate())
                .flat_map(|(at, &(_, count))| (0..count).map(move |i| (at + i) % TILED))
                .collect();
            let list: Vec<u32> = (listed.iter())
                .map(|&row| u32::try_from(row).unwrap())
                .collect();
            let on: Vec<&GpuMatrix> = which.iter().map(|&i| &held[i].2).collect();
            let staged = self::rows(gpu, sums, &on, &x, cols);
            let mut out = gpu.zeros(listed.len() * rows).unwrap();
            gpu.grouped(&on, &spans, &staged, Some(&list), &mut out)
                .unwrap();
            let out = gpu.download(&out).unwrap();
            for (&i, &(first, count)) in which.iter().zip(&spans) {
                let (kind, bytes, ..) = &held[i];
                let dims = [cols as u64, rows as u64];
                let matrix = Matrix::new(*kind, &dims, bytes).unwrap();
                let its = (listed[first..first + count].iter())
                    .flat_map(|&row| x[row * cols..(row + 1) * cols].iter().copied());
                let got = &out[first * rows..(first + count) * rows];
                let off = if matches!(sums, Sums::Halves) {
                    let mut row = vec![0.0; cols];
                    let decoded = (0..rows).flat_map(|r| {
                        matrix.row(r, &mut row);
                        row.iter().copied().map(halved).collect::<Vec<_>>()
                    });
                    let decoded = floats(decoded);
                    let decoded = Matrix::new(NumberFormat::F32, &dims, &decoded).unwrap();
                    off_from_decoded(gpu, &decoded, &its.map(halved).collect::<Vec<_>>(), got)
                } else {
                    off_from_decoded(gpu, &matrix, &its.collect::<Vec<_>>(), got)
                };
                assert_eq!(off, None, "{kind:?}, {cols} columns, {count} tokens");
            }
        }
        for kind in taken(gpu, sums) {
            assert!(multiplied.contains(&kind), "{kind:?} at one of the widths");
        }
    }
}

/// The bits of the products of a matrix of every type that `gpu` lists for `sums` with the first `picks` of
/// [`TILED`] tokens, up to one more than these launches take, in `blocks` where a type has them, and those that the
/// tiles give all of them.
fn few_and_tiled(
    (gpu, sums): (&Gpu, Sums),
    (rows, cols): (usize, usize),
    picks: &[Index],
    blocks: Option<Way>,
    seed: u64,
) -> Vec<(NumberFormat, [Vec<u32>; 2])> {
    let mut rng = StdRng::seed_from_u64(seed);
    let kinds = taken_at(gpu, sums, cols);
    if kinds.is_empty() {
        return Vec::new();
    }
    let dims = [cols as u64, rows as u64];
    let matrix = |&kind: &NumberFormat| {
        let bytes = drawn(kind, rows, cols, &mut rng);
        gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
            .unwrap()
    };
    let on: Vec<GpuMatrix> = kinds.iter().map(matrix).collect();
    let on: Vec<&GpuMatrix> = on.iter().collect();
    let x: Vec<f32> = (0..TILED * cols)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let x = self::rows(gpu, sums, &on, &x, cols);
    // Each matrix reads the tokens' rows from one of its own on.
    let listed: Vec<u32> = (0..on.len())
        .flat_map(|m| (0..TILED).map(move |i| u32::try_from((i + m) % TILED).unwrap()))
        .collect();
    let of = |picks: &[usize]| -> Vec<Vec<u32>> {
        let spans: Vec<(usize, usize)> = (0..).step_by(TILED).zip(picks.iter().copied()).collect();
        let mut out = gpu.zeros(listed.len() * rows).unwrap();
        let (ways, all) = (
            FewWays {
                takes: None,
                blocks,
            },
            (&*on, &*spans),
        );
        let (others, left) = match &x {
            TokenRows::Int8(x) => {
                let x = |kind: WeightType| &**x.get(kind.rounding());
                gpu.multiply_in_blocks(sums, ways, all, &x, Some(&listed), &mut out)
            }
            TokenRows::Half(x) => {
                gpu.multiply_in_blocks(sums, ways, all, &|_| &**x, Some(&listed), &mut out)
            }
            TokenRows::Floats(_) | TokenRows::Fp8(_) => unreachable!("rows for `sums`"),
        }
        .unwrap();
        gpu.grouped(&others, &left, &x, Some(&listed), &mut out)
            .unwrap();
        let out = gpu.download(&out).unwrap();
        let bits = |&(first, take): &(usize, usize)| {
            (out[first * rows..(first + take) * rows].iter())
                .map(|v| v.to_bits())
                .collect()
        };
        spans.iter().map(bits).collect()
    };
    let few: Vec<usize> = (on.iter().zip(picks.iter().cycle()))
        .map(|(matrix, pick)| pick.index(most(gpu, sums, matrix) + 2))
        .collect();
    let of_both = of(&few).into_iter().zip(of(&vec![TILED; on.len()]));
    kinds
        .into_iter()
        .zip(of_both.map(|(few, tiled)| [few, tiled]))
        .collect()
}

proptest! {
    // Each case starts kernels on every GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// Matrices of every listed type that a few int8 or f16 tokens each read give the floats of the tiles
    /// of the same form, whatever the blocks, the rows that the last one takes and wherever the columns end.
    #[test]
    fn products_are_the_tiles(
        picks in vec(any::<Index>(), 24),
        rows in 1..200_usize,
        cols in select(vec![256_usize, 512, 640, 768, 1024, 1152, 2048, 2304, 4096, 5120]),
        blocks in of(select(&Way::BLOCKS[..])),
        seed in any::<u64>(),
    ) {
        for gpu in in_turn() {
            for sums in [Sums::Grouped, Sums::Halves] {
                for (kind, [few, tiled]) in few_and_tiled((gpu, sums), (rows, cols), &picks, blocks, seed) {
                    prop_assert_eq!(&few[..], &tiled[..few.len()], "{:?}", kind);
                }
            }
        }
    }
}

/// Has `gpu` multiply `tokens` tokens of a prompt's experts like `matrix` in `way` for `sums` from now on, none as before
/// any was timed.
fn take(gpu: &Gpu, sums: Sums, matrix: &GpuMatrix, tokens: usize, way: Option<Way>) {
    let choice = Choice::PromptExperts {
        kind: Kind::Rows(matrix.row_type()),
        rows: matrix.rows.unsigned_abs(),
        columns: matrix.cols.unsigned_abs(),
        halves: matches!(sums, Sums::Halves),
    };
    let ranked = Ranked {
        tokens: TokenCount::of(rows_of(&[(0, tokens)])),
        ways: way.into_iter().collect(),
        begun: Way::SpreadFirst,
    };
    gpu.know_choices([(choice, vec![ranked])]);
}

/// Every type's products in pieces of 16 and 32 tokens are the bits of those of whole spans, which end within a warp's
/// tokens, a narrow tile and a long one.
#[test]
fn pieces_give_the_bits_of_whole_spans() {
    let mut rng = StdRng::seed_from_u64(33);
    let (rows, cols) = (130, 256);
    let dims = [cols as u64, rows as u64];
    for (gpu, sums) in in_turn().flat_map(|gpu| [(gpu, Sums::Grouped), (gpu, Sums::Halves)]) {
        for &kind in WeightType::ALL {
            let bytes = drawn(kind.format(), rows, cols, &mut rng);
            let on = gpu.matrix(&Matrix::new(kind.format(), &dims, &bytes).unwrap());
            let on = on.unwrap();
            let takes = match sums {
                Sums::Halves => gpu.halves(kind),
                Sums::Single | Sums::Grouped => gpu.groups(&on),
            };
            if !takes {
                continue;
            }
            for tokens in [17, 33, 64, 97, 200] {
                let x: Vec<f32> = (0..tokens * cols)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let x = self::rows(gpu, sums, &[&on], &x, cols);
                let ways = [
                    None,
                    Some(Way::PiecesOf16Tokens),
                    Some(Way::PiecesOf32Tokens),
                ];
                let [whole, of_16, of_32] = ways.map(|way| {
                    take(gpu, sums, &on, tokens, way);
                    let mut out = gpu.zeros(tokens * rows).unwrap();
                    gpu.grouped(&[&on], &[(0, tokens)], &x, None, &mut out)
                        .unwrap();
                    let out = gpu.download(&out).unwrap();
                    out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                });
                take(gpu, sums, &on, tokens, None);
                assert!(whole == of_16, "{kind:?}, {tokens} tokens in 16s");
                assert!(whole == of_32, "{kind:?}, {tokens} tokens in 32s");
            }
        }
    }
}
