use super::{HeadMatrices, HeadOrder};
use crate::fixture::values;
use crate::gpu::each_architecture;
use crate::matrix::{Matrix, Resident};
use crate::model_files::NumberFormat;
use crate::quant::fixture::drawn;
use crate::weights::Weights;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// The blocks of `heads` matrices of `rows` rows of `cols` columns in `format`.
fn blocks(format: NumberFormat, heads: usize, [rows, cols]: [usize; 2]) -> Vec<Vec<u8>> {
    let mut rng = StdRng::seed_from_u64(31);
    let blocks = (0..heads).map(|_| drawn(format, rows, cols, &mut rng));
    blocks.collect()
}

fn matrix(format: NumberFormat, blocks: &[u8], [rows, cols]: [usize; 2]) -> Matrix<'_> {
    Matrix::new(format, &[cols as u64, rows as u64], blocks).unwrap()
}

/// Each head's products are those of its own matrix, wherever the heads' matrices lie.
#[test]
fn each_head_multiplies_with_its_own_matrix() {
    let (heads, shape) = (5, [64, 96]);
    let [rows, cols] = shape;
    let blocks = blocks(NumberFormat::Q8_0, heads, shape);
    let of = |blocks| matrix(NumberFormat::Q8_0, blocks, shape);
    let each: Vec<Matrix> = blocks.iter().map(|blocks| of(blocks)).collect();
    let resident = |matrix: &Matrix<'_>| Weights::Host(Resident::copy(*matrix));
    let matrices = HeadMatrices::new(each.iter().map(resident).collect());
    for tokens in [1, 3] {
        let x = values(5, tokens * heads * cols, 2.0);
        let mut got = vec![0.0; tokens * heads * rows];
        matrices.apply(&x, &mut got);
        for (i, (x, got)) in x.chunks(cols).zip(got.chunks(rows)).enumerate() {
            let mut want = vec![0.0; rows];
            each[i % heads].apply(x, &mut want);
            assert_eq!(got, want, "row {i} of {tokens} tokens");
        }
    }
}

/// `count` whole numbers up to 127, one of them in each 32, which rounding to 8 bits leaves as they are.
fn whole(count: usize) -> Vec<f32> {
    let values = values(6, count, 60.0).into_iter().enumerate();
    let whole = |(i, v): (usize, f32)| match i % 32 {
        0 => 127.0,
        _ => v.round().clamp(-127.0, 127.0),
    };
    values.map(whole).collect()
}

/// A GPU gives the heads' products of the host, in the order it tells, of as few tokens as one launch takes and of
/// more, by matrices of both of GLM's shapes.
#[test]
fn each_head_multiplies_with_its_own_matrix_on_a_gpu() {
    agree_with_the_host(
        NumberFormat::Q8_0,
        64,
        &[[512, 192], [256, 512]],
        &[1, 2, 8, 40],
    );
}

/// The same of matrices in floats, also of an odd number of rows and by every count of tokens that has code of its own.
#[test]
fn each_head_multiplies_with_its_own_floats_on_a_gpu() {
    for format in [NumberFormat::BF16, NumberFormat::F16, NumberFormat::F32] {
        agree_with_the_host(format, 5, &[[67, 192], [9, 32]], &[1, 2, 3, 4, 7, 8, 9]);
    }
}

fn agree_with_the_host(
    format: NumberFormat,
    heads: usize,
    shapes: &[[usize; 2]],
    counts: &[usize],
) {
    for &shape in shapes {
        let [rows, cols] = shape;
        let blocks = blocks(format, heads, shape);
        let each: Vec<Matrix> =
            (blocks.iter().map(|blocks| matrix(format, blocks, shape))).collect();
        let resident = |matrix: &Matrix<'_>| Weights::Host(Resident::copy(*matrix));
        let host = HeadMatrices::new(each.iter().map(resident).collect());
        for gpu in each_architecture() {
            let place = |matrix: &Matrix<'_>| Weights::Gpu(gpu, gpu.matrix(matrix).unwrap());
            let mut on_gpu = HeadMatrices::new(each.iter().map(place).collect());
            // Without their table, then with it.
            for (ready, tokens) in [false, true]
                .into_iter()
                .flat_map(|ready| counts.iter().map(move |&n| (ready, n)))
            {
                let readied =
                    |heads: &HeadMatrices| heads.table.is_some() || heads.floats.is_some();
                if ready && !readied(&on_gpu) {
                    on_gpu.ready_on(gpu).unwrap();
                    assert!(readied(&on_gpu), "{format:?} of {shape:?} takes one launch");
                }
                let x = whole(tokens * heads * cols);
                let mut want = vec![0.0; tokens * heads * rows];
                host.apply(&x, &mut want);
                let products = on_gpu.apply_on_gpu(gpu, &gpu.upload(&x).unwrap()).unwrap();
                let all = gpu.download(&products.rows).unwrap();
                let [head, token] = products.order.strides(heads, tokens);
                let at = |i: usize| (i % heads) * head + (i / heads) * token;
                let got: Vec<f32> = (0..tokens * heads)
                    .flat_map(|i| &all[at(i) * rows..][..rows])
                    .copied()
                    .collect();
                // Sums round by the size of the largest.
                let most = want.iter().fold(0.0, |most: f32, v| most.max(v.abs()));
                let off = got.iter().zip(&want).map(|(got, want)| (got - want).abs());
                let off = off.fold(0.0, f32::max);
                assert!(
                    off <= 1e-5 * most,
                    "{tokens} tokens by {format:?} of {shape:?}: off by {off} of {most}"
                );
                assert!(tokens > 1 || products.order == HeadOrder::ByToken);
            }
        }
    }
}
