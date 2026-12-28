use super::{Curve, Kernels, Lying, padded};
use crate::fixture::values;
use crate::gpu::{Gpu, each_architecture, in_turn};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::ops::{gelu, gelu_by_tanh};
use crate::vision::attention::Head;
use proptest::prelude::*;
use std::sync::LazyLock;

/// The kernels on each of [`each_architecture`].
static KERNELS: LazyLock<Vec<Kernels<'static>>> = LazyLock::new(|| {
    let kernels = each_architecture().iter().map(Kernels::new);
    kernels.map(Result::unwrap).collect()
});

/// What `of` makes on each architecture.
fn on_each<T>(of: impl Fn(&Kernels, &Gpu) -> T) -> Vec<T> {
    (KERNELS.iter().zip(in_turn()))
        .map(|(kernels, gpu)| of(kernels, gpu))
        .collect()
}

fn near(got: &[f32], want: &[f32], within: f32) {
    assert_eq!(got.len(), want.len());
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() <= within * want.abs().max(1.0),
            "{got} for {want} at {at}"
        );
    }
}

/// A product's rows get their bias and go on their curve as on the CPU, in place or onto other rows.
#[test]
fn rows_finish_as_on_the_cpu() {
    let (width, count) = (37, 11);
    let (rows, bias) = (values(1, width * count, 6.0), values(2, width, 1.0));
    let onto = values(3, rows.len(), 1.0);
    for curve in [Curve::Straight, Curve::Gelu, Curve::GeluByTanh] {
        let mut want: Vec<f32> = rows
            .iter()
            .zip(bias.iter().cycle())
            .map(|(a, b)| a + b)
            .collect();
        match curve {
            Curve::Straight => {}
            Curve::Gelu => want.iter_mut().for_each(|value| *value = gelu(*value)),
            Curve::GeluByTanh => gelu_by_tanh(&mut want),
        }
        let added: Vec<f32> = want.iter().zip(&onto).map(|(a, b)| a + b).collect();
        on_each(|kernels, gpu| {
            let bias = gpu.upload(&bias).unwrap();
            let [mut in_place, mut apart, mut to] =
                [&rows, &rows, &onto].map(|rows| gpu.upload(rows).unwrap());
            kernels.finish(&mut in_place, &bias, curve, None).unwrap();
            kernels
                .finish(&mut apart, &bias, curve, Some(&mut to))
                .unwrap();
            near(&gpu.download(&in_place).unwrap(), &want, 2e-6);
            near(&gpu.download(&to).unwrap(), &added, 2e-6);
        });
    }
}

/// Each row gets what is taken of its four learned rows.
#[test]
fn rows_get_their_learned_places() {
    let (width, learned) = (24, values(4, 24 * 9, 1.0));
    let nearest = [
        [(0, 0.5), (8, 0.25), (3, 0.125), (4, 0.125)],
        [(7, 1.0), (7, 0.0), (1, 0.0), (0, 0.0)],
    ];
    let rows = values(5, 2 * width, 1.0);
    let of = |row: usize, column: usize| {
        let taken = nearest[row]
            .iter()
            .map(|&(place, share)| share * learned[place as usize * width + column]);
        rows[row * width + column] + taken.sum::<f32>()
    };
    let want: Vec<f32> = (0..2 * width)
        .map(|at| of(at / width, at % width))
        .collect();
    on_each(|kernels, gpu| {
        let mut got = gpu.upload(&rows).unwrap();
        kernels
            .add_places(&mut got, &gpu.upload(&learned).unwrap(), &nearest)
            .unwrap();
        near(&gpu.download(&got).unwrap(), &want, 1e-6);
    });
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Patches turned and attended in two parts take what they take on the CPU, whatever is left over of a tile of
    /// keys, of a block's queries and of the width that a kernel takes.
    #[test]
    fn patches_attend_as_on_the_cpu(
        patches in 2_usize..200,
        width in (1_usize..=32).prop_map(|fours| 4 * fours),
        count in 1_usize..4,
        cut: prop::sample::Index,
        seed: u64,
    ) {
        let (dim, cut) = (count * width, 1 + cut.index(patches - 1));
        let (rows, bias) = (values(seed, patches * 3 * dim, 1.5), values(seed ^ 1, 3 * dim, 0.5));
        let places: Vec<u32> = (0..patches).flat_map(|at| [at / 7, at % 7]).map(|at| u32::try_from(at).unwrap()).collect();
        let angles = values(seed ^ 2, patches.div_ceil(7).max(7) * width / 4, 3.0);
        let turns: Vec<f32> = angles.iter().flat_map(|angle| [angle.cos(), angle.sin()]).collect();
        // The heads as the CPU takes them: turned, and still patch by patch.
        let mut turned: Vec<f32> = rows.iter().zip(bias.iter().cycle()).map(|(a, b)| a + b).collect();
        for (patch, row) in turned.chunks_mut(3 * dim).enumerate() {
            for head in row[..2 * dim].chunks_mut(width) {
                for pair in 0..width / 2 {
                    let (side, of) = (pair / (width / 4), pair % (width / 4));
                    let at = 2 * (places[2 * patch + side] as usize * (width / 4) + of);
                    let (a, b, cos, sin) = (head[pair], head[pair + width / 2], turns[at], turns[at + 1]);
                    (head[pair], head[pair + width / 2]) = (a * cos - b * sin, b * cos + a * sin);
                }
            }
        }
        let mut want = vec![0.0; patches * dim];
        for number in 0..count {
            Head::new(&turned, dim, width, number).attend(&turned, dim, number, &mut want);
        }
        let all = on_each(|kernels, gpu| {
            let bias = gpu.upload(&bias).unwrap();
            let lying = Lying { places: gpu.upload(&places).unwrap(), turns: gpu.upload(&turns).unwrap() };
            let mut heads = kernels.heads(patches, count, width).unwrap();
            let (before, after) = rows.split_at(cut * 3 * dim);
            for (first, rows) in [(0, before), (cut, after)] {
                kernels.turn(&gpu.upload(rows).unwrap(), &bias, &lying, &mut heads, first).unwrap();
            }
            let mut got = Vec::new();
            for (first, patches) in [(0, cut), (cut, patches - cut)] {
                let mut out = gpu.zeros(patches * dim).unwrap();
                kernels.attend(&heads, first, &mut out).unwrap();
                got.extend(gpu.download(&out).unwrap());
            }
            got
        });
        for got in all {
            near(&got, &want, 6e-3);
        }
    }
}

/// A matrix with rows and columns of zeros around it holds its own values where they were.
#[test]
fn padded_matrices_keep_their_values() {
    let values: Vec<f32> = (1_u8..=6).map(f32::from).collect();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let matrix = Matrix::new(NumberFormat::F32, &[3, 2], &bytes).unwrap();
    let bytes = padded(&matrix, [3, 4]);
    let padded: Vec<f32> = (bytes.as_chunks().0.iter())
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    assert_eq!(
        padded,
        [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}
