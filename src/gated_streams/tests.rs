use super::{GateSizes, GatedConnection, GatedStreams, Gates};
use crate::fixture::assert_close;
use crate::gpu::{Each, Forms, Gpu, architecture};
use crate::matrix::{Matrix, Resident};
use crate::model_files::NumberFormat;
use crate::ops::{rms_norm, sigmoid};
use crate::quant::Rounding;
use crate::rows::RowKernels;
use crate::stream_parts::COPIES;
use crate::weights::Weights;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use std::sync::LazyLock;

/// The kernels on a GPU of each architecture.
static KERNELS: LazyLock<Each<RowKernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| RowKernels::new(gpu).unwrap()));

const SIZES: GateSizes = GateSizes {
    copies: COPIES,
    eps: 1e-6,
    magnitude: 2.0,
};
const EPS: f32 = 1e-5;

/// What a connection is made of: the rows of its projection, a base for each and a scale for each kind of gate.
#[derive(Clone, Debug)]
struct Made {
    project: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

impl Made {
    /// The connection to streams of `dim` floats, on `gpu` where one is given.
    fn connection(&self, dim: usize, gpu: Option<&'static Gpu>) -> GatedConnection<'static> {
        let bytes: Vec<u8> = self.project.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = [COPIES * dim, self.base.len()].map(|n| n as u64);
        let project = Matrix::new(NumberFormat::F32, &shape, &bytes).unwrap();
        let project = match gpu {
            Some(gpu) => Weights::Gpu(gpu, gpu.matrix(&project).unwrap()),
            None => Weights::Host(Resident::copy(project)),
        };
        let (base, scale) = (self.base.clone(), self.scale.clone());
        GatedConnection::new(project, base, scale, SIZES, EPS)
    }
}

/// Connections to streams of `dim` floats with gates of `kinds` kinds.
fn made(dim: usize, kinds: usize) -> impl Strategy<Value = Made> {
    let gates = kinds * COPIES;
    let project = vec(-0.05_f32..0.05, gates * COPIES * dim);
    (project, vec(-3.0_f32..3.0, gates), vec(0.1_f32..2.0, kinds)).prop_map(
        |(project, base, scale)| Made {
            project,
            base,
            scale,
        },
    )
}

/// Streams of zeros are read and written by the bases alone.
#[test]
fn empty_streams_leave_the_gates_to_their_bases() {
    let base = vec![-3.0, -1.0, 0.0, 2.0, 1.0, 0.5, 0.0, -9.0];
    let made = Made {
        project: vec![0.3; 8 * COPIES * 8],
        base: base.clone(),
        scale: vec![1.5, 0.7],
    };
    let gates = made.connection(8, None).gates(&[0.0; COPIES * 8]);
    let opened = |base: &[f32], most: f32| -> Vec<f32> {
        base.iter()
            .map(|b| most * sigmoid(*b) + SIZES.eps)
            .collect()
    };
    let want = Gates {
        reads: opened(&base[..COPIES], 1.0),
        writes: opened(&base[COPIES..], SIZES.magnitude),
    };
    assert_eq!(gates, [want]);
}

/// Sublayers one after another on a pass's streams: each one's connection and output, then the last read's connection.
#[derive(Clone, Debug)]
struct Pass {
    dim: usize,
    streams: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<(Made, Vec<f32>)>,
    last: Made,
}

fn passes() -> impl Strategy<Value = Pass> {
    let tokens = prop_oneof![1_usize..12, 380_usize..400];
    (tokens, select(vec![32_usize, 96, 1088]), 1_usize..3)
        .prop_filter("quick cases", |(tokens, dim, _)| {
            *tokens < 12 || *dim < 1000
        })
        .prop_flat_map(|(tokens, dim, layers)| {
            let layer = (made(dim, 2), vec(-10.0_f32..10.0, tokens * dim));
            (
                vec(-10.0_f32..10.0, tokens * COPIES * dim),
                vec(-2.0_f32..2.0, dim),
                vec(layer, layers),
                made(dim, 1),
            )
                .prop_map(move |(streams, norm, layers, last)| Pass {
                    dim,
                    streams,
                    norm,
                    layers,
                    last,
                })
        })
}

/// What the host reads of `streams` by `gates`, normed by `norm`.
fn read_on_host(gates: &[Gates], streams: &[f32], norm: &[f32]) -> Vec<f32> {
    let dim = norm.len();
    let mut rows = vec![0.0; gates.len() * dim];
    let mut sum = vec![0.0; dim];
    let tokens = streams.chunks_exact(COPIES * dim).zip(gates);
    for ((streams, gates), row) in tokens.zip(rows.chunks_exact_mut(dim)) {
        gates.read(streams, &mut sum);
        rms_norm(&sum, norm, EPS, row);
    }
    rows
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// On the GPU each sublayer reads what the host reads of the streams, its output joins them as on the host, and its
    /// int8 rows are those of its floats.
    #[test]
    fn sublayers_read_and_write_on_the_gpu_as_on_the_host(
        architecture in architecture(), pass in passes()) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let Pass { dim, streams: mut want, norm, layers, last } = pass;
        let gpu_norm = gpu.upload(&norm).unwrap();
        let mut streams = GatedStreams::new(gpu.upload(&want).unwrap(), dim);
        let forms = Forms::FLOATS | Forms::int8(Rounding::Plain);
        for (made, output) in &layers {
            let gates = made.connection(dim, None).gates(&want);
            let connection = made.connection(dim, Some(gpu));
            let (rows, by) = streams.read(kernels, &connection, (&gpu_norm, EPS), forms).unwrap();
            let got = gpu.download(rows.floats()).unwrap();
            assert_close(&got, &read_on_host(&gates, &want, &norm), 1e-4, "rows");
            let int8 = gpu.download(rows.int8.find(Rounding::Plain).unwrap()).unwrap();
            let rounded = gpu.rounded_to_int8(rows.floats(), dim).unwrap();
            prop_assert_eq!(int8, gpu.download(&rounded).unwrap(), "int8 rows");
            streams.write(gpu.upload(output).unwrap(), by.unwrap());
            for ((token, output), gates) in
                want.chunks_exact_mut(COPIES * dim).zip(output.chunks_exact(dim)).zip(&gates) {
                gates.write(output, token);
            }
        }
        let gates = last.connection(dim, None).gates(&want);
        let connection = last.connection(dim, Some(gpu));
        let settles = layers.len() == 1;
        if settles {
            let settled = gpu.download(streams.settled(kernels).unwrap()).unwrap();
            assert_close(&settled, &want, 1e-5, "streams settled");
        }
        let rows = streams.read_last(kernels, &connection, (&gpu_norm, EPS)).unwrap();
        let got = gpu.download(rows.floats()).unwrap();
        assert_close(&got, &read_on_host(&gates, &want, &norm), 1e-4, "last rows");
        let settled = gpu.download(streams.settled(kernels).unwrap()).unwrap();
        assert_close(&settled, &want, 1e-5, "streams");
    }
}
