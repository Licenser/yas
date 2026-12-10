use super::{Gpu, GpuError, Timing, monotonic_ns};
use crate::gguf::GgmlType;
use crate::matrix::Matrix;
use half::bf16;
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::LazyLock;
use std::thread;
use std::time::Duration;

/// The GPU with the most memory, shared by the tests of this process.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

/// `values` as the bytes of a matrix of `kind`.
fn encoded(kind: GgmlType, values: &[f32]) -> Vec<u8> {
    match kind {
        GgmlType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        other => panic!("no encoder for {other:?}"),
    }
}

/// The GPU's products of `matrix` with `x`.
fn on_gpu(matrix: &Matrix, x: &[f32]) -> Vec<f32> {
    let gpu = &*GPU;
    let weights = gpu.matrix(matrix).unwrap();
    let input = gpu.upload(x).unwrap();
    let mut out = gpu.zeros(x.len() / matrix.cols() * matrix.rows()).unwrap();
    weights.apply(gpu, &input, &mut out).unwrap();
    gpu.download(&out).unwrap()
}

fn kind() -> impl Strategy<Value = GgmlType> {
    prop_oneof![Just(GgmlType::F32), Just(GgmlType::BF16)]
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// The GPU's products are the CPU's, up to the order the sums are taken in.
    #[test]
    fn products_match_the_cpus(
        kind in kind(),
        (rows, cols, tokens) in (1..300_usize, 1..200_usize, 1..5_usize),
        seed in vec(-1.0_f32..1.0, 64),
    ) {
        // Values spread over magnitudes, from the seed, so the sizes stay free to shrink.
        let value = |i: usize| seed[i % 64] * [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0][i % 7];
        let bytes = encoded(kind, &(0..rows * cols).map(value).collect::<Vec<_>>());
        let dims = [u64::try_from(cols).unwrap(), u64::try_from(rows).unwrap()];
        let matrix = Matrix::new(kind, &dims, &bytes).unwrap();
        let x: Vec<f32> = (0..tokens * cols).map(|i| value(i + 13)).collect();
        let mut want = vec![0.0; tokens * rows];
        matrix.apply(&x, &mut want);
        let got = on_gpu(&matrix, &x);
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            let (t, r) = (i / rows, i % rows);
            let mut row = vec![0.0; cols];
            matrix.row(r, &mut row);
            let scale: f32 = row.iter().zip(&x[t * cols..]).map(|(w, x)| (w * x).abs()).sum();
            prop_assert!((got - want).abs() <= 1e-6 * scale.max(1.0), "{i}: {got} against {want}");
        }
    }
}

#[test]
fn a_kind_without_a_kernel_is_refused() {
    let bytes = vec![0; 66];
    let matrix = Matrix::new(GgmlType::IQ2_XXS, &[256, 1], &bytes).unwrap();
    assert!(matches!(
        GPU.matrix(&matrix),
        Err(GpuError::Unsupported(GgmlType::IQ2_XXS))
    ));
}

/// Spans fall on the host's clock: in the order the stream ran them, each starting as the host
/// queued it on the idle GPU, and lasting as long as the GPU took.
#[test]
fn spans_fall_on_the_hosts_clock() {
    const BYTES: usize = 64 << 20;
    // Faster than any GPU's memory, so no span of `BYTES` written can be shorter.
    const FASTEST: usize = 10_000;
    let gpu = &*GPU;
    let mut buffer = gpu.zeros(BYTES / size_of::<f32>()).unwrap();
    let mut timing = Timing::default();
    let mut queued = Vec::new();
    for name in [c"first", c"second"] {
        let zeroed = || Ok(gpu.stream.memset_zeros(&mut buffer)?);
        let called = monotonic_ns();
        timing.time(&gpu.stream, name, BYTES, zeroed).unwrap();
        queued.push(called..monotonic_ns());
        thread::sleep(Duration::from_millis(10));
    }
    let spans = timing.spans().unwrap();
    let names: Vec<_> = spans.iter().map(|span| span.name).collect();
    assert_eq!(names, [c"first", c"second"]);
    // The host's clock is read just after the GPU reaches the anchor, so spans can only be late.
    let late = 1_000_000;
    for (span, queued) in spans.iter().zip(&queued) {
        assert_eq!(span.bytes, BYTES);
        let shortest = u64::try_from(BYTES / FASTEST).unwrap();
        assert!(span.end - span.start >= shortest, "{span:?} too short");
        assert!(
            queued.start <= span.start && span.start <= queued.end + late,
            "{span:?} queued {queued:?}"
        );
    }
    assert!(spans[0].end <= spans[1].start, "{spans:?}");
}

#[test]
fn spans_are_reported_once() {
    let gpu = &*GPU;
    let mut buffer = gpu.zeros(1).unwrap();
    let mut timing = Timing::default();
    assert!(timing.spans().unwrap().is_empty());
    let zeroed = || Ok(gpu.stream.memset_zeros(&mut buffer)?);
    timing.time(&gpu.stream, c"zeroed", 4, zeroed).unwrap();
    assert_eq!(timing.spans().unwrap().len(), 1);
    assert!(
        timing.anchor.is_none(),
        "the next work is timed from an anchor of its own"
    );
    assert!(timing.spans().unwrap().is_empty());
}
