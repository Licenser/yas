use super::{Launched, Launches, SPREAD};
use crate::gpu::fixture::some_of;
use crate::gpu::{
    Buffer, Gpu, GpuMatrix, Slice, architecture, each_architecture, gpu_of, opened, spreads_all,
};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::quant::fixture::drawn;
use proptest::collection::btree_set;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::collections::BTreeSet;
use std::sync::LazyLock;
use std::time::Duration;

/// The GPUs of the property that times, as timing a product keeps a GPU from every other thread.
static OWN: LazyLock<Vec<Gpu>> = LazyLock::new(opened);

/// The types of the matrices the property that times draws.
const KINDS: [NumberFormat; 3] = [NumberFormat::Q4_K, NumberFormat::Q8_0, NumberFormat::IQ2_XS];

/// More ways than a few counts of tokens have to be timed.
const MANY: usize = 200;

/// `count` matrices of `kind`, each of `rows` rows of `cols` columns, on `gpu`.
fn matrices(
    gpu: &Gpu,
    kind: NumberFormat,
    (count, rows, cols): (usize, usize, usize),
    rng: &mut StdRng,
) -> Vec<GpuMatrix> {
    let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
    let matrix = |_| {
        let bytes = drawn(kind, rows, cols, rng);
        gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap())
            .unwrap()
    };
    (0..count).map(matrix).collect()
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// On a GPU that spreads them, products are the same bits before their ways were timed and
    /// after, the timing comes to an end, and the sooner way gets known for every count of tokens
    /// that keeps coming: of matrices alone, and of matrices `together` in one launch.
    #[test]
    fn timing_changes_no_product(
        gpu in some_of((0..OWN.len()).filter(|&gpu| spreads_all(&OWN[gpu], &KINDS)).collect()),
        kind in select(KINDS.to_vec()),
        (count, warps) in (1..4_usize, 1..5_usize),
        cols in select(vec![256_usize, 1024, 2304]),
        tokens in btree_set(2..=8_usize, 1..4),
        together in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let Some(gpu) = gpu.map(|gpu| &OWN[gpu]) else { return Ok(()) };
        let mut rng = StdRng::seed_from_u64(seed);
        let on = matrices(gpu, kind, (count, warps * 8, cols), &mut rng);
        let all: Vec<&GpuMatrix> = on.iter().collect();
        let most = tokens.last().unwrap() * cols;
        let x: Vec<f32> = (0..most).map(|_| rng.random_range(-1.0..1.0)).collect();
        let bits = |out: &Buffer<f32>| -> Vec<u32> {
            gpu.download(out).unwrap().iter().map(|value| value.to_bits()).collect()
        };
        let alone = |tokens: usize| -> Vec<Vec<u32>> {
            let x = gpu.upload(&x[..tokens * cols]).unwrap();
            let product = |matrix: &GpuMatrix| {
                let mut out = gpu.zeros(tokens * matrix.rows()).unwrap();
                matrix.apply(gpu, &x, &mut out).unwrap();
                bits(&out)
            };
            on.iter().map(product).collect()
        };
        let in_one = |tokens: usize| -> Vec<Vec<u32>> {
            let x = gpu.upload(&x[..tokens * cols]).unwrap();
            let rounded = gpu.rounded(on[0].rounding().unwrap(), &x, cols).unwrap();
            let room = |matrix: &GpuMatrix| gpu.zeros(tokens * matrix.rows()).unwrap();
            let mut outs: Vec<Buffer<f32>> = on.iter().map(room).collect();
            let mut each: Vec<&mut Slice<f32>> = outs.iter_mut().map(|out| &mut **out).collect();
            gpu.one_row_int8_products(&all, &rounded, tokens, &mut each).unwrap();
            outs.iter().map(bits).collect()
        };
        let products = || -> Vec<Vec<u32>> {
            let each = tokens.iter().map(|&n| if together { in_one(n) } else { alone(n) });
            each.flatten().collect()
        };
        let before = products();
        let unknown = || -> Vec<usize> {
            let asked = tokens.iter().copied();
            let (launched, of) = if together {
                (Launched::Together, &all[..])
            } else {
                (Launched::Alone, &all[..1])
            };
            asked.filter(|&tokens| gpu.launches().spreads(launched, of, tokens).is_none()).collect()
        };
        // Times of one count may put in doubt what is said of another, until that one comes again;
        // a count with a time of each way stays known.
        for _ in 0..=2 * tokens.len() {
            let slices = (0..MANY).take_while(|_| gpu.time_products().unwrap()).count();
            prop_assert!(slices < MANY);
            if unknown().is_empty() {
                break;
            }
        }
        prop_assert_eq!(unknown(), [0; 0]);
        prop_assert_eq!(products(), before);
    }

    /// Nothing is said of a count of tokens before it was looked at; the way named before both were
    /// timed, as another count's times rule one out, is the sooner one, and so is the one named last.
    #[test]
    fn the_sooner_way_is_found(
        architecture in architecture(),
        ways in [(1..1000_u64, 0..100_u64), (1..1000_u64, 0..100_u64)],
        counts in btree_set(2..=8_usize, 1..5),
    ) {
        let micros = |way: usize, tokens: usize| ways[way].0 + ways[way].1 * tokens as u64;
        let gpu = gpu_of(architecture);
        let mut rng = StdRng::seed_from_u64(0);
        let on = matrices(gpu, NumberFormat::Q8_0, (1, 8, 256), &mut rng);
        let mut launches = Launches::default();
        for &tokens in &counts {
            prop_assert_eq!(launches.spreads(Launched::Alone, &[&on[0]], tokens), None);
        }
        let mut timed = BTreeSet::new();
        while let Some(trial) = launches.due() {
            let tokens = trial.tokens;
            for &later in counts.range(tokens + 1..) {
                let told = launches.spreads(Launched::Alone, &[&on[0]], later);
                prop_assert_eq!(told, None, "{} tokens", later);
            }
            let both = [0, 1].iter().all(|&way| timed.contains(&(tokens, way)));
            let told = launches.spreads(Launched::Alone, &[&on[0]], tokens);
            if both {
                prop_assert!(told.is_some(), "{tokens} tokens");
            } else if let Some(spreads) = told {
                let sooner = micros(SPREAD, tokens) < micros(1 - SPREAD, tokens);
                prop_assert_eq!(spreads, sooner, "{} tokens", tokens);
            }
            timed.insert((tokens, trial.run.way));
            let time = micros(trial.run.way, trial.tokens);
            launches.learn(&trial, Duration::from_micros(time));
        }
        for &tokens in &counts {
            let [row, spread] = [1 - SPREAD, SPREAD].map(|way| micros(way, tokens));
            let told = launches.spreads(Launched::Alone, &[&on[0]], tokens);
            prop_assert!(told.is_some());
            if row.abs_diff(spread) * 4 > row.max(spread) {
                prop_assert_eq!(told, Some(spread < row), "{} tokens", tokens);
            }
        }
    }
}

/// A matrix freed meanwhile is neither kept nor timed.
#[test]
fn freed_matrices_are_forgotten() {
    let gpu = &each_architecture()[0];
    let on = matrices(
        gpu,
        NumberFormat::Q8_0,
        (1, 8, 256),
        &mut StdRng::seed_from_u64(0),
    );
    let mut launches = Launches::default();
    launches.spreads(Launched::Alone, &[&on[0]], 2);
    drop(on);
    assert!(launches.due().is_none());
}
