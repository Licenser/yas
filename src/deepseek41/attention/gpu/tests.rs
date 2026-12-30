use crate::deepseek41::attention::tests::{inputs, run_layers};
use crate::deepseek41::attention::{Attention, window_keys};
use crate::deepseek41::config::{AttentionSizes, Config};
use crate::deepseek41::fixture::{Reference, onto};
use crate::deepseek41::kernels::{HeadRows, Kernels, Picked, Ring};
use crate::deepseek41::load::Loader;
#[cfg(feature = "arc")]
use crate::gpu::Architecture;
use crate::gpu::{Each, Gpu, architecture};
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use crate::products::Written;
use crate::quant::fixture::drawn;
use crate::sequence::Part;
use crate::tokens::{Position, TokenCount};
use crate::weights::{Weights, read_in};
use half::f16;
use proptest::collection::vec;
use proptest::option;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::sync::LazyLock;

/// The kernels on a GPU of each architecture.
static KERNELS: LazyLock<Each<Kernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| Kernels::new(gpu).unwrap()));

/// The lists [`Kernels::key_lists`] makes on the GPU, with `picks` there, and their stride.
fn key_lists(
    kernels: &'static Kernels<'static>,
    start: Position,
    tokens: usize,
    ring: Ring,
    picks: Option<&[Vec<usize>]>,
) -> (Vec<u32>, Vec<i32>, usize) {
    let gpu = kernels.gpu;
    let per_token = 6;
    let picked = picks.map(|picks| {
        let mut rows = vec![0_u32; tokens * per_token];
        for (t, picks) in picks.iter().enumerate() {
            for (slot, &row) in picks.iter().enumerate() {
                rows[t * per_token + slot] = u32::try_from(row).unwrap();
            }
        }
        let counts: Vec<i32> = picks
            .iter()
            .map(|p| i32::try_from(p.len()).unwrap())
            .collect();
        (gpu.upload(&rows).unwrap(), gpu.upload(&counts).unwrap())
    });
    let picked = picked.as_ref().map(|(rows, counts)| Picked {
        rows,
        counts,
        per_token,
    });
    let (lists, counts, stride) = kernels.key_lists(picked, start, tokens, ring).unwrap();
    (
        gpu.download(&lists).unwrap(),
        gpu.download(&counts).unwrap(),
        stride,
    )
}

/// A key row as a list names it: a token's key, its position as a float, or a compressed row.
#[derive(Debug, PartialEq)]
enum Key {
    Position(f32),
    Group(usize),
}

fn float(n: usize) -> f32 {
    f32::from(u16::try_from(n).unwrap())
}

proptest! {
    /// Each token's list names, through the ring the chunks before it left and the chunk's own
    /// keys, the keys the host's window holds for it, oldest first, then its picks.
    #[test]
    fn lists_name_the_keys_the_window_holds(
        architecture in architecture(),
        start in 0_usize..300,
        tokens in 1_usize..20,
        window in 1_usize..10,
        picks in option::of(vec(vec(0_usize..50, 0..6), 20)),
    ) {
        let kernels = KERNELS.of(architecture);
        let picks = picks.map(|p| p[..tokens].to_vec());
        let mut host = Part::<f32>::window(1, window);
        let ring = Ring::reaching(TokenCount::of(window));
        let slots = ring.slots.0 as usize;
        prop_assert_eq!(slots, host.slots());
        let (lists, counts, stride) = key_lists(
            kernels,
            Position(u32::try_from(start).unwrap()),
            tokens,
            ring,
            picks.as_deref(),
        );
        *host.on_host_mut() = vec![f32::NAN; slots];
        let mut ring = vec![usize::MAX; slots];
        for p in 0..start {
            ring[p % slots] = p;
            host.on_host_mut()[p % slots] = float(p);
        }
        for t in 0..tokens {
            let position = start + t;
            host.on_host_mut()[position % slots] = float(position);
            let held = window_keys(&host, position).map(|k| Key::Position(k[0]));
            let picked = picks.iter().flat_map(|p| &p[t]).map(|g| Key::Group(*g));
            let want: Vec<Key> = held.chain(picked).collect();
            let count = usize::try_from(counts[t]).unwrap();
            let got: Vec<Key> = lists[t * stride..t * stride + count]
                .iter()
                .map(|row| {
                    let row = *row as usize;
                    if row < slots {
                        Key::Position(float(ring[row]))
                    } else if row < slots + tokens {
                        Key::Position(float(start + row - slots))
                    } else {
                        Key::Group(row - slots - tokens)
                    }
                })
                .collect();
            prop_assert_eq!(got, want, "token {}", t);
        }
    }
}

/// `values` as `Q8_0` blocks, each scaled to its largest magnitude.
fn q8_0(values: &[f32]) -> Vec<u8> {
    let block = |values: &[f32; 32]| {
        let max = values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let d = f16::from_f32(if max > 0.0 { max / 127.0 } else { 1.0 });
        let levels = values.iter().map(move |v| {
            #[expect(clippy::cast_possible_truncation, reason = "clamped to i8")]
            let q = (v / d.to_f32()).round().clamp(-127.0, 127.0) as i8;
            q.cast_unsigned()
        });
        d.to_le_bytes()
            .into_iter()
            .chain(levels)
            .collect::<Vec<u8>>()
    };
    values.as_chunks::<32>().0.iter().flat_map(block).collect()
}

/// Layer `layer` of the tiny model with its output's matrices on the GPU, each group's in `kind`: its values
/// in `Q8_0`, which the GPU multiplies in int8, or drawn from `rng`.
fn groups_in<'a>(
    kind: NumberFormat,
    (gpu, tiny): (&'static Gpu, &'a Reference),
    config: &Config,
    layer: usize,
    rng: &mut StdRng,
) -> Attention<'a> {
    let loader = Loader::new(tiny.gguf(), config.clone());
    let mut attention = loader.attention(layer).unwrap();
    read_in(tiny.gguf(), attention.weights_mut()).unwrap();
    for weights in &mut attention.weights.out_a {
        let matrix = weights.in_memory().unwrap();
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let mut values = vec![0.0; rows * cols];
        for (r, row) in values.chunks_exact_mut(cols).enumerate() {
            matrix.row(r, row);
        }
        let bytes = match kind {
            NumberFormat::Q8_0 => q8_0(&values),
            _ => drawn(kind, rows, cols, rng),
        };
        let dims = [cols as u64, rows as u64];
        let copy = gpu.matrix(&Matrix::new(kind, &dims, &bytes).unwrap());
        *weights = Weights::Gpu(gpu, copy.unwrap());
    }
    onto(&mut attention.weights.out_b, gpu);
    attention
}

/// A few tokens' heads in one part, their groups multiplied in one launch, in int8 from one rounding or as
/// floats, project to the floats of the host's projection of each token alone, which multiplies each group
/// apart on the GPU and places its products itself.
#[test]
fn a_few_tokens_groups_project_together_as_apart() {
    let kinds = [NumberFormat::Q8_0, NumberFormat::MXFP8];
    for (kernels, kind) in KERNELS.each().flat_map(|on| kinds.map(|kind| (on, kind))) {
        let gpu = kernels.gpu;
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let mut rng = StdRng::seed_from_u64(3);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        #[cfg(feature = "arc")]
        if kind == NumberFormat::MXFP8
            && matches!(gpu.architecture(), Architecture::OpenCl | Architecture::Xe2)
        {
            continue;
        }
        for layer in 0..config.layers.len() {
            let attention = groups_in(kind, (gpu, &tiny), &config, layer, &mut rng);
            let AttentionSizes {
                heads, head_dim, ..
            } = attention.sizes;
            for tokens in [1, 3, 8] {
                let together = attention.groups_together(gpu, tokens);
                assert!(together.is_some(), "the groups in one launch");
                let heads_out: Vec<f32> = (0..tokens * heads * head_dim)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let whole = Written::Floats(gpu.upload(&heads_out).unwrap());
                let whole = HeadRows::Groups(vec![whole]);
                let together = attention.project_out_on_gpu(kernels, &whole).unwrap();
                let mut apart = vec![0.0; tokens * config.dim];
                let each = heads_out.chunks_exact(heads * head_dim);
                for (heads, out) in each.zip(apart.chunks_exact_mut(config.dim)) {
                    attention.project_out(heads, out);
                }
                let got = gpu.download(&together).unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&apart),
                    "{kind:?}, {tokens} tokens, layer {layer}"
                );
            }
        }
    }
}

/// Layers whose output multiplies its groups in MXFP8 attend to a few tokens at a time as to each alone.
#[test]
fn groups_in_mxfp8_attend_to_a_few_tokens_as_to_each_alone() {
    for kernels in KERNELS.each() {
        let gpu = kernels.gpu;
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let inputs = inputs(&config);
        let bits = |chunks: &[usize]| {
            let mut rng = StdRng::seed_from_u64(5);
            let layers = (0..config.layers.len())
                .map(|l| groups_in(NumberFormat::MXFP8, (gpu, &tiny), &config, l, &mut rng))
                .collect();
            let (run, _) = run_layers(layers, &config, &inputs, chunks, Some(gpu));
            let outputs = run.outputs.into_iter().flatten();
            outputs.map(f32::to_bits).collect::<Vec<_>>()
        };
        assert_eq!(bits(&[3, 1, 8, 2, 6]), bits(&[1; 20]), "{gpu:?}");
    }
}
