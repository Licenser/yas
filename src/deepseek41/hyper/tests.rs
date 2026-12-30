use super::{HyperConnection, Mix, Step, collapse, expand_and_collapse};
use crate::deepseek41::config::Hyper;
use crate::deepseek41::fixture::{Reference, assert_close, onto};
use crate::deepseek41::kernels::{COEFFICIENTS, Kernels};
use crate::deepseek41::load::{Loader, Sublayer};
use crate::gpu::{Each, Gpu, Slice, architecture};
use crate::matrix::{Matrix, Resident};
use crate::model_files::NumberFormat;
use crate::ops::rms_norm;
use crate::stream_parts::RUN;
use crate::weights::{Weights, read_in};
use proptest::collection::vec;
use proptest::prelude::*;
use std::ops::Range;
use std::sync::LazyLock;

/// The kernels on a GPU of each architecture.
static KERNELS: LazyLock<Each<Kernels<'static>>> =
    LazyLock::new(|| Each::new(|gpu| Kernels::new(gpu).unwrap()));

const COPIES: usize = 4;
const DIM: usize = 8;
const SIZES: Hyper = Hyper {
    copies: COPIES,
    iterations: 20,
    eps: 1e-6,
};

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A mix of `pre`, `post` and `comb`, laid out as `HyperConnection::mix` returns it.
fn mix(pre: &[f32], post: &[f32], comb: &[f32]) -> Mix {
    Mix {
        copies: pre.len(),
        values: [pre, post, comb].concat(),
    }
}

#[test]
fn mixes_match_the_reference() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let reference = Reference::open("hyper.gguf");
    let loader = Loader::new(tiny.gguf(), config.clone());
    for layer in 0..config.layers.len() {
        for (sublayer, kind) in [
            (Sublayer::Attention, "attn"),
            (Sublayer::FeedForward, "ffn"),
        ] {
            let mut hyper = loader.hyper(layer, sublayer).unwrap();
            read_in(tiny.gguf(), [hyper.weights_mut()].into_iter()).unwrap();
            let case = |part: &str| reference.floats(&format!("blk.{layer}.hc_{kind}.{part}"));
            let mixes = hyper.mix(&case("input"));
            let part =
                |of: fn(&Mix) -> &[f32]| mixes.iter().flat_map(of).copied().collect::<Vec<_>>();
            let what = |part: &str| format!("layer {layer} {kind} {part}");
            assert_close(&part(Mix::pre), &case("pre"), 1e-6, &what("pre"));
            assert_close(&part(Mix::post), &case("post"), 1e-6, &what("post"));
            assert_close(&part(Mix::comb), &case("comb"), 1e-6, &what("comb"));
        }
    }
}

/// The coefficients the GPU mixes from `streams`, [`COEFFICIENTS`] a token, `hyper`'s projection
/// moved there.
fn mixes_on_gpu(
    kernels: &'static Kernels<'static>,
    hyper: &mut HyperConnection,
    streams: &[f32],
) -> Vec<f32> {
    let gpu = kernels.gpu;
    onto(hyper.weights_mut(), gpu);
    let width = hyper.weights_mut().cols();
    let tokens = streams.len() / width;
    let mut streams = gpu.upload(streams).unwrap();
    let coefficients = gpu.upload(&vec![0.0; tokens * COEFFICIENTS]).unwrap();
    let weight = gpu.upload(&vec![1.0; width / COPIES]).unwrap();
    let step = Step {
        kernels,
        coefficients: &coefficients,
        weight: &weight,
        eps: 1e-6,
    };
    let (_, mixes, ()) = step
        .mix_beside(None, &mut streams, hyper, false, |_| Ok(()))
        .unwrap();
    gpu.download(&mixes).unwrap()
}

/// The GPU turns every sublayer's streams into the coefficients the host mixes from them.
#[test]
fn mixes_on_the_gpu_match_the_reference() {
    for kernels in KERNELS.each() {
        let tiny = Reference::open("tiny.gguf");
        let config = tiny.config();
        let reference = Reference::open("hyper.gguf");
        let loader = Loader::new(tiny.gguf(), config.clone());
        for layer in 0..config.layers.len() {
            for (sublayer, kind) in [
                (Sublayer::Attention, "attn"),
                (Sublayer::FeedForward, "ffn"),
            ] {
                let mut hyper = loader.hyper(layer, sublayer).unwrap();
                read_in(tiny.gguf(), [hyper.weights_mut()].into_iter()).unwrap();
                let case = |part: &str| reference.floats(&format!("blk.{layer}.hc_{kind}.{part}"));
                let mixes = mixes_on_gpu(kernels, &mut hyper, &case("input"));
                let (mixes, []) = mixes.as_chunks::<COEFFICIENTS>() else {
                    panic!("whole mixes");
                };
                let part = |of: Range<usize>| -> Vec<f32> {
                    mixes
                        .iter()
                        .flat_map(|mix| &mix[of.clone()])
                        .copied()
                        .collect()
                };
                let what = |part: &str| format!("layer {layer} {kind} {part}");
                assert_close(&part(0..4), &case("pre"), 1e-5, &what("pre"));
                assert_close(&part(4..8), &case("post"), 1e-5, &what("post"));
                assert_close(&part(8..COEFFICIENTS), &case("comb"), 1e-5, &what("comb"));
            }
        }
    }
}

#[test]
fn collapses_match_the_reference() {
    let config = Reference::open("tiny.gguf").config();
    let reference = Reference::open("hyper.gguf");
    let streams = reference.floats("collapse.stream");
    let pres = reference.floats("collapse.mix");
    let mut out = vec![0.0; streams.len() / config.hyper.copies];
    let width = config.hyper.copies * config.dim;
    for ((stream, pre), out) in streams
        .chunks_exact(width)
        .zip(pres.chunks_exact(config.hyper.copies))
        .zip(out.chunks_exact_mut(config.dim))
    {
        collapse(stream, pre, out);
    }
    assert_close(&out, &reference.floats("collapse.output"), 1e-6, "collapse");
}

#[test]
fn expansions_match_the_reference() {
    let config = Reference::open("tiny.gguf").config();
    let reference = Reference::open("hyper.gguf");
    let copies = config.hyper.copies;
    let (dim, width) = (config.dim, copies * config.dim);
    let (inputs, residuals) = (
        reference.floats("expand.input"),
        reference.floats("expand.residual"),
    );
    let (posts, combs) = (
        reference.floats("expand.post"),
        reference.floats("expand.comb"),
    );
    let mut out = vec![0.0; residuals.len()];
    for (i, out) in out.chunks_exact_mut(width).enumerate() {
        let mix = mix(
            &vec![0.0; copies],
            &posts[i * copies..(i + 1) * copies],
            &combs[i * copies * copies..(i + 1) * copies * copies],
        );
        mix.expand(
            &inputs[i * dim..(i + 1) * dim],
            &residuals[i * width..(i + 1) * width],
            out,
        );
    }
    assert_close(&out, &reference.floats("expand.output"), 1e-6, "expand");
}

/// A zero stream mixes by the base alone, and a closed `pre` gate still weighs its copy by `eps`,
/// on the host and on the GPU.
#[test]
fn a_zero_stream_mixes_by_the_base_alone() {
    for kernels in KERNELS.each() {
        let steps = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let weights: Vec<f32> = steps.into_iter().cycle().take(24 * COPIES * DIM).collect();
        let bytes = bytes(&weights);
        let project = Matrix::new(NumberFormat::F32, &[(COPIES * DIM) as u64, 24], &bytes).unwrap();
        let base = [vec![-1000.0; COPIES], vec![0.0; 20]].concat();
        let mut hyper = HyperConnection::new(
            Weights::Host(Resident::copy(project)),
            base,
            [1.0; 3],
            &SIZES,
            1e-6,
        );
        let [mix] = hyper.mix(&[0.0; COPIES * DIM]).try_into().unwrap();
        assert_eq!(mix.pre(), [1e-6; COPIES]);
        assert_eq!(mix.post(), [1.0; COPIES]);
        assert_close(mix.comb(), &[0.25; COPIES * COPIES], 1e-6, "comb");
        let on_gpu = mixes_on_gpu(kernels, &mut hyper, &[0.0; COPIES * DIM]);
        assert_eq!(on_gpu[..COPIES], [1e-6; COPIES]);
        assert_eq!(on_gpu[COPIES..2 * COPIES], [1.0; COPIES]);
        assert_close(
            &on_gpu[2 * COPIES..],
            &[0.25; COPIES * COPIES],
            1e-6,
            "comb on the GPU",
        );
    }
}

proptest! {
    /// Sinkhorn leaves each copy the expansion writes a weighted average of the copies it read.
    #[test]
    fn combs_average_the_copies(
        weights in vec(-1.0_f32..1.0, 24 * COPIES * DIM),
        base in vec(-2.0_f32..2.0, 24),
        scale in vec(0.0_f32..4.0, 3),
        stream in vec(-10.0_f32..10.0, COPIES * DIM),
    ) {
        let bytes = bytes(&weights);
        let project = Matrix::new(NumberFormat::F32, &[(COPIES * DIM) as u64, 24], &bytes).unwrap();
        let hyper = HyperConnection::new(Weights::Host(Resident::copy(project)), base, scale.try_into().unwrap(), &SIZES, 1e-6);
        let [mix] = hyper.mix(&stream).try_into().unwrap();
        let comb = mix.comb();
        prop_assert!(comb.iter().all(|w| *w > 0.0 && *w <= 1.0));
        for target in 0..COPIES {
            let total: f32 = (0..COPIES).map(|source| comb[source * COPIES + target]).sum();
            prop_assert!((total - 1.0).abs() < 1e-5, "copy {target} takes {total}");
        }
    }

    /// Copy `k` of an expansion takes `comb[j][k]` of residual copy `j`: with weights summing to one
    /// per target, identical copies pass through a sublayer that adds nothing.
    #[test]
    fn expansions_keep_identical_copies(
        weights in vec(0.01_f32..1.0, COPIES * COPIES),
        post in vec(0.0_f32..2.0, COPIES),
        copy in vec(-10.0_f32..10.0, DIM),
    ) {
        let mut comb = weights.clone();
        for target in 0..COPIES {
            let total: f32 = (0..COPIES).map(|source| weights[source * COPIES + target]).sum();
            for source in 0..COPIES {
                comb[source * COPIES + target] /= total;
            }
        }
        let mix = mix(&[0.0; COPIES], &post, &comb);
        let mut out = vec![0.0; COPIES * DIM];
        mix.expand(&[0.0; DIM], &copy.repeat(COPIES), &mut out);
        for (got, want) in out.iter().zip(copy.repeat(COPIES)) {
            prop_assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{got} vs {want}");
        }
    }
}

/// Tokens of `dim` floats a copy: their streams, coefficients, sublayer outputs and a norm's
/// weights; whether the outputs are added; and the projection, base and scale of the
/// hyper-connection that mixes the new streams, when one does.
#[derive(Debug)]
struct Expansion {
    dim: usize,
    streams: Vec<f32>,
    coefficients: Vec<f32>,
    outputs: Vec<f32>,
    weight: Vec<f32>,
    added: bool,
    next: Option<(Vec<f32>, Vec<f32>, [f32; 3])>,
}

/// Steps of one token to three blocks' runs of tokens.
fn expansions() -> impl Strategy<Value = Expansion> {
    (
        1_usize..12,
        prop::sample::select(vec![1_usize, 7, 64, 300]),
        any::<bool>(),
    )
        .prop_flat_map(|(tokens, dim, added)| {
            let next = (
                vec(-0.05_f32..0.05, COEFFICIENTS * COPIES * dim),
                vec(-1.0_f32..1.0, COEFFICIENTS),
                [0.0_f32..2.0, 0.0_f32..2.0, 0.0_f32..2.0],
            );
            (
                vec(-10.0_f32..10.0, tokens * COPIES * dim),
                vec(0.01_f32..2.0, tokens * COEFFICIENTS),
                vec(-10.0_f32..10.0, tokens * dim),
                vec(-2.0_f32..2.0, dim),
                prop::option::of(next),
            )
                .prop_map(move |(streams, coefficients, outputs, weight, next)| {
                    Expansion {
                        dim,
                        streams,
                        coefficients,
                        outputs,
                        weight,
                        added,
                        next,
                    }
                })
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// On the GPU each token's streams take its sublayer output as `Mix::expand` adds it, then
    /// collapse and normalize as the host does; the next hyper-connection mixes the new streams
    /// as the host mixes them.
    #[test]
    fn expansions_and_collapses_on_the_gpu_match_the_host(
        architecture in architecture(),case in expansions()) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let Expansion { dim, streams, coefficients, outputs, weight, added, next } = case;
        // Copies may cancel but for their rounding, which a smaller one would blow up to the weights.
        let eps = 1e-2;
        let width = COPIES * dim;
        let mut want_streams = streams.clone();
        let mut want_collapsed = vec![0.0; outputs.len()];
        let mut one = vec![0.0; dim];
        for (token, stream) in want_streams.chunks_exact_mut(width).enumerate() {
            let c = &coefficients[token * COEFFICIENTS..(token + 1) * COEFFICIENTS];
            let mix = mix(&c[..COPIES], &c[COPIES..2 * COPIES], &c[2 * COPIES..]);
            if added {
                let residual = stream.to_vec();
                mix.expand(&outputs[token * dim..(token + 1) * dim], &residual, stream);
            }
            collapse(stream, mix.pre(), &mut one);
            rms_norm(&one, &weight, eps, &mut want_collapsed[token * dim..(token + 1) * dim]);
        }
        let mut gpu_streams = gpu.upload(&streams).unwrap();
        let outputs = gpu.upload(&outputs).unwrap();
        let output = added.then_some(&*outputs);
        let coefficients = gpu.upload(&coefficients).unwrap();
        let weight = gpu.upload(&weight).unwrap();
        let step = Step { kernels, coefficients: &coefficients, weight: &weight, eps };
        let collapsed = match next {
            None => {
                expand_and_collapse(kernels, output, &mut gpu_streams, &coefficients, &weight, eps)
                    .unwrap()
            }
            Some((project, base, scale)) => {
                let bytes = bytes(&project);
                let shape = [width as u64, COEFFICIENTS as u64];
                let project = Matrix::new(NumberFormat::F32, &shape, &bytes).unwrap();
                let project = Weights::Host(Resident::copy(project));
                let mut hyper = HyperConnection::new(project, base, scale, &SIZES, eps);
                let want: Vec<f32> =
                    hyper.mix(&want_streams).into_iter().flat_map(|mix| mix.values).collect();
                onto(hyper.weights_mut(), gpu);
                let (collapsed, mixes, ()) =
                    step.mix_beside(output, &mut gpu_streams, &hyper, false, |_| Ok(())).unwrap();
                assert_close(&gpu.download(&mixes).unwrap(), &want, 1e-4, "mixes");
                collapsed.floats
            }
        };
        assert_close(&gpu.download(&gpu_streams).unwrap(), &want_streams, 1e-5, "streams");
        assert_close(&gpu.download(&collapsed).unwrap(), &want_collapsed, 1e-4, "collapsed");
    }
}

/// Where the bits of `got` first differ from those of `want`, none when they are the same.
fn differs(got: &[f32], want: &[f32]) -> Option<usize> {
    assert_eq!(got.len(), want.len(), "as many values");
    got.iter()
        .zip(want)
        .position(|(got, want)| got.to_bits() != want.to_bits())
}

/// A hyper-connection on [`GPU`] that projects streams of `width` floats by `project`.
fn hyper_on_gpu(
    gpu: &'static Gpu,
    project: &[f32],
    base: Vec<f32>,
    scale: [f32; 3],
    width: usize,
) -> HyperConnection<'static> {
    let shape = [width as u64, COEFFICIENTS as u64];
    let bytes = bytes(project);
    let project = Matrix::new(NumberFormat::F32, &shape, &bytes).unwrap();
    let project = Weights::Host(Resident::copy(project));
    let mut hyper = HyperConnection::new(project, base, scale, &SIZES, 1e-6);
    onto(hyper.weights_mut(), gpu);
    hyper
}

/// Steps of more tokens than one block of the collapsing kernel takes, each with the hyper-connection
/// that mixes its new streams, and the tokens a block takes.
fn projected_steps() -> impl Strategy<Value = (Expansion, usize)> {
    (
        9_usize..40,
        prop::sample::select(vec![7_usize, 64, 300, 320]),
        any::<bool>(),
        1..=RUN,
    )
        .prop_flat_map(|(tokens, dim, added, run)| {
            (
                vec(-10.0_f32..10.0, tokens * COPIES * dim),
                vec(0.01_f32..2.0, tokens * COEFFICIENTS),
                vec(-10.0_f32..10.0, tokens * dim),
                vec(-2.0_f32..2.0, dim),
                vec(-0.05_f32..0.05, COEFFICIENTS * COPIES * dim),
                vec(-1.0_f32..1.0, COEFFICIENTS),
                [0.0_f32..2.0, 0.0_f32..2.0, 0.0_f32..2.0],
            )
                .prop_map(
                    move |(streams, coefficients, outputs, weight, project, base, scale)| {
                        let next = Some((project, base, scale));
                        let step = Expansion {
                            dim,
                            streams,
                            coefficients,
                            outputs,
                            weight,
                            added,
                            next,
                        };
                        (step, run)
                    },
                )
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// The collapsing kernel projects the new streams of a step of many tokens, a block taking
    /// `run` of them: every output has the bits of the step as `Step::mix_beside` takes it and of
    /// each token stepped alone, and the int8 rows are those of the collapse.
    #[test]
    fn many_tokens_project_as_they_collapse(
        architecture in architecture(),(case, run) in projected_steps()) {
        let kernels = KERNELS.of(architecture);
        let gpu = kernels.gpu;
        let Expansion { dim, streams, coefficients, outputs, weight, added, next } = case;
        let (project, base, scale) = next.expect("a next hyper-connection");
        let (eps, tokens) = (1e-6, coefficients.len() / COEFFICIENTS);
        let hyper = hyper_on_gpu(gpu, &project, base, scale, COPIES * dim);
        let up = |values: &[f32]| gpu.upload(values).unwrap();
        let (gpu_outputs, gpu_coefficients, gpu_weight) = (up(&outputs), up(&coefficients), up(&weight));
        let output = added.then_some(&*gpu_outputs);
        let mut whole = up(&streams);
        let step = Step { kernels, coefficients: &gpu_coefficients, weight: &gpu_weight, eps };
        let (collapsed_whole, mixes_whole, ()) =
            step.mix_beside(output, &mut whole, &hyper, false, |_| Ok(())).unwrap();
        let (project, constants) = hyper.on_gpu(kernels);
        let mut inside = up(&streams);
        let (collapsed, parts) = step.parts(output, &mut inside, Some(project), run).unwrap();
        let collapsed = step.finish(&parts, collapsed, dim.is_multiple_of(32)).unwrap();
        let mixes = step.mix(&parts, &hyper, constants).unwrap();
        let down = |values: &Slice<f32>| gpu.download(values).unwrap();
        if let Some(rounded) = &collapsed.rounded {
            let want = gpu.rounded_to_int8(&collapsed.floats, dim).unwrap();
            prop_assert_eq!(gpu.download(rounded).unwrap(), gpu.download(&want).unwrap(), "int8 rows");
        }
        let floats = &collapsed.floats;
        let (inside, collapsed, mixes) = (down(&inside), down(floats), down(&mixes));
        prop_assert_eq!(differs(&inside, &down(&whole)), None, "streams");
        prop_assert_eq!(differs(&collapsed, &down(&collapsed_whole.floats)), None, "collapsed");
        prop_assert_eq!(differs(&mixes, &down(&mixes_whole)), None, "mixes");
        let width = COPIES * dim;
        for token in 0..tokens {
            let mut alone = up(&streams[token * width..(token + 1) * width]);
            let outputs = up(&outputs[token * dim..(token + 1) * dim]);
            let output = added.then_some(&*outputs);
            let coefficients = up(&coefficients[token * COEFFICIENTS..(token + 1) * COEFFICIENTS]);
            let step = Step { coefficients: &coefficients, ..step };
            let (collapsed_alone, mixes_alone, ()) =
                step.mix_beside(output, &mut alone, &hyper, false, |_| Ok(())).unwrap();
            let of = |values: &[f32], each: usize| values[token * each..(token + 1) * each].to_vec();
            let alone = [&down(&alone), &down(&collapsed_alone.floats), &down(&mixes_alone)];
            prop_assert_eq!(differs(&of(&inside, width), alone[0]), None, "streams of {}", token);
            prop_assert_eq!(differs(&of(&collapsed, dim), alone[1]), None, "collapse of {}", token);
            prop_assert_eq!(differs(&of(&mixes, COEFFICIENTS), alone[2]), None, "mixes of {}", token);
        }
    }
}
