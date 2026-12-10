use super::{HyperConnection, Mix, collapse};
use crate::deepseek41::config::Hyper;
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::deepseek41::load::{Loader, Sublayer};
use crate::gguf::GgmlType;
use crate::matrix::{Matrix, Resident};
use crate::weights::{Weights, read_in};
use proptest::collection::vec;
use proptest::prelude::*;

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

/// A zero stream mixes by the base alone, and a closed `pre` gate still weighs its copy by `eps`.
#[test]
fn a_zero_stream_mixes_by_the_base_alone() {
    let steps = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
    let weights: Vec<f32> = steps.into_iter().cycle().take(24 * COPIES * DIM).collect();
    let bytes = bytes(&weights);
    let project = Matrix::new(GgmlType::F32, &[(COPIES * DIM) as u64, 24], &bytes).unwrap();
    let base = [vec![-1000.0; COPIES], vec![0.0; 20]].concat();
    let hyper = HyperConnection::new(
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
        let project = Matrix::new(GgmlType::F32, &[(COPIES * DIM) as u64, 24], &bytes).unwrap();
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
