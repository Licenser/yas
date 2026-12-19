use super::{Delta, DeltaSizes, DeltaState, DeltaWeights, Projected};
use crate::gpu::{Gpu, architecture, each_architecture, gpu_of};
use crate::sequence::fixture::{Only, only};
use crate::sequence::{STEP, Sequence};
use crate::tokens::Position;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const EPS: f32 = 1e-6;

/// Sizes small enough to read by hand, two value heads to a key head.
const SMALL: DeltaSizes = DeltaSizes {
    head_dim: 16,
    key_heads: 2,
    value_heads: 4,
    taps: 4,
};

/// Qwen4-35B-A3B's sizes.
const MODEL: DeltaSizes = DeltaSizes {
    head_dim: 128,
    key_heads: 16,
    value_heads: 32,
    taps: 4,
};

/// The model's head width with few heads, for calls long enough for the chunked form.
const FEW_HEADS: DeltaSizes = DeltaSizes {
    key_heads: 2,
    value_heads: 4,
    ..MODEL
};

/// The largest normalized error allowed in the outputs and in the state.
#[derive(Clone, Copy)]
struct Tolerance {
    output: f64,
    state: f64,
}

/// For work in f32.
const SINGLE: Tolerance = Tolerance {
    output: 1e-5,
    state: 1e-5,
};

/// For f16 products on the tensor cores.
const HALVES: Tolerance = Tolerance {
    output: 2e-3,
    state: 1e-4,
};

/// A layer's weights in memory.
struct Weights {
    conv: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
}

impl Weights {
    fn drawn(sizes: DeltaSizes, rng: &mut StdRng) -> Self {
        let heads = sizes.value_heads;
        Self {
            conv: drawn(sizes.channels() * sizes.taps, 0.5, rng),
            dt: drawn(heads, 1.0, rng),
            a: (0..heads)
                .map(|_| -rng.random_range(-2.0_f32..1.0).exp())
                .collect(),
            norm: (0..sizes.head_dim)
                .map(|_| rng.random_range(0.5..1.5))
                .collect(),
        }
    }

    fn on(&self, gpu: &Gpu) -> DeltaWeights {
        DeltaWeights {
            conv: gpu.upload(&self.conv).unwrap(),
            dt: gpu.upload(&self.dt).unwrap(),
            a: gpu.upload(&self.a).unwrap(),
            norm: gpu.upload(&self.norm).unwrap(),
        }
    }
}

/// `len` values drawn evenly from `-bound..bound`.
fn drawn(len: usize, bound: f32, rng: &mut StdRng) -> Vec<f32> {
    (0..len).map(|_| rng.random_range(-bound..bound)).collect()
}

/// `tokens` tokens' projections and gates.
fn inputs(sizes: DeltaSizes, tokens: usize, rng: &mut StdRng) -> (Vec<f32>, Vec<f32>) {
    let projected = drawn(tokens * sizes.projected(), 2.0, rng);
    let gates = drawn(tokens * sizes.gates(), 4.0, rng);
    (projected, gates)
}

/// A sequence's state in f64 and the layer's five steps in plain loops, a token at a time.
struct Reference {
    sizes: DeltaSizes,
    /// By channel, its last `taps - 1` inputs, oldest first.
    history: Vec<f64>,
    /// By value head, its matrix, a row a key dimension.
    recurrent: Vec<f64>,
}

impl Reference {
    fn new(sizes: DeltaSizes) -> Self {
        let dim = sizes.head_dim;
        Self {
            sizes,
            history: vec![0.0; sizes.channels() * (sizes.taps - 1)],
            recurrent: vec![0.0; sizes.value_heads * dim * dim],
        }
    }

    /// The outputs of the tokens of `projected` and `gates`, a row a token.
    fn forward(&mut self, weights: &Weights, projected: &[f32], gates: &[f32]) -> Vec<f64> {
        let sizes = self.sizes;
        let tokens = gates.len() / sizes.gates();
        let mut y = Vec::with_capacity(tokens * sizes.output());
        for t in 0..tokens {
            let row = &projected[t * sizes.projected()..][..sizes.projected()];
            let gates = &gates[t * sizes.gates()..][..sizes.gates()];
            let h = self.convolved(weights, row);
            y.extend(self.token(weights, &h, &row[sizes.channels()..], gates));
        }
        y
    }

    /// Step 1, then step 2: the token's channels convolved with the history, and its query and key
    /// heads normalized.
    fn convolved(&mut self, weights: &Weights, row: &[f32]) -> Vec<f64> {
        let DeltaSizes {
            head_dim,
            key_heads,
            taps,
            ..
        } = self.sizes;
        let held = taps - 1;
        let mut h = Vec::with_capacity(self.sizes.channels());
        for (c, &x) in row[..self.sizes.channels()].iter().enumerate() {
            let x = f64::from(x);
            let history = &mut self.history[c * held..][..held];
            let taps = &weights.conv[c * taps..][..taps];
            let earlier: f64 = history
                .iter()
                .zip(taps)
                .map(|(v, &w)| v * f64::from(w))
                .sum();
            let sum = earlier + x * f64::from(taps[held]);
            h.push(sum / (1.0 + (-sum).exp()));
            history.rotate_left(1);
            history[held - 1] = x;
        }
        let scale = 1.0 / f64::from(u32::try_from(head_dim).unwrap()).sqrt();
        for (n, head) in h[..2 * key_heads * head_dim]
            .chunks_mut(head_dim)
            .enumerate()
        {
            let squares: f64 = head.iter().map(|v| v * v).sum();
            let query = if n < key_heads { scale } else { 1.0 };
            let by = query / (squares + f64::from(EPS)).sqrt();
            for value in head.iter_mut() {
                *value *= by;
            }
        }
        h
    }

    /// Steps 3 to 5 of each value head: the gates, the delta rule's update and the read, and the
    /// output's norm and gate.
    fn token(
        &mut self,
        weights: &Weights,
        h: &[f64],
        output_gates: &[f32],
        gates: &[f32],
    ) -> Vec<f64> {
        let DeltaSizes {
            head_dim: dim,
            key_heads,
            value_heads,
            ..
        } = self.sizes;
        let mut out = Vec::with_capacity(value_heads * dim);
        for head in 0..value_heads {
            let key = head % key_heads;
            let q = &h[key * dim..][..dim];
            let k = &h[(key_heads + key) * dim..][..dim];
            let v = &h[(2 * key_heads + head) * dim..][..dim];
            let beta = sigmoid(f64::from(gates[head]));
            let decay_in = f64::from(gates[value_heads + head]) + f64::from(weights.dt[head]);
            let softplus = if decay_in > 20.0 {
                decay_in
            } else {
                decay_in.exp().ln_1p()
            };
            let decay = (softplus * f64::from(weights.a[head])).exp();
            let matrix = &mut self.recurrent[head * dim * dim..][..dim * dim];
            let read = delta_rule(matrix, decay, beta, (q, k, v));
            let squares: f64 = read.iter().map(|o| o * o).sum();
            let by =
                1.0 / (squares / f64::from(u32::try_from(dim).unwrap()) + f64::from(EPS)).sqrt();
            let gate = &output_gates[head * dim..][..dim];
            out.extend(
                (0..dim).map(|j| {
                    read[j] * by * f64::from(weights.norm[j]) * sigmoid(f64::from(gate[j]))
                }),
            );
        }
        out
    }
}

/// Step 4 on one value head's `matrix`, a row a key dimension: decays it, updates it by the delta
/// rule, and reads it with the query.
fn delta_rule(
    matrix: &mut [f64],
    decay: f64,
    beta: f64,
    (q, k, v): (&[f64], &[f64], &[f64]),
) -> Vec<f64> {
    let dim = q.len();
    for value in matrix.iter_mut() {
        *value *= decay;
    }
    let delta: Vec<f64> = (0..dim)
        .map(|j| (v[j] - (0..dim).map(|i| matrix[i * dim + j] * k[i]).sum::<f64>()) * beta)
        .collect();
    for i in 0..dim {
        for j in 0..dim {
            matrix[i * dim + j] += k[i] * delta[j];
        }
    }
    (0..dim)
        .map(|j| (0..dim).map(|i| matrix[i * dim + j] * q[i]).sum())
        .collect()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The largest difference from `want`, relative to `want`'s largest magnitude.
fn normalized_max(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "as many values");
    let most = want.iter().fold(0.0_f64, |most, w| most.max(w.abs()));
    let worst = got.iter().zip(want).fold(0.0_f64, |worst, (&g, w)| {
        worst.max((f64::from(g) - w).abs())
    });
    worst / most
}

/// A sequence of one delta net.
type State = Sequence<Only<DeltaState>>;

/// The state of `delta` before the first token, on its GPU.
fn state(delta: &Delta) -> State {
    let mut state = only(delta.state(), DeltaState::walk);
    state.make_room(Some(delta.gpu), Position(1)).unwrap();
    state
}

/// The outputs of `tokens` tokens of `projected` and `gates` from `from` on, on the GPU.
fn forward(
    delta: &Delta,
    weights: &DeltaWeights,
    (projected, gates): (&[f32], &[f32]),
    tokens: std::ops::Range<usize>,
    state: &mut State,
) -> Vec<f32> {
    let state = &mut state.parts_mut().held;
    let gpu = delta.gpu;
    let sizes = delta.sizes;
    let projected = &projected[tokens.start * sizes.projected()..tokens.end * sizes.projected()];
    let gates = &gates[tokens.start * sizes.gates()..tokens.end * sizes.gates()];
    let (projected, gates) = (gpu.upload(projected).unwrap(), gpu.upload(gates).unwrap());
    let y = delta
        .forward(
            weights,
            Projected::Together(&projected),
            &gates,
            tokens.len(),
            state,
            None,
        )
        .unwrap();
    gpu.download(&y).unwrap()
}

/// Calls of `calls` tokens one after another on each GPU match the reference's outputs and its
/// state after the last.
fn matches_the_reference(sizes: DeltaSizes, calls: &[usize], tolerance: Tolerance) {
    let mut rng = StdRng::seed_from_u64(7);
    let weights = Weights::drawn(sizes, &mut rng);
    let tokens = calls.iter().sum();
    let (projected, gates) = inputs(sizes, tokens, &mut rng);
    for gpu in each_architecture() {
        let delta = Delta::new(gpu, sizes, EPS).unwrap();
        let on_gpu = weights.on(gpu);
        let mut state = state(&delta);
        let mut reference = Reference::new(sizes);
        let mut from = 0;
        for &call in calls {
            let range = from..from + call;
            let got = forward(
                &delta,
                &on_gpu,
                (&projected, &gates),
                range.clone(),
                &mut state,
            );
            let want = reference.forward(
                &weights,
                &projected[range.start * sizes.projected()..range.end * sizes.projected()],
                &gates[range.start * sizes.gates()..range.end * sizes.gates()],
            );
            let error = normalized_max(&got, &want);
            assert!(
                error < tolerance.output,
                "{:?} {sizes:?}, {call} tokens from {from}: {error}",
                gpu.architecture()
            );
            from = range.end;
        }
        let recurrent = gpu.download(state.parts().held.recurrent.on_gpu()).unwrap();
        let error = normalized_max(&recurrent, &reference.recurrent);
        assert!(
            error < tolerance.state,
            "{:?} {sizes:?} state: {error}",
            gpu.architecture()
        );
    }
}

/// A first token from a zero history, fewer tokens than the history holds, then more.
#[test]
fn small_heads_match_the_reference() {
    matches_the_reference(SMALL, &[1, 2, 5, 1], SINGLE);
}

#[test]
fn model_heads_match_the_reference() {
    matches_the_reference(MODEL, &[1, 2, 5, 1], SINGLE);
}

/// Calls in chunks, each with a part chunk last, around a token alone: the history passes between
/// the two forms.
#[test]
fn chunked_calls_match_the_reference() {
    matches_the_reference(FEW_HEADS, &[60, 1, 30], HALVES);
}

/// The output's gates in rows of their own give the bits of those behind the channels, to the
/// outputs and to the state, a token at a time and in chunks.
#[test]
fn output_gates_apart_give_the_same_bits() {
    for (sizes, tokens) in [(SMALL, 5), (MODEL, 1), (FEW_HEADS, 60)] {
        let mut rng = StdRng::seed_from_u64(11);
        let weights = Weights::drawn(sizes, &mut rng);
        let (projected, gates) = inputs(sizes, tokens, &mut rng);
        let rows = || projected.chunks_exact(sizes.projected());
        let channels: Vec<f32> = rows()
            .flat_map(|row| &row[..sizes.channels()])
            .copied()
            .collect();
        let outputs: Vec<f32> = rows()
            .flat_map(|row| &row[sizes.channels()..])
            .copied()
            .collect();
        for gpu in each_architecture() {
            let delta = Delta::new(gpu, sizes, EPS).unwrap();
            let on_gpu = weights.on(gpu);
            let [projected, channels, outputs, gates] =
                [&projected, &channels, &outputs, &gates].map(|rows| gpu.upload(rows).unwrap());
            let ran = |projected| {
                let mut state = state(&delta);
                let held = &mut state.parts_mut().held;
                let y = delta
                    .forward(&on_gpu, projected, &gates, tokens, held, None)
                    .unwrap();
                [&y, held.history.on_gpu(), held.recurrent.on_gpu()]
                    .map(|values| bits(&gpu.download(values).unwrap()))
            };
            let together = ran(Projected::Together(&projected));
            assert!(
                ran(Projected::Apart([&channels, &outputs])) == together,
                "{sizes:?}"
            );
        }
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// A call's tokens give the same outputs and state as the same tokens split into two calls:
    /// each token's work depends on the state it finds, not on the call it comes in.
    #[test]
    fn one_call_equals_two(tokens in 2_usize..12, split in 1_usize..11, seed: u64) {
        let split = split.min(tokens - 1);
        let sizes = SMALL;
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = Weights::drawn(sizes, &mut rng);
        let (projected, gates) = inputs(sizes, tokens, &mut rng);
        let inputs = (projected.as_slice(), gates.as_slice());
        for gpu in each_architecture() {
            let delta = Delta::new(gpu, sizes, EPS).unwrap();
            let on_gpu = weights.on(gpu);
            let mut once = state(&delta);
            let whole = forward(&delta, &on_gpu, inputs, 0..tokens, &mut once);
            let mut twice = state(&delta);
            let mut parts = forward(&delta, &on_gpu, inputs, 0..split, &mut twice);
            parts.extend(forward(&delta, &on_gpu, inputs, split..tokens, &mut twice));
            prop_assert_eq!(bits(&whole), bits(&parts));
            let states = [&once, &twice].map(|state| bits(&gpu.download(state.parts().held.recurrent.on_gpu()).unwrap()));
            prop_assert_eq!(&states[0], &states[1]);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// Calls that keep their steps hold the bits of those that do not, and taken back to their first
    /// `kept` tokens those of calls of these alone, call after call.
    #[test]
    fn calls_taken_back_equal_shorter_calls(
        architecture in architecture(),
        sizes in prop::sample::select([SMALL, MODEL].as_slice()),
        tokens in 2..=STEP,
        kept in 1..=STEP,
        seed: u64,
    ) {
        let kept = kept.min(tokens);
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = Weights::drawn(sizes, &mut rng);
        let (projected, gates) = inputs(sizes, 1 + 2 * tokens + 2, &mut rng);
        let inputs = (projected.as_slice(), gates.as_slice());
        let gpu = gpu_of(architecture);
        let delta = Delta::new(gpu, sizes, EPS).unwrap();
        let on_gpu = weights.on(gpu);
        let mut short = state(&delta);
        forward(&delta, &on_gpu, inputs, 0..1, &mut short);
        let mut back = state(&delta);
        forward(&delta, &on_gpu, inputs, 0..1, &mut back);
        let held = |state: &State| {
            let DeltaState { history, recurrent } = &state.parts().held;
            [history, recurrent].map(|part| bits(&gpu.download(part.on_gpu()).unwrap()))
        };

        let mut steps = delta.steps(STEP).unwrap();
        let mut at = 1;
        for _ in 0..2 {
            forward(&delta, &on_gpu, inputs, at..at + kept, &mut short);
            let up = |values: &[f32], width: usize| {
                gpu.upload(&values[at * width..(at + tokens) * width]).unwrap()
            };
            let (projected, gates) = (up(&projected, sizes.projected()), up(&gates, sizes.gates()));
            delta.forward(&on_gpu, Projected::Together(&projected), &gates, tokens, &mut back.parts_mut().held, Some(&mut steps)).unwrap();
            if kept < tokens {
                delta.take_back(&steps, kept, &mut back.parts_mut().held).unwrap();
            }
            prop_assert_eq!(held(&back), held(&short));
            at += kept;
        }
        let on_back = forward(&delta, &on_gpu, inputs, at..at + 2, &mut back);
        let on_short = forward(&delta, &on_gpu, inputs, at..at + 2, &mut short);
        prop_assert_eq!(bits(&on_back), bits(&on_short));
    }
}
