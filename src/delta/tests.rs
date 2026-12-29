use super::{
    Chunks, Delta, DeltaRules, DeltaSizes, DeltaState, DeltaSteps, DeltaWeights, OutputGate,
    Projected, SCANNED_BACK,
};
use crate::backend::{DeltaMany, DeltaNet};
use crate::gpu::{
    Forms, Gpu, Way, architecture, each_architecture, gpu_of, own_blackwell, own_with_stand_ins,
};
use crate::products::Written;
use crate::quant::Rounding;
use crate::sequence::fixture::{Only, only};
use crate::sequence::{STEP, Sequence};
use crate::tokens::{Position, TokenCount};
use half::f16;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// A delta net: its sizes, and how it computes the rest.
type Net = (DeltaSizes, DeltaRules);

/// The rules of a net that gates its outputs last.
const GATED_LAST: DeltaRules = DeltaRules {
    gate: OutputGate::Last,
    key_eps: 1e-6,
    eps: 1e-6,
    least_decay: f32::NEG_INFINITY,
};

/// Sizes small enough to read by hand, two value heads to a key head.
const SMALL: Net = (
    DeltaSizes {
        key_dim: 16,
        value_dim: 16,
        key_heads: 2,
        value_heads: 4,
        updates: 1,
        taps: 4,
    },
    GATED_LAST,
);

/// Qwen4-35B-A3B's net.
const MODEL: Net = (
    DeltaSizes {
        key_dim: 128,
        value_dim: 128,
        key_heads: 16,
        value_heads: 32,
        updates: 1,
        taps: 4,
    },
    GATED_LAST,
);

/// The model's head width with few heads, for calls long enough for the chunked form.
const FEW_HEADS: Net = (
    DeltaSizes {
        key_heads: 2,
        value_heads: 4,
        ..MODEL.0
    },
    GATED_LAST,
);

/// Mistral 5's net with few heads, its decays bounded where half of the drawn ones are.
const THRICE: Net = (
    DeltaSizes {
        key_dim: 128,
        value_dim: 64,
        key_heads: 3,
        value_heads: 3,
        updates: 3,
        taps: 4,
    },
    DeltaRules {
        gate: OutputGate::First,
        key_eps: 1e-6,
        eps: 1e-5,
        least_decay: -0.5,
    },
);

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
    fn drawn((sizes, rules): Net, rng: &mut StdRng) -> Self {
        let heads = sizes.value_heads;
        let norms = match rules.gate {
            OutputGate::Last => sizes.value_dim,
            OutputGate::First => sizes.output(),
        };
        Self {
            conv: drawn(sizes.channels() * sizes.taps, 0.5, rng),
            dt: drawn(heads, 1.0, rng),
            a: (0..heads)
                .map(|_| -rng.random_range(-2.0_f32..1.0).exp())
                .collect(),
            norm: (0..norms).map(|_| rng.random_range(0.5..1.5)).collect(),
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
    rules: DeltaRules,
    /// By channel, its last `taps - 1` inputs, oldest first.
    history: Vec<f64>,
    /// By value head, its matrix, a row a key dimension.
    recurrent: Vec<f64>,
}

impl Reference {
    fn new((sizes, rules): Net) -> Self {
        Self {
            sizes,
            rules,
            history: vec![0.0; sizes.channels() * (sizes.taps - 1)],
            recurrent: vec![0.0; sizes.value_heads * sizes.key_dim * sizes.value_dim],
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
            key_dim,
            key_heads,
            updates,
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
        let scale = 1.0 / f64::from(u32::try_from(key_dim).unwrap()).sqrt();
        for (n, head) in h[..(1 + updates) * key_heads * key_dim]
            .chunks_mut(key_dim)
            .enumerate()
        {
            let squares: f64 = head.iter().map(|v| v * v).sum();
            let query = if n < key_heads { scale } else { 1.0 };
            let by = query / (squares + f64::from(self.rules.key_eps)).sqrt();
            for value in head.iter_mut() {
                *value *= by;
            }
        }
        h
    }

    /// Steps 3 to 5 of each value head: the gates, the delta rule's updates and the read, and the
    /// output's norm and gate.
    fn token(
        &mut self,
        weights: &Weights,
        h: &[f64],
        output_gates: &[f32],
        gates: &[f32],
    ) -> Vec<f64> {
        let DeltaSizes {
            key_dim,
            value_dim,
            key_heads,
            value_heads,
            updates,
            ..
        } = self.sizes;
        let mut out = Vec::with_capacity(value_heads * value_dim);
        let (keys, values) = h.split_at((1 + updates) * key_heads * key_dim);
        for head in 0..value_heads {
            let key = head % key_heads;
            let q = &keys[key * key_dim..][..key_dim];
            let decay_in =
                f64::from(gates[updates * value_heads + head]) + f64::from(weights.dt[head]);
            let softplus = if decay_in > 20.0 {
                decay_in
            } else {
                decay_in.exp().ln_1p()
            };
            let log = softplus * f64::from(weights.a[head]);
            let decay = log.max(f64::from(self.rules.least_decay)).exp();
            let matrix = &mut self.recurrent[head * key_dim * value_dim..][..key_dim * value_dim];
            for value in matrix.iter_mut() {
                *value *= decay;
            }
            for u in 0..updates {
                let beta = sigmoid(f64::from(gates[u * value_heads + head]));
                let k = &keys[((1 + u) * key_heads + key) * key_dim..][..key_dim];
                let v = &values[(u * value_heads + head) * value_dim..][..value_dim];
                delta_rule(matrix, beta, k, v);
            }
            let mut read: Vec<f64> = (0..value_dim)
                .map(|j| (0..key_dim).map(|i| matrix[i * value_dim + j] * q[i]).sum())
                .collect();
            let gate = output_gates[head * value_dim..][..value_dim].iter();
            let gate: Vec<f64> = gate.map(|&z| sigmoid(f64::from(z))).collect();
            let norm = match self.rules.gate {
                OutputGate::Last => &weights.norm[..],
                OutputGate::First => {
                    for (j, o) in read.iter_mut().enumerate() {
                        *o *= f64::from(output_gates[head * value_dim + j]) * gate[j];
                    }
                    &weights.norm[head * value_dim..][..value_dim]
                }
            };
            let mean = read.iter().map(|o| o * o).sum::<f64>()
                / f64::from(u32::try_from(value_dim).unwrap());
            let by = 1.0 / (mean + f64::from(self.rules.eps)).sqrt();
            out.extend((0..value_dim).map(|j| {
                let normed = read[j] * by * f64::from(norm[j]);
                match self.rules.gate {
                    OutputGate::Last => normed * gate[j],
                    OutputGate::First => normed,
                }
            }));
        }
        out
    }
}

/// Updates one value head's `matrix`, a row a key dimension, by the delta rule.
fn delta_rule(matrix: &mut [f64], beta: f64, k: &[f64], v: &[f64]) {
    let width = v.len();
    let read = |j: usize| {
        k.iter()
            .zip(matrix[j..].iter().step_by(width))
            .map(|(k, m)| m * k)
    };
    let delta: Vec<f64> = (v.iter().enumerate())
        .map(|(j, v)| (v - read(j).sum::<f64>()) * beta)
        .collect();
    for (row, k) in matrix.chunks_exact_mut(width).zip(k) {
        for (value, delta) in row.iter_mut().zip(&delta) {
            *value += k * delta;
        }
    }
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
            (state, None),
            Forms::FLOATS,
        )
        .unwrap();
    gpu.download(&y.into_floats()).unwrap()
}

/// The matrices of `held`, as the kernels' `matrix_at` lays them, each row by row.
fn row_by_row(sizes: DeltaSizes, held: &[f32]) -> Vec<f32> {
    let DeltaSizes {
        key_dim,
        value_dim,
        updates,
        ..
    } = sizes;
    let place = |(row, column): (usize, usize)| match updates {
        3 => column / 4 * 512 + row % 16 * 32 + row / 16 * 4 + column % 4,
        _ => row * value_dim + column,
    };
    let places = (0..key_dim).flat_map(|row| (0..value_dim).map(move |column| (row, column)));
    let places: Vec<usize> = places.map(place).collect();
    let heads = held.chunks_exact(places.len());
    heads
        .flat_map(|head| places.iter().map(|&at| head[at]))
        .collect()
}

/// Calls of `calls` tokens one after another on each GPU match the reference's outputs and its
/// state after the last.
fn matches_the_reference(net: Net, calls: &[usize], tolerance: Tolerance) {
    let (sizes, rules) = net;
    let mut rng = StdRng::seed_from_u64(7);
    let weights = Weights::drawn(net, &mut rng);
    let tokens = calls.iter().sum();
    let (projected, gates) = inputs(sizes, tokens, &mut rng);
    for gpu in each_architecture() {
        let delta = Delta::new(gpu, sizes, rules).unwrap();
        let on_gpu = weights.on(gpu);
        let mut state = state(&delta);
        let mut reference = Reference::new(net);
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
        let error = normalized_max(&row_by_row(sizes, &recurrent), &reference.recurrent);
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

/// Three updates a token, values half as wide as keys, outputs gated first and decays bounded.
#[test]
fn several_updates_match_the_reference() {
    matches_the_reference(THRICE, &[1, 2, 5, 1], SINGLE);
}

/// Calls in chunks, each with a part chunk last, around a token alone: the history passes between
/// the two forms.
#[test]
fn chunked_calls_match_the_reference() {
    matches_the_reference(FEW_HEADS, &[60, 1, 30], HALVES);
    matches_the_reference(THRICE, &[60, 1, 30], HALVES);
}

/// Value heads split over blocks give the bits of whole ones, call after call: the outputs in f32 and in
/// f16, the history and the matrices.
#[test]
fn split_heads_give_the_bits_of_whole_ones() {
    let several = DeltaSizes {
        key_heads: 2,
        value_heads: 6,
        ..MODEL.0
    };
    for (net, sizes, rules) in [
        (DeltaNet::Once, several, MODEL.1),
        (DeltaNet::Thrice, THRICE.0, THRICE.1),
    ] {
        let calls = [70, 1, 40, 33];
        let mut rng = StdRng::seed_from_u64(5);
        let weights = Weights::drawn((sizes, rules), &mut rng);
        let (projected, gates) = inputs(sizes, calls.iter().sum(), &mut rng);
        for gpu in each_architecture() {
            let DeltaMany::Chunks(form) = gpu.backend().delta_many(net) else {
                continue;
            };
            let on_gpu = weights.on(gpu);
            let ran = |split, reads| {
                let mut delta = Delta::new(gpu, sizes, rules).unwrap();
                delta.chunks = Some(Chunks::by(gpu, sizes, &form, split).unwrap());
                let mut state = state(&delta);
                let held = &mut state.parts_mut().held;
                let mut at = 0;
                let outputs = calls.map(|tokens| {
                    let up = |values: &[f32], width: usize| {
                        let rows = at * width..(at + tokens) * width;
                        gpu.upload(&values[rows]).unwrap()
                    };
                    let (projected, gates) =
                        (up(&projected, sizes.projected()), up(&gates, sizes.gates()));
                    at += tokens;
                    let rows = Projected::Together(&projected);
                    let held = (&mut *held, None);
                    let y = delta.forward(&on_gpu, rows, &gates, tokens, held, reads);
                    match y.unwrap() {
                        Written::Halves(y) => {
                            let y = gpu.download(&y).unwrap();
                            y.into_iter().map(|v| u32::from(v.to_bits())).collect()
                        }
                        y => bits(&gpu.download(&y.into_floats()).unwrap()),
                    }
                });
                let held = [held.history.on_gpu(), held.recurrent.on_gpu()]
                    .map(|part| bits(&gpu.download(part).unwrap()));
                (outputs, held)
            };
            for reads in [Forms::FLOATS, Forms::HALVES] {
                let same = ran(true, reads) == ran(false, reads);
                assert!(same, "{:?} {sizes:?} {reads:?}", gpu.architecture());
            }
        }
    }
}

/// Projections in rows of their own give the bits of those in one row, to the outputs and to the
/// state, a token at a time and in chunks.
#[test]
fn projections_apart_give_the_same_bits() {
    for (net, tokens) in [
        (SMALL, 5),
        (MODEL, 1),
        (FEW_HEADS, 60),
        (THRICE, 5),
        (THRICE, 60),
    ] {
        let (sizes, rules) = net;
        let mut rng = StdRng::seed_from_u64(11);
        let weights = Weights::drawn(net, &mut rng);
        let (projected, gates) = inputs(sizes, tokens, &mut rng);
        let part = |from: usize, width: usize| -> Vec<f32> {
            let rows = projected.chunks_exact(sizes.projected());
            rows.flat_map(|row| &row[from..from + width])
                .copied()
                .collect()
        };
        let [queries, keys, values] = sizes.kinds();
        let channels = part(0, sizes.channels());
        let outputs = part(sizes.channels(), sizes.output());
        let kinds = [
            part(0, queries),
            part(queries, keys),
            part(queries + keys, values),
        ];
        for gpu in each_architecture() {
            let delta = Delta::new(gpu, sizes, rules).unwrap();
            let on_gpu = weights.on(gpu);
            let [projected, channels, outputs, gates] =
                [&projected, &channels, &outputs, &gates].map(|rows| gpu.upload(rows).unwrap());
            let [q, k, v] = kinds.each_ref().map(|rows| gpu.upload(rows).unwrap());
            let ran = |projected| {
                let mut state = state(&delta);
                let held = &mut state.parts_mut().held;
                let y = delta
                    .forward(
                        &on_gpu,
                        projected,
                        &gates,
                        tokens,
                        (held, None),
                        Forms::FLOATS,
                    )
                    .unwrap();
                [
                    y.tokens().floats().unwrap(),
                    held.history.on_gpu(),
                    held.recurrent.on_gpu(),
                ]
                .map(|values| bits(&gpu.download(values).unwrap()))
            };
            let together = ran(Projected::Together(&projected));
            for apart in [
                Projected::Apart([&channels, &outputs]),
                Projected::Each([&q, &k, &v, &outputs]),
            ] {
                assert!(ran(apart) == together, "{sizes:?}");
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Outputs given in int8 too are those of a rounding of their own, byte for byte, and leave the
    /// outputs and the state at the same bits; a net whose heads share groups gives none.
    #[test]
    fn rows_given_equal_a_rounding_of_their_own(
        architecture in architecture(),
        net in prop::sample::select([SMALL, MODEL, THRICE].as_slice()),
        tokens in 1..=STEP,
        seed: u64,
    ) {
        let (sizes, rules) = net;
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = Weights::drawn(net, &mut rng);
        let (projected, gates) = inputs(sizes, tokens, &mut rng);
        let gpu = gpu_of(architecture);
        let delta = Delta::new(gpu, sizes, rules).unwrap();
        let on_gpu = weights.on(gpu);
        let (projected, gates) = (gpu.upload(&projected).unwrap(), gpu.upload(&gates).unwrap());
        let ran = |reads| {
            let mut state = state(&delta);
            let held = &mut state.parts_mut().held;
            let rows = Projected::Together(&projected);
            let y = delta.forward(&on_gpu, rows, &gates, tokens, (&mut *held, None), reads).unwrap();
            let kept = [y.tokens().floats().unwrap(), held.history.on_gpu(), held.recurrent.on_gpu()]
                .map(|values| bits(&gpu.download(values).unwrap()));
            (y, kept)
        };
        let ((_, want), (y, got)) = (ran(Forms::FLOATS), ran(Forms::int8(Rounding::Plain)));
        prop_assert!(got == want, "{:?}", sizes);
        prop_assert!(rounded_as_on_its_own(gpu, sizes, &y), "{:?}", sizes);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// A cluster of blocks to each value head gives the bits of a block to each: the outputs, their int8 rows, the
    /// history and the matrices, whether calls keep their steps and the next one takes them back or not.
    #[test]
    fn a_cluster_steps_as_a_block_does(
        net in prop::sample::select([MODEL, THRICE].as_slice()),
        calls in prop::collection::vec((1..=STEP, 1..=SCANNED_BACK.0 as usize), 1..4),
        (keeps, rounds) in any::<(bool, bool)>(),
        seed: u64,
    ) {
        let Some(gpu) = own_blackwell() else { return Ok(()) };
        let (sizes, rules) = net;
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = Weights::drawn(net, &mut rng);
        let (projected, gates) = inputs(sizes, calls.len() * STEP + 1, &mut rng);
        let on_gpu = weights.on(gpu);
        let reads = if rounds { Forms::int8(Rounding::Plain) } else { Forms::FLOATS };
        let ran = |way| {
            let mut delta = Delta::new(gpu, sizes, rules).unwrap();
            delta.scans_back = SCANNED_BACK;
            if way == Way::Spread {
                delta.scan_in_cluster = None;
            }
            assert_eq!(delta.begun(STEP), way);
            let (mut state, mut steps) = (state(&delta), delta.steps(STEP).unwrap());
            let mut at = 0;
            let mut outputs = Vec::new();
            for &(tokens, kept) in calls.iter().chain(&[(1, 1)]) {
                let up = |values: &[f32], width: usize| {
                    gpu.upload(&values[at * width..(at + tokens) * width]).unwrap()
                };
                let (projected, gates) = (up(&projected, sizes.projected()), up(&gates, sizes.gates()));
                let held = (&mut state.parts_mut().held, keeps.then_some(&mut steps));
                let rows = Projected::Together(&projected);
                let y = delta.forward(&on_gpu, rows, &gates, tokens, held, reads).unwrap();
                assert!(!rounds || rounded_as_on_its_own(gpu, sizes, &y), "{sizes:?}");
                outputs.push(bits(&gpu.download(y.tokens().floats().unwrap()).unwrap()));
                let kept = if keeps { kept.min(tokens) } else { tokens };
                if kept < tokens {
                    let held = &mut state.parts_mut().held;
                    delta.go_back([(&mut steps, held)], TokenCount::of(kept)).unwrap();
                }
                at += kept;
            }
            let held = &state.parts().held;
            let held = [held.history.on_gpu(), held.recurrent.on_gpu()];
            (outputs, held.map(|part| bits(&gpu.download(part).unwrap())))
        };
        prop_assert!(ran(Way::InCluster) == ran(Way::Spread), "{:?}", sizes);
    }
}

/// Outputs that a call of many tokens writes in f16 are its floats rounded, and leave the history and the
/// matrices at the same bits; a GPU that runs them a token at a time gives floats.
#[test]
fn halves_written_are_the_floats_rounded() {
    let mut rng = StdRng::seed_from_u64(9);
    for (sizes, rules) in [MODEL, THRICE] {
        let tokens = 70;
        let weights = Weights::drawn((sizes, rules), &mut rng);
        let (projected, gates) = inputs(sizes, tokens, &mut rng);
        for gpu in each_architecture() {
            let delta = Delta::new(gpu, sizes, rules).unwrap();
            let on_gpu = weights.on(gpu);
            let [projected, gates] = [&projected, &gates].map(|rows| gpu.upload(rows).unwrap());
            let ran = |reads| {
                let mut state = state(&delta);
                let held = &mut state.parts_mut().held;
                let rows = Projected::Together(&projected);
                let y = delta
                    .forward(&on_gpu, rows, &gates, tokens, (&mut *held, None), reads)
                    .unwrap();
                let kept = [held.history.on_gpu(), held.recurrent.on_gpu()]
                    .map(|part| bits(&gpu.download(part).unwrap()));
                (y, kept)
            };
            let ((floats, want), (halves, got)) = (ran(Forms::FLOATS), ran(Forms::HALVES));
            let floats = gpu.download(&floats.into_floats()).unwrap();
            match (&halves, &delta.chunks) {
                (Written::Halves(halves), _) => {
                    let rounded: Vec<_> = floats.into_iter().map(f16::from_f32).collect();
                    assert!(gpu.download(halves).unwrap() == rounded, "{sizes:?}");
                }
                (_, None) => {}
                _ => panic!("outputs in f16"),
            }
            assert!(got == want, "{sizes:?}");
        }
    }
}

/// Whether the int8 rows of `y` are those of a rounding of its own, or left out where heads share
/// groups.
fn rounded_as_on_its_own(gpu: &Gpu, sizes: DeltaSizes, y: &Written) -> bool {
    match y {
        Written::Rounded(floats, rows) => {
            let own = gpu.rounded_to_int8(floats, sizes.output()).unwrap();
            gpu.download(rows).unwrap() == gpu.download(&own).unwrap()
        }
        _ => sizes.value_dim < 32,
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
    fn one_call_equals_two(
        net in prop::sample::select([SMALL, THRICE].as_slice()),
        tokens in 2_usize..12,
        split in 1_usize..11,
        seed: u64,
    ) {
        let split = split.min(tokens - 1);
        let (sizes, rules) = net;
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = Weights::drawn(net, &mut rng);
        let (projected, gates) = inputs(sizes, tokens, &mut rng);
        let inputs = (projected.as_slice(), gates.as_slice());
        for gpu in each_architecture() {
            let delta = Delta::new(gpu, sizes, rules).unwrap();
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

    /// Calls that keep their steps and round their outputs hold the bits of those that do neither, and
    /// taken back to their first `kept` tokens, all layers at once, those of calls of these alone,
    /// call after call.
    #[test]
    fn calls_taken_back_equal_shorter_calls(
        net in prop::sample::select([SMALL, MODEL, THRICE].as_slice()),
        layers in 1_usize..=3,
        tokens in 2..=STEP,
        kept in 1..=STEP,
        seed: u64,
    ) {
        let kept = kept.min(tokens);
        let (sizes, rules) = net;
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = Weights::drawn(net, &mut rng);
        let inputs: Vec<_> = (0..layers)
            .map(|_| inputs(sizes, 1 + 2 * tokens + 2, &mut rng))
            .collect();
        // GPUs of the test's own, as their queues go unsynced while layers are taken back.
        for gpu in own_with_stand_ins() {
            let gpu = &*gpu;
            let delta = Delta::new(gpu, sizes, rules).unwrap();
            let on_gpu = weights.on(gpu);
            let run = |layer: usize, tokens, state: &mut State| {
                let (projected, gates) = &inputs[layer];
                forward(&delta, &on_gpu, (projected, gates), tokens, state)
            };
            let held = |state: &State| {
                let DeltaState { history, recurrent } = &state.parts().held;
                [history, recurrent].map(|part| bits(&gpu.download(part.on_gpu()).unwrap()))
            };
            let begun = || -> Vec<State> {
                let begin = |layer| {
                    let mut state = state(&delta);
                    run(layer, 0..1, &mut state);
                    state
                };
                (0..layers).map(begin).collect()
            };
            let (mut short, mut back) = (begun(), begun());
            let mut steps: Vec<_> = (0..layers).map(|_| delta.steps(STEP).unwrap()).collect();
            let mut at = 1;
            for _ in 0..2 {
                for (layer, (state, steps)) in back.iter_mut().zip(&mut steps).enumerate() {
                    let alone = run(layer, at..at + kept, &mut short[layer]);
                    let (projected, gates) = &inputs[layer];
                    let up = |values: &[f32], width: usize| {
                        gpu.upload(&values[at * width..(at + tokens) * width]).unwrap()
                    };
                    let (projected, gates) =
                        (up(projected, sizes.projected()), up(gates, sizes.gates()));
                    let (projected, held) = (
                        Projected::Together(&projected),
                        (&mut state.parts_mut().held, Some(steps)),
                    );
                    let y = delta
                        .forward(&on_gpu, projected, &gates, tokens, held, Forms::int8(Rounding::Plain))
                        .unwrap();
                    prop_assert!(rounded_as_on_its_own(gpu, sizes, &y), "{:?}", sizes);
                    let outputs = gpu.download(&y.into_floats()).unwrap();
                    prop_assert_eq!(bits(&outputs[..kept * sizes.output()]), bits(&alone));
                }
                if kept < tokens {
                    let states = back.iter_mut().map(|state| &mut state.parts_mut().held);
                    delta.take_back(steps.iter().zip(states), kept).unwrap();
                }
                for (back, short) in back.iter().zip(&short) {
                    prop_assert_eq!(held(back), held(short));
                }
                at += kept;
            }
            for (layer, (back, short)) in back.iter_mut().zip(&mut short).enumerate() {
                let [on_back, on_short] = [back, short].map(|state| run(layer, at..at + 2, state));
                prop_assert_eq!(bits(&on_back), bits(&on_short));
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Calls taken back to their first tokens, by the next call or before it, hold the bits of calls of
    /// those tokens alone, wherever a GPU draws the line and whatever count of tokens the next has.
    #[test]
    fn the_next_call_takes_the_last_one_back(
        net in prop::sample::select([SMALL, MODEL, THRICE].as_slice()),
        room in prop::sample::select([8, STEP].as_slice()),
        scans_back in 0..=SCANNED_BACK.0,
        calls in prop::collection::vec((1..=STEP, 1..=STEP, any::<bool>()), 1..4),
        last in prop_oneof![1..=STEP, 24_usize..40],
        seed: u64,
    ) {
        let (sizes, rules) = net;
        let mut rng = StdRng::seed_from_u64(seed);
        let weights = Weights::drawn(net, &mut rng);
        let (projected, gates) = inputs(sizes, 3 * STEP + 40, &mut rng);
        // GPUs of the test's own, as their queues go unsynced while states are taken back.
        for gpu in own_with_stand_ins() {
            let gpu = &*gpu;
            let mut delta = Delta::new(gpu, sizes, rules).unwrap();
            delta.scans_back = TokenCount(scans_back);
            let on_gpu = weights.on(gpu);
            let mut steps = delta.steps(room).unwrap();
            let (mut back, mut short) = (state(&delta), state(&delta));
            let ran = |tokens: std::ops::Range<usize>, state: &mut State, steps: Option<&mut DeltaSteps>| {
                let up = |values: &[f32], width: usize| {
                    gpu.upload(&values[tokens.start * width..tokens.end * width]).unwrap()
                };
                let (projected, gates) = (up(&projected, sizes.projected()), up(&gates, sizes.gates()));
                let held = (&mut state.parts_mut().held, steps);
                let rows = Projected::Together(&projected);
                let y = delta.forward(&on_gpu, rows, &gates, tokens.len(), held, Forms::int8(Rounding::Plain)).unwrap();
                assert!(tokens.len() > STEP || rounded_as_on_its_own(gpu, sizes, &y), "{sizes:?}");
                bits(&gpu.download(&y.into_floats()).unwrap())
            };
            let held = |state: &State| {
                let held = &state.parts().held;
                [&held.history, &held.recurrent].map(|part| bits(&gpu.download(part.on_gpu()).unwrap()))
            };
            let mut at = 0;
            for &(tokens, kept, settles) in &calls {
                let tokens = tokens.min(room);
                let kept = kept.min(tokens);
                let all = ran(at..at + tokens, &mut back, steps.for_call(tokens > 1));
                let alone = ran(at..at + kept, &mut short, None);
                prop_assert!(all[..alone.len()] == alone, "a call from {}", at);
                if kept < tokens {
                    delta.go_back([(&mut steps, &mut back.parts_mut().held)], TokenCount::of(kept)).unwrap();
                }
                if settles {
                    delta.settle([(&mut steps, &mut back.parts_mut().held)]).unwrap();
                    prop_assert!(held(&back) == held(&short), "states after {}", at + kept);
                }
                at += kept;
            }
            let all = ran(at..at + last, &mut back, steps.for_call(false));
            let alone = ran(at..at + last, &mut short, None);
            prop_assert!(all == alone, "the last call");
            prop_assert!(held(&back) == held(&short), "states after the last call");
        }
    }
}
