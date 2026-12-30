use super::Gate;
use crate::fixture::{assert_close, values};
use crate::gpu::each_architecture;
use crate::rows::RowKernels;

const DIM: u8 = 64;

/// A gate that is wide open keeps what a round did, one that is shut takes it back, and one between them keeps the share
/// of its sigmoid, whatever the size of the token.
#[test]
fn a_gate_keeps_its_share_of_a_round() {
    let dim = usize::from(DIM);
    let (before, after) = (values(1, 3 * dim, 2.0), values(2, 3 * dim, 2.0));
    let kept = |gate: &Gate, before: &[f32]| {
        let mut x = after.clone();
        gate.keep_shares(before, &mut x);
        x
    };
    let plain = |bias| Gate {
        weight: vec![0.0; dim],
        bias,
    };
    assert_close(&kept(&plain(40.0), &before), &after, 1e-6, "open");
    assert_close(&kept(&plain(-40.0), &before), &before, 1e-6, "shut");
    let half: Vec<f32> = before
        .iter()
        .zip(&after)
        .map(|(b, a)| f32::midpoint(*b, *a))
        .collect();
    assert_close(&kept(&plain(0.0), &before), &half, 1e-6, "half open");

    // Tokens of ones have a root mean square of their size, so the gate sees ones at any.
    let gate = Gate {
        weight: vec![0.5 / f32::from(DIM); dim],
        bias: 0.25,
    };
    let share = 1.0 / (1.0 + (-0.75_f32).exp());
    for size in [0.5, 30.0] {
        let before = vec![size; 3 * dim];
        let want: Vec<f32> = after.iter().map(|a| size + share * (a - size)).collect();
        assert_close(&kept(&gate, &before), &want, 1e-5, "by the token");
    }
}

/// A GPU keeps the shares that the host keeps, of tokens as wide as GLM's.
#[test]
fn a_gate_keeps_the_same_shares_on_a_gpu() {
    let (dim, tokens) = (6144, 5);
    let (before, after) = (values(3, tokens * dim, 2.0), values(4, tokens * dim, 2.0));
    let gate = Gate {
        weight: values(5, dim, 0.05),
        bias: -0.5,
    };
    let mut want = after.clone();
    gate.keep_shares(&before, &mut want);
    for gpu in each_architecture() {
        let kernels = RowKernels::new(gpu).unwrap();
        let mut x = gpu.upload(&after).unwrap();
        let before = gpu.upload(&before).unwrap();
        (gate.on(gpu).unwrap())
            .keep_shares(&kernels, &before, &mut x)
            .unwrap();
        assert_close(&gpu.download(&x).unwrap(), &want, 1e-5, "the shares");
    }
}
