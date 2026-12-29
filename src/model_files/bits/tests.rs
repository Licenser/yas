use super::BitsPerWeight;
use crate::model_files::NumberFormat::{self, BF16, F16, F32, MXFP4, Q8_0};
use crate::model_files::fixture::{Spec, model, spec};
use std::slice;

/// The tensor `name` of `kind` and `dims`, of zeros.
fn zeros(name: &str, kind: NumberFormat, dims: &[u64]) -> Spec {
    let layout = kind.layout();
    let values = usize::try_from(dims.iter().product::<u64>()).unwrap();
    let bytes = values / layout.block * layout.bytes;
    spec(name, kind, dims, vec![0; bytes])
}

/// The bits per weight of a model of `tensors` whose layer 9 does not count.
fn told(tensors: &[Spec]) -> Option<String> {
    let bits = model(&[], tensors).bits_per_weight(|name| !name.starts_with("blk.9."));
    bits.as_ref().map(BitsPerWeight::to_string)
}

/// Experts count by their weights, stacked or apart and with the scales beside them, and nothing else of the model does.
#[test]
fn experts_tell_the_bits_of_a_model_that_has_them() {
    let others = [
        zeros("token_embd.weight", F32, &[64, 8]),
        zeros("blk.0.attn_q.weight", BF16, &[64, 64]),
        zeros("blk.0.ffn_up_shexp.weight", BF16, &[64, 32]),
        zeros("blk.9.ffn_up_exps.weight", F32, &[64, 32, 4]),
    ];
    let with = |experts: &[Spec]| told(&[&others, experts].concat());
    let stacked = zeros("blk.0.ffn_up_exps.weight", MXFP4, &[64, 32, 4]);
    let smaller = zeros("blk.0.ffn_down_exps.weight", Q8_0, &[32, 32, 4]);
    assert_eq!(with(slice::from_ref(&stacked)).as_deref(), Some("4.25 bpw"));
    // Two weights of 4.25 bits to one of 8.5.
    assert_eq!(with(&[stacked, smaller]).as_deref(), Some("5.67 bpw"));
    let apart = [
        zeros("blk.0.ffn_up.0.weight", MXFP4, &[64, 32]),
        zeros("blk.0.ffn_up.0.scales", F16, &[64]),
    ];
    // Half a bit of scales a weight.
    assert_eq!(with(&apart).as_deref(), Some("4.75 bpw"));
}

/// A model without experts tells the bits of its layers, and one without layers none.
#[test]
fn layers_tell_the_bits_of_a_model_without_experts() {
    let table = zeros("token_embd.weight", F32, &[64, 8]);
    let layer = zeros("blk.0.ffn_up.weight", Q8_0, &[64, 32]);
    assert_eq!(told(&[table.clone(), layer]).as_deref(), Some("8.50 bpw"));
    assert_eq!(told(&[table]), None);
}
