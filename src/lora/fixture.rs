//! Makes LoRA files for the tests.

use super::{HALVES, Source};
use crate::gguf::fixture::{Spec, model, spec};
use crate::gguf::{GgmlType, Value};
use half::{bf16, f16};

/// A change to tensor `name`: its halves' dimensions, innermost first, and their values.
#[derive(Clone, Debug)]
pub struct Pair {
    pub name: String,
    pub dims: [Vec<usize>; 2],
    pub values: [Vec<f32>; 2],
}

impl Pair {
    /// Its two tensors, of `kind`.
    pub fn specs(&self, kind: GgmlType) -> [Spec; 2] {
        [0, 1].map(|half| {
            let dims: Vec<u64> = self.dims[half].iter().map(|&n| n as u64).collect();
            let name = format!("{}{}", self.name, HALVES[half]);
            spec(&name, kind, &dims, stored(kind, &self.values[half]))
        })
    }
}

/// `values` as a tensor of `kind`, of floats, stores them.
pub fn stored(kind: GgmlType, values: &[f32]) -> Vec<u8> {
    let each = |value: &f32| match kind {
        GgmlType::F32 => value.to_le_bytes().to_vec(),
        GgmlType::F16 => f16::from_f32(*value).to_le_bytes().to_vec(),
        GgmlType::BF16 => bf16::from_f32(*value).to_le_bytes().to_vec(),
        other => panic!("{other} holds no floats"),
    };
    values.iter().flat_map(each).collect()
}

/// What the file of a LoRA for `architecture` says of itself, with `alpha` where it sets one.
pub fn settings(architecture: &str, alpha: Option<f32>) -> Vec<(String, Value)> {
    let text = |key: &str, value: &str| (key.to_owned(), Value::String(value.to_owned()));
    let mut settings = vec![
        text("general.type", "adapter"),
        text("adapter.type", "lora"),
        text("general.architecture", architecture),
    ];
    settings.extend(alpha.map(|alpha| ("adapter.lora.alpha".to_owned(), Value::F32(alpha))));
    settings
}

/// A file of `settings` and `tensors`, to take on `scale` times.
pub fn source(settings: &[(String, Value)], tensors: &[Spec], scale: f32) -> Source {
    let file = model(settings, tensors);
    let path = file.paths().next().unwrap().to_owned();
    Source { path, scale }
}
