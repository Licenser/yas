//! Makes LoRA files for the tests.

use super::{HALVES, Source};
use crate::matrix::Matrix;
use crate::model_files::fixture::{Drawing, Spec, model, parts, spec};
use crate::model_files::{ModelFiles, NumberFormat, Value};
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
    pub fn specs(&self, kind: NumberFormat) -> [Spec; 2] {
        [0, 1].map(|half| {
            let dims: Vec<u64> = self.dims[half].iter().map(|&n| n as u64).collect();
            let name = format!("{}{}", self.name, HALVES[half]);
            spec(&name, kind, &dims, stored(kind, &self.values[half]))
        })
    }
}

/// `values` as a tensor of `kind`, of floats, stores them.
pub fn stored(kind: NumberFormat, values: &[f32]) -> Vec<u8> {
    let each = |value: &f32| match kind {
        NumberFormat::F32 => value.to_le_bytes().to_vec(),
        NumberFormat::F16 => f16::from_f32(*value).to_le_bytes().to_vec(),
        NumberFormat::BF16 => bf16::from_f32(*value).to_le_bytes().to_vec(),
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

/// The rank of [`adapted`]'s changes, and how many times over they apply.
const RANK: u8 = 5;
const SCALE: f32 = 0.5;

/// A LoRA drawn from `seed`, which changes the tensors of `gguf` whose names `takes` picks by about
/// half their size, and the model with these changes merged in, in f32.
pub fn adapted(gguf: &ModelFiles, seed: u64, takes: impl Fn(&str) -> bool) -> (Source, ModelFiles) {
    let length = |n: u64| usize::try_from(n).unwrap();
    let rank = usize::from(RANK);
    let (model_settings, mut tensors) = parts(gguf);
    // The draws go by name, as a file gives its tensors in any order.
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let mut draw = Drawing::new(seed);
    for tensor in tensors.iter_mut().filter(|tensor| takes(&tensor.name)) {
        let (cols, rows) = (length(tensor.dims[0]), length(tensor.dims[1]));
        let mut half = |name: &str, [cols, rows]: [usize; 2]| {
            let name = format!("{}{name}", tensor.name);
            match tensor.dims.get(2) {
                Some(&count) => draw.stack(&name, NumberFormat::F32, [cols, rows, length(count)]),
                None => draw.matrix(&name, NumberFormat::F32, [cols, rows]),
            }
            values(draw.tensors.last().unwrap())
        };
        let (down, up) = (half(HALVES[0], [cols, rank]), half(HALVES[1], [rank, rows]));
        let mut merged = values(tensor);
        for (row, merged) in merged.chunks_exact_mut(cols).enumerate() {
            let down = down[row / rows * rank * cols..].chunks_exact(cols);
            for (up, down) in up[row * rank..][..rank].iter().zip(down) {
                for (value, down) in merged.iter_mut().zip(down) {
                    *value += SCALE * up * down;
                }
            }
        }
        let data = stored(NumberFormat::F32, &merged);
        *tensor = spec(&tensor.name, NumberFormat::F32, &tensor.dims, data);
    }
    let architecture = gguf.metadata().str("general.architecture").unwrap();
    // An alpha of twice the rank doubles the scale asked for.
    let settings = settings(architecture, Some(2.0 * f32::from(RANK)));
    let lora = source(&settings, &draw.tensors, SCALE / 2.0);
    (lora, model(&model_settings, &tensors))
}

/// The values of `tensor`, in f32.
fn values(tensor: &Spec) -> Vec<f32> {
    let dims = [tensor.dims[0], tensor.dims[1..].iter().product()];
    let matrix = Matrix::new(tensor.kind, &dims, &tensor.data).unwrap();
    let mut values = vec![0.0; matrix.rows() * matrix.cols()];
    for (row, out) in values.chunks_exact_mut(matrix.cols()).enumerate() {
        matrix.row(row, out);
    }
    values
}
