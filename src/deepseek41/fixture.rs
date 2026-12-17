//! What the reference `model.py` computed, as `testdata/generate.py` wrote it.

use crate::deepseek41::config::Config;
pub use crate::fixture::assert_close;
use crate::gguf::fixture::{Drawing, model, parts};
use crate::gguf::{GgmlType, Gguf, Value};
use crate::gpu::Gpu;
use crate::matrix::Matrix;
use crate::weights::Weights;
use std::path::Path;

/// One file of reference results.
pub struct Reference(Gguf);

impl Reference {
    pub fn open(name: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/deepseek41/testdata")
            .join(name);
        Self(Gguf::open(&path).unwrap())
    }

    /// The tiny model's drafter with experts drawn anew, twice as wide as the model's and in int8,
    /// where the model's are floats.
    pub fn drafter_of_other_experts() -> Self {
        const HIDDEN: u32 = 32;
        let (mut settings, tensors) = parts(Self::open("draft.gguf").gguf());
        for (key, value) in &mut settings {
            if key == "dflash.expert_feed_forward_length" {
                *value = Value::U32(HIDDEN);
            }
        }
        let mut draw = Drawing::new(1);
        for tensor in tensors {
            let name = &tensor.name;
            if !(name.contains("_exps.") || name.contains("_shexp.")) {
                draw.tensors.push(tensor);
                continue;
            }
            let mut dims: Vec<usize> = (tensor.dims.iter())
                .map(|&n| usize::try_from(n).unwrap())
                .collect();
            dims[usize::from(!name.contains("_down_"))] = HIDDEN as usize;
            match dims[..] {
                [cols, rows] => draw.matrix(name, GgmlType::Q8_0, [cols, rows]),
                [cols, rows, count] => draw.stack(name, GgmlType::Q8_0, [cols, rows, count]),
                _ => panic!("a matrix or a stack of them: {name}"),
            }
        }
        Self(model(&settings, &draw.tensors))
    }

    /// The file itself.
    pub fn gguf(&self) -> &Gguf {
        &self.0
    }

    /// The settings of the model in the file.
    pub fn config(&self) -> Config {
        Config::from_metadata(self.0.metadata()).unwrap()
    }

    /// The tensor `name` as a matrix.
    pub fn matrix(&self, name: &str) -> Matrix<'_> {
        let tensor = self
            .0
            .tensor(name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        Matrix::new(tensor.kind, tensor.shape.dims(), tensor.bytes).unwrap()
    }

    /// The f32 tensor `name`, flattened.
    pub fn floats(&self, name: &str) -> Vec<f32> {
        let tensor = self
            .0
            .tensor(name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        assert_eq!(tensor.kind, GgmlType::F32, "{name}");
        let (values, _) = tensor.bytes.as_chunks::<4>();
        values.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// The i32 tensor `name`, flattened.
    pub fn ints(&self, name: &str) -> Vec<i32> {
        let tensor = self
            .0
            .tensor(name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        assert_eq!(tensor.kind, GgmlType::I32, "{name}");
        let (values, _) = tensor.bytes.as_chunks::<4>();
        values.iter().map(|b| i32::from_le_bytes(*b)).collect()
    }
}

/// Moves `weights` that were read in onto `gpu`.
pub fn onto<'a>(weights: &mut Weights<'a>, gpu: &'a Gpu) {
    let Weights::Host(host) = weights else {
        panic!("weights read in");
    };
    *weights = Weights::Gpu(gpu, gpu.matrix(&host.matrix()).unwrap());
}
