//! What the reference `model.py` computed, as `testdata/generate.py` wrote it.

use crate::deepseek41::attention::AttentionWeights;
use crate::deepseek41::compressor::CompressorWeights;
use crate::deepseek41::config::Config;
use crate::deepseek41::engram::{EngramWeights, HashTables};
use crate::deepseek41::indexer::{IndexerWeights, KeyWeights};
use crate::gguf::{GgmlType, Gguf};
use crate::matrix::Matrix;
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

    /// The settings of the model in the file.
    pub fn config(&self) -> Config {
        Config::from_metadata(self.0.metadata()).unwrap()
    }

    /// Layer `layer`'s attention weights in the model in the file.
    pub fn attention_weights(&self, layer: usize) -> AttentionWeights<'_> {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        AttentionWeights {
            q_a: self.matrix(&name("attn_q_a")),
            q_norm: self.floats(&name("attn_q_a_norm")),
            q_b: self.matrix(&name("attn_q_b")),
            kv: self.matrix(&name("attn_kv")),
            kv_norm: self.floats(&name("attn_kv_a_norm")),
            out_a: self.stack(&name("attn_output_a")),
            out_b: self.matrix(&name("attn_output_b")),
            sinks: self.floats(&name("attn_sinks")),
        }
    }

    /// Layer `layer`'s compressor weights in the model in the file, which pools `ratio` tokens.
    pub fn compressor_weights(&self, layer: usize, ratio: usize) -> CompressorWeights<'_> {
        let name = |part: &str| format!("blk.{layer}.attn_compressor_{part}.weight");
        CompressorWeights {
            kv: self.matrix(&name("kv")),
            gate: (ratio > 1).then(|| self.matrix(&name("gate"))),
            norm: self.floats(&name("norm")),
        }
    }

    /// Layer `layer`'s indexer weights in the model in the file, with the key weights of a layer
    /// that compresses when `owns_keys`.
    pub fn indexer_weights(&self, layer: usize, owns_keys: bool) -> IndexerWeights<'_> {
        let name = |part: &str| format!("blk.{layer}.indexer.{part}.weight");
        IndexerWeights {
            q_b: self.matrix(&name("attn_q_b")),
            proj: self.matrix(&name("proj")),
            keys: owns_keys.then(|| KeyWeights {
                project: self.matrix(&name("attn_k")),
                norm: self.floats(&name("k_norm")),
            }),
        }
    }

    /// The tables that hash n-grams in the model in the file.
    pub fn hash_tables(&self) -> HashTables {
        let ids = self.ints("engram_token_map.weight").into_iter();
        HashTables {
            token_map: ids.map(|id| u32::try_from(id).unwrap()).collect(),
            multipliers: self.longs("engram_multipliers.weight"),
            primes: self.longs("engram_primes.weight"),
            offsets: self.longs("engram_offsets.weight"),
        }
    }

    /// Layer `layer`'s engram weights in the model in the file.
    pub fn engram_weights(&self, layer: usize) -> EngramWeights<'_> {
        let name = |part: &str| format!("blk.{layer}.engram_{part}.weight");
        let decoded = |part: &str| {
            let matrix = self.matrix(&name(part));
            let mut values = vec![0.0; matrix.rows() * matrix.cols()];
            for (row, out) in values.chunks_exact_mut(matrix.cols()).enumerate() {
                matrix.row(row, out);
            }
            values
        };
        EngramWeights {
            table: self.matrix(&name("embd")),
            kv: self.matrix(&name("wkv")),
            q: decoded("q"),
            k: decoded("k"),
        }
    }

    /// The tensor `name` as a matrix.
    pub fn matrix(&self, name: &str) -> Matrix<'_> {
        let tensor = self
            .0
            .tensor(name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        Matrix::new(tensor.kind, tensor.shape.dims(), tensor.bytes).unwrap()
    }

    /// The tensor `name` as matrices stacked along its last dimension.
    pub fn stack(&self, name: &str) -> Vec<Matrix<'_>> {
        let tensor = self
            .0
            .tensor(name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        Matrix::stack(tensor.kind, tensor.shape.dims(), tensor.bytes).unwrap()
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

    /// The i64 tensor `name`, flattened.
    pub fn longs(&self, name: &str) -> Vec<i64> {
        let tensor = self
            .0
            .tensor(name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        assert_eq!(tensor.kind, GgmlType::I64, "{name}");
        let (values, _) = tensor.bytes.as_chunks::<8>();
        values.iter().map(|b| i64::from_le_bytes(*b)).collect()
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

/// Asserts each value is within `tolerance` of the reference, relative to the larger of 1 and
/// the reference's magnitude.
pub fn assert_close(got: &[f32], want: &[f32], tolerance: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{what}[{i}]: got {g}, want {w}"
        );
    }
}
