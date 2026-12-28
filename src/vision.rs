//! The image encoder beside a model, which makes the rows that a picture's tokens enter the model as.

pub(crate) mod attention;
pub mod config;
mod cpu;
#[cfg(test)]
pub(crate) mod fixture;
pub mod gpu;
pub mod patches;
pub mod picture;
mod places;
mod resize;
#[cfg(test)]
mod tests;

use crate::matrix::{Matrix, Resident};
use crate::model_files::{ModelFiles, NumberFormat};
use crate::tensors::{TensorError, Tensors};
use crate::weights::plan::ReadError;
use crate::weights::{Weights, read_in};
use config::{Config, ConfigError};

/// Why an image encoder cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// An image encoder: a transformer over a picture's patches, and what joins their rows to the model's.
#[derive(Debug)]
pub struct Encoder<'a> {
    pub config: Config,
    /// From the values of a patch, by colour, line and column, to its row.
    pub patches: Linear<'a>,
    /// A learned row for each place of a square of `grid` patches a side, line by line.
    pub places: Vec<f32>,
    pub blocks: Vec<Block<'a>>,
    /// The norm of the rows after the blocks.
    pub norm: LayerNorm,
    /// From the rows of the patches that make a token to the token's, in two steps.
    pub join: [Linear<'a>; 2],
}

/// A block of the transformer: attention among all patches, then a feed-forward network.
#[derive(Debug)]
pub struct Block<'a> {
    pub before_attention: LayerNorm,
    /// To the queries, the keys and the values of all heads.
    pub qkv: Linear<'a>,
    pub out: Linear<'a>,
    pub before_mlp: LayerNorm,
    pub up: Linear<'a>,
    pub down: Linear<'a>,
}

/// A product with a matrix, and what is added to it.
#[derive(Debug)]
pub struct Linear<'a> {
    pub weights: Weights<'a>,
    pub bias: Vec<f32>,
}

/// What a layer norm multiplies the normed values by, and what it then adds.
#[derive(Debug)]
pub struct LayerNorm {
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
}

impl<'a> Encoder<'a> {
    /// The encoder in `files`, its matrices still there.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the settings or tensors are not those of an encoder this engine runs.
    pub fn open(files: &'a ModelFiles) -> Result<Self, LoadError> {
        let config = Config::from_metadata(files.metadata())?;
        let tensors = &Tensors::new(files);
        let (dim, joined) = (config.dim, config.dim * config.merge * config.merge);
        Ok(Self {
            patches: patches(tensors, &config)?,
            places: tensors.floats("v.position_embd.weight", &[dim, config.grid * config.grid])?,
            blocks: (0..config.blocks)
                .map(|number| Block::open(tensors, &config, number))
                .collect::<Result<_, _>>()?,
            norm: LayerNorm::open(tensors, "v.post_ln", dim)?,
            join: [
                Linear::open(tensors, "mm.0", [joined, joined])?,
                Linear::open(tensors, "mm.2", [joined, config.out])?,
            ],
            config,
        })
    }

    /// Reads the matrices from `files`, those of [`Encoder::open`], into memory, for the CPU to multiply.
    ///
    /// # Errors
    ///
    /// [`ReadError`] when they cannot be read.
    pub fn read(&mut self, files: &'a ModelFiles) -> Result<(), ReadError> {
        let blocks = self.blocks.iter_mut().flat_map(|block| {
            [
                &mut block.qkv,
                &mut block.out,
                &mut block.up,
                &mut block.down,
            ]
        });
        let products = blocks.chain(&mut self.join);
        read_in(files, products.map(|product| &mut product.weights))
    }
}

/// What makes the row of a patch: the encoder reads two frames at a time, each by weights of its own, and a
/// still picture is both, so their sum reads it once.
fn patches<'a>(tensors: &Tensors, config: &Config) -> Result<Linear<'a>, TensorError> {
    let (patch, dim) = (config.patch, config.dim);
    let frame = |name: &str| tensors.floats(name, &[patch, patch, 3, dim]);
    let (first, second) = (
        frame("v.patch_embd.weight")?,
        frame("v.patch_embd.weight.1")?,
    );
    let both = first
        .iter()
        .zip(&second)
        .map(|(first, second)| first + second);
    let bytes: Vec<u8> = both.flat_map(f32::to_le_bytes).collect();
    let dims = [3 * patch * patch, dim].map(|n| n as u64);
    let matrix = Matrix::new(NumberFormat::F32, &dims, &bytes).expect("values of its shape");
    Ok(Linear {
        weights: Weights::Host(Resident::copy(matrix)),
        bias: tensors.floats("v.patch_embd.bias", &[dim])?,
    })
}

impl<'a> Block<'a> {
    /// Block `number` of the encoder that `config` describes.
    fn open(tensors: &Tensors<'a>, config: &Config, number: usize) -> Result<Self, TensorError> {
        let name = |part: &str| format!("v.blk.{number}.{part}");
        let (dim, hidden) = (config.dim, config.hidden);
        Ok(Self {
            before_attention: LayerNorm::open(tensors, &name("ln1"), dim)?,
            qkv: Linear::open(tensors, &name("attn_qkv"), [dim, 3 * dim])?,
            out: Linear::open(tensors, &name("attn_out"), [dim, dim])?,
            before_mlp: LayerNorm::open(tensors, &name("ln2"), dim)?,
            up: Linear::open(tensors, &name("ffn_up"), [dim, hidden])?,
            down: Linear::open(tensors, &name("ffn_down"), [hidden, dim])?,
        })
    }
}

impl<'a> Linear<'a> {
    /// The product `name` from rows of `cols` values to rows of `rows`.
    fn open(
        tensors: &Tensors<'a>,
        name: &str,
        [cols, rows]: [usize; 2],
    ) -> Result<Self, TensorError> {
        Ok(Self {
            weights: tensors.weights(&format!("{name}.weight"), cols, rows)?,
            bias: tensors.floats(&format!("{name}.bias"), &[rows])?,
        })
    }
}

impl LayerNorm {
    /// The norm `name` of rows of `width` values.
    fn open(tensors: &Tensors, name: &str, width: usize) -> Result<Self, TensorError> {
        Ok(Self {
            scale: tensors.floats(&format!("{name}.weight"), &[width])?,
            shift: tensors.floats(&format!("{name}.bias"), &[width])?,
        })
    }
}
