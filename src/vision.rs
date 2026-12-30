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
use config::{Biased, Config, ConfigError, Feed, Join, Marked, Norms};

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
    /// A learned row for each place of a square of `grid` patches a side, line by line, where the encoder has those.
    pub places: Option<Vec<f32>>,
    /// The norm of the rows before the blocks, where they get one.
    pub first: Option<Norm>,
    pub blocks: Vec<Block<'a>>,
    /// The norm of the rows after the blocks.
    pub norm: Norm,
    /// From the rows of the patches that make a token to one row, where a product of its own joins them.
    pub merge: Option<Linear<'a>>,
    /// To the token's row, in two steps: from the one that joins its patches', or from theirs one after another.
    pub join: [Linear<'a>; 2],
    /// The rows around those of a picture, where the encoder learned them.
    pub marks: Option<Marks>,
}

/// The rows that a picture's tokens stand between, each as wide as theirs or none.
#[derive(Clone, Debug)]
pub struct Marks {
    /// Before the first token.
    pub start: Vec<f32>,
    /// After each row of tokens.
    pub line: Vec<f32>,
    /// After all of them.
    pub end: Vec<f32>,
}

/// A block of the transformer: attention among all patches, then a feed-forward network.
#[derive(Debug)]
pub struct Block<'a> {
    pub before_attention: Norm,
    /// To the queries, the keys and the values of all heads.
    pub qkv: Linear<'a>,
    pub out: Linear<'a>,
    pub before_mlp: Norm,
    /// To what the activations of [`Block::up`] are gated by, where they are.
    pub gate: Option<Linear<'a>>,
    pub up: Linear<'a>,
    pub down: Linear<'a>,
}

/// A product with a matrix, and what is added to it, if anything is.
#[derive(Debug)]
pub struct Linear<'a> {
    pub weights: Weights<'a>,
    pub bias: Option<Vec<f32>>,
}

/// What a norm multiplies the normed values by, and what a layer norm then adds.
#[derive(Debug)]
pub struct Norm {
    pub scale: Vec<f32>,
    pub shift: Option<Vec<f32>>,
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
        let (dim, out, parts) = (config.dim, config.out, config.parts);
        let all = dim * config.merge * config.merge;
        let norm = |name, norms| Norm::open(tensors, name, dim, norms);
        let biased = parts.biased != Biased::Nowhere;
        let linear = |name, shape| Linear::open(tensors, name, shape, biased);
        let places = |grid| tensors.floats("v.position_embd.weight", &[dim, grid * grid]);
        let (after, merge, join) = match parts.join {
            Join::Wide => {
                let join = [linear("mm.0", [all, all])?, linear("mm.2", [all, out])?];
                ("v.post_ln", None, join)
            }
            Join::Narrow => {
                let join = [linear("mm.1", [all, out])?, linear("mm.2", [out, out])?];
                ("v.post_ln", None, join)
            }
            Join::Merged => {
                let merge = linear("mm.patch_merger", [all, dim])?;
                let join = [linear("mm.1", [dim, out])?, linear("mm.2", [out, out])?];
                ("mm.input_norm", Some(merge), join)
            }
        };
        Ok(Self {
            patches: patches(tensors, &config)?,
            places: config.grid.map(places).transpose()?,
            first: (parts.normed_first.then(|| norm("v.pre_ln", parts.norms))).transpose()?,
            blocks: (0..config.blocks)
                .map(|number| Block::open(tensors, &config, number))
                .collect::<Result<_, _>>()?,
            norm: norm(after, parts.after)?,
            merge,
            join,
            marks: Marks::open(tensors, out, parts.marked)?,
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
            let each = [
                &mut block.qkv,
                &mut block.out,
                &mut block.up,
                &mut block.down,
            ];
            each.into_iter().chain(&mut block.gate)
        });
        let products = blocks.chain(&mut self.merge).chain(&mut self.join);
        read_in(files, products.map(|product| &mut product.weights))
    }
}

/// What makes the row of a patch: an encoder reads some frames at a time, each by weights of its own, and a still
/// picture is all of them, so their sum reads it once.
fn patches<'a>(tensors: &Tensors, config: &Config) -> Result<Linear<'a>, TensorError> {
    let (patch, dim) = (config.patch, config.dim);
    let frame = |name: &str| tensors.floats(name, &[patch, patch, 3, dim]);
    let mut all = frame("v.patch_embd.weight")?;
    for number in 1..config.parts.frames {
        for (sum, value) in (all.iter_mut()).zip(frame(&format!("v.patch_embd.weight.{number}"))?) {
            *sum += value;
        }
    }
    let bytes: Vec<u8> = all.into_iter().flat_map(f32::to_le_bytes).collect();
    let dims = [3 * patch * patch, dim].map(|n| n as u64);
    let matrix = Matrix::new(NumberFormat::F32, &dims, &bytes).expect("values of its shape");
    Ok(Linear {
        weights: Weights::Host(Resident::copy(matrix)),
        bias: bias(
            tensors,
            "v.patch_embd",
            dim,
            config.parts.biased != Biased::Nowhere,
        )?,
    })
}

/// What is added to the products `name` of `rows` values, where the encoder is `biased`.
fn bias(
    tensors: &Tensors,
    name: &str,
    rows: usize,
    biased: bool,
) -> Result<Option<Vec<f32>>, TensorError> {
    let bias = biased.then(|| tensors.floats(&format!("{name}.bias"), &[rows]));
    bias.transpose()
}

impl<'a> Block<'a> {
    /// Block `number` of the encoder that `config` describes.
    fn open(tensors: &Tensors<'a>, config: &Config, number: usize) -> Result<Self, TensorError> {
        let name = |part: &str| format!("v.blk.{number}.{part}");
        let (dim, hidden, parts) = (config.dim, config.hidden, config.parts);
        let norm = |part| Norm::open(tensors, &name(part), dim, parts.norms);
        let linear = |part, shape, biased| Linear::open(tensors, &name(part), shape, biased);
        let biased = parts.biased != Biased::Nowhere;
        let feed = |part, shape| linear(part, shape, parts.biased == Biased::Everywhere);
        Ok(Self {
            before_attention: norm("ln1")?,
            qkv: linear("attn_qkv", [dim, 3 * dim], biased)?,
            out: linear("attn_out", [dim, dim], biased)?,
            before_mlp: norm("ln2")?,
            gate: (parts.feed == Feed::Gated)
                .then(|| feed("ffn_gate", [dim, hidden]))
                .transpose()?,
            up: feed("ffn_up", [dim, hidden])?,
            down: feed("ffn_down", [hidden, dim])?,
        })
    }
}

impl<'a> Linear<'a> {
    /// The product `name` from rows of `cols` values to rows of `rows`, to which something is added where it is `biased`.
    fn open(
        tensors: &Tensors<'a>,
        name: &str,
        [cols, rows]: [usize; 2],
        biased: bool,
    ) -> Result<Self, TensorError> {
        Ok(Self {
            weights: tensors.weights(&format!("{name}.weight"), cols, rows)?,
            bias: bias(tensors, name, rows, biased)?,
        })
    }
}

impl Marks {
    /// `rows`, those of a picture of `columns` tokens a row, with these around them.
    fn around(&self, rows: &[f32], columns: usize) -> Vec<f32> {
        let lines = rows.chunks_exact(columns * self.line.len());
        let mut all = self.start.clone();
        for line in lines {
            all.extend_from_slice(line);
            all.extend_from_slice(&self.line);
        }
        all.extend_from_slice(&self.end);
        all
    }

    /// The learned rows of `width` values, where there are such as `marked` says.
    fn open(tensors: &Tensors, width: usize, marked: Marked) -> Result<Option<Self>, TensorError> {
        let row = |name| tensors.floats(name, &[width]);
        let (start, end) = match marked {
            Marked::Nowhere => return Ok(None),
            Marked::Lines => (Vec::new(), Vec::new()),
            Marked::Around => (row("v.token_embd.img_start")?, row("v.token_embd.img_end")?),
        };
        Ok(Some(Self {
            start,
            line: row("v.image_newline")?,
            end,
        }))
    }
}

impl Norm {
    /// The norm `name`, one of `norms`, of rows of `width` values.
    fn open(
        tensors: &Tensors,
        name: &str,
        width: usize,
        norms: Norms,
    ) -> Result<Self, TensorError> {
        Ok(Self {
            scale: tensors.floats(&format!("{name}.weight"), &[width])?,
            shift: bias(tensors, name, width, norms == Norms::Layer)?,
        })
    }
}
