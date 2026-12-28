//! An image encoder's pass on a GPU.

#[cfg(test)]
mod tests;

use super::config::{self, Config, Feed};
use super::patches::Patches;
use super::places::{Turns, in_tokens, nearest};
use super::{Block, Encoder, Linear, Marks, Norm};
use crate::backend::Vision;
use crate::experts::activation::Activation;
use crate::gpu::{Buffer, Bytes, Function, Gpu, GpuError, GpuMatrix, LaunchConfig, Slice};
use crate::matrix::Matrix;
use crate::rows::{self, Activated, RowKernels, Squares, int, spread};
use crate::weights::Weights;
use half::f16;

/// The most patches that a product takes, so that what lies between products takes little of the GPU's memory.
const AT_ONCE: usize = 4096;

/// The threads of a block of the attention among patches, and the patches that it takes.
const ATTEND_THREADS: u32 = 128;
const ATTEND_PATCHES: usize = 64;

/// Neighbouring values of a head that a thread turns.
const TURNED_AT_ONCE: usize = 2;

/// The columns that products in f16 take a multiple of.
const COLUMNS: usize = 64;

/// The patches that a product takes at most, those of whole tokens.
const fn at_once(config: &Config) -> usize {
    let together = config.merge * config.merge;
    AT_ONCE / together * together
}

/// The curve that values are put on: the kernels' numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum Curve {
    Straight = 0,
    Gelu = 1,
    GeluByTanh = 2,
}

impl From<config::Curve> for Curve {
    fn from(curve: config::Curve) -> Self {
        match curve {
            config::Curve::Gelu => Self::Gelu,
            config::Curve::GeluByTanh => Self::GeluByTanh,
        }
    }
}

/// The kernels of image encoders, loaded onto a GPU.
struct Kernels<'g> {
    gpu: &'g Gpu,
    functions: Vision<Function>,
    rows: RowKernels<'g>,
}

/// The queries, keys and values of a picture's patches, for the attention among them.
struct Heads {
    /// In f16, part by part and head by head, a row of `stored` values for each patch.
    values: Buffer<f16>,
    patches: usize,
    count: usize,
    /// How wide a head is.
    width: usize,
    /// How wide its kernel takes it.
    stored: usize,
}

/// Where a picture's patches lie, for the kernels.
struct Lying {
    /// For each patch the number of its row's turns and of its column's.
    places: Buffer<u32>,
    /// The cosine and the sine of each pair's turn, for each row and then for each column.
    turns: Buffer<f32>,
}

impl Lying {
    fn new(gpu: &Gpu, turns: &Turns) -> Result<Self, GpuError> {
        let number = |place| u32::try_from(place).expect("patches a side fit in u32");
        let places = turns.places.iter();
        let places: Vec<u32> = places.flat_map(|of_patch| of_patch.map(number)).collect();
        let turns: Vec<f32> = turns
            .by_place
            .iter()
            .flat_map(|&(cos, sin)| [cos, sin])
            .collect();
        Ok(Self {
            places: gpu.upload(&places)?,
            turns: gpu.upload(&turns)?,
        })
    }
}

impl<'g> Kernels<'g> {
    fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        Ok(Self {
            gpu,
            functions: gpu.backend().vision().load(|entry| gpu.function(entry))?,
            rows: RowKernels::new(gpu)?,
        })
    }

    /// The narrowest heads that a kernel attends with and that hold those `width` wide, with the kernel.
    fn attends(&self, width: usize) -> Option<(usize, &Function)> {
        let kernels = &self.functions;
        let widths = [
            (64, &kernels.attend_patches_64),
            (80, &kernels.attend_patches_80),
            (128, &kernels.attend_patches_128),
        ];
        widths.into_iter().find(|&(holds, _)| width <= holds)
    }

    /// Adds `bias` to each of `rows`, which are as wide, and puts them on `curve`, in place or, where given, added to
    /// those of `onto`.
    fn finish(
        &self,
        rows: &mut Slice<f32>,
        bias: &Slice<f32>,
        curve: Curve,
        onto: Option<&mut Buffer<f32>>,
    ) -> Result<(), GpuError> {
        assert!(rows.len().is_multiple_of(bias.len()), "whole rows");
        let (config, count, width) = (spread(rows.len()), int(rows.len()), int(bias.len()));
        let (curve, null) = (curve as i32, 0_u64);
        let mut launch = self.gpu.launcher(&self.functions.finish_rows);
        assert!(onto.as_ref().is_none_or(|onto| onto.len() == rows.len()));
        launch.arg(rows).arg(bias);
        match onto {
            Some(onto) => launch.arg(onto),
            None => launch.arg(&null),
        };
        launch.arg(&width).arg(&curve).arg(&count);
        self.gpu.timed(c"finish_rows", 0, || {
            // SAFETY: a thread reads its value of `rows` and its column's of `bias` and writes its place in either.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Adds to each of `rows` what of `learned`, rows as wide, is `nearest` to it: four rows and their weights.
    fn add_places(
        &self,
        rows: &mut Slice<f32>,
        learned: &Slice<f32>,
        nearest: &[[(u32, f32); 4]],
    ) -> Result<(), GpuError> {
        let width = rows.len() / nearest.len();
        assert_eq!(
            rows.len(),
            nearest.len() * width,
            "four places for each row"
        );
        let named = |&(place, _): &(u32, f32)| (place as usize + 1) * width <= learned.len();
        assert!(
            nearest.iter().flatten().all(named),
            "places that were learned"
        );
        let places: Vec<u32> = nearest.iter().flatten().map(|&(place, _)| place).collect();
        let shares: Vec<f32> = nearest.iter().flatten().map(|&(_, share)| share).collect();
        let (places, shares) = (self.gpu.upload(&places)?, self.gpu.upload(&shares)?);
        let (config, count, width) = (spread(rows.len()), int(rows.len()), int(width));
        let mut launch = self.gpu.launcher(&self.functions.add_places);
        launch.arg(rows).arg(learned).arg(&places).arg(&shares);
        launch.arg(&width).arg(&count);
        self.gpu.timed(c"add_places", 0, || {
            // SAFETY: a thread reads four places of `learned` that `places` names within it, and adds to its value.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Room for the `count` heads, `width` wide, of the queries, keys and values of `patches` patches.
    fn heads(&self, patches: usize, count: usize, width: usize) -> Result<Heads, GpuError> {
        let (stored, _) = self.attends(width).ok_or_else(|| too_wide(width))?;
        // SAFETY: `turn` writes every value of the patches before attention reads them.
        let values = unsafe { self.gpu.unwritten(3 * count * patches * stored) }?;
        Ok(Heads {
            values,
            patches,
            count,
            width,
            stored,
        })
    }

    /// Writes the queries, keys and values in `rows`, those of the patches from `first` on, with `bias` added to
    /// `heads`, the queries and keys turned as each patch is `lying`.
    fn turn(
        &self,
        rows: &Slice<f32>,
        bias: &Slice<f32>,
        lying: &Lying,
        heads: &mut Heads,
        first: usize,
    ) -> Result<(), GpuError> {
        let wide = 3 * heads.count * heads.width;
        let patches = rows.len() / wide;
        assert_eq!(rows.len(), patches * wide, "three heads for each");
        assert!(bias.len() == wide && heads.width.is_multiple_of(4));
        assert!(first + patches <= heads.patches && lying.places.len() == 2 * heads.patches);
        let config = spread(patches * 3 * heads.count * heads.stored / TURNED_AT_ONCE);
        let sizes = [
            first,
            patches,
            heads.patches,
            heads.count,
            heads.width,
            heads.stored,
        ]
        .map(int);
        let mut launch = self.gpu.launcher(&self.functions.turn_heads);
        launch
            .arg(rows)
            .arg(bias)
            .arg(&lying.places)
            .arg(&lying.turns);
        launch.arg(&mut heads.values);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"turn_heads", 0, || {
            // SAFETY: a thread reads its values of `rows` and those of the turns of its patch's place, and writes its
            // own of `heads`, which hold every patch.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }

    /// Fills `out`, a row for each patch from `first` on, with what each takes from the values of all in `heads`.
    fn attend(&self, heads: &Heads, first: usize, out: &mut Slice<f32>) -> Result<(), GpuError> {
        let (_, kernel) = self
            .attends(heads.width)
            .ok_or_else(|| too_wide(heads.width))?;
        let dim = heads.count * heads.width;
        let patches = out.len() / dim;
        assert!(out.len() == patches * dim && first + patches <= heads.patches);
        let blocks = [patches.div_ceil(ATTEND_PATCHES), heads.count];
        let [queries, count] = blocks.map(|n| u32::try_from(n).expect("blocks fit in u32"));
        let config = LaunchConfig {
            grid_dim: (queries, count, 1),
            block_dim: (ATTEND_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let sizes = [first, patches, heads.patches, heads.count, heads.width].map(int);
        let mut launch = self.gpu.launcher(kernel);
        launch.arg(&heads.values).arg(out);
        for size in &sizes {
            launch.arg(size);
        }
        self.gpu.timed(c"attend_patches", 0, || {
            // SAFETY: a block reads its head's rows of every patch, and writes its patches' outputs to `out`.
            unsafe { launch.launch(config) }?;
            Ok(())
        })
    }
}

/// That no kernel attends with heads `width` wide.
fn too_wide(width: usize) -> GpuError {
    GpuError::Shape(format!("attention among patches with heads {width} wide"))
}

/// A product with a matrix on the GPU, and what is added to it.
struct GpuLinear {
    weights: GpuMatrix,
    /// Zeros where the encoder adds nothing.
    bias: Buffer<f32>,
    biased: bool,
}

impl GpuLinear {
    fn new(gpu: &Gpu, linear: &Linear) -> Result<Self, GpuError> {
        Self::padded(gpu, linear, [linear.weights.rows(), linear.weights.cols()])
    }

    /// `linear` with rows and columns of zeros up to `rows` and `cols`.
    fn padded(gpu: &Gpu, linear: &Linear, [rows, cols]: [usize; 2]) -> Result<Self, GpuError> {
        let mut bias = linear.bias.clone().unwrap_or_default();
        bias.resize(rows, 0.0);
        let weights = with_matrix(&linear.weights, |matrix| {
            if [rows, cols] == [matrix.rows(), matrix.cols()] {
                return gpu.matrix(&matrix);
            }
            let bytes = padded(&matrix, [rows, cols]);
            let padded = Matrix::new(matrix.kind(), &[cols as u64, rows as u64], &bytes);
            gpu.matrix(&padded.expect("bytes made of its shape"))
        })?;
        Ok(Self {
            weights,
            bias: gpu.upload(&bias)?,
            biased: linear.bias.is_some(),
        })
    }

    /// What it makes of each row in `x`, put on `curve`.
    fn of(&self, kernels: &Kernels, x: &Slice<f32>, curve: Curve) -> Result<Buffer<f32>, GpuError> {
        let mut out = self.products(kernels.gpu, x)?;
        if self.biased || curve != Curve::Straight {
            kernels.finish(&mut out, &self.bias, curve, None)?;
        }
        Ok(out)
    }

    /// Adds what it makes of each row in `x` to those of `rows`.
    fn onto(
        &self,
        kernels: &Kernels,
        x: &Slice<f32>,
        rows: &mut Buffer<f32>,
    ) -> Result<(), GpuError> {
        let mut change = self.products(kernels.gpu, x)?;
        kernels.finish(&mut change, &self.bias, Curve::Straight, Some(rows))
    }

    /// The products of the rows in `x`, nothing added yet.
    fn products(&self, gpu: &Gpu, x: &Slice<f32>) -> Result<Buffer<f32>, GpuError> {
        let rows = x.len() / self.weights.cols();
        // SAFETY: the product writes every value.
        let mut out = unsafe { gpu.unwritten(rows * self.weights.rows()) }?;
        // TODO: keep the matrices in f16 once decoded, a tenth of a small picture's time.
        self.weights.apply(gpu, x, &mut out)?;
        Ok(out)
    }
}

/// What `read` makes of the matrix of `weights`: in memory, still in its file or put together for it.
fn with_matrix<T>(weights: &Weights, read: impl FnOnce(Matrix) -> T) -> T {
    if let Weights::Made(made) = weights {
        return made.read(read);
    }
    let matrix = weights.mapped().or_else(|| weights.in_memory());
    read(matrix.expect("an encoder's matrices, in memory or in its file"))
}

/// The bytes of `matrix` with zeros up to `rows` and `cols`.
fn padded(matrix: &Matrix, [rows, cols]: [usize; 2]) -> Vec<u8> {
    let bytes = matrix.bytes();
    let each = bytes.len() / matrix.rows();
    let wide = each / matrix.cols() * cols;
    let mut out = vec![0; rows * wide];
    for (out, row) in out.chunks_exact_mut(wide).zip(bytes.chunks_exact(each)) {
        out[..each].copy_from_slice(row);
    }
    out
}

/// A norm on the GPU.
struct GpuNorm {
    scale: Buffer<f32>,
    /// What a layer norm adds.
    shift: Option<Buffer<f32>>,
    eps: f32,
}

impl GpuNorm {
    fn new(gpu: &Gpu, norm: &Norm, eps: f32) -> Result<Self, GpuError> {
        let shift = norm.shift.as_ref();
        Ok(Self {
            scale: gpu.upload(&norm.scale)?,
            shift: shift.map(|shift| gpu.upload(shift)).transpose()?,
            eps,
        })
    }

    /// `rows`, normed.
    fn of(&self, kernels: &Kernels, rows: &Slice<f32>) -> Result<Buffer<f32>, GpuError> {
        let (weight, eps) = (&*self.scale, self.eps);
        let normed = if let Some(shift) = &self.shift {
            let norm = rows::LayerNorm {
                weight,
                bias: shift,
                eps,
            };
            kernels.rows.layer_normed_rows(rows, &norm, false)?
        } else {
            let norm = rows::Norm {
                weight,
                width: weight.len(),
                eps,
                squares: Squares::Floats,
            };
            kernels.rows.normed_rows(rows, &norm, false)?
        };
        Ok(normed.into_floats())
    }
}

/// A block of the encoder on the GPU.
struct GpuBlock {
    before_attention: GpuNorm,
    qkv: GpuLinear,
    out: GpuLinear,
    before_mlp: GpuNorm,
    /// What gates the products of `up`, where something does.
    gate: Option<GpuLinear>,
    up: GpuLinear,
    down: GpuLinear,
}

/// An image encoder on a GPU, which holds its weights there until it is dropped.
pub struct GpuEncoder<'g> {
    kernels: Kernels<'g>,
    config: Config,
    patches: GpuLinear,
    places: Option<Buffer<f32>>,
    first: Option<GpuNorm>,
    blocks: Vec<GpuBlock>,
    norm: GpuNorm,
    merge: Option<GpuLinear>,
    join: [GpuLinear; 2],
    /// In host memory, where the rows go.
    marks: Option<Marks>,
}

impl<'g> GpuEncoder<'g> {
    /// `encoder` on `gpu`, its matrices read from its file unless they are in memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when no kernel takes its heads or a matrix, [`GpuError::Driver`] when the GPU cannot hold it.
    pub fn new(gpu: &'g Gpu, encoder: &Encoder) -> Result<Self, GpuError> {
        let config = encoder.config.clone();
        let kernels = Kernels::new(gpu)?;
        let width = config.dim / config.heads;
        kernels.attends(width).ok_or_else(|| too_wide(width))?;
        let norm = |norm: &Norm| GpuNorm::new(gpu, norm, config.norm_eps);
        let hidden = config.hidden.next_multiple_of(COLUMNS);
        // TODO: read by `weights::plan`, 0.6 s in place of 1.3 s for a file that is not cached.
        let block = |block: &Block| {
            let inner = |linear| GpuLinear::padded(gpu, linear, [hidden, config.dim]);
            Ok(GpuBlock {
                before_attention: norm(&block.before_attention)?,
                qkv: GpuLinear::new(gpu, &block.qkv)?,
                out: GpuLinear::new(gpu, &block.out)?,
                before_mlp: norm(&block.before_mlp)?,
                gate: block.gate.as_ref().map(inner).transpose()?,
                up: inner(&block.up)?,
                down: GpuLinear::padded(gpu, &block.down, [config.dim, hidden])?,
            })
        };
        let [first, second] = &encoder.join;
        Ok(Self {
            patches: GpuLinear::new(gpu, &encoder.patches)?,
            places: (encoder.places.as_ref())
                .map(|places| gpu.upload(places))
                .transpose()?,
            first: encoder.first.as_ref().map(norm).transpose()?,
            blocks: encoder
                .blocks
                .iter()
                .map(block)
                .collect::<Result<_, GpuError>>()?,
            norm: norm(&encoder.norm)?,
            merge: (encoder.merge.as_ref())
                .map(|merge| GpuLinear::new(gpu, merge))
                .transpose()?,
            join: [GpuLinear::new(gpu, first)?, GpuLinear::new(gpu, second)?],
            marks: encoder.marks.clone(),
            kernels,
            config,
        })
    }

    /// The memory that encoding `patches` patches takes beside the encoder of `config`, a little more than it is.
    #[must_use]
    pub fn work(config: &Config, patches: usize) -> Bytes {
        let (dim, part) = (config.dim, patches.min(AT_ONCE));
        // The rows and the heads of all patches, and what the products of a part and of its tokens read and write.
        let all = patches * dim * (size_of::<f32>() + 3 * size_of::<f16>());
        let inner = match config.parts.feed {
            Feed::Curved(_) => 2,
            Feed::Gated => 3,
        };
        let tokens = part.div_ceil(config.merge * config.merge);
        let products = part * (4 * dim + inner * config.hidden) + 2 * tokens * config.out;
        Bytes(all + products * size_of::<f32>())
    }

    /// The rows that the tokens of the picture in `patches` enter the model as, one after another.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work or lacks the memory for it.
    ///
    /// # Panics
    ///
    /// When the patches are not of this encoder's size.
    pub fn rows(&self, patches: &Patches) -> Result<Vec<f32>, GpuError> {
        let gpu = self.kernels.gpu;
        let lying = Lying::new(gpu, &Turns::new(patches, &self.config))?;
        let mut parts = self.enter(patches)?;
        for block in &self.blocks {
            block.pass(&self.kernels, &self.config, &lying, &mut parts)?;
        }
        let mut rows = Vec::new();
        for part in self.whole(parts, patches)? {
            rows.extend(gpu.download(&*self.joined(&part)?)?);
        }
        Ok(match &self.marks {
            Some(marks) => marks.around(&rows, patches.columns.div_ceil(self.config.merge)),
            None => rows,
        })
    }

    /// The rows in `parts`, those of `patches`, parted between tokens, with rows of zeros, which an RMS norm leaves so,
    /// for the patches that tokens lack.
    fn whole(
        &self,
        parts: Vec<Buffer<f32>>,
        patches: &Patches,
    ) -> Result<Vec<Buffer<f32>>, GpuError> {
        let (gpu, dim) = (self.kernels.gpu, self.config.dim);
        let Some(held) = in_tokens(patches, self.config.merge) else {
            return Ok(parts);
        };
        let count = patches.rows * patches.columns;
        let mut rows = gpu.zeros((count + 1) * dim)?;
        let mut end = 0;
        for part in parts {
            let start = end;
            end += part.len();
            gpu.copy_into(&part.slice(..), &mut rows.slice_mut(start..end))?;
        }
        // The row behind those of the patches is of zeros.
        let row = |patch: Option<usize>| patch.unwrap_or(count);
        let row = |patch| u32::try_from(row(patch)).expect("patches fit in u32");
        let held: Vec<u32> = held.into_iter().map(row).collect();
        let part = |held| {
            let held = gpu.upload(held)?;
            (self.kernels.rows).gather_rows(&rows, &held.slice(..), dim)
        };
        held.chunks(at_once(&self.config)).map(part).collect()
    }

    /// The rows that the patches enter the first block as, in parts of as many as a product takes.
    fn enter(&self, patches: &Patches) -> Result<Vec<Buffer<f32>>, GpuError> {
        let config = &self.config;
        let values = patches.values(config);
        let nearest = config.grid.map(|grid| nearest(patches, config, grid));
        let each = at_once(config);
        let parts = values.chunks(each * values.len() / (patches.rows * patches.columns));
        let parts = parts.enumerate().map(|(part, values)| {
            let gpu = self.kernels.gpu;
            let values = gpu.upload(values)?;
            let mut rows = self.patches.of(&self.kernels, &values, Curve::Straight)?;
            if let (Some(places), Some(nearest)) = (&self.places, &nearest) {
                let own = nearest.chunks(each).nth(part).expect("places of each part");
                self.kernels.add_places(&mut rows, places, own)?;
            }
            if let Some(norm) = &self.first {
                rows = norm.of(&self.kernels, &rows)?;
            }
            Ok(rows)
        });
        parts.collect()
    }

    /// The rows of the tokens that the patches of `rows` make after the last block.
    fn joined(&self, rows: &Slice<f32>) -> Result<Buffer<f32>, GpuError> {
        let (kernels, [first, second]) = (&self.kernels, &self.join);
        let mut rows = self.norm.of(kernels, rows)?;
        if let Some(merge) = &self.merge {
            rows = merge.of(kernels, &rows, Curve::Straight)?;
        }
        let hidden = first.of(kernels, &rows, self.config.parts.last.into())?;
        second.of(kernels, &hidden, Curve::Straight)
    }
}

impl GpuBlock {
    /// Passes the rows of all patches, in `parts`, through the block.
    fn pass(
        &self,
        kernels: &Kernels,
        config: &Config,
        lying: &Lying,
        parts: &mut [Buffer<f32>],
    ) -> Result<(), GpuError> {
        let (gpu, dim) = (kernels.gpu, config.dim);
        let patches = parts.iter().map(|rows| rows.len() / dim).sum();
        let mut heads = kernels.heads(patches, config.heads, dim / config.heads)?;
        let mut first = 0;
        for rows in &*parts {
            let normed = self.before_attention.of(kernels, rows)?;
            let qkv = self.qkv.products(gpu, &normed)?;
            kernels.turn(&qkv, &self.qkv.bias, lying, &mut heads, first)?;
            first += rows.len() / dim;
        }
        first = 0;
        for rows in parts {
            // SAFETY: attention writes every value.
            let mut taken = unsafe { gpu.unwritten(rows.len()) }?;
            kernels.attend(&heads, first, &mut taken)?;
            first += rows.len() / dim;
            self.out.onto(kernels, &taken, rows)?;
            let normed = self.before_mlp.of(kernels, rows)?;
            let hidden = self.activations(kernels, config, &normed)?;
            self.down.onto(kernels, &hidden, rows)?;
        }
        Ok(())
    }

    /// What the network's last product reads for each row of `normed`.
    fn activations(
        &self,
        kernels: &Kernels,
        config: &Config,
        normed: &Slice<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        match (config.parts.feed, &self.gate) {
            (Feed::Curved(curve), None) => self.up.of(kernels, normed, curve.into()),
            (Feed::Gated, Some(gate)) => {
                let up = self.up.of(kernels, normed, Curve::Straight)?;
                let mut gates = gate.of(kernels, normed, Curve::Straight)?;
                let patches = normed.len() / config.dim;
                let whole = kernels.rows.ones(patches)?;
                kernels.rows.activate(
                    &mut gates.slice_mut(..),
                    Some(&up.slice(..)),
                    &whole.slice(..patches),
                    Activation::SwiGlu { limit: 0.0 },
                    Activated::InPlace,
                )?;
                Ok(gates)
            }
            _ => unreachable!("a gate where the network has one"),
        }
    }
}
