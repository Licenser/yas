//! Rotary position embeddings as the reference computes them, adjacent values paired, with
//! `YaRN` for the compressed layers.

#[cfg(test)]
mod tests;

use crate::attention::at::InTurn;
use crate::deepseek41::config::Yarn;
use crate::gpu::{Buffer, Gpu, GpuError};
use crate::tokens::Position;
use std::f64::consts::PI;
use std::sync::Arc;

/// The rotation frequencies of one kind of layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    freqs: Vec<f32>,
}

/// The rotation at one position: a cosine and a sine per pair.
#[derive(Clone, Debug)]
pub struct Rotation {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    /// Frequencies for `dim` rotated values at base `theta`, stretched by `yarn` if given.
    #[must_use]
    pub fn new(dim: usize, theta: f32, yarn: Option<&Yarn>) -> Self {
        #[expect(clippy::cast_precision_loss, reason = "rotated widths are small")]
        let width = dim as f32;
        let mut freqs: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "rotated widths are small")]
                let i = i as f32;
                1.0 / theta.powf(i / width)
            })
            .collect();
        if let Some(yarn) = yarn {
            let (dim, base) = (f64::from(width), f64::from(theta));
            #[expect(clippy::cast_precision_loss, reason = "contexts are far below 2^52")]
            let original = yarn.original_context as f64;
            // The dimension whose wavelength turns `rotations` times over the original context.
            let corrected =
                |rotations: f64| dim * (original / (rotations * 2.0 * PI)).ln() / (2.0 * base.ln());
            let low = corrected(f64::from(yarn.beta_fast)).floor().max(0.0);
            let high = corrected(f64::from(yarn.beta_slow)).ceil().min(dim - 1.0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the reference ramps in f32"
            )]
            let (low, span) = (low as f32, (high - low).max(1e-3) as f32);
            for (i, freq) in freqs.iter_mut().enumerate() {
                #[expect(clippy::cast_precision_loss, reason = "rotated widths are small")]
                let ramp = ((i as f32 - low) / span).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                *freq = *freq / yarn.factor * (1.0 - smooth) + *freq * smooth;
            }
        }
        Self { freqs }
    }

    /// The rotation at `position`.
    #[must_use]
    pub fn at(&self, position: Position) -> Rotation {
        self.among([position.0; 3], InTurn(0))
    }

    /// The rotation of a token at the time, the row and the column of `place`, by which the pairs turn as `in_turn` says.
    #[must_use]
    pub fn among(&self, place: [u32; 3], InTurn(in_turn): InTurn) -> Rotation {
        #[expect(
            clippy::cast_precision_loss,
            reason = "the reference multiplies in f32"
        )]
        let place = place.map(|at| at as f32);
        let turned = |(pair, freq): (usize, &f32)| {
            let side = if pair < in_turn { pair % 3 } else { 0 };
            (place[side] * freq).sin_cos()
        };
        let (sin, cos) = self.freqs.iter().enumerate().map(turned).unzip();
        Rotation { cos, sin }
    }
}

impl Rope {
    /// The rotations at `tokens` positions from `start`, as the GPU reads them: per position, a
    /// cosine and a sine per pair, side by side.
    #[must_use]
    pub fn table(&self, start: Position, tokens: usize) -> Vec<f32> {
        self.table_at((start.0..).take(tokens).map(Position))
    }

    /// The rotations at `positions`, laid out as [`Rope::table`] lays them out.
    fn table_at(&self, positions: impl IntoIterator<Item = Position>) -> Vec<f32> {
        let pairs = |rotation: Rotation| rotation.cos.into_iter().zip(rotation.sin);
        (positions.into_iter().flat_map(|p| pairs(self.at(p))))
            .flat_map(<[f32; 2]>::from)
            .collect()
    }
}

/// The tables of a pass's positions on a GPU, one for each rope and spacing of the positions:
/// uploaded once for every layer and step that turns by the rope there.
#[derive(Debug, Default)]
pub struct GpuTables {
    tables: Vec<GpuTable>,
}

/// A rope's table at `count` positions from `start`, `step` apart, on a GPU.
#[derive(Debug)]
struct GpuTable {
    rope: Rope,
    start: Position,
    step: u32,
    count: usize,
    rows: Arc<Buffer<f32>>,
}

impl GpuTables {
    /// [`Rope::table`] of `rope` at `tokens` positions from `start`, on `gpu`: uploaded unless
    /// the tables hold it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the table.
    pub fn of(
        &mut self,
        gpu: &Gpu,
        rope: &Rope,
        start: Position,
        tokens: usize,
    ) -> Result<Arc<Buffer<f32>>, GpuError> {
        self.spaced(gpu, rope, start, 1, tokens)
    }

    /// [`GpuTables::of`] at `count` positions `step` apart, as groups of `step` tokens start.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take the table.
    ///
    /// # Panics
    ///
    /// When `step` is zero.
    pub fn spaced(
        &mut self,
        gpu: &Gpu,
        rope: &Rope,
        start: Position,
        step: u32,
        count: usize,
    ) -> Result<Arc<Buffer<f32>>, GpuError> {
        let held =
            |t: &&GpuTable| t.rope == *rope && (t.start, t.step, t.count) == (start, step, count);
        if let Some(table) = self.tables.iter().find(held) {
            return Ok(Arc::clone(&table.rows));
        }
        let positions = (start.0..).step_by(step as usize).take(count);
        let rows = gpu.upload(&rope.table_at(positions.map(Position)))?;
        // A pass's later layers take its last tokens alone, never its earlier positions again.
        self.tables.retain(|t| t.rope != *rope || t.step != step);
        let table = GpuTable {
            rope: rope.clone(),
            start,
            step,
            count,
            rows: Arc::new(rows),
        };
        let rows = Arc::clone(&table.rows);
        self.tables.push(table);
        Ok(rows)
    }
}

impl Rotation {
    /// Rotates each pair of adjacent values of `x` forward.
    ///
    /// # Panics
    ///
    /// When `x` does not hold a pair per frequency.
    pub fn apply(&self, x: &mut [f32]) {
        self.turn(x, 1.0);
    }

    /// Rotates each pair of adjacent values of `x` back.
    ///
    /// # Panics
    ///
    /// When `x` does not hold a pair per frequency.
    pub fn undo(&self, x: &mut [f32]) {
        self.turn(x, -1.0);
    }

    fn turn(&self, x: &mut [f32], direction: f32) {
        let (pairs, rest) = x.as_chunks_mut::<2>();
        assert!(
            rest.is_empty() && pairs.len() == self.cos.len(),
            "a pair per frequency"
        );
        for ((pair, &cos), &sin) in pairs.iter_mut().zip(&self.cos).zip(&self.sin) {
            let [a, b] = *pair;
            let sin = sin * direction;
            *pair = [a * cos - b * sin, a * sin + b * cos];
        }
    }
}
