//! Experts whose products are activated in the launch that multiplies them, where the activation is the squared `ReLU`.

use super::lists::{PicksByExpert, as_u32};
use super::{Activation, Weighed};
use crate::gpu::{
    Buffer, EachRounding, Form, Gpu, GpuError, GpuMatrix, Int8Rows, Slice, SquaredRows, TokenRows,
    int8_row_bytes,
};
use crate::quant::Rounding;
use crate::rows::{Activated, RowKernels};
use std::ops::Deref;

/// Values activated in the launches of their products from which a pass gains more than the further launches and copies
/// cost, as timed on an A40 with prefills of 64 to 1,024 tokens: 1,024 picks of 4,096 values. Tests take any.
// TODO: have yas time it on each card, and list it among the settings in `yas profile`.
const LEAST_VALUES: usize = if cfg!(test) { 1 } else { 1 << 22 };

/// The activated rows of a pass's picks, which [`Squared::multiply`] and then [`Squared::finish`] write.
pub(super) struct Squared {
    limit: f32,
    sent: Weighed,
    rows: EachRounding<Buffer<u8>>,
    /// The picks whose products are floats.
    left: Vec<(usize, usize)>,
}

impl Squared {
    /// Those of `picks` through the matrices `ups`, each row in `form` with its rounding of `roundings`, in buffers
    /// for `capacity` rows of `hidden`; none where launches that do both do not pay.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn of(
        gpu: &Gpu,
        activation: Activation,
        (ups, picks): (&[&GpuMatrix], &PicksByExpert),
        (form, roundings): (Form, impl Iterator<Item = Rounding>),
        (capacity, hidden): (usize, usize),
    ) -> Result<Option<Self>, GpuError> {
        let (Activation::SquaredRelu { limit }, Form::Int8(taken)) = (activation, form) else {
            return Ok(None);
        };
        let squared =
            (ups.iter().zip(&picks.spans)).filter(|&(up, &(_, picks))| gpu.squares(up, picks));
        if squared.map(|(_, (_, picks))| picks * hidden).sum::<usize>() < LEAST_VALUES {
            return Ok(None);
        }
        // TODO: keep the floats' buffer out of passes whose every pick is activated in its launch.
        let bytes = capacity * int8_row_bytes(hidden);
        Ok(Some(Self {
            limit,
            sent: Weighed::sent(gpu, picks.weights.iter().copied(), roundings, [])?,
            // SAFETY: the launches write the row of each pick; only those are read.
            rows: taken.each(|_| unsafe { gpu.unwritten::<u8>(bytes) })?,
            left: Vec::new(),
        }))
    }

    /// Multiplies `ups` with their `spans` of the rows of `x` that `listed` names, into the activated rows or, as
    /// [`Gpu::grouped_products`] does, into `floats`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn multiply(
        &mut self,
        gpu: &Gpu,
        (ups, spans): (&[&GpuMatrix], &[(usize, usize)]),
        x: &EachRounding<impl Deref<Target = Slice<u8>>>,
        listed: Option<&[u32]>,
        floats: &mut Slice<f32>,
    ) -> Result<(), GpuError> {
        let (weights, taken) = (self.sent.weights(), self.sent.roundings());
        let squared = SquaredRows {
            limit: self.limit,
            weights: &weights,
            taken: taken.as_ref(),
            rows: &mut self.rows,
        };
        let (ups, spans) = gpu.grouped_squared_products(ups, spans, x, listed, squared)?;
        gpu.grouped_products(&ups, &spans, x, listed, floats)?;
        self.left = spans;
        Ok(())
    }

    /// The activated rows, once the products left in `floats` are activated.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub(super) fn finish(
        mut self,
        kernels: &RowKernels,
        floats: &mut Slice<f32>,
        hidden: usize,
    ) -> Result<TokenRows<'static>, GpuError> {
        let left = self
            .left
            .iter()
            .flat_map(|&(first, picks)| first..first + picks);
        let named: Vec<u32> = left.map(as_u32).collect();
        if !named.is_empty() {
            let (weights, taken) = (self.sent.weights(), self.sent.roundings());
            let named = kernels.gpu.upload(&named)?;
            let products = &mut floats.slice_mut(..weights.len() * hidden);
            let activation = Activation::SquaredRelu { limit: self.limit };
            let to = Activated::Int8(&mut self.rows, taken.as_ref());
            kernels.activate_named(
                products,
                None,
                &weights,
                Some(&named.slice(..)),
                activation,
                to,
            )?;
        }
        Ok(TokenRows::Int8(self.rows.map(Int8Rows::Own)))
    }
}
