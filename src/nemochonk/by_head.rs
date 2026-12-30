//! The order of a delta net's keys and values where a file's rows of them go head by head.

#[cfg(test)]
mod tests;

use crate::delta::DeltaSizes;
use crate::gpu::{Buffer, Gpu, GpuError};
use crate::rows::RowKernels;
use std::sync::{Arc, Mutex, PoisonError};

/// Puts the keys or the values of tokens in the order that a delta net reads: update by update, each head by head.
pub(super) struct ByHead {
    heads: usize,
    updates: usize,
    /// [`order`] for the longest pass so far that took it.
    order: Mutex<Option<Arc<Buffer<u32>>>>,
}

impl ByHead {
    /// For nets of `sizes`.
    pub fn new(sizes: &DeltaSizes) -> Self {
        Self {
            heads: sizes.value_heads,
            updates: sizes.updates,
            order: Mutex::default(),
        }
    }

    /// The order for at least `tokens` tokens, uploaded only for a pass longer than any before.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold or take it.
    pub fn order(&self, gpu: &Gpu, tokens: usize) -> Result<Arc<Buffer<u32>>, GpuError> {
        let listed = tokens * self.heads * self.updates;
        let mut held = self.order.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(order) = held.as_ref().filter(|order| order.len() >= listed) {
            return Ok(Arc::clone(order));
        }
        let order: Vec<u32> = order(self.heads, self.updates).take(listed).collect();
        Ok(Arc::clone(held.insert(Arc::new(gpu.upload(&order)?))))
    }

    /// The rows of `products`, `width` values a token that go head by head, each head's update by update, in the net's
    /// order.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn by_update(
        &self,
        rows: &RowKernels,
        products: &Buffer<f32>,
        width: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let (tokens, runs) = (products.len() / width, self.heads * self.updates);
        let order = self.order(rows.gpu, tokens)?;
        rows.gather_rows(products, &order.slice(..tokens * runs), width / runs)
    }
}

/// Which run of a head's values for an update, counted through the tokens' products, comes next in a net's order.
fn order(heads: usize, updates: usize) -> impl Iterator<Item = u32> {
    let heads = 0..u32::try_from(heads).expect("a net's heads");
    let updates = 0..u32::try_from(updates).expect("a net's updates");
    (0..).flat_map(move |token| {
        let (heads, each) = (heads.clone(), updates.end);
        updates.clone().flat_map(move |update| {
            let count = heads.end;
            (heads.clone()).map(move |head| (token * count + head) * each + update)
        })
    })
}
