//! Values that each GPU has its own of, as the copies of a vector of the host's.

#[cfg(test)]
mod tests;

use crate::gpu::Ordinal;
use std::sync::OnceLock;

/// A value for each GPU that asked for one, which stays in its place once made.
#[derive(Debug)]
pub(crate) struct PerGpu<T>(OnceLock<Box<One<T>>>);

/// A GPU's value, and those of the GPUs that asked after it.
#[derive(Debug)]
struct One<T> {
    gpu: Ordinal,
    value: T,
    others: PerGpu<T>,
}

impl<T> Default for PerGpu<T> {
    fn default() -> Self {
        Self(OnceLock::new())
    }
}

impl<T> PerGpu<T> {
    /// The value of `gpu`, which `make` makes when it asks first.
    ///
    /// # Errors
    ///
    /// Those of `make`.
    pub(crate) fn get<E>(
        &self,
        gpu: Ordinal,
        make: impl FnOnce() -> Result<T, E>,
    ) -> Result<&T, E> {
        let mut values = self;
        while let Some(one) = values.0.get() {
            if one.gpu == gpu {
                return Ok(&one.value);
            }
            values = &one.others;
        }
        let mut value = make()?;
        loop {
            let others = Self::default();
            let kept = values.0.set(Box::new(One { gpu, value, others }));
            let one = values.0.get().expect("a value was just set");
            match kept {
                Ok(()) => return Ok(&one.value),
                // Another thread's GPU took the place meanwhile.
                Err(back) => value = back.value,
            }
            values = &one.others;
        }
    }
}
