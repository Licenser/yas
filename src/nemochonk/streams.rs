//! How Mistral 5's layers read a token's residual streams and write to them: by weights that are the
//! same for every token.

#[cfg(test)]
mod tests;

use crate::gpu::{Buffer, Formed, Forms, GpuError, Slice};
use crate::rows::{RowKernels, StreamRead, StreamWrite};
use crate::tokens::TokenCount;

/// A read of the streams: their weighted sum, normed.
pub(super) struct Read {
    /// A weight for each stream.
    pub weights: Buffer<f32>,
    pub norm: Buffer<f32>,
    pub eps: f32,
}

impl Read {
    /// Floats of a token's streams.
    pub fn width(&self) -> usize {
        self.weights.len() * self.norm.len()
    }

    /// The rows it reads from the tokens of `streams`, in `forms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn of(
        &self,
        kernels: &RowKernels,
        streams: &Slice<f32>,
        forms: Forms,
    ) -> Result<Formed, GpuError> {
        kernels.read_streams(streams, &self.as_kernels_take_it(), forms)
    }

    fn as_kernels_take_it(&self) -> StreamRead<'_> {
        StreamRead {
            weights: &self.weights,
            norm: &self.norm,
            eps: self.eps,
        }
    }
}

/// A write to the streams: for each, the weights of them all and then that of the update.
pub(super) struct Write(pub Buffer<f32>);

/// The streams of a pass's tokens. From the token count that the GPU's backend names on, the last write
/// to them waits for the next read, which makes it in its own launch, unless writes are made at once.
pub(super) struct TokenStreams<'w> {
    values: Buffer<f32>,
    /// Floats of a token's streams.
    width: usize,
    waiting: Option<Waiting<'w>>,
    /// Whether each write is made at once, into the memory the streams lie in.
    at_once: bool,
}

/// A write that waits: the sum of `update`'s rows and those `beside` them, a row for each token.
struct Waiting<'w> {
    update: Buffer<f32>,
    beside: Option<Buffer<f32>>,
    write: &'w Write,
}

impl Waiting<'_> {
    fn as_kernels_take_it(&self) -> StreamWrite<'_> {
        StreamWrite {
            update: &self.update,
            beside: self.beside.as_deref(),
            weights: &self.write.0,
        }
    }
}

impl<'w> TokenStreams<'w> {
    /// The streams in `values`, `width` floats for each token.
    pub fn new(values: Buffer<f32>, width: usize) -> Self {
        Self {
            values,
            width,
            waiting: None,
            at_once: false,
        }
    }

    /// Has each write made at once, into the memory the streams lie in, or lets writes wait again. At
    /// once is for work captured ahead: writes queued after it run before it, and it reads what they leave.
    ///
    /// # Panics
    ///
    /// When a write waits that is to be made at once.
    pub fn write_at_once(&mut self, at_once: bool) {
        assert!(!at_once || self.waiting.is_none(), "no write waits");
        self.at_once = at_once;
    }

    /// How many tokens they are of.
    pub fn tokens(&self) -> usize {
        self.values.len() / self.width
    }

    /// Whether a write waits for the read after it, which then makes both in one launch.
    pub fn joins(&self, kernels: &RowKernels) -> bool {
        let from = kernels.gpu.backend().joined_streams_from();
        !self.at_once && TokenCount::of(self.tokens()) >= from
    }

    /// Writes the rows of `update`, those `beside` them added, to them by `write`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn write(
        &mut self,
        kernels: &RowKernels,
        update: Buffer<f32>,
        beside: Option<Buffer<f32>>,
        write: &'w Write,
    ) -> Result<(), GpuError> {
        self.settle(kernels)?;
        self.waiting = Some(Waiting {
            update,
            beside,
            write,
        });
        if self.joins(kernels) {
            return Ok(());
        }
        self.settle(kernels)
    }

    /// The rows `read` reads from them, in `forms`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn read(
        &mut self,
        kernels: &RowKernels,
        read: &Read,
        forms: Forms,
    ) -> Result<Formed, GpuError> {
        let Some(waiting) = self.waiting.take() else {
            return read.of(kernels, &self.values, forms);
        };
        let write = waiting.as_kernels_take_it();
        let read = read.as_kernels_take_it();
        let reads = [(read, forms)];
        let [rows] = kernels.write_and_read_streams(&mut self.values, &write, reads)?;
        Ok(rows)
    }

    /// The rows each of `reads` reads from them, in the forms given with it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn read_twice(
        &mut self,
        kernels: &RowKernels,
        reads: [(&Read, Forms); 2],
    ) -> Result<[Formed; 2], GpuError> {
        let Some(waiting) = self.waiting.take() else {
            let [first, second] = reads.map(|(read, forms)| read.of(kernels, &self.values, forms));
            return Ok([first?, second?]);
        };
        let reads = reads.map(|(read, forms)| (read.as_kernels_take_it(), forms));
        kernels.write_and_read_streams(&mut self.values, &waiting.as_kernels_take_it(), reads)
    }

    /// Makes the write that waits, if any.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn settle(&mut self, kernels: &RowKernels) -> Result<(), GpuError> {
        let Some(waiting) = self.waiting.take() else {
            return Ok(());
        };
        let (mut update, Write(weights)) = (waiting.update, waiting.write);
        // TODO: add the rows beside in the write's own launch.
        if let Some(beside) = &waiting.beside {
            kernels.add(&mut update, beside)?;
        }
        let width = update.len() / self.tokens();
        kernels.write_streams(&mut self.values, &update, weights, width)
    }

    /// Their values, every write made.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn settled(mut self, kernels: &RowKernels) -> Result<Buffer<f32>, GpuError> {
        self.settle(kernels)?;
        Ok(self.values)
    }
}
