//! How Mistral 5's layers read a token's residual streams and write to them: by weights that are the
//! same for every token.

#[cfg(test)]
mod tests;

use crate::backend::Backend;
use crate::gpu::{Buffer, Bytes, Choice, Formed, Forms, GpuError, Slice, Way};
use crate::rows::{RowKernels, SharedToken, StreamRead, StreamWrite};

/// A read of the streams: their weighted sum, normed.
pub(crate) struct Read {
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
    // TODO: take so many of a long pass's tokens at once, from the write on, as Qwen4's reads do, for yas to time.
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
pub(crate) struct Write(pub Buffer<f32>);

/// When a pass's writes to its streams are made: each at once, or the last by the reads after it.
#[derive(Debug)]
pub(super) struct Writes<W> {
    /// The last write, which the reads after it are to make.
    waiting: Option<W>,
    /// Whether each write is made at once.
    at_once: bool,
}

impl<W> Default for Writes<W> {
    fn default() -> Self {
        Self {
            waiting: None,
            at_once: false,
        }
    }
}

impl<W> Writes<W> {
    /// Has each write made at once from here on, or lets the last wait for its reads again.
    ///
    /// # Panics
    ///
    /// When a write waits that is to be made at once.
    pub fn make_at_once(&mut self, at_once: bool) {
        assert!(!at_once || !self.waits(), "no write waits");
        self.at_once = at_once;
    }

    /// Whether a write waits for the reads after it.
    pub fn waits(&self) -> bool {
        self.waiting.is_some()
    }

    /// Takes in `write` and gives the write to make now: itself at once, else the one that waited.
    pub fn write(&mut self, write: W) -> Option<W> {
        if self.at_once {
            return Some(write);
        }
        self.waiting.replace(write)
    }

    /// The write that waits, to make now.
    pub fn settle(&mut self) -> Option<W> {
        self.waiting.take()
    }
}

/// Whether a write to `floats` floats of a pass's streams runs in the launch of the `reads` reads after it until both
/// ways are timed.
// TODO: begin apart at one token: a pass of Mistral 5 Nano takes 0.1 ms less so on an A40 and on an RTX 2080 Ti.
fn joins(backend: &dyn Backend, floats: usize, reads: usize) -> bool {
    let apart = backend.streams_apart();
    reads > 1 || !apart.contains(&Bytes(floats * size_of::<f32>()))
}

/// The streams of a pass's tokens, their writes made when [`Writes`] says.
pub(crate) struct TokenStreams<'w> {
    values: Buffer<f32>,
    /// Floats of a token's streams.
    width: usize,
    writes: Writes<Pending<'w>>,
}

/// A write to make: the sum of `update`'s rows and those `beside` them, a row for each token.
struct Pending<'w> {
    update: Buffer<f32>,
    beside: Option<Buffer<f32>>,
    write: &'w Write,
}

impl Pending<'_> {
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
            writes: Writes::default(),
        }
    }

    /// Has each write made at once, in the memory that work captured ahead reads, or lets writes wait again.
    ///
    /// # Panics
    ///
    /// When a write waits that is to be made at once.
    pub fn write_at_once(&mut self, at_once: bool) {
        self.writes.make_at_once(at_once);
    }

    /// How many tokens they are of.
    pub fn tokens(&self) -> usize {
        self.values.len() / self.width
    }

    /// Whether a write waits for the reads after it.
    pub fn waits(&self) -> bool {
        self.writes.waits()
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
        let pending = Pending {
            update,
            beside,
            write,
        };
        match self.writes.write(pending) {
            Some(now) => self.make(kernels, now),
            None => Ok(()),
        }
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
        let [rows] = self.each_read(kernels, [(read, forms)])?;
        Ok(rows)
    }

    /// The rows each of `reads` reads from them, in the forms given with it, after the write that waits for them: in
    /// their launch or in its own, whichever is quicker.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn each_read<const READS: usize>(
        &mut self,
        kernels: &RowKernels,
        reads: [(&Read, Forms); READS],
    ) -> Result<[Formed; READS], GpuError> {
        let alone = |values: &Slice<f32>| {
            let rows = reads.map(|(read, forms)| read.of(kernels, values, forms));
            let rows: Vec<_> = rows.into_iter().collect::<Result<_, _>>()?;
            Ok(rows
                .try_into()
                .unwrap_or_else(|_| unreachable!("rows for each read")))
        };
        let Some(pending) = self.writes.settle() else {
            return alone(&self.values);
        };
        let gpu = kernels.gpu;
        let (floats, tokens) = (self.values.len(), self.tokens());
        let of = reads.map(|(read, forms)| (read.as_kernels_take_it(), forms));
        let [begun, most] = kernels.parts_of_write(floats, &pending.as_kernels_take_it(), &of);
        let count = |n: usize| u32::try_from(n).expect("counts fit in u32");
        let choice = Choice::StreamWrite {
            streams: count(reads[0].0.weights.len()),
            columns: count(reads[0].0.norm.len()),
            reads: count(READS),
            beside: pending.beside.is_some(),
        };
        let clusters = kernels.writes_in_cluster(reads[0].0.norm.len());
        let begun = if !joins(gpu.backend(), floats, READS) {
            Way::Apart
        } else if begun == 1 {
            Way::Together
        } else if clusters {
            Way::InCluster
        } else {
            Way::TogetherInParts
        };
        let runs = |way| match way {
            Way::TogetherInParts => most > 1,
            Way::InCluster => clusters,
            _ => true,
        };
        gpu.choose(choice, tokens, begun, runs, |way| {
            if way == Way::Apart {
                self.make(kernels, pending)?;
                return alone(&self.values);
            }
            let shared = match way {
                Way::InCluster => SharedToken::Cluster,
                Way::TogetherInParts => SharedToken::Parts(most),
                _ => SharedToken::Parts(1),
            };
            let write = pending.as_kernels_take_it();
            kernels.write_and_read_streams(&mut self.values, &write, of, shared)
        })
    }

    /// Makes `write` in launches of its own.
    fn make(&mut self, kernels: &RowKernels, write: Pending<'w>) -> Result<(), GpuError> {
        let (mut update, Write(weights)) = (write.update, write.write);
        // TODO: add the rows beside in the write's own launch.
        if let Some(beside) = &write.beside {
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
        if let Some(write) = self.writes.settle() {
            self.make(kernels, write)?;
        }
        Ok(self.values)
    }
}
