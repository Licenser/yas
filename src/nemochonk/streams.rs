//! How Mistral 5's layers read a token's residual streams and write to them: by weights that are the
//! same for every token.

#[cfg(test)]
mod tests;

use crate::backend::Backend;
use crate::experts::STEP_TOKENS;
use crate::gpu::{Buffer, Bytes, Choice, Formed, Forms, GpuError, Slice, Way};
use crate::rows::{RowKernels, SharedToken, StreamRead, StreamWrite, blocks_of_write};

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

/// A write to a pass's streams and the reads after it, as [`TokenStreams::each_read`] begins with them until yas has
/// timed both ways.
#[derive(Clone, Copy)]
struct WriteThenReads {
    /// Whether the GPU captures a pass of a few tokens, whose work then runs beside other work of it.
    captures: bool,
    multiprocessors: u32,
    tokens: usize,
    streams: usize,
    /// Floats of the tokens' streams.
    floats: usize,
    /// Whether rows are added to the update's.
    beside: bool,
    reads: usize,
}

impl WriteThenReads {
    /// Whether the write begins in a launch of its own, before the reads'.
    fn begins_apart(self, backend: &dyn Backend) -> bool {
        let timed = backend.streams_apart();
        let lone = self.reads == 1 && timed.contains(&Bytes(self.floats * size_of::<f32>()));
        lone || self.captures && self.leaves_room()
    }

    /// Whether the write of a few tokens is a launch that leaves the GPU room for what runs beside it.
    fn leaves_room(self) -> bool {
        // A mixer's write before a lone read runs beside the experts, which take the other half.
        let share = if self.reads == 1 && !self.beside {
            2
        } else {
            1
        };
        self.tokens <= STEP_TOKENS
            && blocks_of_write(self.floats / self.streams) <= self.multiprocessors / share
    }
}

/// The streams of a pass's tokens, their writes made when [`Writes`] says.
pub(crate) struct TokenStreams<'w> {
    values: Buffer<f32>,
    /// Floats of a token's streams.
    width: usize,
    writes: Writes<Pending<'w>>,
}

/// A write to make, for each token the sum of its row of `update` and its rows of those `beside` them, in order.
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

    /// Writes the rows of `update` to them by `write`, each token's rows of those `beside` added to its row in order.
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

    /// The rows each of `reads` reads from them, in the forms given with it, after the write that waits for them: made in
    /// their launch, or in its own before theirs beside each other, whichever is quicker.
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
            let rows = (kernels.gpu).each_beside(READS, |at| {
                let (read, forms) = reads[at];
                read.of(kernels, values, forms)
            })?;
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
        let rows_beside = pending.as_kernels_take_it().rows_beside();
        let [begun, most] = kernels.parts_of_write(floats, &pending.as_kernels_take_it(), &of);
        let count = |n: usize| u32::try_from(n).expect("counts fit in u32");
        let choice = Choice::StreamWrite {
            streams: count(reads[0].0.weights.len()),
            columns: count(reads[0].0.norm.len()),
            reads: count(READS),
            rows_beside: count(rows_beside),
        };
        let clusters = kernels.writes_in_cluster(reads[0].0.norm.len());
        let write = WriteThenReads {
            captures: gpu.captures(),
            multiprocessors: gpu.multiprocessors(),
            tokens,
            streams: reads[0].0.weights.len(),
            floats,
            beside: pending.beside.is_some(),
            reads: READS,
        };
        // TODO: time whole passes on a Blackwell card that begin in a cluster: its launch leaves less room beside it.
        let begun = if write.begins_apart(gpu.backend()) {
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
        let width = update.len() / self.tokens();
        // TODO: add the rows beside in the write's own launch.
        if let Some(beside) = &write.beside {
            kernels.add_rows(&mut update, beside, width)?;
        }
        kernels.write_streams(&mut self.values, &update, weights, width)
    }

    /// Makes the write that waits, and gives their values.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn settle(&mut self, kernels: &RowKernels) -> Result<&mut Slice<f32>, GpuError> {
        if let Some(write) = self.writes.settle() {
            self.make(kernels, write)?;
        }
        Ok(&mut self.values)
    }

    /// Their values by the writes made so far.
    pub fn made(&mut self) -> &mut Slice<f32> {
        &mut self.values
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
