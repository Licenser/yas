//! Matrices read into memory the process owns: read from the disk once, multiplied from memory.

#[cfg(test)]
mod tests;

use super::{Layout, Matrix};
use crate::gguf::Gguf;
use crate::probes;
use memmap2::{Advice, Mmap, MmapMut};
use rayon::prelude::*;
use std::sync::{Arc, Once};
use std::{fmt, io, mem};

/// Bytes a worker reads at a time: a huge page.
const PIECE: usize = 2 << 20;

/// A matrix whose rows are in memory the process owns, in a region it shares with the matrices
/// read in with it.
#[derive(Clone)]
pub struct Resident {
    layout: Layout,
    memory: Arc<Mmap>,
    at: usize,
}

impl Resident {
    /// `matrix`, a tensor of `gguf`, read from its file into a region of its own.
    ///
    /// # Errors
    ///
    /// As [`read_in`].
    pub fn read(gguf: &Gguf, matrix: Matrix<'_>) -> io::Result<Self> {
        Ok(read_in(gguf, &[matrix])?.remove(0))
    }

    /// `matrix` copied into a region of its own, as [`Resident::read`] reads a tensor.
    #[cfg(test)]
    #[must_use]
    pub fn copy(matrix: Matrix<'_>) -> Self {
        copied(&[matrix]).remove(0)
    }

    /// The matrix, its rows read from memory.
    #[must_use]
    pub fn matrix(&self) -> Matrix<'_> {
        let end = self.at + self.layout.rows * self.layout.row_bytes;
        Matrix {
            layout: self.layout,
            bytes: &self.memory[self.at..end],
        }
    }
}

impl fmt::Debug for Resident {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Resident").field(&self.matrix()).finish()
    }
}

/// `matrices`, tensors of `gguf`, read from its files into one region of anonymous memory, in
/// huge pages where the kernel gives them, by the workers of the global pool; locked there where
/// the process's limit allows.
///
/// # Errors
///
/// [`io::Error`] when the memory cannot be mapped or a file cannot be read, of kind
/// [`io::ErrorKind::InvalidInput`] when a matrix lies outside `gguf`.
pub fn read_in(gguf: &Gguf, matrices: &[Matrix<'_>]) -> io::Result<Vec<Resident>> {
    filled(matrices, |part, into| gguf.read(part, into))
}

/// `matrices` copied into one region, as [`read_in`] reads tensors.
#[cfg(test)]
fn copied(matrices: &[Matrix<'_>]) -> Vec<Resident> {
    let copy = |part: &[u8], into: &mut [u8]| {
        into.copy_from_slice(part);
        Ok(())
    };
    filled(matrices, copy).unwrap()
}

/// `matrices` in one region, each piece of their bytes filled by `fill` from the piece of the
/// matrix it stands for.
fn filled(
    matrices: &[Matrix<'_>],
    fill: impl Fn(&[u8], &mut [u8]) -> io::Result<()> + Sync,
) -> io::Result<Vec<Resident>> {
    let total = matrices.iter().map(|m| m.bytes.len()).sum();
    if total == 0 {
        return Ok(Vec::new());
    }
    probes::read_in_start(matrices.len(), total);
    let mut memory = MmapMut::map_anon(total)?;
    // Huge pages are a hint: memory without them holds the same rows.
    memory.advise(Advice::HugePage).ok();
    let mut rest = &mut memory[..];
    let parts: Vec<&mut [u8]> = (matrices.iter())
        .map(|m| {
            let (part, tail) = mem::take(&mut rest).split_at_mut(m.bytes.len());
            rest = tail;
            part
        })
        .collect();
    parts
        .into_par_iter()
        .zip(matrices)
        .try_for_each(|(part, m)| {
            let pieces = part.par_chunks_mut(PIECE).zip(m.bytes.par_chunks(PIECE));
            pieces.try_for_each(|(to, from)| fill(from, to))
        })?;
    let memory = memory.make_read_only()?;
    if let Err(error) = memory.lock() {
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                %error,
                "weights cannot be locked in memory, so the kernel may swap them out; \
                 RLIMIT_MEMLOCK must hold the weights the CPU multiplies"
            );
        });
    }
    let memory = Arc::new(memory);
    probes::read_in_done(total);
    let mut at = 0;
    Ok(matrices
        .iter()
        .map(|m| {
            let resident = Resident {
                layout: m.layout,
                memory: Arc::clone(&memory),
                at,
            };
            at += m.bytes.len();
            resident
        })
        .collect())
}
