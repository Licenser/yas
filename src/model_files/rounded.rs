//! Tensors rounded to a coarser type as the model opens, in memory that is read as a file of its own.

use super::listing::{From as Origin, Span};
use super::{FileError, Mapped, ModelFiles, NumberFormat};
use crate::gpu::Bytes;
use crate::host;
use crate::quant::{WeightType, rounding};
use memmap2::MmapMut;
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// What rounding came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Saved {
    pub before: Bytes,
    pub after: Bytes,
}

impl ModelFiles {
    /// Rounds the routed experts whose names start with `prefix` to `Q2_0`, those of coarser types
    /// and of rows that are no whole blocks left as they are; `None` when that is all of them.
    ///
    /// # Errors
    ///
    /// [`FileError::Io`] naming the file they come from when there is no memory for them.
    ///
    /// # Panics
    ///
    /// When a tensor is not as long as its shape, which opening its file has checked.
    pub fn round_experts(&mut self, prefix: &str) -> Result<Option<Saved>, FileError> {
        let to = NumberFormat::Q2_0.layout();
        let mut named = Vec::new();
        for (name, placed) in &self.tensors.0 {
            let row = placed.shape.dims().first().copied().unwrap_or(0);
            let Some(kind) = WeightType::of(placed.kind) else {
                continue;
            };
            let from = placed.kind.layout();
            let smaller = to.bytes * from.block < from.bytes * to.block;
            let whole = row.is_multiple_of(to.block as u64);
            if name.starts_with(prefix) && name.contains("_exps.") && smaller && whole {
                let len = self.view(placed).size() / from.bytes * from.block / to.block * to.bytes;
                let first = placed.from.spans()[0];
                named.push(((first.file, first.bytes.start), name.clone(), kind, len));
            }
        }
        // In the order of the files, which share-weights knows them by.
        named.sort_by_key(|&(first, ..)| first);
        let Some(&((first, _), ..)) = named.first() else {
            return Ok(None);
        };
        let from = self.files[first].path.clone();
        let mut places = Vec::with_capacity(named.len());
        let mut end = 0_usize;
        for (.., len) in &named {
            let start = end.next_multiple_of(host::page());
            end = start + len;
            places.push(start..end);
        }
        let io = |source| FileError::Io {
            path: from.clone(),
            source,
        };
        let (file, mut memory) = memory(end).map_err(io)?;
        let mut before = 0;
        for ((_, name, kind, _), place) in named.iter().zip(&places) {
            let bytes = self.view(&self.tensors.0[name]).bytes();
            before += bytes.len();
            rounding::to_q2_0(*kind, &bytes, &mut memory[place.clone()])
                .expect("whole blocks of both types");
        }
        let at = self.files.len();
        self.files.push(Mapped {
            path: format!("/proc/self/fd/{}", file.as_raw_fd()).into(),
            map: Arc::new(memory.make_read_only().map_err(io)?),
            looked_in: AtomicBool::new(false),
            _memory: Some(file),
            #[cfg(feature = "share-weights")]
            rounded_from: Some(from),
        });
        let mut after = 0;
        for ((_, name, ..), place) in named.iter().zip(places) {
            after += place.len();
            let tensor = self.tensors.0.get_mut(name).expect("a tensor found above");
            tensor.kind = NumberFormat::Q2_0;
            tensor.from = Origin::File(Span {
                file: at,
                bytes: place,
            });
        }
        Ok(Some(Saved {
            before: Bytes(before),
            after: Bytes(after),
        }))
    }
}

/// A file of `len` bytes of memory, and its map.
fn memory(len: usize) -> io::Result<(File, MmapMut)> {
    // SAFETY: the name ends in a zero byte.
    let fd = unsafe { libc::memfd_create(c"yas-rounded".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the system just opened `fd`, which nothing else owns.
    let file = unsafe { File::from_raw_fd(fd) };
    let bytes = libc::off_t::try_from(len).map_err(io::Error::other)?;
    // SAFETY: allocates memory for the file just made.
    let failed = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, bytes) };
    if failed != 0 {
        return Err(io::Error::from_raw_os_error(failed));
    }
    // SAFETY: only this process knows the file, and writes it through this map alone.
    let map = unsafe { MmapMut::map_mut(&file) }?;
    Ok((file, map))
}

#[cfg(test)]
mod tests;
