//! The memory of the many matrices that a launch reads through their addresses.

use super::{Access, GpuMatrix, Queue, Slice};
use std::ptr;

/// The addresses of matrices that the work of a queue reads until this drops, each allocation asked
/// for once however many of them lie in it.
// TODO: `StqKernels::run` asks for the memory of each matrix; let it ask through this.
pub(super) struct Reads<'a> {
    queue: &'a Queue,
    /// Each allocation with its start, the last one asked for at the end.
    asked: Vec<(&'a Slice<u8>, u64, Access<'a>)>,
}

impl<'a> Reads<'a> {
    pub(super) fn new(queue: &'a Queue) -> Self {
        let asked = Vec::new();
        Self { queue, asked }
    }

    /// Where the bytes of `matrix` start.
    pub(super) fn address(&mut self, matrix: &'a GpuMatrix) -> u64 {
        let memory: &Slice<u8> = &matrix.memory;
        let known = self
            .asked
            .iter()
            .rposition(|(asked, ..)| ptr::eq(*asked, memory));
        let start = if let Some(known) = known {
            self.asked[known].1
        } else {
            let (start, access) = memory.device_ptr(self.queue);
            self.asked.push((memory, start, access));
            start
        };
        start + matrix.at.start as u64
    }
}
