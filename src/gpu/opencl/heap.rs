//! Device memory handed out in spans of large blocks, as each allocation of OpenCL's own is a call
//! to the driver, and NVIDIA's take milliseconds once a hundred are live.

use std::collections::BTreeMap;

/// The bytes of a block taken from OpenCL.
pub(super) const BLOCK: usize = 64 << 20;

/// Allocations of this many bytes and more are OpenCL's own, as a block would hold few of them.
pub(super) const ALONE: usize = BLOCK / 4;

/// The alignment of each span, which OpenCL gives its own allocations too.
pub(super) const SPAN_ALIGN: usize = 256;

/// The blocks and the spans of them not handed out.
#[derive(Debug, Default)]
pub(super) struct Heap {
    blocks: Vec<Block>,
}

/// A block taken from OpenCL.
#[derive(Debug)]
struct Block {
    at: u64,
    size: usize,
    /// Its spans not handed out, by offset, none touching another.
    free: BTreeMap<usize, usize>,
}

impl Block {
    fn is_whole(&self) -> bool {
        self.free.get(&0) == Some(&self.size)
    }
}

/// The bytes a span of `bytes` takes.
pub(super) fn span(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(SPAN_ALIGN)
}

impl Heap {
    /// A span of `bytes` from the blocks there are, at its address.
    pub(super) fn take(&mut self, bytes: usize) -> Option<u64> {
        let bytes = span(bytes);
        self.blocks.iter_mut().find_map(|block| {
            let (&offset, &len) = block.free.iter().find(|&(_, &len)| len >= bytes)?;
            block.free.remove(&offset);
            if len > bytes {
                block.free.insert(offset + bytes, len - bytes);
            }
            Some(block.at + offset as u64)
        })
    }

    /// Adds the block of `size` bytes at `at`, all of it free.
    pub(super) fn add(&mut self, at: u64, size: usize) {
        self.blocks.push(Block {
            at,
            size,
            free: BTreeMap::from([(0, size)]),
        });
    }

    /// Takes back the span of `bytes` at `at`, and gives the block at its address and size to
    /// release, where it is whole beside another whole one.
    ///
    /// # Panics
    ///
    /// When no block holds the span.
    pub(super) fn give(&mut self, at: u64, bytes: usize) -> Option<(u64, usize)> {
        let index = (self.blocks.iter())
            .position(|block| block.at <= at && at < block.at + block.size as u64)
            .expect("a span of a block");
        let block = &mut self.blocks[index];
        let mut offset = usize::try_from(at - block.at).expect("an offset within a block");
        let mut len = span(bytes);
        if let Some((&before, &before_len)) = block.free.range(..offset).next_back()
            && before + before_len == offset
        {
            block.free.remove(&before);
            offset = before;
            len += before_len;
        }
        if let Some(after_len) = block.free.remove(&(offset + len)) {
            len += after_len;
        }
        block.free.insert(offset, len);
        let spare = |block: &Block| block.is_whole();
        if !spare(block) || self.blocks.iter().filter(|block| spare(block)).count() < 2 {
            return None;
        }
        let released = self.blocks.swap_remove(index);
        Some((released.at, released.size))
    }

    /// The bytes of the blocks not handed out.
    pub(super) fn unused(&self) -> usize {
        (self.blocks.iter())
            .flat_map(|block| block.free.values())
            .sum()
    }

    /// The blocks, at their addresses and with their sizes.
    pub(super) fn blocks(&self) -> impl Iterator<Item = (u64, usize)> {
        self.blocks.iter().map(|block| (block.at, block.size))
    }
}

#[cfg(test)]
mod tests;
