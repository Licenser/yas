//! Device memory handed out in spans of large blocks, and large allocations kept for the next ones,
//! as each allocation of OpenCL's own is a call to the driver, and NVIDIA's take milliseconds once a
//! hundred are live.

use std::collections::{BTreeMap, VecDeque};

/// The bytes of a block taken from OpenCL.
pub(super) const BLOCK: usize = 64 << 20;

/// Allocations of this many bytes and more are OpenCL's own, as a block would hold few of them.
pub(super) const ALONE: usize = BLOCK / 4;

/// The alignment of each span, which OpenCL gives its own allocations too.
pub(super) const SPAN_ALIGN: usize = 256;

/// A kept allocation serves one that leaves at most this part of it unused: passes of about as many
/// tokens take about as much.
const SLACK: usize = 8;

/// The blocks and the spans of them not handed out, and the large allocations.
#[derive(Debug, Default)]
pub(super) struct Heap {
    blocks: Vec<Block>,
    /// The sizes of OpenCL's own allocations of [`ALONE`] bytes and more, by address.
    large: BTreeMap<u64, usize>,
    /// Those of them not handed out, the longest kept first.
    kept: VecDeque<u64>,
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
    /// `bytes` of the memory there is, at their address: a kept allocation of about their size where
    /// they are many, else a span of a block.
    pub(super) fn take(&mut self, bytes: usize) -> Option<u64> {
        let bytes = span(bytes);
        if bytes >= ALONE {
            let fits = |&(_, size): &(usize, usize)| size >= bytes && size - bytes <= size / SLACK;
            let sizes = self.kept.iter().map(|at| self.large[at]).enumerate();
            let (index, _) = sizes.filter(fits).min_by_key(|&(_, size)| size)?;
            return self.kept.remove(index);
        }
        self.blocks.iter_mut().find_map(|block| {
            let (&offset, &len) = block.free.iter().find(|&(_, &len)| len >= bytes)?;
            block.free.remove(&offset);
            if len > bytes {
                block.free.insert(offset + bytes, len - bytes);
            }
            Some(block.at + offset as u64)
        })
    }

    /// The bytes to take from OpenCL for an allocation of `bytes`: as many where they are many, else
    /// a block.
    pub(super) fn grows_by(bytes: usize) -> usize {
        let bytes = span(bytes);
        if bytes >= ALONE { bytes } else { BLOCK }
    }

    /// Adds OpenCL's allocation at `at` of the bytes [`Heap::grows_by`] gives for `bytes`, and hands
    /// `bytes` of it out, at their address.
    pub(super) fn grow(&mut self, at: u64, bytes: usize) -> u64 {
        let size = Self::grows_by(bytes);
        if span(bytes) >= ALONE {
            self.large.insert(at, size);
            return at;
        }
        self.blocks.push(Block {
            at,
            size,
            free: BTreeMap::from([(0, size)]),
        });
        self.take(bytes).expect("a span of a whole block")
    }

    /// Takes the allocations kept longest out, until they hold `bytes` or none is left, at their
    /// addresses and with their sizes, to release.
    pub(super) fn shed(&mut self, bytes: usize) -> Vec<(u64, usize)> {
        let (mut shed, mut held) = (Vec::new(), 0);
        while held < bytes
            && let Some(at) = self.kept.pop_front()
        {
            let size = self.large.remove(&at).expect("the size of each allocation");
            shed.push((at, size));
            held += size;
        }
        shed
    }

    /// Takes back the `bytes` at `at`: keeps a large allocation, and gives the block of a span at its
    /// address and size to release, where it is whole beside another whole one.
    ///
    /// # Panics
    ///
    /// When no block holds the span.
    pub(super) fn give(&mut self, at: u64, bytes: usize) -> Option<(u64, usize)> {
        if self.large.contains_key(&at) {
            self.kept.push_back(at);
            return None;
        }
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

    /// The bytes of the blocks and large allocations not handed out.
    pub(super) fn unused(&self) -> usize {
        let spans = self.blocks.iter().flat_map(|block| block.free.values());
        let kept = self.kept.iter().map(|at| &self.large[at]);
        spans.chain(kept).sum()
    }

    /// OpenCL's allocations it holds, at their addresses and with their sizes.
    pub(super) fn held(&self) -> impl Iterator<Item = (u64, usize)> {
        let blocks = self.blocks.iter().map(|block| (block.at, block.size));
        blocks.chain(self.large.iter().map(|(&at, &size)| (at, size)))
    }
}

#[cfg(test)]
mod tests;
