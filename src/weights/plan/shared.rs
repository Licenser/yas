//! Reads weights by way of memory shared with later runs, which keeps every matrix, those on GPUs too.

#[cfg(test)]
mod tests;

use super::cursor::{Piece, Sizes};
use super::stream::{Place, Readers, Stream};
use super::{Placed, Plan, ReadError, Slot, buffers, distinct};
use crate::gpu::{Bytes, Locked};
use crate::host;
use crate::matrix::{Matrix, Region};
use crate::model_files::Order;
use crate::progress::Phase;
use crate::shared::{self, Extent, Share};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use std::{mem, ptr, thread};

/// The matrices of experts, which lie back to back wherever memory holds them, by the address of the first
/// in the model's files.
#[derive(Default)]
pub(super) struct Joined(HashMap<usize, Vec<usize>>);

/// Where the first bytes of `matrix` lie in the model's files, mapped.
fn address(matrix: &Matrix) -> usize {
    let first = matrix.parts().next().expect("a matrix of bytes");
    first.as_ptr().addr()
}

impl<'a> Plan<'a> {
    /// Has `matrices`, an expert's, lie back to back in shared memory, as slots planned in turn do.
    pub(crate) fn join<'m>(&mut self, matrices: impl IntoIterator<Item = &'m Matrix<'a>>)
    where
        'a: 'm,
    {
        let addresses: Vec<usize> = matrices.into_iter().map(address).collect();
        if let Some(&first) = addresses.first() {
            self.joined.0.insert(first, addresses);
        }
    }

    /// All slots in turn, those of an expert's matrices together and the others alone.
    fn groups(&self) -> Vec<Range<usize>> {
        let (mut groups, mut next) = (Vec::new(), 0);
        while let Some(slot) = self.slots.get(next) {
            let joined = self.joined.0.get(&address(slot.matrix()));
            let together = joined.filter(|joined| {
                let slots = self.slots.get(next..next + joined.len());
                slots.is_some_and(|slots| {
                    let addresses = slots.iter().map(|slot| address(slot.matrix()));
                    addresses.eq(joined.iter().copied())
                })
            });
            let end = next + together.map_or(1, Vec::len);
            groups.push(next..end);
            next = end;
        }
        groups
    }

    /// Which of [`Plan::pieces`] are those of the slots of each of `groups`.
    fn pieces_of(&self, groups: &[Range<usize>]) -> Vec<Range<usize>> {
        let mut firsts = vec![0];
        firsts.extend(self.slots.iter().scan(0, |first, slot| {
            *first += slot.matrix().parts().count();
            Some(*first)
        }));
        let of_group = |group: &Range<usize>| firsts[group.start]..firsts[group.end];
        groups.iter().map(of_group).collect()
    }

    /// Reads from the files what the memory of `share` lacks, copies to the GPUs from there, and leaves the
    /// other matrices in it.
    pub(super) fn read_shared(
        self,
        share: &Share,
        sizes: Sizes,
        readers: Readers,
    ) -> Result<Placed<'a>, ReadError> {
        let (pieces, groups) = (self.pieces()?, self.groups());
        let of_groups = self.pieces_of(&groups);
        let Self {
            files,
            slots,
            locks,
            apart,
            ..
        } = self;
        // New weights need memory beside what is held, which counts as free.
        let held = shared::held();
        let free = host::lockable().map(|free| Bytes(free.0.saturating_sub(held.0)));
        let stretches = of_groups.iter().map(|group| {
            let pieces = pieces[group.clone()].iter();
            pieces.map(|piece| (piece.from, piece.placed())).collect()
        });
        let extents = share.extents(stretches, free)?;
        let (mut starts, mut lacks) = (Vec::with_capacity(slots.len()), BTreeMap::new());
        for ((group, pieces), extent) in groups.iter().zip(of_groups).zip(&extents) {
            let mut at = extent.at.start;
            for slot in &slots[group.clone()] {
                starts.push(at);
                at += slot.matrix().size().0;
            }
            if !share.is_filled(extent) {
                lacks.insert(extent.at.start, (extent, pieces));
            }
        }
        let on_gpus = slots.iter().zip(&starts);
        let (from_there, copies): (Vec<Piece>, Vec<Place>) = on_gpus
            .filter_map(|(slot, &start)| match slot {
                Slot::Gpu(gpu, matrix, copy) => {
                    let from = Share::locate(start);
                    let len = matrix.size().0;
                    let order = Order::Blocks;
                    Some((Piece { from, len, order }, Place::Gpu(gpu, copy, 0)))
                }
                Slot::Memory(_) => None,
            })
            .unzip();
        let bytes = |pieces: &[Piece]| Bytes(pieces.iter().map(|piece| piece.len).sum());
        let (read, to_gpus) = (
            Bytes(lacks.values().map(|(extent, _)| extent.at.len()).sum()),
            bytes(&from_there),
        );
        let lacking_pieces = lacks.values().flat_map(|(_, group)| &pieces[group.clone()]);
        let in_files = distinct(lacking_pieces);
        let progress = apart.as_ref().unwrap_or(files.progress());
        progress.expect(in_files, read, slots.iter().filter_map(Slot::to_gpu));
        progress.enter(Phase::Reading);
        let mut memory = share.map().map_err(ReadError::Memory)?;
        let anew = !extents.iter().any(|extent| share.is_filled(extent));
        if !lacks.is_empty() {
            let (from, places) = lacking(&lacks, &pieces, &mut memory);
            let how = (sizes, readers, buffers(read, read, free));
            let (_, speeds) =
                Stream::new(files.paths().collect(), from, places, how, progress).run()?;
            // The few reads that fill gaps tell less of the disk than those of all weights.
            if anew {
                progress.read_at(speeds);
            }
            for (extent, _) in lacks.values() {
                share.fill(extent);
            }
        }
        let mut timed = Vec::new();
        if !copies.is_empty() {
            let path = share.path();
            let how = (sizes, readers, buffers(to_gpus, read, free));
            (timed, _) = Stream::new(vec![path.as_path()], from_there, copies, how, progress)
                .kept_in_memory()
                .run()?;
        }
        files.copied(distinct(&pieces));
        let (matrices, starts): (Vec<Matrix<'a>>, Vec<usize>) = (slots.iter().zip(starts))
            .filter_map(|(slot, start)| Some((slot.in_memory()?, start)))
            .unzip();
        let pinning = locks.or_else(|| slots.iter().find_map(Slot::on_gpu));
        let mut locked = None;
        if let Some(gpu) = pinning.filter(|_| !matrices.is_empty()) {
            progress.enter(Phase::Locking);
            let kept = (groups.iter().zip(&extents))
                .filter(|(group, _)| slots[group.start].in_memory().is_some())
                .map(|(_, extent)| extent.at.clone());
            let kept = stretches_of(kept);
            let base = memory.as_ptr().addr();
            let addresses: Vec<_> = (kept.iter())
                .map(|at| base + at.start..base + at.end)
                .collect();
            let lock = || {
                kept.into_iter()
                    .map(|at| gpu.lock(&mut memory[at]))
                    .collect()
            };
            let done: Result<Vec<_>, _> = map_ahead(&addresses, lock);
            locked = Some(Locked::all(done.map_err(ReadError::Gpu)?));
        }
        let region = Region::shared(memory, &matrices, starts);
        let residents = region.seal(locked).map_err(ReadError::Memory)?;
        Ok(Placed::of(slots, residents, timed))
    }
}

/// The pieces in `lacks`, those of extents by their starts, and the places of `memory` they go to.
fn lacking<'m>(
    lacks: &BTreeMap<usize, (&Extent, Range<usize>)>,
    pieces: &[Piece],
    memory: &'m mut [u8],
) -> (Vec<Piece>, Vec<Place<'m>>) {
    let (mut from, mut places) = (Vec::new(), Vec::new());
    let (mut rest, mut passed) = (memory, 0);
    for (&start, (_, group)) in lacks {
        rest = &mut mem::take(&mut rest)[start - passed..];
        passed = start;
        for &piece in &pieces[group.clone()] {
            let (place, after) = mem::take(&mut rest).split_at_mut(piece.placed());
            from.push(piece);
            places.push(Place::Memory(place));
            rest = after;
            passed += piece.placed();
        }
    }
    (from, places)
}

/// The stretches of whole pages that `extents`, each from the start of a page on, take together.
fn stretches_of(extents: impl Iterator<Item = Range<usize>>) -> Vec<Range<usize>> {
    let mut extents: Vec<_> = extents.collect();
    extents.sort_unstable_by_key(|at| at.start);
    let mut stretches: Vec<Range<usize>> = Vec::new();
    for at in extents {
        let end = at.end.next_multiple_of(host::page());
        match stretches.last_mut() {
            Some(last) if at.start <= last.end => last.end = last.end.max(end),
            _ => stretches.push(at.start..end),
        }
    }
    stretches
}

/// The threads that map pages ahead of a driver that pins them, which outrun it.
const MAPPERS: usize = 4;

/// Runs `work`, which pins `ranges` of addresses in memory shared with other processes, while threads
/// map their pages ahead of it, many at a time where the pinning would map one.
fn map_ahead<R>(ranges: &[Range<usize>], work: impl FnOnce() -> R) -> R {
    const PIECE: usize = 16 << 20;
    let pieces = ranges.iter().flat_map(|range| {
        let starts = range.clone().step_by(PIECE);
        starts.map(|at| (at, PIECE.min(range.end - at)))
    });
    let pieces = Mutex::new(pieces);
    let next = || (pieces.lock().unwrap_or_else(PoisonError::into_inner)).next();
    let map = || {
        while let Some((at, len)) = next() {
            // SAFETY: the call maps pages and leaves their bytes as they are; what it leaves out, the
            // pinning maps.
            unsafe {
                let at = ptr::without_provenance_mut(at);
                libc::madvise(at, len, libc::MADV_POPULATE_READ);
            }
        }
    };
    thread::scope(|scope| {
        for _ in 0..MAPPERS {
            let thread = thread::Builder::new().name("map-ahead".into());
            // Without it, the others and the pinning map the pages.
            thread.spawn_scoped(scope, map).ok();
        }
        work()
    })
}
