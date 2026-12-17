//! The copies a later GPU keeps of the hottest experts the GPUs before it leave, which follow the
//! experts' heats.

use super::{Arriving, Block, Heat, Heats};
use crate::experts::ExpertId;
use crate::experts::limits::MOST_ARRIVING;
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::probes;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::mem;

/// A later GPU's copies of experts, in memory of as many as the load put there.
#[derive(Debug)]
pub(super) struct Later<'a> {
    gpu: &'a Gpu,
    /// The expert each copy is of, in use or on its way, and the sizes of its matrices.
    places: Vec<((usize, ExpertId), [Bytes; 3])>,
    /// The last copies queued, until they are in use.
    arriving: Option<Arriving<'a>>,
}

impl<'a> Later<'a> {
    /// The copies of the experts of `blocks` that `gpu` keeps.
    pub(super) fn new(gpu: &'a Gpu, blocks: &[Block]) -> Self {
        let places = blocks.iter().enumerate().flat_map(|(layer, block)| {
            let sizes = |id| block.moe.streamed_sizes(gpu, id);
            let cached = block.moe.cached(gpu).into_iter();
            cached.filter_map(move |id| Some(((layer, id), sizes(id)?)))
        });
        Self {
            gpu,
            places: places.collect(),
            arriving: None,
        }
    }

    pub(super) fn gpu(&self) -> &'a Gpu {
        self.gpu
    }

    /// Puts the copies that are done in use.
    pub(super) fn arrive(&mut self, blocks: &[Block<'a>]) -> Result<(), GpuError> {
        match self.arriving.take() {
            Some(arriving) if arriving.copied.reached()? => {
                for ((layer, id), copy) in arriving.copies {
                    blocks[layer].moe.put_cached(self.gpu, id, copy);
                }
            }
            waiting => self.arriving = waiting,
        }
        Ok(())
    }

    /// Waits until no copy of `expert` is on its way, so that its memory may change.
    pub(super) fn wait_for(&self, expert: (usize, ExpertId)) -> Result<(), GpuError> {
        if self.on_its_way(expert) {
            self.wait()?;
        }
        Ok(())
    }

    /// Waits until no copies are on their way.
    pub(super) fn wait(&self) -> Result<(), GpuError> {
        match &self.arriving {
            Some(_) => self.gpu.synchronize(),
            None => Ok(()),
        }
    }

    fn on_its_way(&self, expert: (usize, ExpertId)) -> bool {
        let mut arriving = self.arriving.iter().flat_map(|arriving| &arriving.copies);
        arriving.any(|(coming, _)| *coming == expert)
    }

    /// Copies the hottest of `left`, the experts of `blocks` the GPUs before this one leave, over
    /// the coldest copies of their sizes, where those are colder, once the last copies are in use;
    /// gives the experts it leaves. A copy of an expert that a GPU `before` has goes first.
    pub(super) fn take_in(
        &mut self,
        blocks: &[Block<'a>],
        heats: &Heats,
        before: impl Fn((usize, ExpertId)) -> bool,
        mut left: Vec<(usize, ExpertId)>,
    ) -> Result<Vec<(usize, ExpertId)>, GpuError> {
        if self.arriving.is_some() {
            left.retain(|&expert| !self.on_its_way(expert));
            return Ok(left);
        }
        left.retain(|&(layer, id)| !blocks[layer].moe.caches(self.gpu, id));
        if left.is_empty() {
            return Ok(left);
        }
        left.sort_unstable_by_key(|&expert| Reverse((heats.heat(expert), expert)));
        left.dedup();
        let mut colder = self.coldest(heats, before);
        let (mut copies, mut leaves) = (Vec::new(), Vec::new());
        for expert in left {
            let sizes = blocks[expert.0].moe.streamed_sizes(self.gpu, expert.1);
            let place = sizes
                .filter(|_| copies.len() < MOST_ARRIVING)
                .and_then(|sizes| colder.get_mut(&sizes)?.pop())
                .filter(|&(heat, _)| heat < heats.heat(expert));
            let Some((_, place)) = place else {
                leaves.push(expert);
                continue;
            };
            let old = mem::replace(&mut self.places[place].0, expert);
            probes::expert_cached(expert.0, expert.1.0, old.0, old.1.0);
            let copy = blocks[old.0].moe.take_cached(self.gpu, old.1);
            let copy = copy.expect("a copy in use");
            let moe = &blocks[expert.0].moe;
            copies.push((expert, moe.copy_over(self.gpu, expert.1, copy)?));
            leaves.push(old);
        }
        if !copies.is_empty() {
            self.arriving = Some(Arriving {
                copied: self.gpu.mark_copies()?,
                copies,
                fills: false,
            });
        }
        Ok(leaves)
    }

    /// The places by the sizes of their matrices, each size's coldest last; those of experts a GPU
    /// `before` has are colder than all.
    fn coldest(
        &self,
        heats: &Heats,
        before: impl Fn((usize, ExpertId)) -> bool,
    ) -> BTreeMap<[Bytes; 3], Vec<(Heat, usize)>> {
        let mut coldest: BTreeMap<[Bytes; 3], Vec<(Heat, usize)>> = BTreeMap::new();
        for (place, &(expert, sizes)) in self.places.iter().enumerate() {
            let heat = if before(expert) {
                Heat::NONE
            } else {
                heats.heat(expert)
            };
            coldest.entry(sizes).or_default().push((heat, place));
        }
        for places in coldest.values_mut() {
            places.sort_unstable_by(|a, b| b.cmp(a));
        }
        coldest
    }
}
