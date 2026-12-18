//! The model's files as the last of the places experts lie in: those that memory has no room for stay
//! there, and are read into memory once a layer picks them.

use super::Layer;
use crate::experts::card::{Backed, Card, Copied};
use crate::experts::heat::{Heat, Heats};
use crate::experts::routed::Home;
use crate::experts::{ExpertId, Owner};
use crate::gguf::{Gguf, Location};
use crate::gpu::{Bytes, GpuError};
use crate::host;
use crate::threads::crew;
use crate::weights::plan::ReadError;
use std::cmp::Reverse;
use std::fs::File;
use std::path::Path;
use std::time::Instant;
use std::{io, ptr};

/// The most bytes a read takes, so that the crew shares an expert's.
const PIECE: usize = 1 << 20;

/// The files that experts are read from, and what their reading waits for.
#[derive(Debug)]
pub(super) struct Disk<'a> {
    files: Vec<(&'a Gguf, Vec<File>)>,
    /// Places in memory that no expert has, as a read into them failed.
    free: Vec<Home>,
    /// The copies out of memory that the last pass queued.
    pub(super) queued: Option<Copied>,
}

impl<'a> Disk<'a> {
    /// The files of `models`, each opened once.
    ///
    /// # Errors
    ///
    /// [`ReadError::File`] when one cannot be opened.
    pub(super) fn open(models: impl IntoIterator<Item = &'a Gguf>) -> Result<Self, ReadError> {
        let open = |path: &Path| {
            File::open(path).map_err(|source| ReadError::File {
                path: path.to_owned(),
                source,
            })
        };
        let mut files: Vec<(&Gguf, Vec<File>)> = Vec::new();
        for gguf in models {
            if !files.iter().any(|(known, _)| ptr::eq(*known, gguf)) {
                files.push((gguf, gguf.paths().map(open).collect::<Result<_, _>>()?));
            }
        }
        Ok(Self {
            files,
            free: Vec::new(),
            queued: None,
        })
    }
}

/// What brings experts from disk into memory.
#[derive(Debug)]
pub(in crate::experts) struct Fetch<'p, 'a> {
    pub(super) disk: &'p mut Disk<'a>,
    pub(super) layers: &'p mut [Option<Layer<'a>>],
    pub(super) cards: &'p [Card<'a>],
    pub(super) heats: &'p Heats,
}

impl Fetch<'_, '_> {
    /// Reads those of the experts `ids` of the layer of row `row` that lie on disk alone into memory,
    /// each over one of the coldest that no card holds.
    ///
    /// # Errors
    ///
    /// [`GpuError::Disk`] when one cannot be read, or memory has no place for it.
    pub(in crate::experts) fn bring(
        &mut self,
        row: usize,
        ids: impl IntoIterator<Item = ExpertId>,
    ) -> Result<(), GpuError> {
        let layer = self.layers[row].as_ref().expect("a layer that joined");
        let runs = |id| self.cards.iter().any(|card| card.runs((row, id)));
        let ids: Vec<ExpertId> = (ids.into_iter())
            .filter(|&id| layer.routed.space(id).is_none() && !runs(id))
            .collect();
        if ids.is_empty() {
            return Ok(());
        }
        let began = Instant::now();
        // Those that make way may still be read by the copies of a pass on another card.
        drop(self.disk.queued.take());
        let count = ids.len();
        let (coming, short) = self.homes(row, ids);
        let read = match short {
            Some(id) => Err(io::Error::other(format!("memory has no place for {id:?}"))),
            None => self.read(row, &coming),
        };
        if let Err(error) = read {
            self.disk
                .free
                .extend(coming.into_iter().map(|(_, home)| home));
            return Err(GpuError::Disk(error));
        }
        let layer = self.layers[row].as_mut().expect("a layer that joined");
        for (id, home) in coming {
            layer.routed.settle(id, home);
            layer.backed[id.0] = Backed::Yes;
        }
        tracing::debug!(row, count, took = ?began.elapsed(), "experts read from disk");
        Ok(())
    }

    /// A place in memory for each of the experts `ids` of the layer of row `row`, or the first there is
    /// none for. Copies of the experts of that layer and of those beside it may be on their way to a
    /// GPU, so they keep theirs.
    fn homes(
        &mut self,
        row: usize,
        ids: Vec<ExpertId>,
    ) -> (Vec<(ExpertId, Home)>, Option<ExpertId>) {
        let mut coldest = self.leaving(row);
        let mut coming = Vec::new();
        for id in ids {
            let routed = &self.layers[row]
                .as_ref()
                .expect("a layer that joined")
                .routed;
            let needs = Bytes(routed.sizes(id).iter().map(|size| size.0).sum());
            let free = &mut self.disk.free;
            let home = if let Some(at) = free.iter().position(|home| routed.size_of(home) >= needs)
            {
                free.swap_remove(at)
            } else {
                let Some(at) = coldest.iter().rposition(|&(_, _, size)| size >= needs) else {
                    return (coming, Some(id));
                };
                let (_, (row, old), _) = coldest.remove(at);
                let layer = self.layers[row].as_mut().expect("a layer that joined");
                layer.backed[old.0] = Backed::No;
                layer.routed.leave(old)
            };
            coming.push((id, home));
        }
        (coming, None)
    }

    /// The experts that may make way for those of the layer of row `row`, the coldest last, with the
    /// bytes of their places.
    fn leaving(&self, row: usize) -> Vec<(Heat, Owner, Bytes)> {
        let mut leaving = Vec::new();
        for (other, layer) in self.layers.iter().enumerate() {
            let Some(layer) = layer.as_ref().filter(|_| other.abs_diff(row) > 1) else {
                continue;
            };
            for id in (0..layer.routed.count()).map(ExpertId) {
                let expert = (other, id);
                if layer.backed[id.0] == Backed::Yes
                    && !self.cards.iter().any(|card| card.holds(expert))
                    && let Some(space) = layer.routed.space(id)
                {
                    leaving.push((self.heats.of(expert), expert, space.size()));
                }
            }
        }
        leaving.sort_unstable_by_key(|&(heat, expert, _)| Reverse((heat, expert)));
        leaving
    }

    /// Reads the experts of `coming`, of the layer of row `row`, each into its place.
    fn read(&self, row: usize, coming: &[(ExpertId, Home)]) -> io::Result<()> {
        let layer = self.layers[row].as_ref().expect("a layer that joined");
        let mut files = self.disk.files.iter();
        let (_, files) = files
            .find(|(gguf, _)| ptr::eq(*gguf, layer.gguf))
            .expect("the files of every layer");
        let mut pieces = Vec::new();
        for (id, home) in coming {
            let places = layer.routed.matrices_in(home, *id);
            for (matrix, place) in layer.routed.file(*id).iter().zip(places) {
                let from = layer.gguf.locate(matrix.bytes());
                let Location { file, at } = from.expect("an expert in the model's files");
                host::make_writable(place.bytes())?;
                let starts = (at..).step_by(PIECE);
                let parts = starts.zip(place.bytes().chunks(PIECE));
                pieces.extend(parts.map(|(at, to)| (&files[file], at, to)));
            }
        }
        // SAFETY: the places were made writable and are no expert's until they are settled.
        let read = crew().map(pieces, |(file, at, to)| unsafe {
            host::read_into(file, at, to)
        });
        read.into_iter().collect()
    }
}
