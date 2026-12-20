//! The model's files as the last of the places experts lie in: those that memory has no room for stay
//! there, and are read into memory once a layer picks them, or ahead of a layer of a long pass.

use super::Layer;
use crate::experts::card::{Backed, Card, Copied};
use crate::experts::costs::{AtOnce, PerToken, Rate, Worth};
use crate::experts::heat::{Heat, Heats};
use crate::experts::routed::Home;
use crate::experts::{ExpertId, Owner};
use crate::gguf::{Gguf, Location};
use crate::gpu::{Bytes, GpuError};
use crate::host;
use crate::matrix::Space;
use crate::stats::ExpertCount;
use crate::threads::{self, crew};
use crate::timings;
use crate::weights::plan::ReadError;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::cmp::Reverse;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use std::{io, ptr};

/// The most bytes a read takes, so that the crew shares an expert's.
pub(super) const PIECE: usize = 1 << 20;

/// The experts read at once ahead of a layer, as many as keep a fast disk busy.
pub(super) const READERS: usize = 8;

/// The files that experts are read from, and what their reading waits for.
#[derive(Debug)]
pub(super) struct Disk<'a> {
    files: Vec<(&'a Gguf, Vec<Arc<File>>)>,
    /// The threads that read ahead, and how many experts they and the crew read now.
    readers: ThreadPool,
    reading: Arc<AtomicUsize>,
    ahead: Option<Ahead>,
    /// Places in memory that no expert has, as a read into them failed or a plan left them.
    pub(super) free: Vec<Home>,
    /// What a read of one expert that a layer waits for takes, in seconds a byte.
    pub(super) one: Rate,
    /// How many layers waited for reads.
    pub(super) waited: usize,
    /// How many experts left memory for copies before such a read was timed.
    pub(super) untimed: usize,
    /// Experts on cards that gave up their places in memory, until the cards list them so.
    pub(super) alone: Vec<Owner>,
    /// The copies out of memory that the last pass queued.
    pub(super) queued: Option<Copied>,
    /// Places in memory for the experts that a layer picks from disk, which leave again once it ran, while a
    /// plan alone says what memory keeps.
    pub(super) aside: Option<Vec<Home>>,
    /// The experts that lie in those.
    passing: Vec<Owner>,
}

/// Experts of the layer of row `row` that are read ahead of it.
#[derive(Debug)]
struct Ahead {
    row: usize,
    experts: Vec<Reading>,
}

impl Ahead {
    /// Each with the row of its layer.
    fn experts(self) -> impl Iterator<Item = (usize, Reading)> {
        self.experts
            .into_iter()
            .map(move |expert| (self.row, expert))
    }
}

/// An expert that a thread reads unless others take it over first.
#[derive(Debug)]
struct Reading {
    expert: Coming,
    /// Set by the first to take it.
    taken: Arc<AtomicBool>,
    read: mpsc::Receiver<io::Result<Took>>,
}

/// How many experts were read at once while one was and how long that took, unless the number changed.
pub(super) type Took = Option<(ExpertCount, Duration)>;

/// An expert and the place in memory it is read into.
#[derive(Debug)]
struct Coming {
    id: ExpertId,
    home: Home,
    /// The expert that made way, whose bytes lie there until the read begins.
    left: Option<Owner>,
}

/// Bytes of a file and the part of a place in memory they go to.
#[derive(Clone)]
struct Piece {
    file: Arc<File>,
    at: u64,
    space: Space,
    to: Range<usize>,
}

impl Piece {
    /// Reads it.
    ///
    /// # Safety
    ///
    /// The place was made writable, and nothing else reads or writes it meanwhile.
    unsafe fn read(&self) -> io::Result<()> {
        let (region, start) = self.space.in_region();
        let to = &region[start + self.to.start..start + self.to.end];
        // SAFETY: the caller leaves the bytes to this read.
        unsafe { host::read_into(&self.file, self.at, to) }
    }
}

impl<'a> Disk<'a> {
    /// The files of `models`, each opened once, and the threads that read ahead beside the engine's.
    ///
    /// # Errors
    ///
    /// [`ReadError::File`] when one cannot be opened.
    ///
    /// # Panics
    ///
    /// When the system cannot start a thread.
    pub(super) fn open(models: impl IntoIterator<Item = &'a Gguf>) -> Result<Self, ReadError> {
        let open = |path: &Path| match File::open(path) {
            Ok(file) => Ok(Arc::new(file)),
            Err(source) => Err(ReadError::File {
                path: path.to_owned(),
                source,
            }),
        };
        let mut files: Vec<(&Gguf, Vec<Arc<File>>)> = Vec::new();
        for gguf in models {
            if !files.iter().any(|(known, _)| ptr::eq(*known, gguf)) {
                files.push((gguf, gguf.paths().map(open).collect::<Result<_, _>>()?));
            }
        }
        let readers = ThreadPoolBuilder::new()
            .num_threads(READERS)
            .thread_name(|i| format!("read-experts-{i}"))
            // The thread that runs the layers takes the CPUs first.
            .start_handler(|_| {
                threads::leave_engine_core();
                // SAFETY: setpriority only lowers the calling thread's own priority.
                unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 19) };
            })
            .build();
        Ok(Self {
            files,
            readers: readers.expect("the threads that read experts ahead start"),
            reading: Arc::default(),
            ahead: None,
            free: Vec::new(),
            one: Rate::default(),
            waited: 0,
            untimed: 0,
            alone: Vec::new(),
            queued: None,
            aside: None,
            passing: Vec::new(),
        })
    }

    /// Has a thread read expert `id` of `layer` into `home`, unless others take it over by `taken` first;
    /// gives what tells that it is there.
    ///
    /// # Errors
    ///
    /// When the place cannot be made writable.
    pub(super) fn read_beside(
        &self,
        layer: &Layer<'a>,
        id: ExpertId,
        home: &Home,
        taken: Arc<AtomicBool>,
    ) -> io::Result<mpsc::Receiver<io::Result<Took>>> {
        let pieces = self.pieces(layer, id, home, usize::MAX)?;
        let (done, read) = mpsc::channel();
        let reading = Arc::clone(&self.reading);
        self.readers.spawn_fifo(move || {
            if !taken.swap(true, Ordering::AcqRel) {
                let (began, others) = (Instant::now(), reading.fetch_add(1, Ordering::Relaxed));
                // SAFETY: the place was made writable and is no expert's until it is settled.
                let read = pieces.iter().try_for_each(|piece| unsafe { piece.read() });
                let same = reading.fetch_sub(1, Ordering::Relaxed) == others + 1;
                let took = same.then(|| (ExpertCount(others + 1), began.elapsed()));
                // Nobody asks any more once the model is dropped.
                let _ = done.send(read.map(|()| took));
            }
        });
        Ok(read)
    }

    /// Has the experts that lie in places set aside leave them, as their layer of `layers` ran.
    pub(super) fn clear_aside(&mut self, layers: &[Option<Layer<'a>>]) {
        for (row, id) in self.passing.drain(..) {
            let layer = layers[row].as_ref().expect("a layer that joined");
            self.aside
                .get_or_insert_default()
                .push(layer.routed.leave(id));
        }
    }

    /// Whether experts are read ahead of their layer.
    pub(super) fn reads_ahead(&self) -> bool {
        self.ahead.is_some()
    }

    /// What it takes to read an expert of `bytes` again whenever it is picked, `rate` times a token,
    /// once reads were timed.
    pub(super) fn again(&self, rate: f64, bytes: Bytes) -> Option<PerToken> {
        let read = self.one.typical()? * timings::count(bytes.0);
        Some(PerToken(rate * read))
    }

    /// The row of the layer whose experts are read ahead.
    #[cfg(test)]
    pub(super) fn read_ahead(&self) -> Option<usize> {
        self.ahead.as_ref().map(|ahead| ahead.row)
    }

    /// The pieces of expert `id` of `layer`, of at most `most` bytes, to read into `home`, which is
    /// made writable.
    fn pieces(
        &self,
        layer: &Layer<'a>,
        id: ExpertId,
        home: &Home,
        most: usize,
    ) -> io::Result<Vec<Piece>> {
        let mut files = self.files.iter();
        let (_, files) = files
            .find(|(gguf, _)| ptr::eq(*gguf, layer.gguf))
            .expect("the files of every layer");
        let (space, mut pieces, mut end) = (layer.routed.at(home), Vec::new(), 0);
        let (region, start) = space.in_region();
        for matrix in layer.routed.file(id) {
            let from = layer.gguf.locate(matrix.bytes());
            let Location { file, at } = from.expect("an expert in the model's files");
            for from in (0..matrix.bytes().len()).step_by(most) {
                let len = most.min(matrix.bytes().len() - from);
                pieces.push(Piece {
                    file: Arc::clone(&files[file]),
                    at: at + from as u64,
                    space: space.clone(),
                    to: end..end + len,
                });
                end += len;
            }
        }
        host::make_writable(&region[start..start + end])?;
        Ok(pieces)
    }
}

/// Whether an expert that memory holds may give its place there up to another: one of `cards` runs it
/// for good, and no copy of it is on its way.
pub(super) fn gives(cards: &[Card], expert: Owner) -> bool {
    cards.iter().any(|card| card.runs_for_good(expert))
        && (cards.iter().filter(|card| card.holds(expert))).all(|card| card.runs(expert))
}

/// Experts that may make way, with the bytes of their places in memory, the first to do so last.
type Leaving = Vec<(Heat, Owner, Bytes)>;

/// What brings experts from disk into memory.
#[derive(Debug)]
pub(in crate::experts) struct Fetch<'p, 'a> {
    pub(super) disk: &'p mut Disk<'a>,
    pub(super) layers: &'p mut [Option<Layer<'a>>],
    pub(super) cards: &'p [Card<'a>],
    pub(super) heats: &'p Heats,
    pub(super) worth: &'p mut Worth,
    /// What the reads a layer waits for take by themselves.
    pub(super) reads: &'p mut AtOnce,
    /// The row of the next layer of a long pass, which picks nearly all of its experts.
    pub(super) next: Option<usize>,
}

impl<'a> Fetch<'_, 'a> {
    /// Reads those of the experts `ids` of the layer of row `row` that lie on disk alone into memory,
    /// each over that of its size whose place is worth the least, and begins to read those of the next
    /// layer.
    ///
    /// # Errors
    ///
    /// [`GpuError::Disk`] when one cannot be read, or memory has no place for it.
    pub(in crate::experts) fn bring(
        &mut self,
        row: usize,
        ids: impl IntoIterator<Item = ExpertId>,
    ) -> Result<(), GpuError> {
        let ids = ids.into_iter();
        let mut missing: Vec<ExpertId> = ids.filter(|&id| self.lacks((row, id))).collect();
        let ahead = self.disk.ahead.take();
        if missing.is_empty() && ahead.is_none() && self.next.is_none() {
            return Ok(());
        }
        if self.disk.aside.is_some() {
            return self.bring_aside(row, &missing);
        }
        let (began, count) = (Instant::now(), missing.len());
        // Those that make way may still be read by the copies of a pass on another card.
        drop(self.disk.queued.take());
        let (mut coming, mut started) = (Vec::new(), Vec::new());
        for (of, reading) in ahead.into_iter().flat_map(Ahead::experts) {
            let picked = (missing.iter()).position(|&id| (of, reading.expert.id) == (row, id));
            let picked = picked.map(|at| missing.swap_remove(at)).is_some();
            if reading.taken.swap(true, Ordering::AcqRel) {
                started.push((of, reading, picked));
            } else if picked {
                coming.push(reading.expert);
            } else {
                self.give_back(reading.expert);
            }
        }
        let (mut leaving, mut kept) = self.leaving(row);
        let late = coming.len() + missing.len();
        self.disk.waited += usize::from(late + started.len() > 0);
        let homes = missing.into_iter().try_for_each(|id| {
            // A larger place only where none of its own size is left: a larger expert may need it.
            let home = (self.home((row, id), &mut leaving, Bytes::eq))
                .or_else(|| self.home((row, id), &mut leaving, Bytes::ge))
                .or_else(|| self.home((row, id), &mut kept, Bytes::ge));
            coming.push(home?);
            Some(())
        });
        let one = match &coming[..] {
            [one] if started.is_empty() && self.next.is_none() => {
                Some(self.layer(row).needs(one.id))
            }
            _ => None,
        };
        let needs = coming.iter().map(|one| self.layer(row).needs(one.id).0);
        let (bytes, reads) = (Bytes(needs.sum()), Instant::now());
        let mut read = match homes {
            Some(()) => self.read(row, &coming),
            None => Err(io::Error::other("memory has no place for an expert")),
        };
        if read.is_ok() && started.is_empty() {
            self.reads.push(ExpertCount(late), bytes, reads.elapsed());
        }
        for expert in coming {
            self.land(row, expert, read.is_ok());
        }
        for (of, reading, picked) in started {
            let done = reading.read.recv().expect("a thread that reads");
            self.land(of, reading.expert, done.is_ok());
            if picked {
                read = read.and(done.map(drop));
            }
        }
        read.map_err(GpuError::Disk)?;
        let took = began.elapsed();
        if let Some(bytes) = one {
            let bytes = timings::count(bytes.0);
            self.disk.one.push(took.as_secs_f64() / bytes);
        }
        tracing::debug!(row, count, late, ?took, "experts read from disk");
        if let Some(next) = self.next {
            self.begin(next, &mut leaving);
        }
        Ok(())
    }

    /// Reads the experts `ids` of the layer of row `row` into places set aside, until
    /// [`Disk::clear_aside`].
    fn bring_aside(&mut self, row: usize, ids: &[ExpertId]) -> Result<(), GpuError> {
        if ids.is_empty() {
            return Ok(());
        }
        let layer = self.layers[row].as_ref().expect("a layer that joined");
        let aside = self.disk.aside.get_or_insert_default();
        let (began, mut coming) = (Instant::now(), Vec::new());
        for &id in ids {
            let holds = |home: &Home| layer.routed.at(home).size() >= layer.needs(id);
            let at = aside.iter().position(holds);
            let home = at.map(|at| aside.swap_remove(at));
            let left = None;
            coming.extend(home.map(|home| Coming { id, home, left }));
        }
        self.disk.waited += 1;
        let read = if coming.len() == ids.len() {
            self.read(row, &coming)
        } else {
            Err(io::Error::other("memory has no place for an expert"))
        };
        let took = began.elapsed();
        let bytes = Bytes(ids.iter().map(|&id| self.layer(row).needs(id).0).sum());
        for Coming { id, home, .. } in coming {
            if read.is_ok() {
                self.layer(row).routed.settle(id, home);
                self.disk.passing.push((row, id));
            } else {
                self.disk.aside.get_or_insert_default().push(home);
            }
        }
        read.map_err(GpuError::Disk)?;
        self.reads.push(ExpertCount(ids.len()), bytes, took);
        if ids.len() == 1 {
            let bytes = timings::count(bytes.0);
            self.disk.one.push(took.as_secs_f64() / bytes);
        }
        Ok(())
    }

    fn layer(&self, row: usize) -> &Layer<'a> {
        self.layers[row].as_ref().expect("a layer that joined")
    }

    /// Whether `expert` lies on disk alone.
    fn lacks(&self, expert: Owner) -> bool {
        let (row, id) = expert;
        self.layer(row).routed.space(id).is_none()
            && !self.cards.iter().any(|card| card.runs(expert))
    }

    /// Has memory hold `expert` of the layer of row `row` in its place if it was `read` there.
    fn land(&mut self, row: usize, expert: Coming, read: bool) {
        if read {
            let layer = self.layers[row].as_mut().expect("a layer that joined");
            layer.routed.settle(expert.id, expert.home);
            layer.backed[expert.id.0] = Backed::Yes;
        } else {
            self.disk.free.push(expert.home);
        }
    }

    /// Gives the place of `expert`, of which nothing was read, back to the one that made way.
    fn give_back(&mut self, expert: Coming) {
        match expert.left {
            Some((row, id)) => self.land(row, Coming { id, ..expert }, true),
            None => self.disk.free.push(expert.home),
        }
    }

    /// A place in memory for `expert` whose size `fits` the bytes it needs: a free one, or that of the
    /// last of `leaving`.
    fn home(
        &mut self,
        expert: Owner,
        leaving: &mut Leaving,
        fits: fn(&Bytes, &Bytes) -> bool,
    ) -> Option<Coming> {
        let (row, id) = expert;
        let routed = &self.layer(row).routed;
        let needs = self.layer(row).needs(id);
        let mut free = self.disk.free.iter();
        if let Some(at) = free.position(|home| fits(&routed.at(home).size(), &needs)) {
            let home = self.disk.free.swap_remove(at);
            return Some(Coming {
                id,
                home,
                left: None,
            });
        }
        let at = leaving
            .iter()
            .rposition(|(_, _, size)| fits(size, &needs))?;
        let (_, (row, old), _) = leaving.remove(at);
        let layer = self.layers[row].as_mut().expect("a layer that joined");
        layer.backed[old.0] = Backed::No;
        let (home, left) = (layer.routed.leave(old), Some((row, old)));
        if self.cards.iter().any(|card| card.holds((row, old))) {
            self.worth.give_up();
            self.disk.alone.push((row, old));
        }
        Some(Coming { id, home, left })
    }

    /// The experts that may make way while the layer of row `row` runs, and those that do only where
    /// none of these is left. First go spare ones that a card runs too, the hottest before the others,
    /// as swaps need it last; then those that no card holds, the coldest first, and in a long pass
    /// those of the layers behind before them. The others that a card runs too go where reading the
    /// next again costs more than their swaps save. Copies of the experts of that layer and of those
    /// beside it may be on their way to a GPU, so they stay.
    fn leaving(&self, row: usize) -> (Leaving, Leaving) {
        let (mut leaving, mut twice) = (Leaving::new(), Leaving::new());
        for (other, layer) in self.layers.iter().enumerate() {
            let Some(layer) = layer.as_ref().filter(|_| other.abs_diff(row) > 1) else {
                continue;
            };
            for id in (0..layer.routed.count()).map(ExpertId) {
                let expert = (other, id);
                let Some(space) =
                    (layer.routed.space(id)).filter(|_| layer.backed[id.0] == Backed::Yes)
                else {
                    continue;
                };
                let place = (self.heats.of(expert), expert, space.size());
                if !self.cards.iter().any(|card| card.holds(expert)) {
                    leaving.push(place);
                } else if gives(self.cards, expert) {
                    twice.push(place);
                }
            }
        }
        let behind = |other: usize| self.next.is_some() && other < row;
        leaving
            .sort_unstable_by_key(|&(heat, expert, _)| (behind(expert.0), Reverse((heat, expert))));
        twice.sort_unstable();
        let spare = twice.split_off(twice.len().saturating_sub(self.worth.spare()));
        let saves = self.worth.of_copy().filter(|_| self.next.is_none());
        if let Some(saves) = saves {
            let dearer = |&(_, expert, bytes): &(Heat, Owner, Bytes)| {
                let again = self.disk.again(self.heats.rate(expert), bytes);
                again.is_some_and(|again| again > saves)
            };
            let colder = leaving.split_off(leaving.partition_point(dearer));
            if !leaving.is_empty() {
                leaving.append(&mut twice);
            }
            leaving.extend(colder);
        }
        leaving.extend(spare);
        (leaving, twice)
    }

    /// Reads the experts of `coming`, of the layer of row `row`, each into its place, on the crew.
    fn read(&self, row: usize, coming: &[Coming]) -> io::Result<()> {
        let layer = self.layer(row);
        let pieces = |Coming { id, home, .. }: &Coming| self.disk.pieces(layer, *id, home, PIECE);
        let pieces: Vec<Vec<Piece>> = coming.iter().map(pieces).collect::<io::Result<_>>()?;
        let reading = &self.disk.reading;
        reading.fetch_add(coming.len(), Ordering::Relaxed);
        // SAFETY: the places were made writable and are no expert's until they are settled.
        let read = crew().map(pieces.concat(), |piece| unsafe { piece.read() });
        reading.fetch_sub(coming.len(), Ordering::Relaxed);
        read.into_iter().collect()
    }

    /// Begins to read the experts of the layer of row `row` that lie on disk alone, the hottest first,
    /// into places of their own size that `leaving` give up.
    fn begin(&mut self, row: usize, leaving: &mut Leaving) {
        let ids = (0..self.layer(row).routed.count()).map(ExpertId);
        let mut ids: Vec<ExpertId> = ids.filter(|&id| self.lacks((row, id))).collect();
        ids.sort_by_key(|&id| Reverse(self.heats.of((row, id))));
        let mut experts = Vec::new();
        for id in ids {
            let Some(expert) = self.home((row, id), leaving, Bytes::eq) else {
                break;
            };
            let taken = Arc::new(AtomicBool::new(false));
            let (layer, by) = (self.layer(row), Arc::clone(&taken));
            let Ok(read) = self.disk.read_beside(layer, id, &expert.home, by) else {
                self.give_back(expert);
                break;
            };
            experts.push(Reading {
                expert,
                taken,
                read,
            });
        }
        self.disk.ahead = Some(Ahead { row, experts });
    }
}
