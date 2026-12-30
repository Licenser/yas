//! The model's files as the last of the places experts lie in: those that memory has no room for stay
//! there, and are read into memory once a layer picks them, or ahead of a layer of a long pass.

use super::Layer;
use super::pool::{self, Pool};
use super::watched::shown;
use crate::experts::card::{Backed, Card, Copied};
use crate::experts::costs::{AtOnce, PerToken, Rate, Worth};
use crate::experts::heat::{Heat, Heats};
use crate::experts::routed::Home;
use crate::experts::{ExpertId, Owner};
use crate::gpu::{Bytes, GpuError};
use crate::host;
use crate::matrix::Space;
use crate::model_files::{Location, ModelFiles, Order};
#[cfg(feature = "glados-program")]
use crate::program;
use crate::stats::ExpertCount;
use crate::threads::{self, crew};
use crate::timings;
use crate::weights::plan::ReadError;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use std::{io, mem, ptr, slice};
use yas_plan::flow::{By, Flows};
use yas_plan::live::READ;

/// The most bytes a read takes, so that the crew shares an expert's.
pub(super) const PIECE: usize = 1 << 20;

/// The experts read at once ahead of a layer, as many as keep a fast disk busy.
pub(super) const READERS: usize = 8;

/// The rows on each side of a layer's own whose experts stay in memory while a read brings that layer's, as
/// copies of them may be on their way to a card.
pub(super) const NEAR: usize = 1;

/// The files that experts are read from, and what their reading waits for.
#[derive(Debug)]
pub(super) struct Disk<'a> {
    files: Vec<(&'a ModelFiles, Vec<Arc<File>>)>,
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
    /// The executor's own places while a plan runs, which take the experts that a step picks from disk alone.
    pub(super) pool: Option<Pool>,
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

/// An expert's bytes to read into its place, and those of them that are to be laid as blocks once they are there.
struct Bringing {
    pieces: Vec<Piece>,
    laying: Vec<Laying>,
}

/// Bytes read into a place that hold blocks in another [`Order`], and what of the place each matrix in them takes.
#[derive(Clone)]
struct Laying {
    space: Space,
    bytes: Range<usize>,
    to: Vec<(Order, Range<usize>)>,
}

/// A copy of the bytes of a [`Laying`], whose place takes the blocks.
struct Taken {
    space: Space,
    bytes: Vec<u8>,
    to: Vec<(Order, Range<usize>)>,
}

impl Laying {
    /// Takes the bytes out of the place.
    fn take(self) -> Taken {
        let Self { space, bytes, to } = self;
        let (region, start) = space.in_region();
        let bytes = region[start + bytes.start..start + bytes.end].to_vec();
        Taken { space, bytes, to }
    }
}

impl Taken {
    /// Lays the blocks of matrix `of` in the place.
    ///
    /// # Safety
    ///
    /// As for [`Piece::read`].
    unsafe fn lay(&self, of: usize) -> io::Result<()> {
        let (region, start) = self.space.in_region();
        let (order, at) = &self.to[of];
        let to = &region[start + at.start..start + at.end];
        // SAFETY: the bytes are writable, and the caller leaves them to this call.
        let to = unsafe { slice::from_raw_parts_mut(to.as_ptr().cast_mut(), to.len()) };
        Ok(order.lay(&self.bytes, to)?)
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
    pub(super) fn open(
        models: impl IntoIterator<Item = &'a ModelFiles>,
    ) -> Result<Self, ReadError> {
        let open = |path: &Path| match File::open(path) {
            Ok(file) => Ok(Arc::new(file)),
            Err(source) => Err(ReadError::File {
                path: path.to_owned(),
                source,
            }),
        };
        let mut files: Vec<(&ModelFiles, Vec<Arc<File>>)> = Vec::new();
        for model in models {
            if !files.iter().any(|(known, _)| ptr::eq(*known, model)) {
                files.push((model, model.paths().map(open).collect::<Result<_, _>>()?));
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
            pool: None,
        })
    }

    /// How many reads are under way.
    pub(super) fn reading(&self) -> usize {
        self.reading.load(Ordering::Relaxed)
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
        let Bringing { pieces, laying } = self.pieces(layer, id, home, usize::MAX)?;
        let (done, read) = mpsc::channel();
        let reading = Arc::clone(&self.reading);
        self.readers.spawn_fifo(move || {
            if !taken.swap(true, Ordering::AcqRel) {
                let (began, others) = (Instant::now(), reading.fetch_add(1, Ordering::Relaxed));
                // SAFETY: the place was made writable and is no expert's until it is settled.
                let read = pieces.iter().try_for_each(|piece| unsafe { piece.read() });
                let read = read.and_then(|()| {
                    laying.into_iter().map(Laying::take).try_for_each(|taken| {
                        // SAFETY: as above.
                        (0..taken.to.len()).try_for_each(|of| unsafe { taken.lay(of) })
                    })
                });
                let same = reading.fetch_sub(1, Ordering::Relaxed) == others + 1;
                let took = same.then(|| (ExpertCount(others + 1), began.elapsed()));
                // Nobody asks any more once the model is dropped.
                let _ = done.send(read.map(|()| took));
            }
        });
        Ok(read)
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
    ) -> io::Result<Bringing> {
        let mut files = self.files.iter();
        let (_, files) = files
            .find(|(model, _)| ptr::eq(*model, layer.files))
            .expect("the files of every layer");
        let (space, mut end) = (layer.routed.at(home), 0);
        let (mut pieces, mut laying) = (Vec::new(), Vec::<Laying>::new());
        let (region, start) = space.in_region();
        let mut last: Option<&[u8]> = None;
        for matrix in layer.routed.file(id).iter() {
            let to = end..end + matrix.size().0;
            let mut next = mem::replace(&mut end, to.end);
            for part in matrix.parts() {
                let laid = (matrix.order() != Order::Blocks).then(|| (matrix.order(), to.clone()));
                let known = last.replace(part).is_some_and(|last| ptr::eq(last, part));
                if let (true, Some(laying)) = (known, laying.last_mut()) {
                    laying.to.extend(laid);
                    continue;
                }
                let from = layer.files.locate(part);
                let Location { file, at } = from.expect("an expert in the model's files");
                let bytes = next..next + part.len();
                if let Some(laid) = laid {
                    let (space, bytes, to) = (space.clone(), bytes.clone(), vec![laid]);
                    laying.push(Laying { space, bytes, to });
                }
                for from in bytes.clone().step_by(most) {
                    pieces.push(Piece {
                        file: Arc::clone(&files[file]),
                        at: at + (from - bytes.start) as u64,
                        space: space.clone(),
                        to: from..bytes.end.min(from.saturating_add(most)),
                    });
                }
                next = bytes.end;
            }
        }
        host::make_writable(&region[start..start + end])?;
        Ok(Bringing { pieces, laying })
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
    /// The row of the run that waits for them.
    pub(super) run: usize,
    /// The rows of the runs that run a layer once more, each with that of the layer.
    pub(super) again: &'p BTreeMap<usize, usize>,
    pub(super) worth: &'p mut Worth,
    /// What the reads a layer waits for take by themselves.
    pub(super) reads: &'p mut AtOnce,
    /// The row of the next layer of a long pass, which picks nearly all of its experts.
    pub(super) next: Option<usize>,
    /// Where the pass counts what it comes to, while a page watches.
    pub(super) counts: Option<&'p mut Flows>,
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
        let ids: Vec<ExpertId> = ids.into_iter().collect();
        let lacks = |&id: &ExpertId| self.lacks((row, id));
        let mut missing: Vec<ExpertId> = ids.iter().copied().filter(lacks).collect();
        let ahead = self.disk.ahead.take();
        if missing.is_empty() && ahead.is_none() && self.next.is_none() {
            return Ok(());
        }
        if self.disk.pool.is_some() {
            return self.bring_pooled(row, &ids, &missing);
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
        let (mut leaving, mut kept) = self.leaving();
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
            Some(()) => {
                self.count_reads(coming.iter().map(|one| (row, one.id)));
                self.read(row, &coming)
            }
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
            if done.is_ok() {
                self.count_reads([(of, reading.expert.id)]);
            }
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

    /// Reads the experts `missing` of the layer of row `row` into the executor's own places, each over the coldest
    /// there that the layer's picks `ids` leave.
    fn bring_pooled(
        &mut self,
        row: usize,
        ids: &[ExpertId],
        missing: &[ExpertId],
    ) -> Result<(), GpuError> {
        if missing.is_empty() {
            return Ok(());
        }
        // Copies out of memory that the last pass queued may still read a place taken.
        drop(self.disk.queued.take());
        let (began, mut coming) = (Instant::now(), Vec::new());
        for &id in missing {
            let pool = self.disk.pool.as_mut().expect("the executor's places");
            let heats = self.heats;
            let uses = |(of, one): Owner| of == row && ids.contains(&one);
            let Some(taken) = pool.take(uses, |expert| heats.of(expert)) else {
                break;
            };
            let (home, left) = match taken {
                pool::Taken::Empty(home) => (home, None),
                pool::Taken::Over((of, old)) => {
                    let layer = self.layers[of].as_mut().expect("a layer that joined");
                    layer.backed[old.0] = Backed::No;
                    let home = layer.routed.leave(old);
                    if self.cards.iter().any(|card| card.holds((of, old))) {
                        self.worth.give_up();
                        self.disk.alone.push((of, old));
                    }
                    (home, Some((of, old)))
                }
            };
            coming.push(Coming { id, home, left });
        }
        self.disk.waited += 1;
        let read = if coming.len() == missing.len() {
            self.count_reads(missing.iter().map(|&id| (row, id)));
            self.read(row, &coming)
        } else {
            Err(io::Error::other("memory has no place for an expert"))
        };
        #[cfg(feature = "glados-program")]
        program::brought(began);
        let took = began.elapsed();
        let bytes = Bytes(missing.iter().map(|&id| self.layer(row).needs(id).0).sum());
        let pool = self.disk.pool.as_mut().expect("the executor's places");
        for Coming { id, home, .. } in coming {
            if read.is_ok() {
                let layer = self.layers[row].as_mut().expect("a layer that joined");
                layer.routed.settle(id, home);
                layer.backed[id.0] = Backed::Yes;
                pool.keep((row, id));
            } else {
                pool.give(home);
            }
        }
        read.map_err(GpuError::Disk)?;
        self.reads.push(ExpertCount(missing.len()), bytes, took);
        if missing.len() == 1 {
            let bytes = timings::count(bytes.0);
            self.disk.one.push(took.as_secs_f64() / bytes);
        }
        Ok(())
    }

    fn layer(&self, row: usize) -> &Layer<'a> {
        self.layers[row].as_ref().expect("a layer that joined")
    }

    /// Counts the reads of the experts of `read` for the passes' picks.
    fn count_reads(&mut self, read: impl IntoIterator<Item = Owner>) {
        let Some(counts) = self.counts.as_deref_mut() else {
            return;
        };
        for (row, id) in read {
            let layer = self.layers[row].as_ref().expect("a layer that joined");
            counts.arrived(shown((row, id), READ, By::Picks, layer.needs(id)));
        }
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

    /// The experts that may make way while the fetch's run goes on, and those that do only where
    /// none of these is left. First go spare ones that a card runs too, the hottest before the others,
    /// as swaps need it last; then those that no card holds, the coldest first, and in a long pass
    /// those of the layers behind before them. The others that a card runs too go where reading the
    /// next again costs more than their swaps save. Copies of the experts of that run and of those
    /// beside it may be on their way to a GPU, so they stay.
    pub(super) fn leaving(&self) -> (Leaving, Leaving) {
        let run = self.run;
        let near = |other: usize| {
            let mut beside = self.again.range(run.saturating_sub(NEAR)..=run + NEAR);
            other.abs_diff(run) <= NEAR || beside.any(|(_, &owner)| owner == other)
        };
        let (mut leaving, mut twice) = (Leaving::new(), Leaving::new());
        for (other, layer) in self.layers.iter().enumerate() {
            let Some(layer) = layer.as_ref().filter(|_| !near(other)) else {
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
        let later: BTreeSet<usize> = self
            .again
            .range(run + 1..)
            .map(|(_, &owner)| owner)
            .collect();
        let behind = |other: usize| self.next.is_some() && other < run && !later.contains(&other);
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
        let each: Vec<Bringing> = coming.iter().map(pieces).collect::<io::Result<_>>()?;
        let (pieces, laying): (Vec<_>, Vec<_>) =
            each.into_iter().map(|one| (one.pieces, one.laying)).unzip();
        let reading = &self.disk.reading;
        reading.fetch_add(coming.len(), Ordering::Relaxed);
        // SAFETY: the places were made writable and are no expert's until they are settled.
        let read = crew().map(pieces.concat(), |piece| unsafe { piece.read() });
        reading.fetch_sub(coming.len(), Ordering::Relaxed);
        read.into_iter().collect::<io::Result<()>>()?;
        let taken = crew().map(laying.concat(), Laying::take);
        let mut matrices: Vec<(&Taken, usize)> = Vec::new();
        for taken in &taken {
            matrices.extend((0..taken.to.len()).map(|of| (taken, of)));
        }
        // SAFETY: as above, and every read is done.
        let laid = crew().map(matrices, |(taken, of)| unsafe { taken.lay(of) });
        laid.into_iter().collect()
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
