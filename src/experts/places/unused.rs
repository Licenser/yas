//! Times the ways experts go between places that answers leave unused, and the updates of the cards'
//! tables, so that each has a time of late.

#[cfg(test)]
mod tests;

use super::disk::{PIECE, READERS};
use super::{Places, State};
use crate::experts::costs::After;
use crate::experts::matrices::Matrices;
use crate::experts::{ExpertId, Owner};
use crate::gpu::{Bytes, Gpu, GpuError, Slot};
use crate::matrix::{Matrix, Region, Space};
use crate::model_files::Location;
use crate::stats::ExpertCount;
use crate::threads::{self, crew};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};
use std::{io, thread};

/// Times the ways that the last answer left unused, while no job waits.
#[derive(Debug)]
pub struct Unused {
    /// When the last answer began, whose own times stand.
    since: Instant,
    /// Whether experts were read since then, which wakes disks that sleep.
    woken: bool,
    /// How many experts were read only to time that.
    read: usize,
    reading: Option<Reading>,
}

impl Default for Unused {
    /// To time every way that the load left without a speed.
    fn default() -> Self {
        Self {
            since: Instant::now(),
            woken: false,
            read: 0,
            reading: None,
        }
    }
}

impl Unused {
    /// Times one more way an expert goes in `places` or a table's update, or sees whether a read is done,
    /// for which it does not wait; gives whether there was one. Every expert stays where it lies.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot copy an expert, [`GpuError::Disk`] when one cannot be read.
    pub fn slice(&mut self, places: &Places) -> Result<bool, GpuError> {
        if let Some(reading) = &self.reading {
            let took = match reading.took.try_recv() {
                Err(TryRecvError::Empty) => {
                    thread::yield_now();
                    return Ok(true);
                }
                Err(TryRecvError::Disconnected) => Err(io::Error::other("the reads stopped")),
                Ok(took) => took,
            };
            let took = took.map_err(GpuError::Disk)?;
            // The first read since the last answer took as long as the disks needed to wake.
            if self.woken {
                let mut state = places.state();
                state.reads.push(reading.experts, reading.bytes, took);
            }
            self.woken = true;
            self.reading = None;
        }
        let mut state = places.state();
        // The moves of a plan under way would take part of the links' time.
        if state.moves_between()? {
            thread::yield_now();
            return Ok(true);
        }
        if state.time_a_link(self.since)? {
            return Ok(true);
        }
        if let Some(count) = state.reads.stale(self.since, READERS) {
            let experts = (self.read..).take(count);
            let experts: Vec<Owner> = experts.filter_map(|turn| state.in_turn(turn)).collect();
            let parts: Vec<Part> = experts.iter().flat_map(|&id| state.parts(id)).collect();
            if !parts.is_empty() {
                let count = ExpertCount(experts.len());
                self.reading = Some(Reading::start(count, parts).map_err(GpuError::Disk)?);
                self.read += experts.len();
            }
        }
        Ok(self.reading.is_some())
    }

    /// Gives way to a job: ends a read under way uncounted, and has the ways timed anew that the job's
    /// answer leaves unused.
    pub fn give_way(&mut self) {
        *self = Self {
            read: self.read,
            ..Self::default()
        };
    }
}

/// Experts that threads of their own read only to time that. Dropped, they read no further part.
#[derive(Debug)]
struct Reading {
    experts: ExpertCount,
    bytes: Bytes,
    took: Receiver<io::Result<Duration>>,
    stop: Arc<AtomicBool>,
}

impl Reading {
    /// Begins to read `parts`, those of `experts` experts.
    fn start(experts: ExpertCount, parts: Vec<Part>) -> io::Result<Self> {
        let bytes = Bytes(parts.iter().map(|part| part.len).sum());
        let (tell, took) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        thread::Builder::new()
            .name("time-reads".into())
            .spawn(move || {
                // Nobody asks any more once a job came.
                let _ = tell.send(time(&parts, &stopped));
            })?;
        Ok(Self {
            experts,
            bytes,
            took,
            stop,
        })
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Bytes of a file, at most [`PIECE`].
#[derive(Debug)]
struct Part {
    path: PathBuf,
    at: u64,
    len: usize,
}

/// How long reading `parts` takes, as many at once as the crew that reads a layer's experts has threads
/// and on CPUs beside the engine's core; no further one is read after `stop`.
fn time(parts: &[Part], stop: &AtomicBool) -> io::Result<Duration> {
    let files = parts.iter().map(|part| File::open(&part.path));
    let files: Vec<File> = files.collect::<io::Result<_>>()?;
    let count = crew().threads().clamp(1, parts.len().max(1));
    let (next, ready) = (AtomicUsize::new(0), Barrier::new(count));
    let read = || -> io::Result<(Instant, Instant)> {
        threads::leave_engine_core();
        // Written to once, so that the reads take no new pages.
        let mut memory = vec![1; PIECE];
        ready.wait();
        let began = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            let turn = next.fetch_add(1, Ordering::Relaxed);
            let Some((part, file)) = parts.get(turn).zip(files.get(turn)) else {
                break;
            };
            file.read_exact_at(&mut memory[..part.len], part.at)?;
        }
        Ok((began, Instant::now()))
    };
    let took = thread::scope(|scope| {
        let readers: Vec<_> = (0..count).map(|_| scope.spawn(read)).collect();
        let readers = readers.into_iter();
        let took = readers.map(|reader| reader.join().expect("a read that does not panic"));
        took.collect::<io::Result<Vec<_>>>()
    });
    Ok(first_to_last(&took?))
}

/// The time from the first start to the last end of `reads`, each a start and an end.
fn first_to_last(reads: &[(Instant, Instant)]) -> Duration {
    let began = reads.iter().map(|(began, _)| *began).min();
    let ended = reads.iter().map(|(_, ended)| *ended).max();
    began
        .zip(ended)
        .map_or(Duration::ZERO, |(began, ended)| ended - began)
}

impl Places<'_> {
    /// Times the ways of an expert to and from each card, the updates of its tables and the reads from disk
    /// that have no speed since the load began, as often as a speed takes. Every expert stays where it lies.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot copy an expert, [`GpuError::Disk`] when one cannot be read.
    pub fn time_links(&self) -> Result<(), GpuError> {
        let mut state = self.state();
        let since = state.made;
        while state.time_a_link(since)? {}
        let mut turn = 0;
        while state.reads.speeds().is_empty()
            && let Some(expert) = state.in_turn(turn)
        {
            let parts = state.parts(expert);
            let bytes = Bytes(parts.iter().map(|part| part.len).sum());
            let took = time(&parts, &AtomicBool::new(false)).map_err(GpuError::Disk)?;
            state.reads.push(ExpertCount(1), bytes, took);
            turn += 1;
        }
        Ok(())
    }
}

impl State<'_> {
    /// Times one more way an expert goes to or from a card, or a table's update, of those that were not
    /// timed since `since`; gives whether there was one.
    fn time_a_link(&mut self, since: Instant) -> Result<bool, GpuError> {
        for card in 0..self.cards.len() {
            if self.there_and_back(card, since)? || self.cards[card].update_unchanged(since)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Copies an expert of card `card` into memory of its own, and back over itself where that was not timed
    /// since `since`, unless both were; gives whether it timed one.
    fn there_and_back(&mut self, card: usize, since: Instant) -> Result<bool, GpuError> {
        let card = &mut self.cards[card];
        let Some((row, id)) = card.any() else {
            return Ok(false);
        };
        let layer = self.layers[row].as_ref().expect("a layer that joined");
        let (gpu, needs, file) = (card.gpu, layer.needs(id), layer.routed.file(id));
        // What passes left being timed is done by now.
        card.link.up.learn()?;
        card.link.down.learn()?;
        let ways = [&card.link.up, &card.link.down];
        let [up, down] = ways.map(|way| way.prices.stale(needs, since));
        if !up && !down {
            return Ok(false);
        }
        let began = Instant::now();
        // TODO: keep this memory for the next time: locking it takes about 0.6 ms a MiB.
        let memory = blank(file, gpu)?;
        let places = file.with(memory.matrices(file.iter()));
        let copy = card.copies(row).get(id).expect("a copy in use");
        let matrices = copy.matrices_on(gpu).expect("a copy on the GPU");
        let copied = card
            .link
            .down
            .time_after_work(gpu, After::WorkWhenTimed, needs, || {
                (matrices.each().zip(places.iter())).try_for_each(|(matrix, place)| {
                    // SAFETY: the memory is this call's own, and it waits for the copies below.
                    unsafe { gpu.copy_back(matrix, place.bytes()) }
                })
            });
        gpu.mark_copies()?.wait()?;
        copied?;
        if up {
            let slot = Slot::of(matrices.each());
            // SAFETY: no pass runs, and the memory stays until the copies are done below.
            let back = || unsafe { slot.fill(gpu, places.iter()) };
            let copied = card
                .link
                .up
                .time_after_work(gpu, After::WorkWhenTimed, needs, back);
            gpu.mark_copies()?.wait()?;
            copied?;
        }
        card.link.up.learn()?;
        card.link.down.learn()?;
        let ways = [&card.link.up, &card.link.down];
        Ok(ways.iter().any(|way| way.prices.timed_since(began)))
    }

    /// The expert whose turn `turn` is: one of each layer after another.
    fn in_turn(&self, turn: usize) -> Option<Owner> {
        let rows: Vec<usize> = (0..self.layers.len())
            .filter(|&row| self.layers[row].is_some())
            .collect();
        let row = *rows.get(turn % rows.len().max(1))?;
        let count = self.layer(row).routed.count();
        Some((row, ExpertId(turn / rows.len() % count)))
    }

    /// The parts of the files that hold an expert.
    fn parts(&self, (row, id): Owner) -> Vec<Part> {
        let layer = self.layer(row);
        let paths: Vec<_> = layer.files.paths().collect();
        let pieces = |part: &[u8]| {
            let (bytes, from) = (part.len(), layer.files.locate(part));
            let Location { file, at } = from.expect("an expert in the model's files");
            let path = paths[file].to_owned();
            (0..bytes).step_by(PIECE).map(move |from| Part {
                path: path.clone(),
                at: at + from as u64,
                len: PIECE.min(bytes - from),
            })
        };
        let parts = layer.routed.file(id).iter().flat_map(Matrix::parts);
        parts.flat_map(pieces).collect()
    }
}

/// Memory for an expert of the matrices `like`, page-locked for the GPUs as `gpu` is one, and
/// written to once, as the places in memory are.
pub(super) fn blank(like: &Matrices<Matrix<'_>>, gpu: &Gpu) -> Result<Space, GpuError> {
    let like: Vec<Matrix> = like.iter().copied().collect();
    let mut region = Region::new(&like).map_err(GpuError::Disk)?;
    region.bytes_mut().fill(0);
    let locked = gpu.lock(region.bytes_mut())?;
    let matrices = region.seal(Some(locked)).map_err(GpuError::Disk)?;
    Ok(Space::of(&matrices))
}
