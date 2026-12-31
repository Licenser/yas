//! Times the forms of each GPU's tiles that nothing is known of, between answers, and keeps the soonest.

use super::Desk;
use super::between::Work;
use super::choices::Done;
use crate::config::{Kept, New, TimedModel};
use crate::gpu::{Gpu, GpuError};
use crate::replay::ready::Ready;
use std::slice;
use std::time::{Duration, Instant};

/// The GPUs, each with what it timed since nothing was left to time.
pub(super) struct Tiles<'g> {
    cards: Vec<Timing<'g>>,
    /// Where they go for the next start.
    store: Option<Store>,
    /// How often a GPU had nothing left to time after some, and how often `store` could not hold what it timed.
    ended: usize,
    unkept: usize,
}

/// Where what the GPUs time goes for the next start, and the model that they time it with.
#[derive(Clone, Debug)]
pub struct Store {
    pub kept: Kept,
    pub model: TimedModel,
}

struct Timing<'g> {
    gpu: &'g Gpu,
    slices: u32,
    took: Duration,
}

impl<'g> Tiles<'g> {
    /// Has each of `cards` time its tiles, and `store` hold what they find.
    pub(super) fn new(cards: &'g [Gpu], store: Option<Store>) -> Self {
        let timing = |gpu| Timing {
            gpu,
            slices: 0,
            took: Duration::ZERO,
        };
        let cards = cards.iter().map(timing).collect();
        Self {
            cards,
            store,
            ended: 0,
            unkept: 0,
        }
    }

    /// Times a form on one GPU, one that fails to keeping to the forms it knows, and gives whether there was one.
    fn step(&mut self) -> bool {
        let (mut timed, mut ended) = (false, None);
        self.cards.retain_mut(|timing| {
            if timed || ended.is_some() {
                return true;
            }
            match timing.slice() {
                Ok(Slice::Timed) => timed = true,
                Ok(Slice::Ended) => ended = Some(timing.gpu),
                Ok(Slice::Idle) => {}
                Err(err) => {
                    let ordinal = timing.gpu.ordinal();
                    tracing::warn!("GPU {ordinal} cannot time the forms of its kernels: {err}");
                    return false;
                }
            }
            true
        });
        self.ended += usize::from(ended.is_some());
        if let (Some(gpu), Some(store)) = (ended, &mut self.store) {
            let tiles = gpu.known_tiles();
            let new = New {
                tiles,
                ..New::default()
            };
            self.unkept += usize::from(!store.keep(gpu, new));
            // Another card of the same kind takes them too.
            self.cards
                .iter()
                .for_each(|timing| know(slice::from_ref(timing.gpu), &store.kept));
        }
        timed || ended.is_some()
    }
}

/// What a slice of a GPU's timing came to.
enum Slice {
    Timed,
    /// Nothing was left to time, after some was.
    Ended,
    Idle,
}

impl Timing<'_> {
    /// Times one form with one count of tiles, where there is one to time.
    fn slice(&mut self) -> Result<Slice, GpuError> {
        let (began, ordinal) = (Instant::now(), self.gpu.ordinal());
        if self.gpu.time_tiles()? {
            if self.slices == 0 {
                tracing::info!("GPU {ordinal} times the forms of its kernels");
            }
            self.slices += 1;
            self.took += began.elapsed();
            return Ok(Slice::Timed);
        }
        if self.slices == 0 {
            return Ok(Slice::Idle);
        }
        let (slices, took) = (self.slices, self.took.as_millis());
        tracing::info!(
            "GPU {ordinal} timed the forms of its kernels in {took} ms, {slices} slices"
        );
        (self.slices, self.took) = (0, Duration::ZERO);
        Ok(Slice::Ended)
    }
}

impl Store {
    /// Whether all choices of the model's passes were timed on each of `cards`.
    pub(crate) fn has_timed(&self, cards: &[Gpu]) -> bool {
        let timed = |gpu: &Gpu| {
            let of = gpu.identity();
            of.is_ok_and(|of| self.kept.has_timed(&of, &self.model))
        };
        cards.iter().all(timed)
    }

    /// Has the settings hold all that each of `cards` knows once passes of the model were `done`, and gives whether they
    /// do. The next start runs none only where all of them ran.
    pub(crate) fn keep_all(&mut self, cards: &[Gpu], done: &Done) -> bool {
        let new = |gpu: &Gpu| New {
            tiles: gpu.known_tiles(),
            choices: gpu.known_choices(),
            model: done.all_ran().then(|| self.model.clone()),
            ..New::default()
        };
        let new: Vec<_> = cards.iter().map(new).collect();
        let kept = cards.iter().zip(new).map(|(gpu, new)| self.keep(gpu, new));
        kept.fold(true, |all, kept| all & kept)
    }

    /// Has the settings hold what is `new` of `gpu`, and gives whether they do.
    fn keep(&mut self, gpu: &Gpu, new: New) -> bool {
        let path = self.kept.path().display().to_string();
        let done = (gpu.identity().map_err(|err| err.to_string()))
            .and_then(|of| self.kept.keep(&of, new).map_err(|err| err.to_string()));
        match &done {
            Ok(()) => tracing::info!("kept what GPU {} timed in {path}", gpu.ordinal()),
            Err(err) => tracing::warn!(
                "{path}: the kernels will be timed anew, as this cannot keep them: {err}"
            ),
        }
        done.is_ok()
    }
}

/// Lets each of `cards` launch by what `kept` has of it.
pub fn know(cards: &[Gpu], kept: &Kept) {
    for gpu in cards {
        match gpu.identity() {
            Ok(identity) => {
                gpu.know_tiles(kept.tiles_of(&identity));
                gpu.know_choices(kept.choices_of(&identity));
            }
            Err(err) => tracing::warn!("GPU {} cannot tell what it is: {err}", gpu.ordinal()),
        }
    }
}

/// What tuning came to.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tuned {
    /// The GPUs that timed a form.
    pub cards: usize,
    /// The shapes of matrices that a GPU had no room to time.
    pub roomless: usize,
    /// Whether the settings hold what was timed.
    pub kept: bool,
}

/// Times all forms that each of `cards` is yet to time, and has `store` hold the soonest.
#[must_use]
pub fn tune(cards: &[Gpu], store: Store) -> Tuned {
    let mut tiles = Tiles::new(cards, Some(store));
    while tiles.step() {}
    Tuned {
        cards: tiles.ended,
        roomless: cards.iter().map(Gpu::roomless_tiles).sum(),
        kept: tiles.unkept == 0,
    }
}

/// Times all choices of the GPUs in the passes of the model that is `ready`, and has `store` hold them; gives what the
/// passes came to, and whether it does.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
pub fn tune_passes(ready: Ready, mut store: Store) -> Result<(Done, bool), GpuError> {
    let done = ready.time_passes()?;
    let kept = store.keep_all(ready.gpus, &done);
    Ok((done, kept))
}

impl Work<Desk<'_, '_, '_, '_>> for Tiles<'_> {
    fn slice(&mut self, _: &mut Desk) -> bool {
        self.step()
    }

    /// Drops nothing: each time stands by itself.
    fn give_way(&mut self) {}
}
