//! Times the forms of each GPU's tiles that nothing is known of, between answers, and keeps the soonest.

use super::Desk;
use super::between::Work;
use crate::config::Kept;
use crate::gpu::{Gpu, GpuError};
use std::slice;
use std::time::{Duration, Instant};

/// The GPUs, each with what it timed since nothing was left to time.
pub(super) struct Tiles<'g> {
    cards: Vec<Timing<'g>>,
    /// Where they go for the next start.
    kept: Option<Kept>,
    /// How often a GPU had nothing left to time after some, and how often `kept` could not hold what it timed.
    ended: usize,
    unkept: usize,
}

struct Timing<'g> {
    gpu: &'g Gpu,
    slices: u32,
    took: Duration,
}

impl<'g> Tiles<'g> {
    /// Has each of `cards` time its tiles, and `kept` hold what they find.
    pub(super) fn new(cards: &'g [Gpu], kept: Option<Kept>) -> Self {
        let timing = |gpu| Timing {
            gpu,
            slices: 0,
            took: Duration::ZERO,
        };
        let cards = cards.iter().map(timing).collect();
        Self {
            cards,
            kept,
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
        if let (Some(gpu), Some(kept)) = (ended, &mut self.kept) {
            self.unkept += usize::from(!keep(kept, gpu));
            // Another card of the same kind takes them too.
            self.cards
                .iter()
                .for_each(|timing| know(slice::from_ref(timing.gpu), kept));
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

/// Lets each of `cards` launch by what `kept` has of it.
pub fn know(cards: &[Gpu], kept: &Kept) {
    for gpu in cards {
        match gpu.identity() {
            Ok(identity) => gpu.know_tiles(kept.of(&identity)),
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

/// Times all forms that each of `cards` is yet to time, and has `kept` hold the soonest.
#[must_use]
pub fn tune(cards: &[Gpu], kept: Kept) -> Tuned {
    let mut tiles = Tiles::new(cards, Some(kept));
    while tiles.step() {}
    Tuned {
        cards: tiles.ended,
        roomless: cards.iter().map(Gpu::roomless_tiles).sum(),
        kept: tiles.unkept == 0,
    }
}

/// Has `kept` hold what `gpu` timed, and gives whether it does.
fn keep(kept: &mut Kept, gpu: &Gpu) -> bool {
    let path = kept.path().display().to_string();
    let done = (gpu.identity().map_err(|err| err.to_string())).and_then(|of| {
        kept.keep(&of, gpu.known_tiles())
            .map_err(|err| err.to_string())
    });
    match &done {
        Ok(()) => tracing::info!("kept the soonest forms of GPU {} in {path}", gpu.ordinal()),
        Err(err) => tracing::warn!(
            "{path}: the kernels will be timed anew, as this cannot keep them: {err}"
        ),
    }
    done.is_ok()
}

impl Work<Desk<'_, '_, '_, '_>> for Tiles<'_> {
    fn slice(&mut self, _: &mut Desk) -> bool {
        self.step()
    }

    /// Drops nothing: each time stands by itself.
    fn give_way(&mut self) {}
}
