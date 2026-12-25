//! Times the forms of each GPU's tiles that nothing is known of, between answers.

use super::Desk;
use super::between::Work;
use crate::gpu::{Gpu, GpuError};
use std::time::{Duration, Instant};

/// The GPUs, each with what it timed since nothing was left to time.
pub(super) struct Tiles<'g>(Vec<Timing<'g>>);

struct Timing<'g> {
    gpu: &'g Gpu,
    slices: u32,
    took: Duration,
}

impl<'g> Tiles<'g> {
    /// Has each of `cards` time its tiles.
    pub(super) fn new(cards: &'g [Gpu]) -> Self {
        let timing = |gpu| Timing {
            gpu,
            slices: 0,
            took: Duration::ZERO,
        };
        Self(cards.iter().map(timing).collect())
    }
}

impl Timing<'_> {
    /// Times one form with one count of tiles, and gives whether there was one to time.
    fn slice(&mut self) -> Result<bool, GpuError> {
        let (began, ordinal) = (Instant::now(), self.gpu.ordinal());
        let timed = self.gpu.time_tiles()?;
        if timed {
            if self.slices == 0 {
                tracing::info!("GPU {ordinal} times the forms of its kernels");
            }
            self.slices += 1;
            self.took += began.elapsed();
        } else if self.slices > 0 {
            let (slices, took) = (self.slices, self.took.as_millis());
            tracing::info!(
                "GPU {ordinal} timed the forms of its kernels in {took} ms, {slices} slices"
            );
            (self.slices, self.took) = (0, Duration::ZERO);
        }
        Ok(timed)
    }
}

impl Work<Desk<'_, '_, '_, '_>> for Tiles<'_> {
    /// Times a form on one GPU; one that fails to keeps to the forms it knows.
    fn slice(&mut self, _: &mut Desk) -> bool {
        let mut timed = false;
        self.0.retain_mut(|timing| {
            if timed {
                return true;
            }
            let done = timing.slice();
            if let Err(err) = &done {
                let ordinal = timing.gpu.ordinal();
                tracing::warn!("GPU {ordinal} cannot time the forms of its kernels: {err}");
            }
            timed = done.as_ref().is_ok_and(|done| *done);
            done.is_ok()
        });
        timed
    }

    /// Drops nothing: each time stands by itself.
    fn give_way(&mut self) {}
}
