//! How fast the cards' links are in the slots they are in, measured before a load: a card does not tell how many lanes it
//! has or which it shares.

#[cfg(test)]
mod tests;

use super::{Buffer, Gpu, GpuError, Lane, Pinned, TimedWork};
use crate::stats::BytesPerSecond;
use std::time::{Duration, Instant};

/// How fast a card's link is in the slot it is in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub to_card: BytesPerSecond,
    pub from_card: BytesPerSecond,
    /// The same to the card while every other one takes copies too.
    pub to_card_among: BytesPerSecond,
}

/// The bytes of a timed copy, about those of a few experts.
const COPIED: usize = 32 << 20;

/// How often a copy is timed.
const TIMES: usize = 5;

/// How long copies go to a card before it is measured: one at rest takes a moment to raise its link's speed and its clocks.
const WAKES_IN: Duration = Duration::from_millis(250);

/// A card and page-locked memory of the host, with what goes between them.
struct End<'g> {
    gpu: &'g Gpu,
    card: Buffer<u8>,
    host: Pinned,
}

impl<'g> End<'g> {
    fn new(gpu: &'g Gpu) -> Result<Self, GpuError> {
        let end = Self {
            gpu,
            card: gpu.zeroed(COPIED)?,
            host: gpu.pinned(COPIED)?,
        };
        gpu.synchronize()?;
        Ok(end)
    }

    /// Queues a copy of `bytes` bytes to the card, or from it.
    fn copy(&mut self, bytes: usize, up: bool) -> Result<TimedWork, GpuError> {
        let copies = &self.gpu.copies;
        let host = &mut self.host.bytes()?[..bytes];
        let (at, _held) = self.card.device_ptr(copies);
        let ((), work) = self.gpu.time(Lane::Copies, || {
            // SAFETY: both hold the bytes, and stay until each copy is done, as every caller waits for it.
            unsafe {
                if up {
                    copies.upload_raw(at, host)
                } else {
                    copies.download_raw(host, at)
                }
            }
        })?;
        Ok(work)
    }

    /// The seconds that the queued `work` took, once it is done.
    fn took(&self, work: &TimedWork) -> Result<f64, GpuError> {
        self.gpu.wait_for_copies()?;
        self.gpu.synchronize()?;
        Ok(work.took()?.expect("work that is done").as_secs_f64())
    }

    /// The seconds of a copy of [`COPIED`] bytes to the card, or from it.
    fn copied(&mut self, up: bool) -> Result<f64, GpuError> {
        let work = self.copy(COPIED, up)?;
        self.took(&work)
    }
}

/// The seconds that `what` gives in the middle of several times.
fn typical(mut what: impl FnMut() -> Result<f64, GpuError>) -> Result<f64, GpuError> {
    let each = (0..TIMES).map(|_| what()).collect::<Result<_, _>>()?;
    Ok(median(each))
}

/// The one in the middle of `times`.
fn median(mut times: Vec<f64>) -> f64 {
    times.sort_unstable_by(f64::total_cmp);
    times.get(times.len() / 2).copied().unwrap_or_default()
}

/// How fast the links of `gpus` are, in their order.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
pub fn links(gpus: &[Gpu]) -> Result<Vec<Link>, GpuError> {
    let mut ends = gpus.iter().map(End::new).collect::<Result<Vec<_>, _>>()?;
    let mut links = Vec::with_capacity(ends.len());
    let began = Instant::now();
    while began.elapsed() < WAKES_IN {
        let going = ends.iter_mut().map(|end| end.copy(COPIED, true));
        let going = going.collect::<Result<Vec<_>, _>>()?;
        for (end, work) in ends.iter().zip(&going) {
            end.took(work)?;
        }
    }
    for end in &mut ends {
        let up = typical(|| end.copied(true))?;
        let down = typical(|| end.copied(false))?;
        links.push(Link {
            to_card: speed(up),
            from_card: speed(down),
            to_card_among: speed(up),
        });
    }
    if let [_, _, ..] = gpus {
        let mut among = vec![Vec::with_capacity(TIMES); ends.len()];
        for _ in 0..TIMES {
            let going = ends.iter_mut().map(|end| end.copy(COPIED, true));
            let going = going.collect::<Result<Vec<_>, _>>()?;
            for ((times, end), work) in among.iter_mut().zip(&ends).zip(&going) {
                times.push(end.took(work)?);
            }
        }
        for (link, times) in links.iter_mut().zip(among) {
            link.to_card_among = speed(median(times));
        }
    }
    Ok(links)
}

/// The speed of a copy of [`COPIED`] bytes that takes `seconds`.
fn speed(seconds: f64) -> BytesPerSecond {
    #[expect(clippy::cast_precision_loss, reason = "a few MiB")]
    let bytes = COPIED as f64;
    BytesPerSecond(bytes / seconds.max(f64::MIN_POSITIVE))
}
