//! How long a thread waited for its core while others ran on it.

#[cfg(test)]
mod tests;

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Duration;

/// Tells how long the thread that made it was ready to run and did not, as its core ran something else.
#[derive(Debug)]
pub struct CoreWaits {
    /// The kernel's own count for the thread.
    counts: File,
    told: Duration,
}

impl CoreWaits {
    /// Those of the calling thread from now on, where the system counts them.
    #[must_use]
    pub fn of_this_thread() -> Option<Self> {
        let mut waits = Self {
            counts: File::open("/proc/thread-self/schedstat").ok()?,
            told: Duration::ZERO,
        };
        waits.told = waits.all()?;
        Some(waits)
    }

    /// How long the thread waited since this was asked last.
    pub fn since(&mut self) -> Duration {
        let all = self.all().unwrap_or(self.told);
        let since = all.saturating_sub(self.told);
        self.told = all;
        since
    }

    /// How long the thread waited since it started.
    fn all(&self) -> Option<Duration> {
        let mut text = [0; 80];
        let read = self.counts.read_at(&mut text, 0).ok()?;
        waited(str::from_utf8(&text[..read]).ok()?)
    }
}

/// The wait in a `schedstat` line: nanoseconds on a core, nanoseconds waiting for one, turns on one.
fn waited(line: &str) -> Option<Duration> {
    let nanoseconds = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(Duration::from_nanos(nanoseconds))
}
