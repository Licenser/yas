//! What a planner takes of the speeds measured.

use super::{AtOnce, Link, Loose, Prices, Rate, ReadAtOnce, Sized};
use crate::gpu::{Bytes, Lane, Ordinal};
use crate::stats::{Speed, Took};
use yas_plan::live;
use yas_plan::machine::Alike;

/// `count` as a planner counts.
pub(in crate::experts) fn counted(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// `bytes` as a planner counts them.
pub(in crate::experts) fn sized(bytes: Bytes) -> yas_plan::units::Bytes {
    yas_plan::units::Bytes(bytes.0 as u64)
}

impl From<Speed> for live::Speed {
    fn from(speed: Speed) -> Self {
        Self {
            bytes_per_second: speed.bytes_per_second.0,
            age_seconds: speed.timed.elapsed().as_secs_f64(),
        }
    }
}

impl From<Took> for live::Took {
    fn from(took: Took) -> Self {
        Self {
            milliseconds: took.milliseconds.0,
            age_seconds: took.timed.elapsed().as_secs_f64(),
        }
    }
}

impl From<Sized> for live::Sized {
    fn from(Sized { bytes, speed }: Sized) -> Self {
        Self {
            bytes: bytes.0 as u64,
            speed: speed.into(),
        }
    }
}

impl From<ReadAtOnce> for live::AtOnce {
    fn from(ReadAtOnce { experts, speed }: ReadAtOnce) -> Self {
        Self {
            experts: experts.0 as u64,
            speed: speed.into(),
        }
    }
}

impl Prices {
    /// How fast work of each size that has a price goes.
    fn told(&self) -> Vec<live::Sized> {
        self.speeds().into_iter().map(Into::into).collect()
    }
}

/// GPU `ordinal` as a planner takes it, which has `places` for the experts planned: its copies went over
/// `link`, `steps` priced its runs, `updates` timed those of its `tables` tables, with its layers' `trip`.
pub(in crate::experts) fn card(
    ordinal: Ordinal,
    places: Vec<Alike>,
    link: &Link,
    steps: &Prices,
    (tables, updates): (usize, &Rate),
    trip: Option<Took>,
) -> live::Card {
    live::Card {
        ordinal: counted(ordinal.0),
        places,
        copies_at_once: counted(Lane::AT_ONCE),
        times_over: counted(Loose::ONE.on_card().0),
        from_host: link.up.prices.told(),
        to_host: link.down.prices.told(),
        steps: steps.told(),
        tables: counted(tables),
        table_update: updates.took().map(Into::into),
        trip: trip.map(Into::into),
    }
}

/// The host as a planner takes it, whose memory has `places` for the experts planned: `reads` timed what
/// came from disk, at most `at_once` experts together, `steps` priced its runs, and a layer's rows take `trip` to it and
/// back.
pub(in crate::experts) fn host(
    places: Vec<Alike>,
    (reads, at_once): (&AtOnce, usize),
    steps: &Prices,
    trip: Option<Took>,
) -> live::Host {
    live::Host {
        places,
        reads_at_once: counted(at_once),
        times_over: counted(Loose::ONE.on_host().0),
        from_disk: reads.speeds().into_iter().map(Into::into).collect(),
        steps: steps.told(),
        trip: trip.map(Into::into),
    }
}
