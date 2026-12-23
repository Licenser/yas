use super::{LoadProgress, Phase, ReadSpeed, Tally};
use crate::gpu::{Bytes, Ordinal};
use crate::stats::{BytesPerSecond, Speed};
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::Instant;

/// The step told is the one the load entered last.
#[test]
fn a_load_is_at_the_step_it_entered() {
    let progress = LoadProgress::default();
    assert_eq!(progress.snapshot().phase, Phase::Opening);
    for phase in Phase::ALL {
        progress.enter(phase);
        assert_eq!(progress.snapshot().phase, phase);
    }
}

/// The speeds of the load's reads are those the latest read found of each number of readers, the
/// fewest first.
#[test]
fn each_number_of_readers_has_the_latest_speed_found() {
    let timed = Instant::now();
    let read = |readers, bytes| ReadSpeed {
        readers,
        speed: Speed {
            bytes_per_second: BytesPerSecond(bytes),
            timed,
        },
    };
    let progress = LoadProgress::default();
    assert_eq!(progress.reads(), []);
    progress.read_at([read(4, 3.0), read(1, 1.0)]);
    progress.read_at([read(2, 2.0), read(4, 5.0)]);
    progress.read_at([]);
    assert_eq!(progress.reads(), [read(1, 1.0), read(2, 2.0), read(4, 5.0)]);
}

/// The bytes that a read brings to memory, and to GPUs by their numbers.
type Read = (usize, Vec<(usize, usize)>);

proptest! {
    /// Memory and each GPU have their own bytes counted, however the load's reads are split between them, and the GPUs
    /// together have the sum of theirs.
    #[test]
    fn each_side_has_its_own_bytes_counted(
        reads in vec((0..1000_usize, vec((0..4_usize, 0..1000_usize), 0..6)), 0..6),
        done in 0..=6_usize,
    ) {
        let progress = LoadProgress::default();
        let named = |gpus: &[(usize, usize)]| -> Vec<_> {
            gpus.iter().map(|&(gpu, bytes)| (Ordinal(gpu), Bytes(bytes))).collect()
        };
        for (memory, gpus) in &reads {
            progress.expect(Bytes(0), Bytes(*memory), named(gpus));
        }
        let came = &reads[..done.min(reads.len())];
        for (memory, gpus) in came {
            progress.in_memory(Bytes(*memory));
            progress.on_gpus(named(gpus));
        }
        let told = progress.snapshot();
        let tally = |bytes: &dyn Fn(&Read) -> usize| Tally {
            done: Bytes(came.iter().map(bytes).sum()),
            total: Bytes(reads.iter().map(bytes).sum()),
        };
        prop_assert_eq!(told.memory, tally(&|(memory, _)| *memory));
        for gpu in 0..4 {
            let its = tally(&|(_, gpus)| {
                gpus.iter().filter(|(to, _)| *to == gpu).map(|(_, bytes)| bytes).sum()
            });
            prop_assert_eq!(told.gpus.get(&Ordinal(gpu)).copied().unwrap_or_default(), its);
        }
        let all = tally(&|(_, gpus)| gpus.iter().map(|(_, bytes)| bytes).sum());
        prop_assert_eq!(told.on_gpus(), all);
    }
}
