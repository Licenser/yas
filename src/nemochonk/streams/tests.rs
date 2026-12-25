use super::{Read, TokenStreams, Write};
use crate::fixture::values;
use crate::gpu::{
    Forms, Gpu, Graph, architecture, each_architecture, own_of_each_cuda_architecture,
};
use crate::rows::RowKernels;
use proptest::prelude::*;
use proptest::sample::select;

fn bits(gpu: &Gpu, rows: &crate::gpu::Slice<f32>) -> Vec<u32> {
    let rows = gpu.download(rows).unwrap();
    rows.iter().map(|v| v.to_bits()).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// The choice of launches leaves the numbers alone: in a pass one token short of the count from
    /// which a write joins the read after it, in one of that count and in a longer one, with writes
    /// that may wait and with writes made at once, the streams give the rows and end with the values
    /// of writes and reads made one by one, bit for bit.
    #[test]
    fn streams_read_what_was_written_whether_a_write_joins_its_read_or_not(
        architecture in architecture(),
        (count, n) in (1_usize..=3, select(vec![128_usize, 300, 3072])),
        (more, at_once) in (select(vec![0_usize, 1, 30]), any::<bool>()),
        seed in any::<u64>(),
    ) {
        let gpus = each_architecture().iter();
        let gpu = gpus.into_iter().find(|gpu| gpu.architecture() == architecture).unwrap();
        let kernels = RowKernels::new(gpu).unwrap();
        let from = gpu.backend().joined_streams_from().0 as usize;
        let tokens = (from + more).saturating_sub(1).clamp(1, 512);
        let drawn = |nth: u64, len, scale| gpu.upload(&values(seed.wrapping_add(nth), len, scale)).unwrap();
        let read = |nth| Read { weights: drawn(nth, count, 2.0), norm: drawn(nth + 1, n, 1.5), eps: 1e-5 };
        let [experts, mixer, shared] = [0, 2, 4].map(read);
        let [after_experts, after_mixer] = [6, 7].map(|nth| Write(drawn(nth, count * (count + 1), 0.4)));
        let update = |nth| drawn(nth, tokens * n, 3.0);
        let (width, floats) = (count * n, Forms::FLOATS);

        let mut streams = TokenStreams::new(drawn(8, tokens * width, 3.0), width);
        streams.write_at_once(at_once);
        streams.write(&kernels, update(9), Some(update(10)), &after_experts).unwrap();
        let twice = streams.read_twice(&kernels, [(&experts, floats), (&mixer, floats)]).unwrap();
        streams.write(&kernels, update(11), None, &after_mixer).unwrap();
        let once = streams.read(&kernels, &shared, floats).unwrap();
        streams.write(&kernels, update(12), None, &after_experts).unwrap();
        let left = streams.settled(&kernels).unwrap();

        let mut apart = drawn(8, tokens * width, 3.0);
        let mut sum = update(9);
        kernels.add(&mut sum, &update(10)).unwrap();
        kernels.write_streams(&mut apart, &sum, &after_experts.0, n).unwrap();
        let want_twice = [&experts, &mixer].map(|read| read.of(&kernels, &apart, floats).unwrap());
        kernels.write_streams(&mut apart, &update(11), &after_mixer.0, n).unwrap();
        let want_once = shared.of(&kernels, &apart, floats).unwrap();
        kernels.write_streams(&mut apart, &update(12), &after_experts.0, n).unwrap();

        for (got, want) in twice.iter().chain([&once]).zip(want_twice.iter().chain([&want_once])) {
            prop_assert_eq!(bits(gpu, got.floats()), bits(gpu, want.floats()), "read of {} tokens", tokens);
        }
        prop_assert_eq!(bits(gpu, &left), bits(gpu, &apart), "streams of {} tokens", tokens);
    }
}

/// Work captured while writes are made at once reads what a write queued after it leaves: its rows and
/// the streams at the end are those of the same writes and read queued in the order they run in.
#[test]
fn work_captured_ahead_reads_what_a_later_write_leaves() {
    for gpu in own_of_each_cuda_architecture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let kernels = RowKernels::new(&gpu).unwrap();
        let tokens = gpu.backend().joined_streams_from().0 as usize;
        for n in [128, 3072] {
            let (count, floats) = (3, Forms::FLOATS);
            let drawn = |nth: u64, len, scale| gpu.upload(&values(nth, len, scale)).unwrap();
            let shared = Read {
                weights: drawn(0, count, 2.0),
                norm: drawn(1, n, 1.5),
                eps: 1e-5,
            };
            let [after_experts, after_mixer] =
                [2, 3].map(|nth| Write(drawn(nth, count * (count + 1), 0.4)));
            let update = |nth| drawn(nth, tokens * n, 3.0);
            let width = count * n;

            let mut streams = TokenStreams::new(drawn(4, tokens * width, 3.0), width);
            let (mixed, routed, beside) = (update(5), update(6), update(7));
            let mut graph = Graph::default();
            streams.write_at_once(true);
            let work = || {
                streams.write(&kernels, mixed, None, &after_mixer)?;
                streams.read(&kernels, &shared, floats)
            };
            let ahead = gpu.capture(&mut graph, work).unwrap();
            streams
                .write(&kernels, routed, Some(beside), &after_experts)
                .unwrap();
            streams.write_at_once(false);
            gpu.launch(&mut graph).unwrap();
            let left = streams.settled(&kernels).unwrap();

            let mut apart = drawn(4, tokens * width, 3.0);
            let mut sum = update(6);
            kernels.add(&mut sum, &update(7)).unwrap();
            kernels
                .write_streams(&mut apart, &sum, &after_experts.0, n)
                .unwrap();
            kernels
                .write_streams(&mut apart, &update(5), &after_mixer.0, n)
                .unwrap();
            let want = shared.of(&kernels, &apart, floats).unwrap();
            let read = [&ahead, &want].map(|rows| bits(&gpu, rows.floats()));
            assert!(read[0] == read[1], "read of {n} floats");
            assert!(
                bits(&gpu, &left) == bits(&gpu, &apart),
                "streams of {n} floats"
            );
        }
    }
}

/// In captured work with other work beside it, a write that waits is made in the launch of the reads
/// after it, each token in several blocks, as a pass of few tokens queues them: the rows read and the
/// streams at the end are those of the same writes and reads made one by one.
#[test]
fn writes_join_their_reads_in_captured_work_beside_other_work() {
    for gpu in own_of_each_cuda_architecture() {
        // SAFETY: the test's work is on the work's queue alone.
        let _untracked = unsafe { gpu.untracked() };
        let kernels = RowKernels::new(&gpu).unwrap();
        let tokens = gpu.backend().joined_streams_from().0 as usize;
        let (count, n, floats) = (3, 3072, Forms::FLOATS);
        let drawn = |nth: u64, len, scale| gpu.upload(&values(nth, len, scale)).unwrap();
        let read = |nth| Read {
            weights: drawn(nth, count, 2.0),
            norm: drawn(nth + 1, n, 1.5),
            eps: 1e-5,
        };
        let [experts, mixer, shared] = [0, 2, 4].map(read);
        let [after_experts, after_mixer] =
            [6, 7].map(|nth| Write(drawn(nth, count * (count + 1), 0.4)));
        let update = |nth| drawn(nth, tokens * n, 3.0);
        let width = count * n;

        let mut streams = TokenStreams::new(drawn(8, tokens * width, 3.0), width);
        let (first, beside, second, mut added) = (update(9), update(10), update(11), update(12));
        streams
            .write(&kernels, first, Some(beside), &after_experts)
            .unwrap();
        let mut graph = Graph::default();
        let got = gpu
            .capture(&mut graph, || {
                let reads = [(&experts, floats), (&mixer, floats)];
                let [x, next] = streams.read_twice(&kernels, reads)?;
                let side = || kernels.add(&mut added, x.floats());
                let main = || {
                    streams.write(&kernels, second, None, &after_mixer)?;
                    streams.read(&kernels, &shared, floats)
                };
                let ((), once) = gpu.beside(side, main)?;
                Ok([x, next, once])
            })
            .unwrap();
        gpu.launch(&mut graph).unwrap();
        let left = streams.settled(&kernels).unwrap();

        let mut apart = drawn(8, tokens * width, 3.0);
        let (mut sum, mut want_added) = (update(9), update(12));
        kernels.add(&mut sum, &update(10)).unwrap();
        kernels
            .write_streams(&mut apart, &sum, &after_experts.0, n)
            .unwrap();
        let [x, next] = [&experts, &mixer].map(|read| read.of(&kernels, &apart, floats).unwrap());
        kernels.add(&mut want_added, x.floats()).unwrap();
        kernels
            .write_streams(&mut apart, &update(11), &after_mixer.0, n)
            .unwrap();
        let once = shared.of(&kernels, &apart, floats).unwrap();
        for (got, want) in got.iter().zip([&x, &next, &once]) {
            assert!(
                bits(&gpu, got.floats()) == bits(&gpu, want.floats()),
                "rows read"
            );
        }
        assert!(
            bits(&gpu, &added) == bits(&gpu, &want_added),
            "the work beside"
        );
        assert!(bits(&gpu, &left) == bits(&gpu, &apart), "streams");
    }
}
