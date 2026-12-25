use super::{Read, TokenStreams, Write};
use crate::fixture::values;
use crate::gpu::{Forms, Gpu, architecture, each_architecture};
use crate::rows::RowKernels;
use proptest::prelude::*;
use proptest::sample::select;

fn bits(gpu: &Gpu, rows: &crate::gpu::Slice<f32>) -> Vec<u32> {
    let rows = gpu.download(rows).unwrap();
    rows.iter().map(|v| v.to_bits()).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    /// The choice of launches by the count of tokens leaves the numbers alone: in a pass one token
    /// short of the count from which a write joins the read after it, and in one of that count, the
    /// streams give the rows and end with the values of writes and reads made one by one, bit for bit.
    #[test]
    fn streams_read_what_was_written_whether_a_write_joins_its_read_or_not(
        architecture in architecture(),
        (count, n, short) in (1_usize..=3, select(vec![128_usize, 300]), any::<bool>()),
        seed in any::<u64>(),
    ) {
        let gpus = each_architecture().iter();
        let gpu = gpus.into_iter().find(|gpu| gpu.architecture() == architecture).unwrap();
        let kernels = RowKernels::new(gpu).unwrap();
        let from = gpu.backend().joined_streams_from().0 as usize;
        let tokens = (if short { from.saturating_sub(1) } else { from }).clamp(1, 512);
        let drawn = |nth: u64, len, scale| gpu.upload(&values(seed.wrapping_add(nth), len, scale)).unwrap();
        let read = |nth| Read { weights: drawn(nth, count, 2.0), norm: drawn(nth + 1, n, 1.5), eps: 1e-5 };
        let [experts, mixer, shared] = [0, 2, 4].map(read);
        let [after_experts, after_mixer] = [6, 7].map(|nth| Write(drawn(nth, count * (count + 1), 0.4)));
        let update = |nth| drawn(nth, tokens * n, 3.0);
        let (width, floats) = (count * n, Forms::FLOATS);

        let mut streams = TokenStreams::new(drawn(8, tokens * width, 3.0), width);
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
