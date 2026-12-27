use super::{SHARED, decode, place, planes};
use proptest::collection::vec;
use proptest::prelude::*;

/// A block of `LEVELS` levels from the words of its path and of each upper bit.
fn block<const LEVELS: usize>(head: (&[u8], f32, f32, &[u8]), words: &[[u32; 8]]) -> Vec<u8> {
    let (levels, middle, unit, scales) = head;
    let mut block = [levels, &middle.to_le_bytes(), &unit.to_le_bytes(), scales].concat();
    block.resize(LEVELS + 16 + 32 * words.len(), 0);
    for (plane, words) in words.iter().enumerate() {
        for (sub, word) in words.iter().enumerate() {
            let at = place::<LEVELS>(plane, sub);
            block[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    block
}

/// Checks the values of a block against the code told a bit at a time.
fn follows_the_path<const LEVELS: usize>(
    levels: &[u8],
    (middle, unit): (f32, f32),
    scales: &[u8],
    words: &[[u32; 8]],
) {
    let words = &words[..planes(LEVELS)];
    let block = block::<LEVELS>((&levels[..LEVELS], middle, unit, scales), words);
    let mut got = [0.0; 256];
    decode::<LEVELS>(&block, &mut got);
    let bit = |plane: usize, t: Option<usize>| {
        t.is_some_and(|t| words[plane][t / SHARED] >> (t % SHARED) & 1 == 1)
    };
    for t in 0..256_usize {
        let back = |by: usize| bit(0, t.checked_sub(by));
        let mut number = usize::from(back(2) ^ back(4));
        number |= usize::from(back(0) ^ back(5) ^ back(6)) << 1;
        for plane in 1..words.len() {
            number |= usize::from(bit(plane, Some(t))) << (plane + 1);
        }
        let scale = f32::from_bits((u32::from(scales[t / SHARED]) << 20) + 0x3300_0000);
        let want = (f32::from(levels[number]) - middle) * (unit * scale);
        let at = SHARED * (t / SHARED) + 8 * (t % 4) + t % SHARED / 4;
        assert_eq!(got[at].to_bits(), want.to_bits(), "position {t}");
    }
}

proptest! {
    /// A value is the level its number names less the middle, times the unit and its scale; its number's lower two bits
    /// come from the path's bits at its position and up to six before.
    #[test]
    fn values_follow_the_path_a_bit_at_a_time(
        levels in vec(0_u8..128, 64),
        middle in 0.0_f32..127.0,
        unit in 1e-4_f32..1e-2,
        scales in vec(any::<u8>(), 8),
        words in vec(any::<[u32; 8]>(), 5),
    ) {
        follows_the_path::<32>(&levels, (middle, unit), &scales, &words);
        follows_the_path::<64>(&levels, (middle, unit), &scales, &words);
    }
}

/// Each word of a block has a place of its own behind its head, up to its end.
#[test]
fn words_fill_a_block() {
    fn places<const LEVELS: usize>() -> Vec<usize> {
        let mut places: Vec<_> = (0..planes(LEVELS))
            .flat_map(|plane| (0..8).map(move |sub| place::<LEVELS>(plane, sub)))
            .collect();
        places.sort_unstable();
        places
    }
    assert!(places::<32>().into_iter().eq((48..176).step_by(4)));
    assert!(places::<64>().into_iter().eq((80..240).step_by(4)));
}
