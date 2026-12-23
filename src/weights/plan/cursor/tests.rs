use super::{Chunk, Cursor, Piece, Sizes};
use crate::model_files::{Location, Order};
use proptest::collection::vec;
use proptest::prelude::*;

const ALIGN: usize = 4096;

/// Bytes of each of the files the pieces lie in.
const FILE: u64 = 40_000;

/// Pieces of up to three files, of which some share bytes, as a matrix kept in two places does.
pub fn pieces(size: u64) -> impl Strategy<Value = Vec<Piece>> {
    let piece = (0_usize..3, 0..size).prop_flat_map(move |(file, at)| {
        let room = usize::try_from(size - at).unwrap();
        (0..=room.min(3 * ALIGN), any::<bool>()).prop_map(move |(len, planar)| Piece {
            from: Location { file, at },
            len: if planar { len / 17 * 17 } else { len },
            order: if planar { Order::Planar } else { Order::Blocks },
        })
    });
    vec(piece, 0..40)
}

/// Read sizes of a few aligned units, and gaps up to a few units.
pub fn sizes(align: usize) -> impl Strategy<Value = Sizes> {
    (1_usize..5, 0..3 * align).prop_map(move |(units, gap)| Sizes {
        chunk: units * align,
        gap,
    })
}

/// The reads of `pieces`, each in the next of `sizes`, over and over.
fn reads(pieces: &[Piece], sizes: &[Sizes]) -> Vec<(Chunk, Sizes)> {
    let mut cursor = Cursor::new(pieces.to_vec(), ALIGN);
    let mut sizes = sizes.iter().copied().cycle();
    std::iter::from_fn(|| {
        let sizes = sizes.next()?;
        let chunk = cursor.next(sizes)?;
        cursor.take(&chunk);
        Some((chunk, sizes))
    })
    .collect()
}

fn piece(file: usize, at: u64, len: usize) -> Piece {
    let from = Location { file, at };
    let order = Order::Blocks;
    Piece { from, len, order }
}

proptest! {
    /// Whatever sizes suit along the way, the reads go once through each file, front to back,
    /// aligned and no longer than asked, and bring each byte of every piece once and in order. A read counts a byte of
    /// several pieces once.
    #[test]
    fn reads_bring_every_piece_once_in_one_aligned_pass(
        pieces in pieces(FILE),
        sizes in vec(sizes(ALIGN), 1..5),
    ) {
        let reads = reads(&pieces, &sizes);
        for pair in reads.windows(2) {
            let [(before, _), (after, _)] = pair else { unreachable!() };
            let stop = before.at + before.len as u64;
            prop_assert!((before.file, stop) <= (after.file, after.at), "{:?}", pair);
        }
        let mut brought = vec![0; pieces.len()];
        for (chunk, sizes) in &reads {
            prop_assert!(chunk.at.is_multiple_of(ALIGN as u64) && chunk.len.is_multiple_of(ALIGN));
            prop_assert!(chunk.len > 0 && chunk.len <= sizes.chunk, "{:?}", chunk);
            prop_assert!(!chunk.parts.is_empty(), "{:?}", chunk);
            let mut held = vec![false; chunk.len];
            for part in &chunk.parts {
                held[part.from..part.from + part.len].fill(true);
            }
            let distinct = held.iter().filter(|&&held| held).count();
            prop_assert_eq!(chunk.distinct(), distinct, "{:?}", chunk);
            for part in &chunk.parts {
                let Piece { from, .. } = pieces[part.piece];
                prop_assert_eq!(part.at, brought[part.piece], "{:?}", part);
                prop_assert_eq!(from.file, chunk.file);
                prop_assert_eq!(from.at + part.at as u64, chunk.at + part.from as u64);
                prop_assert!(part.from + part.len <= chunk.len);
                brought[part.piece] += part.len;
            }
        }
        prop_assert_eq!(brought, pieces.iter().map(|piece| piece.len).collect::<Vec<_>>());
    }

    /// A read holds no bytes between pieces further apart than the gap it may go through, but what
    /// aligns it, and ends where no piece is near enough or it is as long as it may be.
    #[test]
    fn reads_go_through_short_gaps_only(pieces in pieces(FILE), sizes in sizes(ALIGN)) {
        let reads = reads(&pieces, &[sizes]);
        for (chunk, _) in &reads {
            let mut held: Vec<_> = (chunk.parts.iter())
                .map(|part| (part.from, part.from + part.len))
                .collect();
            held.sort_unstable();
            let mut stop = ALIGN - 1;
            for (from, to) in held {
                let through = sizes.gap.max(ALIGN);
                prop_assert!(from <= stop + through, "{} after {} in {:?}", from, stop, chunk);
                stop = stop.max(to);
            }
            prop_assert!(chunk.len < stop + ALIGN, "{:?} ends at {}", chunk, stop);
        }
        for pair in reads.windows(2) {
            let [(before, _), (after, _)] = pair else { unreachable!() };
            let ends = before.parts.iter().map(|part| part.from + part.len);
            let stop = before.at + ends.max().unwrap() as u64;
            let starts = after.parts.iter().map(|part| part.from);
            let next = after.at + starts.min().unwrap() as u64;
            let apart = before.file != after.file || next > stop + sizes.gap as u64;
            let whole = next >= before.at + sizes.chunk as u64;
            prop_assert!(apart || whole, "{:?}", pair);
        }
    }

    /// What is left to read are the bytes the reads are yet to bring.
    #[test]
    fn what_is_left_counts_down_to_nothing(pieces in pieces(FILE), sizes in sizes(ALIGN)) {
        let mut cursor = Cursor::new(pieces.clone(), ALIGN);
        let mut left: usize = pieces.iter().map(|piece| piece.len).sum();
        prop_assert_eq!(cursor.left(), left);
        while let Some(chunk) = cursor.next(sizes) {
            cursor.take(&chunk);
            left -= chunk.bytes();
            prop_assert_eq!(cursor.left(), left);
        }
        prop_assert_eq!(left, 0);
    }
}

#[test]
fn gaps_as_long_as_the_limit_are_read_through_and_longer_ones_are_not() {
    let pieces = [0, 3].map(|unit| piece(0, unit * ALIGN as u64, ALIGN));
    let reads = |gap| {
        let chunk = 16 * ALIGN;
        let reads = reads(&pieces, &[Sizes { chunk, gap }]);
        (reads.iter().map(|(c, _)| (c.at, c.len))).collect::<Vec<_>>()
    };
    assert_eq!(reads(2 * ALIGN), [(0, 4 * ALIGN)]);
    let apart = [(0, ALIGN), (3 * ALIGN as u64, ALIGN)];
    assert_eq!(reads(2 * ALIGN - 1), apart);
}
