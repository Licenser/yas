use super::{ALIGN, Chunk, Part, Piece, Readers, Reads, Sizes, chunks, order, spans};
use crate::gguf::Location;
use crate::weights::plan::ReadError;
use proptest::collection::vec;
use proptest::prelude::*;
use std::path::{Path, PathBuf};

/// The tiny model's file, read whole.
fn tiny() -> (PathBuf, Vec<u8>) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf");
    let bytes = std::fs::read(&path).unwrap();
    (path, bytes)
}

/// Pieces of up to three files of `size` bytes each.
fn pieces(size: u64) -> impl Strategy<Value = Vec<Piece>> {
    let piece = (0_usize..3, 0..size).prop_flat_map(move |(file, at)| {
        let room = usize::try_from(size - at).unwrap();
        (0..=room.min(3 * ALIGN)).prop_map(move |len| Piece {
            from: Location { file, at },
            len,
        })
    });
    vec(piece, 0..40)
}

/// Read sizes of a few aligned units, and gaps up to a few units.
fn sizes() -> impl Strategy<Value = Sizes> {
    (1_usize..5, 0..3 * ALIGN).prop_map(|(units, gap)| Sizes {
        chunk: units * ALIGN,
        gap,
    })
}

/// Which bytes of each file `ranges` cover, by file.
fn covered(ranges: impl Iterator<Item = (usize, u64, u64)>, size: u64) -> Vec<Vec<bool>> {
    let mut bytes = vec![vec![false; usize::try_from(size + 2 * ALIGN as u64).unwrap()]; 3];
    for (file, start, end) in ranges {
        for at in start..end {
            bytes[file][usize::try_from(at).unwrap()] = true;
        }
    }
    bytes
}

proptest! {
    /// The reads go once through each file, front to back, aligned and no longer than a chunk;
    /// they hold every byte of every piece once, and list every piece they hold part of.
    #[test]
    fn reads_cover_every_piece_once_in_one_aligned_pass(
        pieces in pieces(40_000),
        sizes in sizes(),
    ) {
        let order = order(&pieces);
        let chunks = chunks(&pieces, &order, sizes);
        for pair in chunks.windows(2) {
            prop_assert!(
                (pair[0].file, pair[0].at + pair[0].len as u64) <= (pair[1].file, pair[1].at),
                "{pair:?}"
            );
        }
        for chunk in &chunks {
            prop_assert!(chunk.at.is_multiple_of(ALIGN as u64) && chunk.len.is_multiple_of(ALIGN));
            prop_assert!(chunk.len > 0 && chunk.len <= sizes.chunk, "{chunk:?}");
        }
        for (index, piece) in pieces.iter().enumerate() {
            let (start, end) = (piece.from.at, piece.from.at + piece.len as u64);
            let holding: Vec<&Chunk> = (chunks.iter())
                .filter(|c| c.file == piece.from.file && c.at < end && start < c.at + c.len as u64)
                .collect();
            let held: u64 = (holding.iter())
                .map(|c| end.min(c.at + c.len as u64) - start.max(c.at))
                .sum();
            prop_assert_eq!(held, end - start, "piece {}", index);
            if let Some(position) = order.iter().position(|&p| p == index) {
                for chunk in holding {
                    prop_assert!(chunk.pieces.contains(&position), "piece {} in {:?}", index, chunk);
                }
            }
        }
    }

    /// The reads go through every gap between pieces no longer than `sizes.gap`, and read
    /// nothing outside the pieces but those gaps and what aligns them.
    #[test]
    fn reads_go_through_short_gaps_only(pieces in pieces(40_000), sizes in sizes()) {
        let chunks = chunks(&pieces, &order(&pieces), sizes);
        let wanted = covered(
            pieces.iter().map(|p| (p.from.file, p.from.at, p.from.at + p.len as u64)),
            40_000,
        );
        let read = covered(chunks.iter().map(|c| (c.file, c.at, c.at + c.len as u64)), 40_000);
        for (wanted, read) in wanted.iter().zip(&read) {
            let starts = (0..wanted.len()).filter(|&at| wanted[at] && (at == 0 || !wanted[at - 1]));
            let ends = (1..=wanted.len()).filter(|&at| wanted[at - 1] && !wanted.get(at).copied().unwrap_or(false));
            let spans: Vec<(usize, usize)> = starts.zip(ends).collect();
            let mut allowed = vec![false; wanted.len()];
            for (index, &(start, end)) in spans.iter().enumerate() {
                allowed[start / ALIGN * ALIGN..end.next_multiple_of(ALIGN)].fill(true);
                match spans.get(index + 1) {
                    Some(&(next, _)) if next - end <= sizes.gap => {
                        prop_assert!(read[end..next].iter().all(|&r| r), "gap {}..{}", end, next);
                        allowed[end..next].fill(true);
                    }
                    _ => {}
                }
            }
            let outside = (0..read.len()).find(|&at| read[at] && !allowed[at]);
            prop_assert_eq!(outside, None);
        }
    }

    /// The readers take the reads in runs that follow each other in the reads' order, and none
    /// reads more than its share of the bytes by a whole read.
    #[test]
    fn reads_are_split_in_order_among_the_readers(
        pieces in pieces(40_000),
        sizes in sizes(),
        readers in 1_usize..5,
    ) {
        let chunks = chunks(&pieces, &order(&pieces), sizes);
        let spans = spans(&chunks, readers);
        prop_assert_eq!(spans.len(), readers);
        let mut next = 0;
        for span in &spans {
            prop_assert_eq!(span.start, next, "{:?}", spans);
            next = span.end;
        }
        prop_assert_eq!(next, chunks.len());
        let total: usize = chunks.iter().map(|c| c.len).sum();
        for span in spans {
            let read: usize = chunks[span.clone()].iter().map(|c| c.len).sum();
            prop_assert!(read < total.div_ceil(readers) + sizes.chunk, "{:?} reads {}", span, read);
        }
    }

    /// The stream hands on every piece's bytes as the files hold them, however many readers
    /// share however many buffers.
    #[test]
    fn streamed_pieces_hold_the_bytes_of_their_files(
        pieces in pieces(1_500_000),
        sizes in sizes(),
        readers in 1_usize..4,
        buffers in 1_usize..5,
    ) {
        let (path, bytes) = tiny();
        let paths = [path.as_path(), path.as_path(), path.as_path()];
        let mut got: Vec<Vec<u8>> = pieces.iter().map(|p| vec![0; p.len]).collect();
        let mut held = vec![0; pieces.len()];
        let reads = Reads::new(&pieces, sizes);
        let mut buffers = vec![vec![0; reads.buffer()]; buffers];
        let buffers = buffers.iter_mut().map(Vec::as_mut_slice).collect();
        let readers = Readers(readers.try_into().unwrap());
        reads.stream(&paths, readers, buffers, |parts: &[Part]| {
            for part in parts {
                got[part.piece][part.at..part.at + part.bytes.len()].copy_from_slice(part.bytes);
                held[part.piece] += part.bytes.len();
            }
            Ok(())
        })
        .unwrap();
        for (index, (piece, got)) in pieces.iter().zip(&got).enumerate() {
            let at = usize::try_from(piece.from.at).unwrap();
            prop_assert_eq!(held[index], piece.len, "piece {}", index);
            prop_assert_eq!(got.as_slice(), &bytes[at..at + piece.len], "piece {}", index);
        }
    }
}

#[test]
fn what_deliver_fails_with_ends_the_stream() {
    let (path, _) = tiny();
    let sizes = Sizes {
        chunk: ALIGN,
        gap: 0,
    };
    let pieces = [0, 3, 6].map(|unit| Piece {
        from: Location {
            file: 0,
            at: unit * ALIGN as u64,
        },
        len: ALIGN,
    });
    let reads = Reads::new(&pieces, sizes);
    let mut buffers = vec![vec![0; reads.buffer()]; 2];
    let buffers = buffers.iter_mut().map(Vec::as_mut_slice).collect();
    let mut calls = 0;
    let error = reads
        .stream(&[path.as_path()], Readers::default(), buffers, |_| {
            calls += 1;
            Err(ReadError::Outside)
        })
        .unwrap_err();
    assert!(matches!(error, ReadError::Outside), "{error}");
    assert_eq!(calls, 1);
}

#[test]
fn files_that_cannot_be_read_are_named() {
    let dir = tempfile::tempdir().unwrap();
    let short = dir.path().join("short");
    std::fs::write(&short, [7; 100]).unwrap();
    let missing = dir.path().join("missing");
    for (path, len, kind) in [
        (&short, 200, std::io::ErrorKind::UnexpectedEof),
        (&missing, 1, std::io::ErrorKind::NotFound),
    ] {
        let piece = Piece {
            from: Location { file: 0, at: 0 },
            len,
        };
        let pieces = [piece];
        let reads = Reads::new(&pieces, Sizes::LOAD);
        let mut buffers = vec![vec![0; reads.buffer()]; 2];
        let buffers = buffers.iter_mut().map(Vec::as_mut_slice).collect();
        let error = reads
            .stream(&[path.as_path()], Readers::default(), buffers, |_| Ok(()))
            .unwrap_err();
        assert!(
            matches!(&error, ReadError::File { path: at, source } if at == path && source.kind() == kind),
            "{error}"
        );
    }
}

#[test]
fn gaps_as_long_as_the_limit_are_read_through_and_longer_ones_are_not() {
    let pieces = [0, 3].map(|unit| Piece {
        from: Location {
            file: 0,
            at: unit * ALIGN as u64,
        },
        len: ALIGN,
    });
    let reads = |gap| {
        let sizes = Sizes {
            chunk: 16 * ALIGN,
            gap,
        };
        let chunks = chunks(&pieces, &order(&pieces), sizes);
        chunks.iter().map(|c| (c.at, c.len)).collect::<Vec<_>>()
    };
    assert_eq!(reads(2 * ALIGN), [(0, 4 * ALIGN)]);
    assert_eq!(
        reads(2 * ALIGN - 1),
        [(0, ALIGN), (3 * ALIGN as u64, ALIGN)]
    );
}

#[test]
fn buffers_are_as_long_as_the_longest_read_and_room_to_align_it() {
    let piece = |at, len| Piece {
        from: Location { file: 0, at },
        len,
    };
    let small = Sizes {
        chunk: 2 * ALIGN,
        gap: 0,
    };
    assert_eq!(Reads::new(&[], Sizes::LOAD).buffer(), ALIGN);
    assert_eq!(
        Reads::new(&[piece(5000, 100)], Sizes::LOAD).buffer(),
        2 * ALIGN
    );
    assert_eq!(
        Reads::new(&[piece(0, 3 * ALIGN)], Sizes::LOAD).buffer(),
        4 * ALIGN
    );
    assert_eq!(
        Reads::new(&[piece(0, 7 * ALIGN)], small).buffer(),
        3 * ALIGN
    );
}
