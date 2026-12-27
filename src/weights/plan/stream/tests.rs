use super::{Place, Readers, Stream};
use crate::gpu::Bytes;
use crate::host;
use crate::model_files::{Location, Order};
use crate::progress::LoadProgress;
use crate::quant::fixture::drawn_packed;
use crate::quant::packed::{Packed, Side};
use crate::quant::weave;
use crate::weights::plan::ReadError;
use crate::weights::plan::cursor::tests::{pieces, sizes};
use crate::weights::plan::cursor::{Piece, Sizes};
use proptest::collection::vec;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::path::{Path, PathBuf};

/// The tiny model's file, read whole.
fn tiny() -> (PathBuf, Vec<u8>) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/deepseek41/testdata/tiny.gguf");
    let bytes = std::fs::read(&path).unwrap();
    (path, bytes)
}

/// `pieces` of the files at `paths`, read into memory.
fn read(
    paths: &[&Path],
    pieces: &[Piece],
    sizes: Sizes,
    readers: usize,
    most: usize,
) -> Result<Vec<Vec<u8>>, ReadError> {
    let mut got: Vec<Vec<u8>> = pieces.iter().map(|piece| vec![0; piece.placed()]).collect();
    let places = got.iter_mut().map(|got| Place::Memory(got)).collect();
    let readers = Readers(readers.try_into().unwrap());
    let progress = LoadProgress::default();
    let how = (sizes, readers, Bytes(most));
    Stream::new(paths.to_vec(), pieces.to_vec(), places, how, &progress).run()?;
    Ok(got)
}

proptest! {
    /// Every piece comes to its place as the files hold it, or woven where that is in planes, however many reads are
    /// made at once and however few bytes the buffers may take.
    #[test]
    fn pieces_hold_the_bytes_of_their_files(
        pieces in pieces(1_500_000),
        sizes in sizes(host::block(&tiny().0)),
        readers in 1_usize..5,
        most in 0_usize..4_000_000,
    ) {
        let (path, bytes) = tiny();
        let got = read(&[path.as_path(); 3], &pieces, sizes, readers, most).unwrap();
        for (index, (piece, got)) in pieces.iter().zip(&got).enumerate() {
            let at = usize::try_from(piece.from.at).unwrap();
            let held = &bytes[at..at + piece.len];
            let mut want = held.to_vec();
            if piece.order == Order::Planar {
                weave(held, &mut want);
            }
            prop_assert_eq!(got, &want, "piece {}", index);
        }
    }

    /// The matrices of a packed expert come to all their places in blocks, in any order and beside other bytes, however
    /// the reads split it; one whose flags tell of other bytes is told with its file.
    #[test]
    fn packed_experts_come_to_their_places_in_blocks(
        before in 0_usize..20_000,
        sides in vec(prop::sample::select(vec![Some(Side::Up), Some(Side::Down), None]), 1..5),
        sizes in sizes(host::block(&tiny().0)),
        readers in 1_usize..5,
        most in 0_usize..1_000_000,
        seed: u64,
        torn: bool,
    ) {
        let shape = [512, 256];
        let mut expert = drawn_packed(shape, &mut StdRng::seed_from_u64(seed));
        expert[0] ^= u8::from(torn);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experts");
        let ahead = vec![7; before];
        std::fs::write(&path, [&ahead[..], &expert].concat()).unwrap();
        let packed = |side| Packed::new(side, shape).unwrap();
        let pieces: Vec<Piece> = (sides.iter())
            .map(|side| match side {
                Some(side) => Piece {
                    from: Location { file: 0, at: before as u64 },
                    len: expert.len(),
                    order: Order::Packed(packed(*side)),
                },
                None => Piece { from: Location { file: 0, at: 0 }, len: before, order: Order::Blocks },
            })
            .collect();
        let got = read(&[path.as_path()], &pieces, sizes, readers, most);
        if torn && sides.iter().any(Option::is_some) {
            let told = matches!(
                got,
                Err(ReadError::File { path: at, source })
                    if at == path && source.kind() == std::io::ErrorKind::InvalidData
            );
            prop_assert!(told);
            return Ok(());
        }
        for (side, got) in sides.iter().zip(got.unwrap()) {
            let mut want = ahead.clone();
            if let Some(side) = side {
                want = vec![0; packed(*side).unpacked()];
                packed(*side).unpack(&expert, &mut want).unwrap();
            }
            prop_assert!(got == want, "{:?}", side);
        }
    }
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
        let from = Location { file: 0, at: 0 };
        for readers in [1, 3] {
            let order = Order::Blocks;
            let pieces = [Piece { from, len, order }];
            let error = read(&[path.as_path()], &pieces, Sizes::FIRST, readers, 0).unwrap_err();
            assert!(
                matches!(&error, ReadError::File { path: at, source } if at == path && source.kind() == kind),
                "{error}"
            );
        }
    }
}
