use super::{Place, Readers, Stream};
use crate::gpu::Bytes;
use crate::host;
use crate::model_files::Location;
use crate::progress::LoadProgress;
use crate::weights::plan::ReadError;
use crate::weights::plan::cursor::tests::{pieces, sizes};
use crate::weights::plan::cursor::{Piece, Sizes};
use proptest::prelude::*;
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
    let mut got: Vec<Vec<u8>> = pieces.iter().map(|piece| vec![0; piece.len]).collect();
    let places = got.iter_mut().map(|got| Place::Memory(got)).collect();
    let readers = Readers(readers.try_into().unwrap());
    let progress = LoadProgress::default();
    let how = (sizes, readers, Bytes(most));
    Stream::new(paths.to_vec(), pieces.to_vec(), places, how, &progress).run()?;
    Ok(got)
}

proptest! {
    /// Every piece comes to its place as the files hold it, however many reads are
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
            prop_assert_eq!(got.as_slice(), &bytes[at..at + piece.len], "piece {}", index);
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
            let pieces = [Piece { from, len }];
            let error = read(&[path.as_path()], &pieces, Sizes::FIRST, readers, 0).unwrap_err();
            assert!(
                matches!(&error, ReadError::File { path: at, source } if at == path && source.kind() == kind),
                "{error}"
            );
        }
    }
}
