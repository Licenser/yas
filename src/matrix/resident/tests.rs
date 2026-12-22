use super::{Region, Space, copied};
use crate::host::page;
use crate::matrix::Matrix;
use crate::model_files::NumberFormat;
use proptest::collection::vec;
use proptest::prelude::*;
use std::env;
use std::process::Command;
use std::sync::Arc;

/// Rows of whole `Q8_0` blocks: two bytes of scale, then 32 values.
const BLOCK: usize = 34;

proptest! {
    /// Matrices read in keep their shapes and products, in one region of their own: changing
    /// the bytes they were read from changes neither.
    #[test]
    fn matrices_read_in_are_copies(
        shapes in vec((1_usize..4, 1_usize..3), 1..6),
        seed in any::<u8>(),
    ) {
        let sizes: Vec<usize> = shapes.iter().map(|(rows, blocks)| rows * blocks * BLOCK).collect();
        let mut bytes: Vec<u8> = (0..sizes.iter().sum::<usize>())
            .map(|i| u8::try_from(i % 251).unwrap().wrapping_mul(seed | 1))
            .collect();
        // Scales of 1.0, so no product overflows.
        for block in bytes.as_chunks_mut::<BLOCK>().0 {
            block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
        }
        let original = bytes.clone();
        let (mut at, mut matrices) = (0, Vec::new());
        for (&(rows, blocks), size) in shapes.iter().zip(&sizes) {
            let dims = [32 * blocks as u64, rows as u64];
            matrices.push(Matrix::new(NumberFormat::Q8_0, &dims, &bytes[at..at + size]).unwrap());
            at += size;
        }
        let x: Vec<Vec<f32>> = matrices.iter().map(|m| vec![0.5; m.cols()]).collect();
        let want: Vec<Vec<f32>> = matrices.iter().zip(&x).map(|(m, x)| {
            let mut out = vec![0.0; m.rows()];
            m.apply(x, &mut out);
            out
        }).collect();
        let resident = copied(&matrices);
        bytes.fill(0);
        let mut at = 0;
        for ((resident, want), (x, size)) in resident.iter().zip(&want).zip(x.iter().zip(&sizes)) {
            let matrix = resident.matrix();
            prop_assert_eq!(matrix.bytes(), &original[at..at + size]);
            let mut got = vec![0.0; matrix.rows()];
            matrix.apply(x, &mut got);
            prop_assert_eq!(&got, want);
            at += size;
        }
        prop_assert!(resident.windows(2).all(|pair| Arc::ptr_eq(&pair[0].memory, &pair[1].memory)));
    }
}

/// `Q8_0` matrices of as many rows as `rows` says, 32 values wide, in `bytes`.
fn blocks<const N: usize>(rows: [usize; N], bytes: &[u8]) -> [Matrix<'_>; N] {
    let mut rest = bytes;
    rows.map(|rows| {
        let (bytes, after) = rest.split_at(rows * BLOCK);
        rest = after;
        Matrix::new(NumberFormat::Q8_0, &[32, rows as u64], bytes).unwrap()
    })
}

/// Matrices of other shapes lie back to back from the start of the space that others fill, beside
/// what is read in before and after them.
#[test]
fn a_space_holds_matrices_of_any_shapes_that_fit() {
    let bytes: Vec<u8> = (0..8 * BLOCK)
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let [_, gate, up, down, _] =
        <[_; 5]>::try_from(copied(&blocks([1, 2, 3, 1, 1], &bytes))).unwrap();
    let space = Space::of(&[gate, up, down]);
    assert_eq!(space.size().0, 6 * BLOCK);
    assert_eq!(space.in_region().1, BLOCK);
    for rows in [[2, 3, 1], [1, 1, 4], [1, 1, 1]] {
        let want = blocks(rows, &bytes[BLOCK..]);
        for (matrix, want) in space.matrices(&want).zip(&want) {
            assert_eq!(matrix.rows(), want.rows());
            assert_eq!(matrix.bytes(), want.bytes());
        }
    }
}

/// A space refuses matrices that take more than its bytes.
#[test]
#[should_panic(expected = "matrices the space holds")]
fn a_space_holds_no_more_than_its_bytes() {
    let bytes = [0; 5 * BLOCK];
    let space = Space::of(&<[_; 2]>::try_from(copied(&blocks([1, 2], &bytes))).unwrap());
    let _ = space.matrices(&blocks([2, 2], &bytes)).count();
}

#[test]
fn a_region_of_no_matrices_holds_none() {
    assert!(Region::new(&[]).unwrap().seal(None).unwrap().is_empty());
}

/// The value of `key` for the mapping at `address`, from `/proc/self/smaps`.
fn smaps(address: usize, key: &str) -> String {
    let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let mut inside = false;
    for line in smaps.lines() {
        let range = line.split_whitespace().next().unwrap_or_default();
        if let Some((start, end)) = range.split_once('-')
            && let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start, 16),
                usize::from_str_radix(end, 16),
            )
        {
            inside = (start..end).contains(&address);
        } else if inside && let Some(value) = line.strip_prefix(key) {
            return value.trim().to_owned();
        }
    }
    panic!("no {key} for a mapping at {address:#x}");
}

/// The kilobytes of the mapping at `address` that are locked in memory.
fn locked_kb(address: usize) -> usize {
    let locked = smaps(address, "Locked:");
    locked.trim_end_matches(" kB").parse().unwrap()
}

/// A region takes the kernel's ordinary pages, whose faults never compact memory: compacting it
/// swaps out other pages, experts among them.
#[test]
fn regions_take_ordinary_pages() {
    let bytes = vec![0; 16 * BLOCK];
    let matrix = Matrix::new(NumberFormat::Q8_0, &[32 * 16, 1], &bytes).unwrap();
    let resident = copied(&[matrix]);
    let flags = smaps(resident[0].memory.bytes.as_ptr() as usize, "VmFlags:");
    assert!(!flags.split_whitespace().any(|f| f == "hg"), "{flags}");
}

/// Set in the process of its own that [`alone`] runs a test in.
const ALONE: &str = "YAS_TEST_ALONE";

/// Runs `body` as this module's test `name` in a process of its own, with the lock limit to itself.
fn alone(name: &str, body: fn()) {
    if env::var_os(ALONE).is_some() {
        body();
        return;
    }
    let (_, module) = module_path!().split_once("::").unwrap();
    let output = Command::new(env::current_exe().unwrap())
        .args(["--exact", &format!("{module}::{name}")])
        .env(ALONE, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains(" 1 passed;"),
        "{stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Within the process's limit, a region is locked so the kernel cannot swap it out.
#[test]
fn regions_are_locked_in_memory() {
    alone("regions_are_locked_in_memory", || {
        let bytes = vec![0; 16 * BLOCK];
        let matrix = Matrix::new(NumberFormat::Q8_0, &[32 * 16, 1], &bytes).unwrap();
        let resident = copied(&[matrix]);
        let region = &resident[0].memory.bytes;
        assert!(locked_kb(region.as_ptr() as usize) * 1024 >= region.len());
    });
}

/// A region's pages are locked once they are written, and take no memory before.
#[test]
fn regions_are_locked_as_they_are_written() {
    alone("regions_are_locked_as_they_are_written", || {
        let bytes = vec![0; 4 * page()];
        let blocks = (bytes.len() / BLOCK) as u64;
        let matrix = Matrix::new(
            NumberFormat::Q8_0,
            &[32 * blocks, 1],
            &bytes[..bytes.len() / BLOCK * BLOCK],
        );
        let mut region = Region::new(&[matrix.unwrap()]).unwrap();
        let at = region.bytes_mut().as_ptr() as usize;
        assert_eq!(locked_kb(at), 0);
        region.bytes_mut()[page()] = 1;
        assert_eq!(locked_kb(at) * 1024, page());
    });
}

/// Past the process's limit a region is read in all the same, only unlocked.
#[test]
fn regions_past_the_lock_limit_are_read_in() {
    let limits = std::fs::read_to_string("/proc/self/limits").unwrap();
    let limit = limits
        .lines()
        .find(|l| l.starts_with("Max locked memory"))
        .and_then(|l| l.split_whitespace().nth(3)?.parse::<usize>().ok())
        .unwrap_or(8 << 20);
    let rows = (2 * limit).div_ceil(BLOCK);
    let bytes: Vec<u8> = (0..rows * BLOCK)
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let matrix = Matrix::new(NumberFormat::Q8_0, &[32, rows as u64], &bytes).unwrap();
    let resident = copied(&[matrix]);
    assert_eq!(resident[0].matrix().bytes(), &bytes[..]);
}
