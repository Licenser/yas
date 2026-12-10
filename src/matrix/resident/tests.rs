use super::{copied, read_in};
use crate::deepseek41::fixture::Reference;
use crate::gguf::GgmlType;
use crate::matrix::Matrix;
use proptest::collection::vec;
use proptest::prelude::*;
use std::io;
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
            matrices.push(Matrix::new(GgmlType::Q8_0, &dims, &bytes[at..at + size]).unwrap());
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

#[test]
fn nothing_reads_in_to_nothing() {
    let tiny = Reference::open("tiny.gguf");
    assert!(read_in(tiny.gguf(), &[]).unwrap().is_empty());
}

#[test]
fn tensors_read_in_hold_the_bytes_of_their_files() {
    let tiny = Reference::open("tiny.gguf");
    let names = [
        "token_embd.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.3.attn_q_a.weight",
        "output.weight",
    ];
    let matrices = names.map(|name| tiny.matrix(name));
    let resident = read_in(tiny.gguf(), &matrices).unwrap();
    for ((resident, matrix), name) in resident.iter().zip(&matrices).zip(names) {
        assert_eq!(resident.matrix().bytes(), matrix.bytes(), "{name}");
    }
}

#[test]
fn matrices_outside_the_model_do_not_read_in() {
    let tiny = Reference::open("tiny.gguf");
    let bytes = vec![0; BLOCK];
    let elsewhere = Matrix::new(GgmlType::Q8_0, &[32, 1], &bytes).unwrap();
    let matrices = [tiny.matrix("output.weight"), elsewhere];
    let error = read_in(tiny.gguf(), &matrices).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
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
    let matrix = Matrix::new(GgmlType::Q8_0, &[32 * 16, 1], &bytes).unwrap();
    let resident = copied(&[matrix]);
    let flags = smaps(resident[0].memory.as_ptr() as usize, "VmFlags:");
    assert!(!flags.split_whitespace().any(|f| f == "hg"), "{flags}");
}

/// Within the process's limit, a region is locked so the kernel cannot swap it out.
#[test]
fn regions_are_locked_in_memory() {
    let bytes = vec![0; 16 * BLOCK];
    let matrix = Matrix::new(GgmlType::Q8_0, &[32 * 16, 1], &bytes).unwrap();
    let resident = copied(&[matrix]);
    let region = &resident[0].memory;
    assert!(locked_kb(region.as_ptr() as usize) * 1024 >= region.len());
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
    let matrix = Matrix::new(GgmlType::Q8_0, &[32, rows as u64], &bytes).unwrap();
    let resident = copied(&[matrix]);
    assert_eq!(resident[0].matrix().bytes(), &bytes[..]);
}
