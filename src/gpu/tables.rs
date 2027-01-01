//! The tables that the kernels in CUDA's language decode the IQ types with, as their modules hold them.

use crate::quant::grids;
use std::collections::{BTreeMap, BTreeSet};

/// Each table's name in a module, and its bytes.
pub(super) fn all() -> [(&'static str, Vec<u8>); 17] {
    [
        ("ksigns_iq2xs", grids::KSIGNS_IQ2XS.to_vec()),
        ("iq2xxs_grid", le_bytes(&grids::IQ2XXS_GRID)),
        ("e8p_nibbles", nibbles(&le_bytes(&grids::E8P_GRID), 8)),
        ("iq2xs_grid", le_bytes(&grids::IQ2XS_GRID)),
        ("iq1s_grid", le_bytes(&grids::IQ1S_GRID)),
        (
            "iq3xxs_grid",
            grids::IQ3XXS_GRID
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        ),
        (
            "iq3s_grid",
            (grids::IQ3S_GRID.iter())
                .flat_map(|word| word.to_le_bytes())
                .collect(),
        ),
        ("iq2s_grid", le_bytes(&grids::IQ2S_GRID)),
        ("iq2xxs_ranks", ranks(&grids::IQ2XXS_GRID)),
        ("iq2xs_ranks", ranks(&grids::IQ2XS_GRID)),
        ("iq1s_ranks", ranks(&grids::IQ1S_GRID)),
        (
            "iq2xxs_nibbles",
            rank_nibbles(&le_bytes(&grids::IQ2XXS_GRID)),
        ),
        ("iq2xs_nibbles", rank_nibbles(&le_bytes(&grids::IQ2XS_GRID))),
        ("iq2s_nibbles", rank_nibbles(&le_bytes(&grids::IQ2S_GRID))),
        (
            "iq1s_nibbles",
            nibbles(&le_bytes(&grids::IQ1S_GRID.map(iq1_ranks)), 8),
        ),
        (
            "iq3xxs_nibbles",
            rank_nibbles(grids::IQ3XXS_GRID.map(u32::to_le_bytes).as_flattened()),
        ),
        (
            "iq3s_nibbles",
            nibbles(grids::IQ3S_GRID.map(u32::to_le_bytes).as_flattened(), 4),
        ),
    ]
}

/// `words` as the GPU reads them: each one's bytes, least significant first.
fn le_bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// A grid's `values`, all below 16, as 4 bits each: the first half of an entry's `each` values are the low nibbles of
/// its bytes, the other half the high ones.
fn nibbles(values: &[u8], each: usize) -> Vec<u8> {
    let entry = |entry: &[u8]| {
        let (low, high) = entry.split_at(each / 2);
        let bytes = low.iter().zip(high).map(|(low, high)| low | high << 4);
        bytes.collect::<Vec<_>>()
    };
    values.chunks_exact(each).flat_map(entry).collect()
}

/// The ranks of an entry of `IQ1S_GRID`: its values of -1, 0 and 1 plus one.
fn iq1_ranks(entry: u64) -> u64 {
    u64::from_le_bytes(entry.to_le_bytes().map(|value| value.wrapping_add(1)))
}

/// A grid's `values` as 4 bits each, the first of two the low ones: its rank among them, the lowest 0.
fn rank_nibbles(values: &[u8]) -> Vec<u8> {
    let distinct: BTreeSet<u8> = values.iter().copied().collect();
    let ranks: BTreeMap<u8, u8> = distinct.into_iter().zip(0..).collect();
    let (pairs, _) = values.as_chunks();
    (pairs.iter())
        .map(|[first, second]| ranks[first] | ranks[second] << 4)
        .collect()
}

/// The entries of `grid`, eight of three ascending values each, as two bits a value: its rank.
fn ranks(grid: &[u64]) -> Vec<u8> {
    let values = || {
        grid.iter()
            .flat_map(|entry| entry.to_le_bytes())
            .map(u8::cast_signed)
    };
    let least = values().min();
    let most = values().max();
    let rank = |value: u8| match Some(value.cast_signed()) {
        value if value == least => 0,
        value if value == most => 2,
        _ => 1,
    };
    let entry = |entry: &u64| {
        let values = entry.to_le_bytes().into_iter().enumerate();
        values.fold(0_u16, |ranks, (i, value)| ranks | rank(value) << (2 * i))
    };
    grid.iter().flat_map(|e| entry(e).to_le_bytes()).collect()
}
