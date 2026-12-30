use super::{Lookups, MOST, Remembered, Saved, VERSION, most_read};
use crate::gpu::Bytes;
use crate::lookup::cache::Cache;
use crate::lookup::{Lookup, LookupTable, reading_ahead};
use crate::matrix::Table;
use crate::model_files::NumberFormat;
use crate::ngram::{Before, HashTables, Lookback, NgramHash, NgramKey, NgramRules};
use crate::tokens::TokenId;
use std::fs;
use std::path::Path;
use std::sync::Arc;

const HEADS: usize = 2;
const WIDTH: usize = 4;
const TEXT: [u32; 9] = [5, 6, 7, 5, 6, 7, 8, 5, 6];

/// Hashes 2- and 3-grams for two layers, each to two rows.
fn hash() -> NgramHash {
    let primes = [31, 37, 41, 43];
    let offsets = [0, 31, 68, 109];
    let tables = HashTables {
        token_map: None,
        multipliers: vec![1_003, 70_001, 9_000_011, 1_777, 80_021, 7_000_003],
        primes: primes.repeat(2),
        offsets: offsets.repeat(2),
    };
    let rules = NgramRules {
        max_ngram: 3,
        heads: HEADS,
        before: Before::Pad(TokenId(0)),
        picture: None,
        silent: Vec::new(),
    };
    NgramHash::new(tables, &rules)
}

/// The bytes of a table for `hash` whose rows all differ.
fn rows(hash: &NgramHash) -> Vec<u8> {
    let values = u16::try_from(hash.reach(0) * WIDTH).unwrap();
    (0..values)
        .flat_map(|value| f32::from(value).to_le_bytes())
        .collect()
}

/// A table of `bytes` for each of two layers that stays on disk, with room for all n-grams.
fn tables(bytes: &[u8]) -> [LookupTable<'_>; 2] {
    let dims = [WIDTH, bytes.len() / WIDTH / size_of::<f32>()].map(|n| n as u64);
    [(); 2].map(|()| {
        let table = Table::new(NumberFormat::F32, &dims, bytes).unwrap();
        let cache = Cache::new(table.row_len(), HEADS);
        cache.resize(Bytes(1 << 20));
        let mut table = LookupTable::new(table, HEADS);
        table.cache = Some(Arc::new(cache));
        table
    })
}

/// Looks up the n-grams of [`TEXT`] as a pass does.
fn pass(hash: &NgramHash, tables: &[LookupTable; 2]) {
    let hashes = hash.hash(&TEXT.map(TokenId), &mut Lookback::default());
    let lookups = [0, 1].map(|index| Lookup {
        index,
        table: &tables[index],
        rows: hashes.layer(index),
        keys: hashes.keys(index),
    });
    reading_ahead(&lookups, || ());
}

fn saved(path: &Path) -> Saved {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The rows of the n-grams that text read again are in memory after the next start, before any text; a
/// start that ends before they came keeps them in the file, at half their reads.
#[test]
fn a_next_start_has_the_rows_that_text_read_most() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("made/ngrams.json");
    let (hash, bytes) = (hash(), rows(&hash()));
    // A start whose one answer ends before any row came back.
    let answer = |tables: &[LookupTable; 2]| {
        let lookups = Lookups {
            hash: &hash,
            tables: tables.iter().collect(),
        };
        let remembered = Remembered::open(path.clone(), &lookups).unwrap();
        remembered.answered();
    };
    let first = tables(&bytes);
    (0..4).for_each(|_| pass(&hash, &first));
    answer(&first);
    let written = saved(&path).tables;
    let hashes = hash.hash(&TEXT.map(TokenId), &mut Lookback::default());
    for (index, ngrams) in written.iter().enumerate() {
        let mut keys: Vec<NgramKey> = hashes.keys(index).iter().copied().flatten().collect();
        keys.sort_unstable_by_key(|key| (key.length, key.hash));
        keys.dedup();
        assert_eq!(ngrams.len(), keys.len());
    }

    answer(&tables(&bytes));
    for (before, after) in written.iter().zip(&saved(&path).tables) {
        let halved = before
            .iter()
            .map(|&(hash, length, reads)| (hash, length, reads / 2));
        let mut halved: Vec<_> = halved.collect();
        let mut after = after.clone();
        halved.sort_unstable();
        after.sort_unstable();
        assert_eq!(after, halved);
    }

    let next = tables(&bytes);
    let lookups = Lookups {
        hash: &hash,
        tables: next.iter().collect(),
    };
    let mut remembered = Remembered::open(path, &lookups).unwrap();
    while remembered.recall(&lookups) {}
    for (index, table) in next.iter().enumerate() {
        let rows = hashes.layer(index).as_chunks::<HEADS>().0.iter();
        for (&key, rows) in hashes.keys(index).iter().flatten().zip(rows) {
            let want: Vec<u8> = (rows.iter())
                .flat_map(|&row| table.table.row_bytes(row).to_vec())
                .collect();
            let cache = table.cache.as_ref().unwrap();
            assert!(cache.read(key, |held| assert_eq!(held, want)), "{key:?}");
        }
    }
}

/// A file that this yas cannot read stays as it is.
#[test]
fn a_file_of_another_version_is_left_alone() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("ngrams.json");
    let newer = format!("{{\"version\":{},\"tables\":[]}}", VERSION + 1);
    fs::write(&path, &newer).unwrap();
    let (hash, bytes) = (hash(), rows(&hash()));
    let tables = tables(&bytes);
    let lookups = Lookups {
        hash: &hash,
        tables: tables.iter().collect(),
    };
    assert!(Remembered::open(path.clone(), &lookups).is_none());
    assert_eq!(fs::read_to_string(&path).unwrap(), newer);
}

/// Of more n-grams than a file holds, those read most stay, the most read first.
#[test]
fn those_read_most_stay() {
    let ngrams = 0..i64::try_from(MOST).unwrap() + 100;
    let read = |hash: i64| (NgramKey { hash, length: 0 }, u32::try_from(hash).unwrap());
    let all: Vec<_> = ngrams.clone().map(read).collect();
    let kept = most_read(&all, None);
    let want = ngrams.rev().take(MOST);
    assert!(kept.iter().map(|&(hash, ..)| hash).eq(want));
}
