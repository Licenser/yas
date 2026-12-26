use super::{Cache, MOST_USES};
use crate::ngram::NgramKey;
use proptest::collection::vec;
use proptest::prelude::*;

const ROW: usize = 3;
const ROWS: usize = 2;

fn key(id: i64) -> NgramKey {
    let length = u8::try_from(id % 3).unwrap();
    NgramKey { hash: id, length }
}

/// The bytes of row `at` of n-gram `id`, unlike every other's.
fn row(id: i64, at: usize) -> [u8; ROW] {
    let [low, high, ..] = id.to_le_bytes();
    [low, high, u8::try_from(at).unwrap()]
}

/// Reads n-gram `id` through `cache` as passes do; whether its rows came from the table.
fn read(cache: &Cache, id: i64) -> bool {
    let lacks = cache.claim(key(id));
    if lacks {
        (0..ROWS).for_each(|at| cache.fill(key(id), at, &row(id, at)));
    }
    lacks
}

/// The bytes `cache` holds of n-gram `id`.
fn held(cache: &Cache, id: i64) -> Option<Vec<u8>> {
    let mut bytes = None;
    let holds = cache.read(key(id), |rows| bytes = Some(rows.to_vec()));
    assert_eq!(holds, bytes.is_some());
    bytes
}

proptest! {
    /// Whatever is read in whatever order, what a cache gives of an n-gram is that n-gram's rows, and
    /// it never holds more n-grams than it has room for.
    #[test]
    fn it_gives_an_ngram_its_own_rows_within_its_room(
        ids in vec(0_i64..60, 0..400),
        shards in 1_usize..4,
        most in 0_usize..40,
    ) {
        let cache = Cache::of(shards, ROW, ROWS, most);
        for &id in &ids {
            read(&cache, id);
            let all: Vec<_> = (0..60).filter_map(|id| Some((id, held(&cache, id)?))).collect();
            prop_assert!(all.len() <= most);
            for (id, bytes) in all {
                prop_assert_eq!(bytes, (0..ROWS).flat_map(|at| row(id, at)).collect::<Vec<_>>());
            }
        }
    }

    /// N-grams that were read again stay however many others are read once after them.
    #[test]
    fn text_read_once_leaves_what_is_read_often(once in 100_i64..2_000) {
        let cache = Cache::of(1, ROW, ROWS, 40);
        let often = 0..20;
        for id in often.clone().chain(often.clone()) {
            read(&cache, id);
        }
        for id in 100..100 + once {
            read(&cache, id);
        }
        for id in often {
            prop_assert!(!read(&cache, id), "{id} left");
        }
    }
}

/// An n-gram that left before its second read stays once it is read again.
#[test]
fn an_ngram_read_again_soon_after_it_left_stays() {
    let cache = Cache::of(1, ROW, ROWS, 10);
    (0..11).for_each(|id| assert!(read(&cache, id)));
    assert!(read(&cache, 0), "the first of eleven left a room of ten");
    (100..200).for_each(|id| assert!(read(&cache, id)));
    assert!(!read(&cache, 0));
}

/// An n-gram that is read no more leaves in the end, however often it was read before.
#[test]
fn what_is_read_no_more_leaves() {
    let cache = Cache::of(1, ROW, ROWS, 10);
    for _ in 0..100 {
        read(&cache, 0);
    }
    for round in 0..=i64::from(MOST_USES) {
        for id in 1..100 {
            read(&cache, round * 100 + id);
            read(&cache, round * 100 + id);
        }
    }
    assert_eq!(held(&cache, 0), None);
}

/// A row that comes late, once its n-gram has left, changes nothing; one not all of whose rows came is
/// not given.
#[test]
fn only_whole_ngrams_are_given() {
    let cache = Cache::of(1, ROW, ROWS, 1);
    assert!(cache.claim(key(1)));
    cache.fill(key(1), 0, &row(1, 0));
    assert_eq!(held(&cache, 1), None);
    assert!(cache.claim(key(2)));
    cache.fill(key(1), 1, &row(1, 1));
    assert_eq!((held(&cache, 1), held(&cache, 2)), (None, None));
}
