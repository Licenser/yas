use super::{BLOCK, Cache, MOST_USES, SLACK, fit};
use crate::gpu::Bytes;
use crate::ngram::NgramKey;
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::Arc;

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

/// A cache whose room shrinks keeps the n-grams read often, each with its own rows, and gives back the
/// blocks it needs no more; it grows again.
#[test]
fn a_smaller_room_keeps_what_is_read_often() {
    let cache = Cache::of(1, ROW, ROWS, 4 * BLOCK);
    let all = 0..i64::try_from(4 * BLOCK).unwrap();
    let often = || all.clone().step_by(16);
    for id in all.clone().chain(often()) {
        read(&cache, id);
    }
    let blocks = || cache.shards[0].lock().unwrap().blocks.len();
    assert_eq!(blocks(), 4);
    cache.resize(Bytes(BLOCK / 2 * cache.each()));
    assert_eq!(blocks(), 1);
    assert_eq!(cache.taken(), Bytes(BLOCK / 2 * cache.each()));
    for id in often() {
        let own = (0..ROWS).flat_map(|at| row(id, at)).collect::<Vec<_>>();
        assert_eq!(held(&cache, id), Some(own), "{id}");
    }
    cache.resize(Bytes(4 * BLOCK * cache.each()));
    for id in all {
        read(&cache, id);
    }
    assert_eq!(cache.taken(), Bytes(4 * BLOCK * cache.each()));
}

/// Caches take as much as they leave free, in even parts, and stay as they are while that is about what
/// they have.
#[test]
fn caches_take_as_much_as_they_leave_free() {
    let caches = [(); 2].map(|()| Arc::new(Cache::of(1, ROW, ROWS, 0)));
    let each = caches[0].each();
    let rooms = || {
        caches
            .each_ref()
            .map(|cache| cache.shards[0].lock().unwrap().most)
    };
    fit(&caches, Some(Bytes(400 * each)));
    assert_eq!(rooms(), [100, 100]);
    for cache in &caches {
        for id in 0..100 {
            read(cache, id);
        }
    }
    let about = 200 * each - 200 * each / SLACK;
    fit(&caches, Some(Bytes(about)));
    assert_eq!(rooms(), [100, 100]);
    fit(&caches, Some(Bytes(0)));
    assert_eq!(rooms(), [50, 50]);
    fit(&caches, None);
    assert_eq!(rooms(), [0, 0]);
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

/// N-grams remembered from an earlier start take only room that is free, stay however much text is read
/// once after them, and count their reads on; of those that text does not read, the least read go first.
#[test]
fn remembered_ngrams_stay_beside_text_read_once() {
    let cache = Cache::of(1, ROW, ROWS, 40);
    for id in 100..110 {
        read(&cache, id);
    }
    let recalled = |id: i64| cache.recall(key(id), 100 - u32::try_from(id).unwrap());
    let took: Vec<i64> = (0..40).filter(|&id| recalled(id)).collect();
    assert_eq!(took, (0..30).collect::<Vec<_>>());
    for id in 0..30 {
        (0..ROWS).for_each(|at| cache.fill(key(id), at, &row(id, at)));
    }
    for id in 200..400 {
        read(&cache, id);
    }
    assert!(!read(&cache, 0));
    assert!(cache.read_again().contains(&(key(0), 101)));
    cache.resize(Bytes(10 * cache.each()));
    let left: Vec<i64> = (0..30).filter(|&id| held(&cache, id).is_some()).collect();
    assert_eq!(left, (0..9).collect::<Vec<_>>());
}
