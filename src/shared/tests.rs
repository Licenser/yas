use super::{MAGIC, SPAN, Share, Shared, SharedError};
use crate::gpu::Bytes;
use crate::host::page;
use crate::model_files::Location;
use proptest::collection::vec;
use proptest::prelude::*;
use std::collections::HashMap;
use std::fs::{self, File};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

/// Where a process finds `memory`, which this one shares.
pub fn path(memory: &File) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", memory.as_raw_fd()))
}

/// Two files of a model, in a directory of their own.
fn files() -> (tempfile::TempDir, [PathBuf; 2]) {
    let dir = tempfile::tempdir().unwrap();
    let files = ["a", "b"].map(|name| dir.path().join(name));
    for file in &files {
        fs::write(file, "weights").unwrap();
    }
    (dir, files)
}

fn share(memory: &File, files: &[PathBuf]) -> Share {
    let shared = Shared::open(&path(memory)).unwrap();
    Share::new(&shared, files.iter().map(|file| (file.as_path(), 7))).unwrap()
}

/// What a run does with the memory.
#[derive(Clone, Debug)]
enum Step {
    /// Fills the extent of a group.
    Fill(usize),
    /// Fills it, then writes over it.
    Change(usize),
    /// Ends, and another starts.
    Restart,
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        3 => (0..6_usize).prop_map(Step::Fill),
        2 => (0..6_usize).prop_map(Step::Change),
        2 => Just(Step::Restart),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Whatever runs do and wherever they end, a later one finds each group in the extent it had, apart
    /// from all others, with the bytes last written there, and as filled only if those are the files'.
    #[test]
    fn a_run_finds_what_those_before_left(
        lens in vec(vec(1..9000_usize, 1..=3), 6),
        steps in vec(step(), 1..20),
    ) {
        let (_dir, files) = files();
        let memory = super::share().unwrap();
        let groups: Vec<Vec<(Location, usize)>> = (lens.iter().enumerate())
            .map(|(g, lens)| {
                let part = |(p, &len): (usize, &usize)| {
                    (Location { file: g % 2, at: (g * 100_000 + p * 10_000) as u64 }, len)
                };
                lens.iter().enumerate().map(part).collect()
            })
            .collect();
        let mut run = share(&memory, &files);
        let mut known = HashMap::new();
        for step in steps {
            match step {
                Step::Restart => {
                    drop(run);
                    run = share(&memory, &files);
                }
                Step::Fill(g) | Step::Change(g) => {
                    let extent = run.extents([groups[g].clone()], None).unwrap().remove(0);
                    let mut map = run.map().unwrap();
                    let byte = u8::try_from(g + 1).unwrap();
                    map[extent.at.clone()].fill(byte);
                    run.fill(&extent);
                    let changes = matches!(step, Step::Change(_));
                    if changes {
                        super::changes(&map[extent.at.clone()]);
                        map[extent.at.start] = 0;
                    }
                    let before = known.insert(g, (extent.clone(), changes));
                    prop_assert!(before.is_none_or(|(before, _)| before == extent));
                }
            }
            let map = run.map().unwrap();
            for (&g, (extent, changed)) in &known {
                let found = run.extents([groups[g].clone()], None).unwrap().remove(0);
                prop_assert_eq!(&found, extent);
                prop_assert_eq!(extent.at.len(), lens[g].iter().sum::<usize>());
                prop_assert!(extent.at.start.is_multiple_of(page()));
                prop_assert_eq!(run.is_filled(&found), !changed);
                let skip = usize::from(*changed);
                let wanted = u8::try_from(g + 1).unwrap();
                prop_assert!(map[extent.at.clone()][skip..].iter().all(|&byte| byte == wanted));
            }
        }
    }
}

/// A file that was written to, or replaced by one of the same length, has extents of its own, not yet
/// filled; the other file of the model keeps those it had.
#[test]
fn a_changed_file_is_not_served_from_memory() {
    let (dir, files) = files();
    let memory = super::share().unwrap();
    let groups = || [0, 1].map(|file| vec![(Location { file, at: 0 }, 7)]);
    let write = |path: &Path| fs::write(path, "weights and more").unwrap();
    let replace = |path: &Path| {
        let times = fs::metadata(path).unwrap().modified().unwrap();
        let other = dir.path().join("other");
        fs::copy(path, &other).unwrap();
        let file = File::options().write(true).open(&other).unwrap();
        file.set_modified(times).unwrap();
        fs::rename(other, path).unwrap();
    };
    let changes: [&dyn Fn(&Path); 2] = [&write, &replace];
    for change in changes {
        let run = share(&memory, &files);
        let before = run.extents(groups(), None).unwrap();
        for extent in &before {
            run.fill(extent);
        }
        drop(run);
        change(&files[0]);
        let run = share(&memory, &files);
        let after = run.extents(groups(), None).unwrap();
        assert_ne!(after[0].at, before[0].at);
        assert!(!run.is_filled(&after[0]));
        assert_eq!(after[1], before[1]);
        assert!(run.is_filled(&after[1]));
    }
}

/// One process at a time uses the memory, and what is none says so.
#[test]
fn a_file_whose_mode_changed_is_served_from_memory() {
    let memory = super::share().unwrap();
    let (_folder, files) = files();
    let group = vec![(Location { file: 0, at: 0 }, 7)];
    let first = share(&memory, &files);
    let [extent] = &first.extents([group.clone()], None).unwrap()[..] else {
        panic!("an extent for the group");
    };
    first.fill(extent);
    drop(first);
    let mode = fs::metadata(&files[0]).unwrap().permissions().mode();
    fs::set_permissions(&files[0], fs::Permissions::from_mode(mode ^ 0o20)).unwrap();
    let again = share(&memory, &files);
    let extents = again.extents([group], None).unwrap();
    assert!(again.is_filled(&extents[0]));
}

#[test]
fn only_shared_memory_that_nobody_uses_opens() {
    let memory = super::share().unwrap();
    let at = path(&memory);
    let used = Shared::open(&at).unwrap();
    assert!(matches!(Shared::open(&at), Err(SharedError::Taken(_))));
    drop(used);
    Shared::open(&at).unwrap();
    let other = tempfile::NamedTempFile::new().unwrap();
    let foreign = |path: &Path| matches!(Shared::open(path), Err(SharedError::Foreign(_)));
    assert!(foreign(other.path()));
    other.as_file().set_len(SPAN as u64).unwrap();
    assert!(foreign(other.path()));
    fs::write(other.path(), MAGIC.to_ne_bytes()).unwrap();
    assert!(foreign(other.path()));
    let none = Shared::open(Path::new("/proc/self/fd/none"));
    assert!(matches!(none, Err(SharedError::Open { .. })));
}

/// New weights need free memory, and those there need no other; only what this run reads counts as held
/// for it.
#[test]
fn weights_that_are_there_need_no_free_memory() {
    let (_dir, files) = files();
    let memory = super::share().unwrap();
    let len = 64 * page();
    let group = || [vec![(Location { file: 0, at: 0 }, len)]];
    let run = share(&memory, &files[..1]);
    let short = run.extents(group(), Some(Bytes(len / 2)));
    assert!(matches!(short, Err(SharedError::Room { .. })), "{short:?}");
    let extent = run.extents(group(), Some(Bytes(len))).unwrap().remove(0);
    run.map().unwrap()[extent.at.clone()].fill(1);
    assert_eq!(run.extents(group(), Some(Bytes(0))).unwrap(), [extent]);
    assert_eq!(run.memory.held(), Bytes(len));
    drop(run);
    assert_eq!(share(&memory, &files[..1]).memory.held(), Bytes(len));
    assert_eq!(share(&memory, &files[1..]).memory.held(), Bytes(0));
}
