use super::{
    LARGE_PAGE, available, block, evictable, group, in_large_pages, interleave, left_in, list,
    make_writable, movable, near, page, read_into, room, room_for, swapless,
};
use crate::gpu::Bytes;
use memmap2::MmapMut;
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::io::Write;
use std::path::Path;
use std::{fs, io};

#[test]
fn the_system_tells_its_pages_and_free_memory() {
    assert!(page().is_power_of_two());
    assert!(available().is_some_and(|free| free.0 > 0));
}

#[test]
fn zfs_gives_back_its_cache_down_to_its_floor() {
    let stats = "25 1 0x01 147 39984 8 9\n\
                 name                            type data\n\
                 size                            4    1000\n\
                 c_min                           4    300\n";
    assert_eq!(evictable(stats), Some(700));
    assert_eq!(evictable("size 4 200\nc_min 4 300\n"), Some(0));
    assert_eq!(evictable("name type data\n"), None);
}

/// The kernel's regions for memory that can be moved count in every zone, whatever of them is free.
#[test]
fn memory_kept_for_what_can_be_moved_is_found_in_every_zone() {
    let zones = "Node 0, zone    DMA32\n  pages free     9\n        cma      3\n      nr_free_cma  2\n\
                 Node 0, zone   Normal\n        cma      40\n      nr_free_cma  7\n";
    assert_eq!(movable(zones), 43 * page());
    assert_eq!(movable("Node 0, zone   Normal\n  pages free     9\n"), 0);
}

#[test]
fn the_unified_control_group_is_the_processs() {
    assert_eq!(group("12:cpu:/old\n0::/a/b.scope\n"), Some("a/b.scope"));
    assert_eq!(group("0::/\n"), Some(""));
    assert_eq!(group("12:cpu:/old\n"), None);
}

/// Unbuffered reads align to whole pages, also of a file nobody can tell more of.
#[test]
fn reads_align_to_whole_pages() {
    for path in [env!("CARGO_MANIFEST_DIR"), "/nowhere"] {
        let block = block(Path::new(path));
        assert!(
            block.is_power_of_two() && block.is_multiple_of(page()),
            "{path}: {block}"
        );
    }
}

/// The tightest limit counts, of the process's own group or of one that holds it, and pages of
/// files do not count as taken.
#[test]
fn the_tightest_control_group_limits_what_is_left() {
    let root = tempfile::tempdir().unwrap();
    let write = |group: &str, [most, taken]: [&str; 2], files: usize| {
        let at = root.path().join(group);
        fs::create_dir_all(&at).unwrap();
        fs::write(at.join("memory.max"), format!("{most}\n")).unwrap();
        fs::write(at.join("memory.current"), format!("{taken}\n")).unwrap();
        let stat = format!("anon 5\nactive_file {files}\ninactive_file 1\n");
        fs::write(at.join("memory.stat"), stat).unwrap();
    };
    write("outer", ["1000", "400"], 99);
    write("outer/inner", ["max", "300"], 0);
    let left = |group: &str| left_in(root.path(), group);
    assert_eq!(left("outer/inner"), Some(700));
    write("outer/inner", ["350", "300"], 9);
    assert_eq!(left("outer/inner"), Some(60));
    write("outer/inner", ["200", "300"], 9);
    assert_eq!(left("outer/inner"), Some(0));
    assert_eq!(left("other"), None);
    assert_eq!(left_in(Path::new("/nowhere"), "outer"), None);
}

/// A group that may take no swap keeps those inside it from swapping, whatever they may take.
#[test]
fn no_swap_for_a_group_is_none_for_those_inside() {
    let root = tempfile::tempdir().unwrap();
    let inner = root.path().join("outer/inner");
    fs::create_dir_all(&inner).unwrap();
    let write = |group: &str, most: &str| {
        fs::write(root.path().join(group).join("memory.swap.max"), most).unwrap();
    };
    let without = || swapless(root.path(), "outer/inner");
    assert!(!without());
    write("outer", "max\n");
    write("outer/inner", "4096\n");
    assert!(!without());
    write("outer", "0\n");
    assert!(without());
    write("outer", "max\n");
    write("outer/inner", "0\n");
    assert!(without());
    assert!(!swapless(root.path(), "outer"));
}

#[test]
fn kernel_lists_hold_ranges_and_single_numbers() {
    let read = |text| list(text).map(Vec::from_iter);
    assert_eq!(read("24,0"), Some(vec![0, 24]));
    assert_eq!(read("2-3,7"), Some(vec![2, 3, 7]));
    for malformed in ["", "a", "1-", "3-1", "1,,2"] {
        assert_eq!(read(malformed), None, "{malformed:?}");
    }
}

/// Memory comes from the nodes whose CPUs the process may use, so from none without a CPU.
#[test]
fn memory_comes_from_the_nodes_of_the_processs_cpus() {
    let cpus_of = |node| {
        [list("0-3"), list("4-7"), None]
            .get(node)
            .cloned()
            .flatten()
    };
    let nodes = |cpus: &str| near(BTreeSet::from([0, 1, 2]), &list(cpus).unwrap(), cpus_of);
    assert_eq!(nodes("1,6"), BTreeSet::from([0, 1]));
    assert_eq!(nodes("4"), BTreeSet::from([1]));
}

#[test]
fn the_system_takes_the_nodes_memory_comes_from() {
    let mut memory = MmapMut::map_anon(3 * page() + 1).unwrap();
    let nodes = fs::read_to_string("/sys/devices/system/node/has_memory").unwrap();
    interleave(&mut memory, &list(nodes.trim()).unwrap()).unwrap();
    memory.fill(7);
    assert!(memory.iter().all(|&byte| byte == 7));
    assert!(interleave(&mut memory, &BTreeSet::from([usize::BITS as usize * 16])).is_err());
}

proptest! {
    /// What can be done without takes at most what it may and what it leaves free, all it may take
    /// where the system tells nothing; taking some of its room leaves the room as it was.
    #[test]
    fn what_can_be_done_without_leaves_as_much_free(
        (taken, free, more) in (0_usize..1 << 40, 0_usize..1 << 40, 0_usize..1 << 40),
        most in proptest::option::of(0_usize..1 << 40),
    ) {
        let most = most.map(Bytes);
        let roomy = |taken, free| room(Bytes(taken), Some(Bytes(free)), most);
        let now = roomy(taken, free);
        prop_assert!(most.is_none_or(|most| now <= most));
        let leaves = (taken + free) - now.0;
        prop_assert!(now.0 <= leaves);
        prop_assert!(Some(now) == most || leaves - now.0 <= 1);
        let more = more.min(now.0.saturating_sub(taken));
        prop_assert_eq!(roomy(taken + more, free - more), now);
        prop_assert_eq!(room(Bytes(taken), None, most), most.unwrap_or(Bytes(0)));
    }
}

/// A file's bytes come from where they are asked for, and those after its end fail.
#[test]
fn bytes_are_read_from_anywhere_in_a_file() {
    let bytes: Vec<u8> = (0..=255).cycle().take(3 * page() + 5).collect();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&bytes).unwrap();
    for at in [0, 1, page() + 3] {
        let to = MmapMut::map_anon(bytes.len() - at)
            .unwrap()
            .make_read_only()
            .unwrap();
        make_writable(&to).unwrap();
        // SAFETY: nothing else has the memory.
        unsafe { read_into(&file, at as u64, &to) }.unwrap();
        assert_eq!(&to[..], &bytes[at..]);
        // SAFETY: as above.
        let after = unsafe { read_into(&file, at as u64 + 1, &to) }.unwrap_err();
        assert_eq!(after.kind(), io::ErrorKind::UnexpectedEof);
    }
}

proptest! {
    /// Bytes anywhere in read-only memory, made writable, take writes at their first and last byte,
    /// whichever pages those lie in.
    #[test]
    fn bytes_made_writable_take_writes_at_both_ends(at in 0..3 * page() - 1, len in 1..2 * page()) {
        let memory = MmapMut::map_anon(3 * page()).unwrap().make_read_only().unwrap();
        let len = len.min(memory.len() - at);
        make_writable(&memory[at..at + len]).unwrap();
        for end in [at, at + len - 1] {
            // SAFETY: the byte lies in the memory, whose pages take writes now; nothing borrows it.
            unsafe { memory.as_ptr().add(end).cast_mut().write_volatile(7) };
            prop_assert_eq!(memory[end], 7);
        }
    }
}

/// Whether the memory at the start and at the end of `values` lies in one region, for whose pages the system was given
/// the advice that it shows as `flag`.
fn advised(values: &Vec<u32>, flag: &str) -> bool {
    let first = values.as_ptr().addr();
    let last = first + values.capacity() * size_of::<u32>() - 1;
    let maps = fs::read_to_string("/proc/self/smaps").unwrap();
    let mut held = [false; 2];
    for line in maps.lines() {
        let range = line
            .split(' ')
            .next()
            .and_then(|range| range.split_once('-'));
        let ends = range.map(|(a, b)| [a, b].map(|end| usize::from_str_radix(end, 16)));
        if let Some([Ok(from), Ok(to)]) = ends {
            held = [first, last].map(|at| (from..to).contains(&at));
        } else if held[0]
            && let Some(flags) = line.strip_prefix("VmFlags:")
        {
            return held[1] && flags.split_whitespace().any(|given| given == flag);
        }
    }
    panic!("no mapping holds {first:x}");
}

/// Whether the system has large pages.
fn has_large_pages() -> bool {
    Path::new("/sys/kernel/mm/transparent_hugepage").exists()
}

/// Room for many values lies in memory that the system may give large pages.
#[test]
fn room_for_many_values_is_in_large_pages() {
    if !has_large_pages() {
        return;
    }
    let many: Vec<u32> = room_for(64 * LARGE_PAGE / size_of::<u32>());
    assert!(many.is_empty() && many.capacity() * size_of::<u32>() >= 64 * LARGE_PAGE);
    assert!(advised(&many, "hg"));
    assert!(room_for::<u32>(10).capacity() >= 10);
}

/// Memory asks for large pages only while it is written in them, and room added to it later for small ones.
#[test]
fn memory_asks_for_large_pages_while_it_is_written() {
    if !has_large_pages() {
        return;
    }
    let count = 64 * LARGE_PAGE / size_of::<u32>();
    let mut values: Vec<u32> = Vec::with_capacity(count);
    let large = in_large_pages(&mut values, |values| {
        values.extend([1, 2, 3]);
        advised(values, "hg")
    });
    assert!(large && advised(&values, "nh"));
    values.reserve_exact(2 * count);
    assert!(advised(&values, "nh"));
    assert_eq!(values, [1, 2, 3]);
}
