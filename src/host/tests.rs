use super::{
    IN_USE, KEPT, LARGE_PAGE, Pages, advise, available, beside_files_in_use, block, evictable,
    group, installed, interleave, left_in, list, make_writable, most_in, movable, near, node, page,
    pages_for, pages_from, read_into, room, room_for, swapless, total, write_in,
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
    assert!(available() <= total());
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
    let most = |group: &str| most_in(root.path(), group);
    assert_eq!(left("outer/inner"), Some(700));
    assert_eq!(most("outer/inner"), Some(1000));
    write("outer/inner", ["350", "300"], 9);
    assert_eq!(left("outer/inner"), Some(60));
    assert_eq!(most("outer/inner"), Some(350));
    assert_eq!(most("other"), None);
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

/// What yas can do without never takes so much that less than the files in use need stays available, however often it
/// takes all it may.
#[test]
fn what_yas_can_do_without_leaves_the_files_in_use_their_memory() {
    let (mut taken, mut free) = (Bytes(0), Bytes::gib(4));
    for _ in 0..8 {
        let may = room(taken, Some(beside_files_in_use(free)), None);
        let more = may.0.saturating_sub(taken.0);
        (taken, free) = (Bytes(taken.0 + more), Bytes(free.0 - more));
    }
    assert!(
        taken > Bytes(0) && free >= IN_USE,
        "{taken:?} taken, {free:?} free"
    );
    assert_eq!(
        room(Bytes(0), Some(beside_files_in_use(Bytes::gib(2))), None),
        Bytes(0)
    );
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

/// Whether the system gives large pages at all.
fn gives_large_pages() -> bool {
    Path::new("/sys/kernel/mm/transparent_hugepage").exists()
}

/// The room of many values is in the pages it was given, and that of a few in any.
#[test]
fn room_for_many_values_is_in_the_pages_it_is_given() {
    let many: Vec<u32> = room_for(64 * LARGE_PAGE / size_of::<u32>());
    assert!(many.is_empty() && many.capacity() * size_of::<u32>() >= 64 * LARGE_PAGE);
    assert!(room_for::<u32>(10).capacity() >= 10);
    if !gives_large_pages() {
        return;
    }
    assert_ne!(advised(&many, "hg"), advised(&many, "nh"));
    for (pages, flag) in [(Pages::Large, "hg"), (Pages::Small, "nh")] {
        advise(&many, pages);
        assert!(advised(&many, flag), "{pages:?}");
    }
}

/// Memory asks for large pages only while it is written in them, and room added to it later for small ones.
#[test]
fn memory_asks_for_large_pages_while_it_is_written() {
    if !gives_large_pages() {
        return;
    }
    let count = 64 * LARGE_PAGE / size_of::<u32>();
    for (pages, flag) in [(Pages::Large, "hg"), (Pages::Small, "nh")] {
        let mut values: Vec<u32> = Vec::with_capacity(count);
        let given = write_in(pages, &mut values, |values| {
            values.extend([1, 2, 3]);
            advised(values, flag)
        });
        assert!(given && advised(&values, "nh"), "{pages:?}");
        values.reserve_exact(2 * count);
        assert!(advised(&values, "nh"), "{pages:?}");
        assert_eq!(values, [1, 2, 3]);
    }
}

/// The line of `/proc/buddyinfo` for `zone` of the memory node `node`, with `blocks` free of one page, two, four...
fn zone(node: usize, zone: &str, blocks: &[usize]) -> String {
    let blocks: Vec<String> = blocks.iter().map(|count| format!("{count:>6}")).collect();
    format!("Node {node}, zone {zone:>8} {} \n", blocks.join(" "))
}

/// Free blocks by their pages, as many of each size as `large` tells for those that hold `LARGE_PAGE` and `small` for
/// the others.
fn blocks(small: usize, large: [usize; 2]) -> Vec<usize> {
    let order = (LARGE_PAGE / page()).ilog2() as usize;
    [vec![small; order], large.to_vec()].concat()
}

/// Large pages are for memory of which the system has as much free in large blocks beside what it keeps, in the zones
/// that programs' memory comes from, on the node of the thread that writes.
#[test]
fn large_pages_are_for_what_the_nodes_large_blocks_hold() {
    let bytes = Bytes(10 * LARGE_PAGE);
    let machine = Bytes(4 * LARGE_PAGE * KEPT);
    let pages = |text: &str, node| pages_from(text, node, bytes, machine);
    let enough = zone(0, "Normal", &blocks(0, [4, 5]));
    assert_eq!(pages(&enough, 0), Pages::Large);
    assert_eq!(
        pages(&zone(0, "Normal", &blocks(1 << 20, [3, 5])), 0),
        Pages::Small
    );
    let shared = zone(0, "Normal", &blocks(0, [2, 5])) + &zone(0, "Movable", &blocks(0, [2, 0]));
    assert_eq!(pages(&shared, 0), Pages::Large);
    for other in ["DMA", "DMA32", "Device"] {
        assert_eq!(
            pages(&zone(0, other, &blocks(9, [99, 99])), 0),
            Pages::Small,
            "{other}"
        );
    }
    let nodes = zone(0, "Normal", &blocks(9, [0, 1])) + &zone(1, "Normal", &blocks(0, [4, 5]));
    assert_eq!(
        [0, 1, 2].map(|node| pages(&nodes, node)),
        [Pages::Small, Pages::Large, Pages::Small]
    );
}

/// Pages are small where the list cannot be read or tells something else, whatever its other lines tell.
#[test]
fn pages_are_small_where_the_list_has_another_shape() {
    let enough = zone(0, "Normal", &blocks(9, [99, 99]));
    let pages = |text: &str| pages_from(text, 0, Bytes(LARGE_PAGE), Bytes(LARGE_PAGE));
    assert_eq!(pages(&enough), Pages::Large);
    let small_blocks_only = zone(0, "Normal", &blocks(9, [9, 9])[..3]);
    let too_many = zone(0, "Normal", &blocks(9, [usize::MAX, 1]));
    for other in [
        "",
        "\n",
        "Node 0\n",
        "Node 0, zone Normal\n",
        &small_blocks_only,
        &too_many,
    ] {
        assert_eq!(pages(other), Pages::Small, "{other:?}");
    }
    for line in [
        "Free blocks",
        "Node 0, zone Normal 1 2 x 4",
        "Node 0, zone Normal -1",
        "Node x, zone Normal 1",
    ] {
        assert_eq!(
            pages(&format!("{enough}{line}\n")),
            Pages::Small,
            "{line:?}"
        );
    }
}

/// The system tells the node of a thread, its memory and its free blocks, so that a look decides from numbers.
#[test]
fn the_system_tells_what_a_look_needs() {
    let blocks = fs::read_to_string("/proc/buddyinfo").unwrap();
    let node = node().unwrap();
    assert!(
        blocks
            .lines()
            .any(|line| line.starts_with(&format!("Node {node}, zone ")))
    );
    assert!(installed().unwrap() >= available().unwrap());
    assert_eq!(pages_for(Bytes(usize::MAX)), Pages::Small);
}

proptest! {
    /// The most memory that gets large pages is what the large blocks hold less a share of the machine's, to the byte.
    #[test]
    fn large_pages_leave_a_share_of_the_machine_free(
        small in 0_usize..1 << 20,
        large in [0_usize..1 << 16, 0_usize..1 << 16],
        machine in 0_usize..1 << 40,
    ) {
        let text = zone(0, "DMA32", &blocks(small, [9, 9])) + &zone(0, "Normal", &blocks(small, large));
        let pages = |bytes| pages_from(&text, 0, Bytes(bytes), Bytes(machine));
        let free = (large[0] + 2 * large[1]) * LARGE_PAGE;
        if let Some(most) = free.checked_sub(machine / KEPT) {
            prop_assert_eq!(pages(most), Pages::Large);
            prop_assert_eq!(pages(most + 1), Pages::Small);
        } else {
            prop_assert_eq!(pages(0), Pages::Small);
        }
    }
}
