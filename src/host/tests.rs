use super::{available, evictable, group, left_in, page};
use std::fs;
use std::path::Path;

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

#[test]
fn the_unified_control_group_is_the_processs() {
    assert_eq!(group("12:cpu:/old\n0::/a/b.scope\n"), Some("a/b.scope"));
    assert_eq!(group("0::/\n"), Some(""));
    assert_eq!(group("12:cpu:/old\n"), None);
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
