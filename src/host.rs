//! What the system tells of the machine's memory.

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use crate::stats::field;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

/// Bytes of a page of the system's memory.
pub fn page() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        // SAFETY: sysconf only reads a constant of the system.
        let bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(bytes).expect("the system has pages")
    })
}

/// The memory programs can still take without swapping, where the system tells it: what is free or
/// given back when it is asked for, within what the process's control groups leave it.
pub(crate) fn available() -> Option<Bytes> {
    let machine = field(&fs::read_to_string("/proc/meminfo").ok()?, "MemAvailable")?;
    let cached = fs::read_to_string("/proc/spl/kstat/zfs/arcstats");
    let evictable = cached.ok().and_then(|stats| evictable(&stats)).unwrap_or(0);
    let groups = fs::read_to_string("/proc/self/cgroup").ok();
    let path = groups.as_deref().and_then(group);
    let left = path.and_then(|path| left_in(Path::new("/sys/fs/cgroup"), path));
    let free = machine.0 + evictable;
    Some(Bytes(left.map_or(free, |left| left.min(free))))
}

/// The bytes ZFS's cache gives back when they are asked for, which the kernel does not count as
/// available, from the `stats` it tells.
fn evictable(stats: &str) -> Option<usize> {
    let size = value(stats, "size")?;
    Some(size.saturating_sub(value(stats, "c_min")?))
}

/// The number at the end of the line of `stats` that starts with `name`.
fn value(stats: &str, name: &str) -> Option<usize> {
    let mut lines = stats.lines().map(str::split_whitespace);
    lines.find_map(|mut words| (words.next()? == name).then(|| words.last()?.parse().ok())?)
}

/// The process's control group in `groups`, the text of `/proc/self/cgroup`.
fn group(groups: &str) -> Option<&str> {
    groups.lines().find_map(|line| line.strip_prefix("0::/"))
}

/// The bytes that the control group `path` below `root` and those that hold it leave it to take,
/// file pages given back; `None` where none of them has a limit.
fn left_in(root: &Path, path: &str) -> Option<usize> {
    let group = root.join(path);
    let groups = group
        .ancestors()
        .take_while(|group| group.starts_with(root));
    let left = groups.filter_map(|group| {
        let read = |name: &str| fs::read_to_string(group.join(name)).ok();
        let most: usize = read("memory.max")?.trim().parse().ok()?;
        let taken: usize = read("memory.current")?.trim().parse().ok()?;
        let stats = read("memory.stat")?;
        let files = ["active_file", "inactive_file"].map(|name| value(&stats, name).unwrap_or(0));
        Some((most + files.iter().sum::<usize>()).saturating_sub(taken))
    });
    left.min()
}
