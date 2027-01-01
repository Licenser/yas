//! What the system tells of the machine's memory, and where it puts the process's.

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use crate::stats::field;
use memmap2::MmapMut;
use std::collections::BTreeSet;
use std::ffi::CString;
use std::fs::{self, File};
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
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

/// Bytes of a large page of the system's memory.
const LARGE_PAGE: usize = 2 << 20;

/// The part of the machine's memory, one in so many, that large blocks hold beside what is asked for. The system gives
/// not all of them: it keeps up to 1 % of a zone and what its watermarks ask, and others take some meanwhile.
const KEPT: usize = 64;

/// The size of the pages that the system gives new memory as it is first written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pages {
    Small,
    /// Cleared sooner than small ones of as many bytes; where none is free, a search for each took 4 to 12 ms.
    Large,
}

/// An empty vector with room for `len` values, in the pages that [`pages_for`] tells.
pub(crate) fn room_for<T>(len: usize) -> Vec<T> {
    let values = Vec::with_capacity(len);
    if has_large_pages(&values) {
        advise(&values, pages_for(Bytes(len * size_of::<T>())));
    }
    values
}

/// Has `write` write to the room of `values`, in the pages that [`pages_for`] tells for it.
pub(crate) fn in_free_pages<T, R>(values: &mut Vec<T>, write: impl FnOnce(&mut Vec<T>) -> R) -> R {
    if !has_large_pages(values) {
        return write(values);
    }
    let room = values.capacity() - values.len();
    write_in(pages_for(Bytes(room * size_of::<T>())), values, write)
}

/// Has `write` write to the room of `values` while the system gives its new pages as `pages`.
fn write_in<T, R>(pages: Pages, values: &mut Vec<T>, write: impl FnOnce(&mut Vec<T>) -> R) -> R {
    advise(values, pages);
    let written = write(values);
    // Room added later gets the pages asked for last, and no look tells then whether large ones are free.
    advise(values, Pages::Small);
    written
}

/// Whether the memory of `values` holds whole large pages.
fn has_large_pages<T>(values: &Vec<T>) -> bool {
    values.capacity() * size_of::<T>() >= 2 * LARGE_PAGE
}

/// Has the system give the memory of `values` its new pages as `pages`, on every page that it touches: memory under more
/// than one advice moves when it grows.
fn advise<T>(values: &Vec<T>, pages: Pages) {
    let before = values.as_ptr().addr() % page();
    let bytes = (before + values.capacity() * size_of::<T>()).next_multiple_of(page());
    let advice = match pages {
        Pages::Small => libc::MADV_NOHUGEPAGE,
        Pages::Large => libc::MADV_HUGEPAGE,
    };
    // SAFETY: the pages are mapped, as each holds bytes of the vector's memory, and advice on the size of pages leaves
    // their bytes as they are; a system without large pages only says so.
    unsafe {
        let from = values.as_ptr().byte_sub(before).cast_mut().cast();
        libc::madvise(from, bytes, advice);
    }
}

/// The pages for `bytes` that this thread writes next: large ones where the system has them free, else small ones.
fn pages_for(bytes: Bytes) -> Pages {
    let blocks = fs::read_to_string("/proc/buddyinfo").unwrap_or_default();
    match (node(), installed()) {
        (Some(node), Some(machine)) => pages_from(&blocks, node, bytes, machine),
        _ => Pages::Small,
    }
}

/// The pages for `bytes` on the memory node `node`, from `blocks`, the text of `/proc/buddyinfo`, on a machine with so
/// much memory.
fn pages_from(blocks: &str, node: usize, bytes: Bytes, machine: Bytes) -> Pages {
    let free = in_large_blocks(blocks, node).and_then(|free| free.0.checked_sub(machine.0 / KEPT));
    if free.is_some_and(|free| free >= bytes.0) {
        Pages::Large
    } else {
        Pages::Small
    }
}

/// The bytes that the node `node` has free in blocks of a large page and more, from `blocks`, a line for each zone with
/// its free blocks of one page, of two, of four and so on; `None` where a line has another shape.
fn in_large_blocks(blocks: &str, node: usize) -> Option<Bytes> {
    let mut free = 0_usize;
    for line in blocks.lines() {
        let (of, zone) = line.strip_prefix("Node ")?.split_once(", zone ")?;
        let of: usize = of.parse().ok()?;
        let mut words = zone.split_whitespace();
        let programs = matches!(words.next()?, "Normal" | "Movable");
        let mut size = page();
        for count in words {
            let count: usize = count.parse().ok()?;
            if programs && of == node && size >= LARGE_PAGE {
                free = free.checked_add(count.checked_mul(size)?)?;
            }
            size = size.saturating_mul(2);
        }
    }
    Some(Bytes(free))
}

/// The memory node of the CPU that this thread runs on, which its new pages come from first.
fn node() -> Option<usize> {
    let (mut node, unused) = (0 as libc::c_uint, std::ptr::null_mut::<libc::c_void>());
    // SAFETY: the system writes the node, and nothing through the null pointers.
    let done = unsafe { libc::syscall(libc::SYS_getcpu, unused, &raw mut node, unused) };
    (done == 0).then_some(node as usize)
}

/// The machine's memory.
fn installed() -> Option<Bytes> {
    // SAFETY: sysconf only reads a number of the system.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    usize::try_from(pages).ok()?.checked_mul(page()).map(Bytes)
}

/// Lets the process write the pages that hold `bytes`, mapped memory of its own.
///
/// # Errors
///
/// The system's error when it cannot change the pages' protection.
pub(crate) fn make_writable(bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "share-weights")]
    crate::shared::changes(bytes);
    let at = bytes.as_ptr().cast_mut();
    let first = at.wrapping_sub(at.addr() % page());
    let len = (at.addr() + bytes.len()).next_multiple_of(page()) - first.addr();
    let flags = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: the pages hold `bytes`, memory the process maps; only their protection changes.
    if unsafe { libc::mprotect(first.cast(), len, flags) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Fills `to`, memory of the process, with the bytes of `file` from `at` on.
///
/// # Safety
///
/// Nothing else reads or writes `to` meanwhile.
///
/// # Errors
///
/// The system's error when it cannot read them or write `to`, [`io::ErrorKind::UnexpectedEof`] when
/// the file ends before.
pub(crate) unsafe fn read_into(file: &File, at: u64, to: &[u8]) -> io::Result<()> {
    let mut done = 0;
    while done < to.len() {
        let rest = &to[done..];
        let from = libc::off_t::try_from(at + done as u64).map_err(io::Error::other)?;
        // SAFETY: the system writes at most `rest`, which the caller leaves to it.
        let read = unsafe {
            let to = rest.as_ptr().cast_mut().cast();
            libc::pread(file.as_raw_fd(), to, rest.len(), from)
        };
        match usize::try_from(read) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => done += read,
            Err(_) => {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
    }
    Ok(())
}

/// What reads of the file at `path` that bypass the page cache align their offsets, lengths and
/// memory to: what its file system asks, and at least a page.
pub(crate) fn block(path: &Path) -> usize {
    let asked = CString::new(path.as_os_str().as_bytes())
        .ok()
        .and_then(|path| {
            let mut told = MaybeUninit::<libc::statx>::zeroed();
            let what = libc::STATX_DIOALIGN;
            // SAFETY: `path` ends in a zero byte, and the system fills `told`, whose zeroes are valid.
            let (done, told) = unsafe {
                let done = libc::statx(libc::AT_FDCWD, path.as_ptr(), 0, what, told.as_mut_ptr());
                (done, told.assume_init())
            };
            let align = told.stx_dio_offset_align.max(told.stx_dio_mem_align);
            (done == 0 && told.stx_mask & what != 0).then_some(align)
        });
    asked.map_or(0, |asked| asked as usize).max(page())
}

/// The memory programs can still take without swapping, where the system tells it: what is free or
/// given back when it is asked for, within what the process's control groups leave it.
pub(crate) fn available() -> Option<Bytes> {
    available_beside(0)
}

/// The memory that stays available beside all that yas can do without: the pages of files in use, yas's own code and the
/// GPU driver's among them, count as available, and where little else is, the system takes them, to be read again from disk.
const IN_USE: Bytes = Bytes::mib(2560);

/// What is [`available`] to what yas can do without.
pub(crate) fn spare() -> Option<Bytes> {
    available().map(beside_files_in_use)
}

fn beside_files_in_use(free: Bytes) -> Bytes {
    Bytes(free.0.saturating_sub(IN_USE.0))
}

/// As [`available`], the memory that can be locked for the GPUs: none of the regions that the kernel
/// keeps for what it can move.
pub(crate) fn lockable() -> Option<Bytes> {
    let zones = fs::read_to_string("/proc/zoneinfo").unwrap_or_default();
    let free = available_beside(movable(&zones));
    #[cfg(feature = "share-weights")]
    let free = free.map(|free| Bytes(free.0 + crate::shared::held().0));
    free
}

/// What is [`available`] beside `apart` bytes of the machine's.
fn available_beside(apart: usize) -> Option<Bytes> {
    let machine = field(&fs::read_to_string("/proc/meminfo").ok()?, "MemAvailable")?;
    let cached = fs::read_to_string("/proc/spl/kstat/zfs/arcstats");
    let evictable = cached.ok().and_then(|stats| evictable(&stats)).unwrap_or(0);
    let groups = fs::read_to_string("/proc/self/cgroup").ok();
    let path = groups.as_deref().and_then(group);
    let left = path.and_then(|path| left_in(Path::new("/sys/fs/cgroup"), path));
    let free = (machine.0 + evictable).saturating_sub(apart);
    Some(Bytes(left.map_or(free, |left| left.min(free))))
}

/// All the memory there is for the process, where the system tells it: the machine's, within the limits of the
/// process's control groups.
pub(crate) fn total() -> Option<Bytes> {
    let machine = field(&fs::read_to_string("/proc/meminfo").ok()?, "MemTotal")?;
    let groups = fs::read_to_string("/proc/self/cgroup").ok();
    let path = groups.as_deref().and_then(group);
    let most = path.and_then(|path| most_in(Path::new("/sys/fs/cgroup"), path));
    Some(Bytes(most.map_or(machine.0, |most| most.min(machine.0))))
}

/// The memory that what yas can do without may take, which takes `taken` now and leaves `free`: no
/// more than it leaves free, and at most `most`; all of `most` where the system tells nothing.
pub(crate) fn room(taken: Bytes, free: Option<Bytes>, most: Option<Bytes>) -> Bytes {
    let half = free.map(|free| Bytes(usize::midpoint(taken.0, free.0)));
    half.into_iter().chain(most).min().unwrap_or(Bytes(0))
}

/// The bytes ZFS's cache gives back when they are asked for, which the kernel does not count as
/// available, from the `stats` it tells.
fn evictable(stats: &str) -> Option<usize> {
    let size = number(stats, "size")?;
    Some(size.saturating_sub(number(stats, "c_min")?))
}

/// The bytes of the regions for memory that can be moved, in all of `zones`, the text of
/// `/proc/zoneinfo`.
fn movable(zones: &str) -> usize {
    let pages = zones.lines().filter_map(|line| number(line, "cma"));
    pages.sum::<usize>() * page()
}

/// The number at the end of the line of `stats` that starts with `name`.
fn number(stats: &str, name: &str) -> Option<usize> {
    value(stats, name)?.parse().ok()
}

/// The word at the end of the line of `stats` that starts with `name`.
fn value<'s>(stats: &'s str, name: &str) -> Option<&'s str> {
    let mut lines = stats.lines().map(str::split_whitespace);
    lines.find_map(|mut words| (words.next()? == name).then(|| words.last())?)
}

/// The process's control group in `groups`, the text of `/proc/self/cgroup`.
fn group(groups: &str) -> Option<&str> {
    groups.lines().find_map(|line| line.strip_prefix("0::/"))
}

/// The bytes that the control group `path` below `root` and those that hold it leave it to take,
/// file pages given back; `None` where none of them has a limit.
fn left_in(root: &Path, path: &str) -> Option<usize> {
    let left = holding(root, path).into_iter().filter_map(|group| {
        let read = |name: &str| fs::read_to_string(group.join(name)).ok();
        let most: usize = read("memory.max")?.trim().parse().ok()?;
        let taken: usize = read("memory.current")?.trim().parse().ok()?;
        let stats = read("memory.stat")?;
        let files = ["active_file", "inactive_file"].map(|name| number(&stats, name).unwrap_or(0));
        Some((most + files.iter().sum::<usize>()).saturating_sub(taken))
    });
    left.min()
}

/// The most bytes that the control group `path` below `root` and those that hold it let it take; `None` where none of
/// them has a limit.
fn most_in(root: &Path, path: &str) -> Option<usize> {
    let limits = holding(root, path).into_iter().filter_map(|group| {
        let most = fs::read_to_string(group.join("memory.max")).ok()?;
        most.trim().parse().ok()
    });
    limits.min()
}

/// The control group `path` below `root` and those that hold it.
fn holding(root: &Path, path: &str) -> Vec<PathBuf> {
    let group = root.join(path);
    let groups = group.ancestors().take_while(|at| at.starts_with(root));
    groups.map(Path::to_owned).collect()
}

/// Whether the kernel may look through the process's memory for pages to swap out.
pub(crate) fn swaps() -> bool {
    // The first line names the columns.
    let areas = fs::read_to_string("/proc/swaps").map_or(0, |areas| areas.lines().skip(1).count());
    let groups = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let without = |path| swapless(Path::new("/sys/fs/cgroup"), path);
    areas > 0 && !group(&groups).is_some_and(without)
}

/// Whether the control group `path` below `root`, or one that holds it, may take no swap.
fn swapless(root: &Path, path: &str) -> bool {
    let most = |group: PathBuf| fs::read_to_string(group.join("memory.swap.max"));
    (holding(root, path).into_iter()).any(|group| most(group).is_ok_and(|most| most.trim() == "0"))
}

/// Locks each page of `memory` once it is written, which keeps it from the kernel's search for pages
/// to swap out.
///
/// # Errors
///
/// [`io::Error`] when the process may not lock as much.
pub(crate) fn lock_as_written(memory: &mut MmapMut) -> io::Result<()> {
    // SAFETY: the call changes only how the kernel keeps the mapping's pages.
    let done = unsafe {
        libc::mlock2(
            memory.as_ptr().cast(),
            memory.len(),
            libc::MLOCK_ONFAULT as _,
        )
    };
    if done == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The numbers of a kernel list such as `0,24` or `0-1`.
pub(crate) fn list(text: &str) -> Option<BTreeSet<usize>> {
    let mut numbers = BTreeSet::new();
    for item in text.split(',') {
        let (first, last) = item.split_once('-').unwrap_or((item, item));
        let (first, last): (usize, usize) = (first.parse().ok()?, last.parse().ok()?);
        if first > last {
            return None;
        }
        numbers.extend(first..=last);
    }
    Some(numbers)
}

/// Spreads the pages of `memory` that are yet to be written evenly over the memory nodes of the
/// CPUs the process may use, so that its threads read from all of them at once.
pub(crate) fn spread(memory: &mut MmapMut) {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let allowed = |name: &str| value(&status, name);
    let cpus_of = |node: usize| {
        let path = format!("/sys/devices/system/node/node{node}/cpulist");
        list(fs::read_to_string(path).ok()?.trim())
    };
    let lists = allowed("Mems_allowed_list:").zip(allowed("Cpus_allowed_list:"));
    let lists = lists.and_then(|(nodes, cpus)| Some((list(nodes)?, list(cpus)?)));
    let nodes = lists.map_or(BTreeSet::new(), |(nodes, cpus)| near(nodes, &cpus, cpus_of));
    if nodes.len() > 1
        && let Err(error) = interleave(memory, &nodes)
    {
        tracing::warn!("cannot spread the weights over the memory nodes {nodes:?}: {error}");
    }
}

/// Those of `nodes` that have one of `cpus`, as `cpus_of` tells a node's.
fn near(
    nodes: BTreeSet<usize>,
    cpus: &BTreeSet<usize>,
    cpus_of: impl Fn(usize) -> Option<BTreeSet<usize>>,
) -> BTreeSet<usize> {
    let has_one = |node: &usize| cpus_of(*node).is_some_and(|of| !of.is_disjoint(cpus));
    nodes.into_iter().filter(has_one).collect()
}

/// Has the pages of `memory` come from each of `nodes` in turn.
fn interleave(memory: &mut MmapMut, nodes: &BTreeSet<usize>) -> io::Result<()> {
    const BITS: usize = libc::c_ulong::BITS as usize;
    let most = nodes.last().map_or(0, |last| last + 1);
    let mut mask = vec![0 as libc::c_ulong; most.div_ceil(BITS)];
    for node in nodes {
        mask[node / BITS] |= 1 << (node % BITS);
    }
    // SAFETY: the call sets where the mapping's pages come from and leaves their bytes; the mask
    // holds the bits it reads, one less than it is told.
    let done = unsafe {
        libc::syscall(
            libc::SYS_mbind,
            memory.as_mut_ptr(),
            memory.len(),
            libc::MPOL_INTERLEAVE,
            mask.as_ptr(),
            mask.len() * BITS + 1,
            0,
        )
    };
    if done == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
