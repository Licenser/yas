//! What the machine is, as the system tells it.

use crate::gpu::Bytes;
use crate::host;
use crate::stats::field;
use crate::threads::crew;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// The most characters of [`Words`].
const LONGEST: usize = 64;

/// What the instruction sets are called, of x86 and then of Arm, that products are written for or may be.
const SETS: [&str; 19] = [
    "sse4_1",
    "avx",
    "avx2",
    "fma",
    "f16c",
    "avx_vnni",
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
    "avx512_fp16",
    "avx512vbmi",
    "amx_int8",
    "amx_bf16",
    "asimddp",
    "i8mm",
    "bf16",
    "sve",
];

/// A name that the system tells, such as a processor's: its letters, digits and simple punctuation, up to so many
/// that no other text fits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub(super) struct Words(String);

impl Words {
    pub(super) fn of(text: &str) -> Self {
        let kept = |char: &char| char.is_ascii_alphanumeric() || " ()+-._@".contains(*char);
        let kept: String = text.trim().chars().filter(kept).take(LONGEST).collect();
        Self(kept)
    }
}

/// A machine, of which what the system does not tell is none.
#[derive(Debug, Default, PartialEq, Serialize)]
pub(super) struct Machine {
    system: Option<Words>,
    system_version: Option<Words>,
    /// The numbers of the kernel's version alone, as whoever builds one names the rest.
    kernel: Option<Words>,
    cpu: Option<Words>,
    instruction_sets: Vec<&'static str>,
    cores: Vec<Cores>,
    /// The threads that the CPU's work spreads over, the one that runs the passes among them.
    engine_threads: usize,
    memory_nodes: usize,
    memory_bytes: Option<Bytes>,
    available_bytes: Option<Bytes>,
}

/// The cores of one kind.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct Cores {
    count: usize,
    #[serde(flatten)]
    each: Core,
}

/// What a core is.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Core {
    /// The highest clock.
    most_khz: Option<usize>,
    threads: usize,
    /// The last cache, and how many cores share it.
    cache_bytes: Option<Bytes>,
    cores_a_cache: Option<usize>,
}

impl Machine {
    /// This one.
    pub(super) fn here() -> Self {
        Self {
            engine_threads: crew().threads(),
            available_bytes: host::available(),
            ..Self::under(Path::new("/"))
        }
    }

    /// The one whose system tells of it in the files under `root`.
    pub(super) fn under(root: &Path) -> Self {
        let read = |path: &str| fs::read_to_string(root.join(path)).unwrap_or_default();
        let (release, info) = (read("etc/os-release"), read("proc/cpuinfo"));
        let of_release = |name: &str| {
            let mut lines = release.lines();
            let value = lines.find_map(|line| line.strip_prefix(name)?.strip_prefix('='));
            value.map(Words::of)
        };
        let of_cpu = |names: [&str; 2]| {
            let mut lines = info.lines().filter_map(|line| line.split_once(':'));
            lines
                .find(|(name, _)| names.contains(&name.trim()))
                .map(|(_, value)| value)
        };
        let kernel = read("proc/sys/kernel/osrelease");
        let numbers = kernel.split(|char: char| char != '.' && !char.is_ascii_digit());
        let sets: BTreeSet<&str> = of_cpu(["flags", "Features"])
            .into_iter()
            .flat_map(str::split_whitespace)
            .collect();
        Self {
            system: of_release("ID"),
            system_version: of_release("VERSION_ID"),
            kernel: numbers
                .into_iter()
                .next()
                .filter(|text| !text.is_empty())
                .map(Words::of),
            cpu: of_cpu(["model name", "Model"]).map(Words::of),
            instruction_sets: SETS.into_iter().filter(|set| sets.contains(set)).collect(),
            cores: cores(&root.join("sys/devices/system/cpu")),
            engine_threads: 0,
            memory_nodes: numbered(&root.join("sys/devices/system/node"), "node").len(),
            memory_bytes: field(&read("proc/meminfo"), "MemTotal"),
            available_bytes: None,
        }
    }
}

/// The numbers of the entries of `folder` that are called `name` and a number.
fn numbered(folder: &Path, name: &str) -> BTreeSet<usize> {
    let entries = fs::read_dir(folder).into_iter().flatten().flatten();
    let number = |entry: fs::DirEntry| entry.file_name().to_str()?.strip_prefix(name)?.parse().ok();
    entries.filter_map(number).collect()
}

/// The cores of the CPUs in `folder` by their kind, those with the highest clock first.
fn cores(folder: &Path) -> Vec<Cores> {
    let read = |cpu: usize, path: &str| {
        let text = fs::read_to_string(folder.join(format!("cpu{cpu}/{path}"))).ok()?;
        Some(text.trim().to_owned())
    };
    let siblings = |cpu, path| host::list(&read(cpu, path)?);
    let of: BTreeMap<usize, BTreeSet<usize>> = (numbered(folder, "cpu").into_iter())
        .filter_map(|cpu| Some((cpu, siblings(cpu, "topology/thread_siblings_list")?)))
        .collect();
    // A core goes by its lowest CPU.
    let first = |cpu: &usize| of.get(cpu).and_then(BTreeSet::first) == Some(cpu);
    let mut kinds: BTreeMap<Core, usize> = BTreeMap::new();
    for (&cpu, threads) in of.iter().filter(|(cpu, _)| first(cpu)) {
        let caches = numbered(&folder.join(format!("cpu{cpu}/cache")), "index");
        let last = caches.last().map(|index| format!("cache/index{index}"));
        let of_cache = |name: &str| read(cpu, &format!("{}/{name}", last.as_ref()?));
        let core = Core {
            most_khz: read(cpu, "cpufreq/cpuinfo_max_freq").and_then(|clock| clock.parse().ok()),
            threads: threads.len(),
            cache_bytes: of_cache("size").and_then(|size| {
                let kib: usize = size.strip_suffix('K')?.parse().ok()?;
                Some(Bytes(kib << 10))
            }),
            cores_a_cache: of_cache("shared_cpu_list")
                .and_then(|shared| host::list(&shared))
                .map(|shared| shared.iter().filter(|cpu| first(cpu)).count()),
        };
        *kinds.entry(core).or_default() += 1;
    }
    let kinds = kinds.into_iter().rev();
    kinds.map(|(each, count)| Cores { count, each }).collect()
}
