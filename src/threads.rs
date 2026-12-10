//! The engine's worker threads: one per physical core, each pinned to it, leaving the core of
//! CPU 0 to the HTTP layer.

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::fs;
use std::io;

/// A logical CPU, numbered as the kernel numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cpu(pub usize);

/// Why the engine's threads could not start.
#[derive(Debug, thiserror::Error)]
pub enum ThreadsError {
    #[error("cannot read the CPU topology: {0}")]
    Topology(#[source] io::Error),
    #[error("malformed CPU sibling list {0:?}")]
    Siblings(String),
    #[error("no core is left for the engine")]
    NoCores,
    #[error("cannot start the engine's threads: {0}")]
    Pool(#[from] rayon::ThreadPoolBuildError),
}

/// The first logical CPU of each physical core this process may run on, but CPU 0's core.
///
/// # Errors
///
/// [`ThreadsError`] when the topology cannot be read or leaves no core.
pub fn engine_cpus() -> Result<Vec<Cpu>, ThreadsError> {
    let allowed: BTreeSet<usize> = core_affinity::get_core_ids()
        .unwrap_or_default()
        .into_iter()
        .map(|core| core.id)
        .collect();
    let lists = allowed
        .iter()
        .map(|cpu| {
            fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(ThreadsError::Topology)?;
    let cpus: Vec<Cpu> = first_of_each_core(lists.iter().map(|list| list.trim()))?
        .into_iter()
        .filter(|cpu| allowed.contains(&cpu.0))
        .collect();
    if cpus.is_empty() {
        return Err(ThreadsError::NoCores);
    }
    Ok(cpus)
}

/// Starts the global thread pool with a worker pinned to each of `cpus`. The calling thread keeps
/// every CPU the process may use, as do the threads it starts later, which take that CPU mask.
///
/// # Errors
///
/// [`ThreadsError`] when `cpus` is empty or the pool has already started.
pub fn start(cpus: &[Cpu]) -> Result<(), ThreadsError> {
    if cpus.is_empty() {
        return Err(ThreadsError::NoCores);
    }
    let pinned = cpus.to_vec();
    rayon::ThreadPoolBuilder::new()
        .num_threads(cpus.len())
        .thread_name(|i| format!("engine-{i}"))
        .start_handler(move |i| pin(pinned[i]))
        .build_global()?;
    Ok(())
}

fn pin(cpu: Cpu) {
    if !core_affinity::set_for_current(core_affinity::CoreId { id: cpu.0 }) {
        tracing::warn!("cannot pin a thread to CPU {}", cpu.0);
    }
}

/// The lowest CPU of each core in `lists`, every CPU's sibling list, but the core of CPU 0.
fn first_of_each_core<'a>(
    lists: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<Cpu>, ThreadsError> {
    let mut firsts = BTreeSet::new();
    for list in lists {
        let siblings = siblings(list)?;
        if let Some(&first) = siblings.iter().min()
            && first != 0
        {
            firsts.insert(Cpu(first));
        }
    }
    Ok(firsts.into_iter().collect())
}

/// The CPUs of a kernel CPU list such as `0,24` or `0-1`.
fn siblings(text: &str) -> Result<Vec<usize>, ThreadsError> {
    let malformed = || ThreadsError::Siblings(text.to_owned());
    let number = |text: &str| text.parse::<usize>().map_err(|_| malformed());
    let mut cpus = Vec::new();
    for item in text.split(',') {
        match item.split_once('-') {
            Some((first, last)) => {
                let (first, last) = (number(first)?, number(last)?);
                if first > last {
                    return Err(malformed());
                }
                cpus.extend(first..=last);
            }
            None => cpus.push(number(item)?),
        }
    }
    Ok(cpus)
}
