use super::{InstructionSet, Runnable, first_choice};
use std::io::{self, Write};

/// `sets` as a list to read.
fn listed(sets: impl Iterator<Item = InstructionSet>) -> String {
    let names: Vec<_> = sets.map(|set| set.to_string()).collect();
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

/// The tests of kernels go through the sets that this CPU runs, the portable one first, and which it lacks is told.
#[test]
fn sets_that_this_cpu_lacks_are_told() {
    let run: Vec<_> = Runnable::all().iter().map(|on| on.set()).collect();
    assert_eq!(run[0], InstructionSet::Portable);
    assert_eq!(run.last(), Some(&Runnable::latest().set()));
    let lacking = InstructionSet::ALL.iter().filter(|set| !run.contains(set));
    // Written past the harness, which shows what a test prints only once it fails.
    writeln!(
        io::stderr(),
        "\nCPU kernels tested in: {}. Not run, as this CPU lacks them: {}.",
        listed(run.iter().copied()),
        listed(lacking.copied())
    )
    .unwrap();
}

/// Portable code is the one form that every kernel has on a CPU without AVX2.
#[test]
fn a_cpu_without_avx2_chooses_among_all_its_sets() {
    let older = InstructionSet::ALL.iter().copied();
    let older = older.take_while(|set| !set.outruns_earlier());
    assert_eq!(first_choice(older), 0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn a_cpu_with_avx2_chooses_from_it_on() {
    let first = first_choice(InstructionSet::ALL.iter().copied());
    let avx2 = InstructionSet::X86(super::X86::Avx2);
    assert_eq!(InstructionSet::ALL[first], avx2);
}
