use super::{Cpu, ThreadsError, first_of_each_core};
use proptest::collection::vec;
use proptest::prelude::*;

fn cpus(ids: &[usize]) -> Vec<Cpu> {
    ids.iter().copied().map(Cpu).collect()
}

#[test]
fn keeps_one_cpu_per_core_but_the_first_core() {
    let lists = ["0,24", "1,25", "2,26", "0,24", "1,25", "2,26"];
    assert_eq!(first_of_each_core(lists).unwrap(), cpus(&[1, 2]));
}

#[test]
fn reads_ranges_and_single_cpus() {
    assert_eq!(
        first_of_each_core(["0-1", "0-1", "2-3", "2-3"]).unwrap(),
        cpus(&[2])
    );
    assert_eq!(first_of_each_core(["0", "1", "2"]).unwrap(), cpus(&[1, 2]));
    assert_eq!(first_of_each_core(["0-0", "3-3"]).unwrap(), cpus(&[3]));
}

#[test]
fn rejects_malformed_lists() {
    for list in ["", "a", "1-", "3-1", "1,,2"] {
        assert!(
            matches!(first_of_each_core([list]), Err(ThreadsError::Siblings(_))),
            "{list:?}"
        );
    }
}

/// Splits CPUs `0..n` into cores of consecutive or interleaved siblings.
fn topology() -> impl Strategy<Value = Vec<Vec<usize>>> {
    (1_usize..16, 1_usize..3, any::<bool>()).prop_map(|(cores, smt, interleaved)| {
        (0..cores)
            .map(|core| {
                (0..smt)
                    .map(|thread| {
                        if interleaved {
                            thread * cores + core
                        } else {
                            core * smt + thread
                        }
                    })
                    .collect()
            })
            .collect()
    })
}

proptest! {
    /// Each core but CPU 0's yields its lowest CPU once, in order, whatever order CPUs are listed in.
    #[test]
    fn one_cpu_per_core(cores in topology(), order in vec(any::<u32>(), 64)) {
        let mut listed: Vec<(usize, String)> = cores
            .iter()
            .flat_map(|siblings| {
                let list = siblings.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
                siblings.iter().map(move |&cpu| (cpu, list.clone()))
            })
            .collect();
        listed.sort_by_key(|(cpu, _)| order[*cpu % order.len()]);
        let mut expected: Vec<usize> = cores
            .iter()
            .filter(|siblings| !siblings.contains(&0))
            .map(|siblings| *siblings.iter().min().unwrap())
            .collect();
        expected.sort_unstable();
        let got = first_of_each_core(listed.iter().map(|(_, list)| list.as_str())).unwrap();
        prop_assert_eq!(got, cpus(&expected));
    }
}
