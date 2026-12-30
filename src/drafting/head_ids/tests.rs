use super::HeadIds;
use crate::tokens::TokenId;
use proptest::prelude::*;

proptest! {
    /// The head's rows are the first ids in their order, then the runs of the ids past them once, in the
    /// order first read; a copy shares them until a read adds a run.
    #[test]
    fn the_heads_rows_are_the_first_ids_then_each_later_run_once_as_first_read(
        (first, run) in (1..16_u32, 1..5_u32).prop_map(|(runs, run)| (runs * run, run)),
        reads in prop::collection::vec(prop::collection::vec(0..128_u32, 0..8), 0..16),
    ) {
        let mut ids = HeadIds::in_runs(first as usize, run as usize);
        let mut later: Vec<u32> = Vec::new();
        for read in &reads {
            let (before, copy) = (later.len(), ids.clone());
            for &id in read {
                let start = id - id % run;
                if id >= first && !later.contains(&start) {
                    later.push(start);
                }
            }
            let tokens: Vec<TokenId> = read.iter().map(|&id| TokenId(id)).collect();
            ids.read(&tokens);
            prop_assert_eq!(ids.shares(&copy), later.len() == before);
            prop_assert_eq!(copy.later().len(), before, "a copy stays");
        }
        let got: Vec<u32> = ids.later().iter().map(|token| token.0).collect();
        prop_assert_eq!(&got, &later);
        prop_assert_eq!(ids.rows(), first as usize + later.len() * run as usize);
        let rows: Vec<u32> = (0..ids.rows()).map(|row| ids.id(row).0).collect();
        let runs = later.iter().flat_map(|&start| start..start + run);
        let want: Vec<u32> = (0..first).chain(runs).collect();
        prop_assert_eq!(rows, want);
    }
}
