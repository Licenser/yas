use super::HeadIds;
use crate::tokens::TokenId;
use proptest::prelude::*;

proptest! {
    /// The head's rows are the first ids in their order, then each id past them once, in the
    /// order first read; a copy shares them until a read adds a row.
    #[test]
    fn the_heads_rows_are_the_first_ids_then_each_later_id_once_as_first_read(
        first in 1..64_u32,
        reads in prop::collection::vec(prop::collection::vec(0..128_u32, 0..8), 0..16),
    ) {
        let mut ids = HeadIds::new(first as usize);
        let mut later: Vec<u32> = Vec::new();
        for read in &reads {
            let (before, copy) = (later.len(), ids.clone());
            for &id in read {
                if id >= first && !later.contains(&id) {
                    later.push(id);
                }
            }
            let tokens: Vec<TokenId> = read.iter().map(|&id| TokenId(id)).collect();
            ids.read(&tokens);
            prop_assert_eq!(ids.shares(&copy), later.len() == before);
            prop_assert_eq!(copy.later().len(), before, "a copy stays");
        }
        let got: Vec<u32> = ids.later().iter().map(|token| token.0).collect();
        prop_assert_eq!(&got, &later);
        prop_assert_eq!(ids.rows(), first as usize + later.len());
        let rows: Vec<u32> = (0..ids.rows()).map(|row| ids.id(row).0).collect();
        let want: Vec<u32> = (0..first).chain(later).collect();
        prop_assert_eq!(rows, want);
    }
}
