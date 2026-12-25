use super::{List, PickedTokens, PicksByExpert, by_expert};
use crate::experts::{Choice, ExpertId, Pick, each_pick};
use crate::tokens::TokenCount;
use proptest::collection::{btree_set, vec};
use proptest::prelude::*;
use std::collections::BTreeSet;

proptest! {
    /// The flat lists of some experts' picks hold every pick in the experts' order, and each token's
    /// picks in that order too, all tokens in as many entries as the one of the most picks fills.
    #[test]
    fn flat_lists_hold_each_pick_once_for_its_expert_and_its_token(
        routes in vec(btree_set(0_u8..16, 0..6), 0..40),
        left_out in 0_usize..16,
    ) {
        // A weight of its own for each pick.
        let mut weights = (0_u16..).map(f32::from);
        let mut choice = |&e: &u8| Choice { expert: ExpertId(e.into()), weight: weights.next().unwrap() };
        let routes: Vec<Vec<Choice>> = (routes.iter())
            .map(|experts| experts.iter().map(&mut choice).collect())
            .collect();
        let picks = by_expert(each_pick(&routes), 16);
        let groups: Vec<&[Pick]> = (picks.chunk_by(|a, b| a.0 == b.0))
            .filter(|group| group[0].0 != ExpertId(left_out))
            .collect();
        let lists = PicksByExpert::of(&groups);
        prop_assert_eq!(lists.spans.len(), groups.len());
        for (&(first, count), group) in lists.spans.iter().zip(&groups) {
            let listed = first..first + count;
            let tokens = lists.rows[listed.clone()].iter().map(|&row| row as usize);
            prop_assert!(tokens.eq(group.iter().map(|pick| pick.1)));
            prop_assert!(lists.weights[listed].iter().eq(group.iter().map(|pick| &pick.2)));
        }
        let mut most = 1;
        let (order, each) = lists.by_token(TokenCount::of(routes.len()));
        prop_assert_eq!(order.len(), routes.len() * each);
        for (token, order) in order.chunks_exact(each).enumerate() {
            let its = (0_u32..).zip(lists.rows.iter()).filter(|&(_, &row)| row as usize == token);
            let mut want: Vec<u32> = its.map(|(pick, _)| pick).collect();
            most = most.max(want.len());
            want.resize(each, u32::MAX);
            prop_assert_eq!(order, want);
        }
        prop_assert_eq!(each, most);
    }

    /// The tokens of some experts' picks are those that pick one of them, in order, and the row of
    /// each is its place among them.
    #[test]
    fn picked_tokens_have_the_rows_of_their_order(
        routes in vec(btree_set(0_u8..16, 0..4), 0..40),
        left_out in btree_set(0_usize..16, 0..16),
    ) {
        let choice = |&e: &u8| Choice { expert: ExpertId(e.into()), weight: 1.0 };
        let routes: Vec<Vec<Choice>> = (routes.iter())
            .map(|experts| experts.iter().map(choice).collect())
            .collect();
        let picks = by_expert(each_pick(&routes), 16);
        let groups: Vec<&[Pick]> = (picks.chunk_by(|a, b| a.0 == b.0))
            .filter(|group| !left_out.contains(&group[0].0.0))
            .collect();
        let want: BTreeSet<usize> = groups.iter().copied().flatten().map(|pick| pick.1).collect();
        let picked = PickedTokens::of(&groups, TokenCount::of(routes.len()));
        prop_assert!(picked.tokens.iter().map(|&token| token as usize).eq(want.iter().copied()));
        for (row, &token) in want.iter().enumerate() {
            prop_assert_eq!(picked.row(token), row);
        }
    }

    /// Picks hold each expert's tokens together, the experts by id and each one's tokens in order.
    #[test]
    fn picks_list_each_experts_tokens_in_order(
        routes in vec(vec((0_usize..16, -2.0_f32..2.0), 0..6), 0..40),
    ) {
        let routes: Vec<Vec<Choice>> = (routes.into_iter())
            .map(|choices| choices.into_iter().map(|(e, weight)| Choice { expert: ExpertId(e), weight }).collect())
            .collect();
        let mut expected: Vec<Pick> = (routes.iter().enumerate())
            .flat_map(|(t, choices)| choices.iter().map(move |c| (c.expert, t, c.weight)))
            .collect();
        expected.sort_by_key(|&(expert, token, _)| (expert, token));
        prop_assert_eq!(&*by_expert(each_pick(&routes), 16), &expected);
    }
}

/// Lists start empty in the memory that the last ones of their thread left, however many it had at once.
#[test]
fn lists_take_the_memory_of_the_last_ones() {
    let lists = || [(); 12].map(|()| List::of_words());
    let memory = |lists: &[List<u32>]| {
        lists
            .iter()
            .map(|list| list.as_ptr())
            .collect::<BTreeSet<_>>()
    };
    let mut last = lists();
    for list in &mut last {
        list.extend(0..1000);
    }
    let left = memory(&last);
    drop(last);
    let next = lists();
    assert!(next.iter().all(|list| list.is_empty()));
    assert_eq!(memory(&next), left);
}
