use super::Runs;
use crate::pass::reach::{Keeps, Rows, reaches};
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;

proptest! {
    /// A prompt of any length runs through each layer's experts with all its tokens, or with as many of its last as
    /// the family told.
    #[test]
    fn a_prompts_last_tokens_run_as_told(
        windows in vec(proptest::option::of(1_usize..200), 1..12),
        tokens in 1_usize..3000,
        each in any::<bool>(),
    ) {
        let keeps: Vec<Keeps> = windows
            .iter()
            .map(|window| window.map_or(Keeps::All, Keeps::Window))
            .collect();
        let rows = if each { Rows::Each } else { Rows::Last };
        for (layer, reach) in reaches(&keeps, rows, tokens, 0).iter().enumerate() {
            let told = Runs::of(&keeps, rows, layer).reads;
            prop_assert_eq!(TokenCount::of(reach.experts), told.min(TokenCount::of(tokens)));
        }
    }
}
