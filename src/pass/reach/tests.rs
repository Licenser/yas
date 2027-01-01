use super::{Keeps, Reach, Rows, reaches};
use proptest::collection::vec;
use proptest::prelude::*;

/// How many tokens run through each layer, and whether its experts run.
fn ran(reaches: &[Reach]) -> Vec<(usize, bool)> {
    (reaches.iter())
        .map(|reach| (reach.tokens, reach.experts > 0))
        .collect()
}

/// Layers up to the last that keeps every token run them all; each later one runs a window more than
/// the next, less the prompt's tokens after the pass; and the last layer that runs needs no experts
/// in a pass before the prompt's last.
#[test]
fn layers_run_the_tokens_that_are_read() {
    let keeps = [
        Keeps::Window(4),
        Keeps::All,
        Keeps::Window(4),
        Keeps::Window(4),
    ];
    let run = |rows, tokens, ahead| ran(&reaches(&keeps, rows, tokens, ahead));
    assert_eq!(
        run(Rows::Last, 20, 0),
        [(20, true), (20, true), (8, true), (4, true)]
    );
    assert_eq!(
        run(Rows::Last, 20, 5),
        [(20, true), (20, true), (3, false), (0, false)]
    );
    assert_eq!(
        run(Rows::Last, 20, 8),
        [(20, true), (20, false), (0, false), (0, false)]
    );
    assert_eq!(run(Rows::Last, 3, 0), [(3, true); 4]);
    assert_eq!(run(Rows::Each, 20, 0), [(20, true); 4]);
}

/// A router asked early reads the rows of every token through the earlier layer, however few run its own experts, and none
/// where these do not run.
#[test]
fn a_router_asked_early_reads_all_rows_of_the_earlier_layer() {
    let keeps = [Keeps::All, Keeps::All, Keeps::Window(4)];
    let read = |tokens, ahead| {
        let reaches = reaches(&keeps, Rows::Last, tokens, ahead);
        reaches[1].foretells(reaches[2])
    };
    assert_eq!(read(3, 0), Some(3));
    assert_eq!(read(20, 0), Some(20));
    assert_eq!(read(20, 2), None);
    assert_eq!(read(20, 20), None);
}

proptest! {
    /// Where a next-token layer drafts, every pass of a prompt runs all its tokens through every layer and its experts.
    #[test]
    fn a_next_token_layer_reads_every_token_whole(
        keeps in vec(prop_oneof![Just(Keeps::All), (1..9_usize).prop_map(Keeps::Window)], 1..6),
        each in any::<bool>(),
        tokens in 1..12_usize,
        ahead in 0..12_usize,
    ) {
        let whole = Reach { tokens, experts: tokens };
        let pass = reaches(&keeps, Rows::read_after(each, true), tokens, ahead);
        prop_assert_eq!(pass, vec![whole; keeps.len()]);
    }

    /// A layer runs at least the tokens the next one runs, its experts for at least those, and at
    /// most those of the pass; and passes that cut a prompt run through a layer just the tokens one
    /// pass over all of it runs there.
    #[test]
    fn passes_run_what_one_over_the_prompt_runs(
        keeps in vec(prop_oneof![Just(Keeps::All), (1..9_usize).prop_map(Keeps::Window)], 1..6),
        passes in vec(1..12_usize, 1..6),
    ) {
        let prompt: usize = passes.iter().sum();
        let whole = reaches(&keeps, Rows::Last, prompt, 0);
        let mut ran = vec![0; keeps.len()];
        let mut ahead = prompt;
        for &tokens in &passes {
            ahead -= tokens;
            let pass = reaches(&keeps, Rows::Last, tokens, ahead);
            for (layer, reach) in pass.iter().enumerate() {
                let next = pass.get(layer + 1).map_or(0, |next| next.tokens);
                prop_assert!(next <= reach.experts && reach.experts <= reach.tokens);
                prop_assert!(reach.tokens <= tokens);
                ran[layer] += reach.tokens;
            }
        }
        let whole: Vec<usize> = whole.iter().map(|reach| reach.tokens).collect();
        prop_assert_eq!(ran, whole);
    }
}
