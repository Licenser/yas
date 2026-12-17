use super::{Behind, Read};
use crate::tokens::TokenId;
use proptest::prelude::*;

/// What a decoder does to a sequence.
#[derive(Clone, Debug)]
enum Step {
    /// The trunk reads these tokens; the first is the token read ahead, where there is one.
    Pass(Vec<u32>),
    /// The trunk takes back its last pass to a token after the first; the share of the way.
    Cut(f64),
    /// The layer reads what it has yet to and this token after it.
    Draft(u32),
    CatchUp,
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        proptest::collection::vec(0_u32..50, 1..10).prop_map(Step::Pass),
        (0.0..1.0).prop_map(Step::Cut),
        (0_u32..50).prop_map(Step::Draft),
        Just(Step::CatchUp),
    ]
}

/// The trunk's tokens and a stamp for the streams after each, new at each pass that writes them.
#[derive(Default)]
struct Trunk {
    tokens: Vec<TokenId>,
    stamps: Vec<u64>,
    next_stamp: u64,
    /// Where the last pass began and what the layer had yet to read then, until the layer reads on.
    last: Option<(usize, Behind)>,
}

/// Checks that `read` pairs each token with the streams after the position before it.
fn check(read: &Read, rows: &[u64], trunk: &Trunk, ahead: Option<TokenId>) {
    for (i, token) in read.tokens.iter().enumerate() {
        let p = read.start + i;
        let before = if p == 0 { 0 } else { trunk.stamps[p - 1] };
        assert_eq!(rows[i], before, "the streams after the position before {p}");
        let want = trunk.tokens.get(p).copied().or(ahead);
        assert_eq!(Some(*token), want, "the token at {p}");
    }
}

proptest! {
    /// Through any passes, cuts and drafts, the layer reads each position once, in order.
    #[test]
    fn the_layer_reads_each_token_with_the_streams_before_it(steps in proptest::collection::vec(step(), 1..60)) {
        let mut behind = Behind::default();
        let mut trunk = Trunk::default();
        let mut rows = vec![0_u64];
        let mut ahead: Option<TokenId> = None;
        let mut read_to = 0;
        for step in steps {
            match step {
                Step::Pass(ids) => {
                    let mut tokens: Vec<TokenId> = ids.into_iter().map(TokenId).collect();
                    if let Some(ahead) = ahead.take() {
                        tokens[0] = ahead;
                    }
                    trunk.last = Some((trunk.tokens.len(), behind.clone()));
                    for &token in &tokens {
                        trunk.next_stamp += 1;
                        trunk.tokens.push(token);
                        trunk.stamps.push(trunk.next_stamp);
                        rows.push(trunk.next_stamp);
                    }
                    behind.passed(&tokens);
                }
                Step::Cut(share) => {
                    let Some((start, before)) = trunk.last.take() else {
                        continue;
                    };
                    let (least, most) = (start + 1, trunk.tokens.len());
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
                    let to = least + ((most - least) as f64 * share) as usize;
                    behind = before;
                    behind.passed(&trunk.tokens[start..to]);
                    trunk.tokens.truncate(to);
                    trunk.stamps.truncate(to);
                    rows.truncate(behind.rows());
                }
                Step::Draft(id) => {
                    if ahead.is_some() {
                        continue;
                    }
                    let token = TokenId(id);
                    let read = behind.read_with(token);
                    prop_assert_eq!(read.start, read_to, "after the last read");
                    prop_assert_eq!(read.tokens.len(), rows.len(), "a row a token");
                    check(&read, &rows, &trunk, Some(token));
                    read_to = read.start + read.tokens.len();
                    rows.clear();
                    ahead = Some(token);
                    trunk.last = None;
                }
                Step::CatchUp => {
                    let read = behind.catch_up();
                    if ahead.is_some() {
                        prop_assert!(read.tokens.is_empty(), "nothing past what it read ahead");
                        continue;
                    }
                    prop_assert_eq!(read.start, read_to, "after the last read");
                    prop_assert_eq!(read.tokens.len() + 1, rows.len(), "a row a token, and the last");
                    check(&read, &rows, &trunk, None);
                    read_to = read.start + read.tokens.len();
                    rows.drain(..rows.len() - 1);
                    trunk.last = None;
                }
            }
            prop_assert_eq!(behind.read(), read_to, "the tokens read");
            prop_assert_eq!(behind.rows(), rows.len(), "the rows kept");
            prop_assert_eq!(behind.tokens(), &trunk.tokens[read_to.min(trunk.tokens.len())..], "the tokens yet to read");
        }
    }
}
