use super::{Costs, Link, Loose, Rate, Rows};
use crate::experts::ExpertId;
use crate::gpu::Bytes;
use crate::timings::count;
use proptest::collection::vec;
use proptest::prelude::*;

/// The costs where the host goes over a byte in `host` seconds and the link copies one in `link`.
fn timed(link: f64, host: f64) -> Costs {
    let rate = |seconds: f64| {
        let mut rate = Rate::default();
        (0..3).for_each(|_| rate.push(seconds));
        rate
    };
    let link = Link {
        rate: rate(link),
        ..Link::default()
    };
    Costs::of(&link, &rate(host))
}

/// The experts picked by as many tokens as `drawn` says, of so many bytes.
fn loose(drawn: &[(usize, usize)]) -> Vec<Loose> {
    let expert = |(id, &(tokens, bytes)): (usize, &(usize, usize))| Loose {
        id: ExpertId(id),
        tokens,
        bytes: Bytes(bytes),
    };
    drawn.iter().enumerate().map(expert).collect()
}

/// The seconds a layer takes for `loose`, of which the card gets those `there` says.
fn seconds(
    loose: &[Loose],
    (link, host): (f64, f64),
    rows: Rows,
    there: impl Fn(&Loose) -> bool,
) -> f64 {
    let (here, left): (Vec<&Loose>, Vec<&Loose>) = loose.iter().partition(|expert| there(expert));
    let copies: f64 = here.iter().map(|expert| count(expert.bytes.0) * link).sum();
    let run: f64 = left.iter().map(|expert| expert.gone_over() * host).sum();
    let picks: usize = left.iter().map(|expert| expert.tokens).sum();
    let tokens = if rows.anyway {
        rows.tokens
    } else {
        rows.tokens.min(picks)
    };
    let rows = count(tokens * rows.row.0) * link;
    copies.max(rows + run) + rows
}

proptest! {
    /// Whatever the link and the host take, no fixed number of tokens from which experts are copied
    /// would end the layer sooner, nor would copying all of them, but by having the link copy what the
    /// host runs sooner.
    #[test]
    fn no_fixed_number_of_tokens_shares_the_experts_better(
        drawn in vec((1_usize..200, 1_usize..1 << 24), 0..60),
        link in 1e-12_f64..1e-8,
        host in 1e-12_f64..1e-8,
        tokens in 1_usize..4096,
        row in 1_usize..1 << 16,
        anyway: bool,
        least in 1_usize..200,
    ) {
        let experts = loose(&drawn);
        let rows = Rows { tokens, row: Bytes(row), anyway };
        let copied = timed(link, host).copied(&experts, rows);
        let takes = |there: &dyn Fn(&Loose) -> bool| seconds(&experts, (link, host), rows, there);
        let found = takes(&|expert| copied.contains(&expert.id));
        let near = 1.0 + 1e-9;
        prop_assert!(found <= takes(&|_| true) * near);
        prop_assert!(found <= takes(&|_| false) * near);
        let sooner = |expert: &Loose| expert.gone_over() * host <= count(expert.bytes.0) * link;
        if !experts.iter().any(|expert| expert.tokens >= least && sooner(expert)) {
            prop_assert!(found <= takes(&|expert| expert.tokens >= least) * near);
        }
    }
}

/// Until the link and the host were timed, an expert that many tokens picked is copied and one that a
/// single token picked is not.
#[test]
fn an_expert_of_many_tokens_is_copied_before_anything_was_timed() {
    let costs = Costs::of(&Link::default(), &Rate::default());
    let rows = Rows {
        tokens: 64,
        row: Bytes(1 << 14),
        anyway: false,
    };
    let copied = costs.copied(&loose(&[(1, 1 << 23), (40, 1 << 23), (1, 1 << 23)]), rows);
    assert_eq!(copied, [ExpertId(1)]);
}
