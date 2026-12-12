use super::Cli;
use clap::Parser;
use clap::error::ErrorKind;

/// An expert bonus is a share from 0 to 1, and is turned down beside a learned profile, whose
/// counts would hold the steered picks.
#[test]
fn an_expert_bonus_is_a_share_given_without_a_learned_profile() {
    let kind = |args: &[&str]| Cli::try_parse_from(args).unwrap_err().kind();
    let high = ["yas", "--expert-bonus", "1.5"];
    assert_eq!(kind(&high), ErrorKind::ValueValidation);
    let learning = [
        "yas",
        "--expert-bonus",
        "0.2",
        "--learned-profile",
        "learned",
    ];
    assert_eq!(kind(&learning), ErrorKind::ArgumentConflict);
}
