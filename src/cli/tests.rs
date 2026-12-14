use super::Cli;
use crate::deepseek41::model::draft::{Limits, Verify};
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

/// A server with a drafter reads its drafts by `gated:2:0.3` unless it is given another rule.
#[test]
fn a_drafter_reads_by_the_gated_rule_unless_given_another() {
    let read = |args: &[&str]| Cli::try_parse_from(args).unwrap().drafts();
    let gated = Verify::Gated {
        least: 2.0,
        sure: 0.3,
    };
    assert_eq!(read(&["yas", "--drafter", "d.gguf"]), gated);
    let named = |rule| read(&["yas", "--drafter", "d.gguf", "--drafts", rule]);
    assert_eq!(named("fixed:3"), Verify::Fixed(3));
    assert_eq!(named("sure:0.5"), Verify::Sure(0.5));
    let gated = Verify::Gated {
        least: 1.5,
        sure: 0.2,
    };
    assert_eq!(named("gated:1.5:0.2"), gated);
}

/// A rule is turned down without a drafter, and one of none of the forms with the forms named.
#[test]
fn a_rule_needs_a_drafter_and_one_of_the_forms() {
    let alone = Cli::try_parse_from(["yas", "--drafts", "fixed:3"]).unwrap_err();
    assert_eq!(alone.kind(), ErrorKind::MissingRequiredArgument);
    let often = ["yas", "--drafter", "d.gguf", "--drafts", "often"];
    let unknown = Cli::try_parse_from(often).unwrap_err();
    assert_eq!(unknown.kind(), ErrorKind::ValueValidation);
    let told = unknown.to_string();
    for form in [
        "fixed:<drafts>",
        "sure:<chance from 0 to 1>",
        "gated:<drafts kept>:<chance>",
    ] {
        assert!(told.contains(form), "{told}");
    }
}

/// A server with a drafter reads the limits that rest it when they are given, and none else; the
/// limits are turned down without a drafter, and limits that do not parse are turned down.
#[test]
fn drafter_out_reads_its_limits_beside_a_drafter() {
    let out = |args: &[&str]| Cli::try_parse_from(args).map(|cli| cli.drafter_out());
    let limits: Limits = "3:256:4096".parse().unwrap();
    let drafter = ["yas", "--drafter", "d.gguf"];
    assert_eq!(out(&drafter).unwrap(), None);
    let given = [&drafter[..], &["--drafter-out", "3:256:4096"]].concat();
    assert_eq!(out(&given).unwrap(), Some(limits));
    let alone = out(&["yas", "--drafter-out", "3:256:4096"]).unwrap_err();
    assert_eq!(alone.kind(), ErrorKind::MissingRequiredArgument);
    let short = [&drafter[..], &["--drafter-out", "3:256"]].concat();
    assert_eq!(out(&short).unwrap_err().kind(), ErrorKind::ValueValidation);
}
