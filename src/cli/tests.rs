use super::Cli;
use crate::deepseek41::model::draft::{Limits, Verify};
use crate::gpu::Bytes;
use crate::payoff::Rule;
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

/// A server with a drafter names no rule unless it is given one: which is the default hangs on the
/// model and on whether a failing drafter is to rest.
#[test]
fn a_drafter_reads_by_the_default_rule_unless_given_another() {
    let read = |args: &[&str]| Cli::try_parse_from(args).unwrap().drafts();
    assert_eq!(read(&["yas", "--drafter", "d.gguf"]), None);
    let named = |rule| read(&["yas", "--drafter", "d.gguf", "--drafts", rule]).unwrap();
    assert_eq!(named("tuned"), Rule::Tuned);
    assert_eq!(named("fixed:3"), Rule::Set(Verify::Fixed(3)));
    assert_eq!(named("sure:0.5"), Rule::Set(Verify::Sure(0.5)));
    let gated = Rule::Set(Verify::Gated {
        least: 1.5,
        sure: 0.2,
    });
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

/// A server drafts with the model's own next-token layer only when asked, by the tuned rule unless
/// given another, and never beside a drafter, whose drafts a step would read in their place.
#[test]
fn own_drafts_are_asked_for_by_a_rule_and_stand_without_a_drafter() {
    let own = |args: &[&str]| Cli::try_parse_from(args).unwrap().own_drafts();
    assert_eq!(own(&["yas"]), None);
    assert_eq!(own(&["yas", "--own-drafts"]), Some(Rule::Tuned));
    let gated = Rule::Set(Verify::Gated {
        least: 0.5,
        sure: 0.2,
    });
    assert_eq!(own(&["yas", "--own-drafts=gated:0.5:0.2"]), Some(gated));
    let both = ["yas", "--own-drafts", "--drafter", "d.gguf"];
    let kind = Cli::try_parse_from(both).unwrap_err().kind();
    assert_eq!(kind, ErrorKind::ArgumentConflict);
    let often = Cli::try_parse_from(["yas", "--own-drafts=often"]).unwrap_err();
    assert_eq!(often.kind(), ErrorKind::ValueValidation);
}

/// Experts trade places by default where a profile tells which are cold; a value given counts.
#[test]
fn experts_trade_places_by_default_with_an_expert_profile() {
    let ram = |args: &[&str]| Cli::try_parse_from(args).unwrap().expert_ram();
    assert_eq!(ram(&["yas"]), Bytes(0));
    assert_eq!(ram(&["yas", "--expert-profile", "p"]), Bytes::gib(1));
    let given = |gib| ram(&["yas", "--expert-profile", "p", "--expert-ram", gib]);
    assert_eq!(given("0"), Bytes(0));
    assert_eq!(given("32"), Bytes::gib(32));
}

/// Memory is given in the option's unit; more than can be addressed is turned down.
#[test]
fn memory_is_given_in_units() {
    let saved = |args: &[&str]| Cli::try_parse_from(args).map(|cli| cli.cache_ram());
    assert_eq!(saved(&["yas"]).unwrap(), Bytes::gib(8));
    assert_eq!(saved(&["yas", "--cache-ram", "3"]).unwrap(), Bytes::mib(3));
    for (option, most) in [
        ("--cache-ram", usize::MAX >> 20),
        ("--expert-ram", usize::MAX >> 30),
    ] {
        assert!(saved(&["yas", option, &most.to_string()]).is_ok());
        let error = saved(&["yas", option, &(most + 1).to_string()]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ValueValidation);
    }
}
