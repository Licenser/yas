use super::{Folder, OWN_AGAIN, QUIET, Work, all, last_lines, profiles, with_own, without_paths};
use crate::Cli;
use crate::measured::Card;
use clap::Parser;
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

proptest! {
    /// Every value is tried once and in order, with yas's own before the first, after the last, and never far away.
    #[test]
    fn own_values_stand_between_the_others(count in 0_usize..60) {
        let held: Vec<String> = (0..count).map(|n| n.to_string()).collect();
        let runs = with_own(&held);
        let tried: Vec<&str> = runs.iter().copied().flatten().collect();
        prop_assert_eq!(tried, held.iter().map(String::as_str).collect::<Vec<_>>());
        prop_assert!(runs.first() == Some(&None) && runs.last() == Some(&None));
        prop_assert!(runs.split(Option::is_none).all(|some| some.len() <= OWN_AGAIN));
    }
}

/// A card that runs the kernels for `architecture`.
fn card(architecture: &str) -> Card {
    let gpu = [("kernels".to_owned(), architecture.into())];
    Card {
        gpu: gpu.into_iter().collect(),
        ..Card::default()
    }
}

/// Only cards with kernels of their own are profiled with those that they share, by the option of their architecture, and
/// every card twice by yas's own.
#[test]
fn each_card_is_profiled_with_the_kernels_it_has() {
    for (architecture, shared) in [
        ("Turing", None),
        ("Ampere", None),
        ("Ada", Some("--no-ada")),
        ("Blackwell", Some("--no-blackwell")),
    ] {
        let profiles = profiles(&card(architecture));
        let options: Vec<_> = profiles.iter().filter_map(|(_, option)| *option).collect();
        assert_eq!(options.first().copied(), shared, "{architecture}");
        let own = profiles.iter().filter(|(_, option)| option.is_none());
        assert_eq!(own.count(), 2, "{architecture}");
    }
}

/// Each part has a file of its own, and the steps' arguments are ones that this program takes.
#[test]
fn parts_are_steps_of_this_program() {
    let Cli { asked, .. } = Cli::parse_from(["blackwell-profile", "--model", "a", "--model", "b"]);
    let card = Card {
        trials: vec!["index_scores_a_token_at_a_time=off".to_owned()],
        ..card("Blackwell")
    };
    let parts = all(&asked, &card);
    let files: BTreeSet<_> = parts.iter().map(|part| &part.file).collect();
    assert_eq!(files.len(), parts.len());
    for part in &parts {
        if let Work::Once(step) = &part.work {
            let program = ["blackwell-profile".into()].into_iter();
            let parsed = Cli::try_parse_from(
                program.chain(step.arguments(part.file.clone(), Path::new("ways"))),
            );
            assert!(parsed.unwrap().step.is_some(), "{}", part.about);
        }
    }
}

#[test]
fn paths_are_left_out() {
    assert_eq!(
        without_paths("cannot open /home/someone/model.gguf: no such file"),
        "cannot open <path> no such file"
    );
    assert_eq!(
        without_paths("panicked at src/gpu.rs:12:3:"),
        "panicked at src/gpu.rs:12:3:"
    );
    assert_eq!(
        last_lines("a\n\nb\nc\nd\ne\nf /x\n"),
        "b\nc\nd\ne\nf <path>"
    );
}

/// A program that fails is told with what it printed last, and one that prints nothing is ended.
#[test]
fn programs_that_fail_or_hang_are_ended() {
    let place = tempfile::tempdir().unwrap();
    let folder = Folder::at(&place.path().join("run")).unwrap();
    let run = |script: &str, quiet| {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        folder
            .watch(&mut command, None, Path::new("file"), quiet)
            .unwrap()
    };
    assert_eq!(run("echo fine", QUIET), Ok(()));
    let why = run("echo it broke >&2; exit 3", QUIET).unwrap_err();
    assert!(why.contains('3') && why.ends_with("it broke"), "{why}");
    let why = run("exec sleep 60", Duration::from_millis(200)).unwrap_err();
    assert!(why.starts_with("it told nothing"), "{why}");
}
