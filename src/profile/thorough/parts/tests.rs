use super::{
    Folder, OWN_AGAIN, Part, QUIET, With, Work, all, last_lines, left_out, profiles, with_own,
    without_paths,
};
use crate::gpu::{Held, OwnKernels};
use crate::model::asked::tests::nothing;
use crate::profile::thorough::measured::Card;
use crate::profile::thorough::{Measuring, Model};
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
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

/// Only cards with kernels of their own are profiled with those that they share, without those of their architecture
/// alone, and every card twice by yas's own.
#[test]
fn each_card_is_profiled_with_the_kernels_it_has() {
    let yas = OwnKernels::default();
    for (architecture, shared) in [
        ("Turing", None),
        ("Ampere", None),
        ("Ada", Some(OwnKernels { ada: false, ..yas })),
        (
            "Blackwell",
            Some(OwnKernels {
                blackwell: false,
                ..yas
            }),
        ),
        ("Rdna3", None),
        (
            "Rdna4",
            Some(OwnKernels {
                rdna4: false,
                ..yas
            }),
        ),
    ] {
        let profiles = profiles(&card(architecture));
        let found = profiles.iter().find_map(|(_, with)| match with {
            With::Shared(kernels) => Some(*kernels),
            _ => None,
        });
        assert_eq!(found, shared, "{architecture}");
        let own = profiles.iter().filter(|(_, with)| *with == With::Own);
        assert_eq!(own.count(), 2, "{architecture}");
    }
}

/// A program without the tests, or without the other sizes that a card has, tells how to build one that has them.
#[test]
fn what_a_build_leaves_out_is_told_with_the_commands_for_all() {
    let tests = [Part {
        about: String::new(),
        file: PathBuf::new(),
        work: Work::Tests("yas-tests".into()),
    }];
    let has_sizes = cfg!(feature = "resized-kernels");
    for (architecture, parts, tests_left, sizes_left) in [
        ("Ampere", &tests[..], false, false),
        ("Ampere", &[], true, false),
        ("Blackwell", &tests, false, !has_sizes),
        ("Blackwell", &[], true, !has_sizes),
    ] {
        let told = left_out(parts, &card(architecture));
        assert_eq!(told.is_some(), tests_left || sizes_left, "{architecture}");
        let Some(told) = told else {
            continue;
        };
        assert_eq!(told.about.contains("tests of single"), tests_left);
        assert_eq!(told.about.contains("other sizes"), sizes_left);
        let with_sizes = told.commands.matches(" --features resized-kernels").count();
        assert_eq!(with_sizes, if architecture == "Blackwell" { 3 } else { 0 });
        assert!(
            told.commands
                .contains(r"sed -n 's/.*Executable.*(\(.*\))$/\1/p'")
        );
    }
}

/// Each part has a file of its own, by which its process finds it, and the settings are held as yas takes them.
#[test]
fn parts_are_found_by_their_files() {
    let model = |path: &str| Model {
        path: path.into(),
        asked: nothing(),
        template: None,
    };
    let asked = Measuring {
        models: vec![model("a"), model("b")],
        output: PathBuf::new(),
        gpu: None,
        tests: None,
        arguments: Vec::new(),
    };
    let card = Card {
        trials: vec!["index_scores_a_token_at_a_time=off".to_owned()],
        ..card("Blackwell")
    };
    let parts = all(&asked, &card);
    let files: BTreeSet<_> = parts.iter().map(|part| &part.file).collect();
    assert_eq!(files.len(), parts.len());
    let held = parts.iter().filter_map(|part| match &part.work {
        Work::Speeds { model, held } => Some((*model, held.as_ref()?.parse::<Held>())),
        _ => None,
    });
    let held: Vec<_> = held.collect();
    assert!(
        matches!(&*held, [(0, Ok(a)), (1, Ok(b))] if a == b),
        "{held:?}"
    );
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
    let folder = Folder::at(&place.path().join("run"), Vec::new()).unwrap();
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
