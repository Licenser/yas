use super::{Cli, data_folder};
use crate::attention::kept::Precision;
use crate::gpu::Bytes;
use crate::model::asked::DraftSource;
use clap::Parser;
use clap::error::ErrorKind;

#[test]
fn an_expert_bonus_is_a_share() {
    let high = ["yas", "--expert-bonus", "1.5"];
    let kind = Cli::try_parse_from(high).unwrap_err().kind();
    assert_eq!(kind, ErrorKind::ValueValidation);
}

/// Data goes where the user's applications keep theirs, by a path that does not depend on where yas starts.
#[test]
fn data_is_kept_in_the_users_folder() {
    let folder = |named: Option<&str>, home: Option<&str>| {
        data_folder(named.map(Into::into), home.map(Into::into))
    };
    let own = Some("/home/me/.local/share/yas".into());
    assert_eq!(
        folder(Some("/data"), Some("/home/me")),
        Some("/data/yas".into())
    );
    assert_eq!(folder(None, Some("/home/me")), own);
    assert_eq!(folder(Some("data"), Some("/home/me")), own);
    assert_eq!(folder(None, Some("")), None);
    assert_eq!(folder(None, None), None);
}

/// A server drafts with the model's own next-token layer only when asked, and never beside a drafter, whose
/// drafts a step would read in their place.
#[test]
fn own_drafts_are_asked_for_and_stand_without_a_drafter() {
    let from = |args: &[&str]| {
        let drafts = Cli::try_parse_from(args).unwrap().asked().drafts;
        drafts.map(|drafts| drafts.from)
    };
    assert_eq!(from(&["yas"]), None);
    assert_eq!(from(&["yas", "--own-drafts"]), Some(DraftSource::Own));
    let file = DraftSource::File("d.gguf".into());
    assert_eq!(from(&["yas", "--drafter", "d.gguf"]), Some(file));
    let both = ["yas", "--own-drafts", "--drafter", "d.gguf"];
    let kind = Cli::try_parse_from(both).unwrap_err().kind();
    assert_eq!(kind, ErrorKind::ArgumentConflict);
}

/// The network that drafts, whichever it is, keeps its file's precision only when asked, and the option is
/// turned down where nothing drafts.
#[test]
fn a_drafter_keeps_its_precision_when_asked() {
    let full = |args: &[&str]| Cli::try_parse_from(args).map(|cli| cli.asked().drafts);
    let option = "--full-drafter-precision";
    for source in [&["--own-drafts"][..], &["--drafter", "d.gguf"]] {
        let plain = [&["yas"], source].concat();
        assert!(!full(&plain).unwrap().unwrap().full_precision);
        let asked = [&plain[..], &[option]].concat();
        assert!(full(&asked).unwrap().unwrap().full_precision);
    }
    let kind = full(&["yas", option]).unwrap_err().kind();
    assert_eq!(kind, ErrorKind::MissingRequiredArgument);
}

/// Memory is given in the option's unit; more than can be addressed is turned down.
#[test]
fn memory_is_given_in_units() {
    let asked = |args: &[&str]| Cli::try_parse_from(args).map(|cli| cli.asked());
    let saved = |args: &[&str]| asked(args).map(|asked| asked.cache_ram);
    assert_eq!(saved(&["yas"]).unwrap(), None);
    let three = saved(&["yas", "--cache-ram", "3"]).unwrap();
    assert_eq!(three, Some(Bytes::mib(3)));
    let ram = |args: &[&str]| asked(args).unwrap().expert_ram;
    assert_eq!(ram(&["yas"]), None);
    assert_eq!(ram(&["yas", "--expert-ram", "32"]), Some(Bytes::gib(32)));
    let free = |args: &[&str]| asked(args).unwrap().free_memory;
    assert_eq!(free(&["yas"]), None);
    assert_eq!(free(&["yas", "--free-memory", "5"]), Some(Bytes::gib(5)));
    for (option, most) in [
        ("--cache-ram", usize::MAX >> 20),
        ("--expert-ram", usize::MAX >> 30),
        ("--free-memory", usize::MAX >> 30),
    ] {
        assert!(saved(&["yas", option, &most.to_string()]).is_ok());
        let error = saved(&["yas", option, &(most + 1).to_string()]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ValueValidation);
    }
}

/// Keys and values are kept as the model does by default unless a precision is named.
#[test]
fn a_cache_precision_is_named() {
    let asked = |args: &[&str]| Cli::try_parse_from(args).map(|cli| cli.asked().cache_precision);
    assert_eq!(asked(&["yas"]).unwrap(), None);
    let named = |name| asked(&["yas", "--cache-precision", name]);
    assert_eq!(named("f16").unwrap(), Some(Precision::Halves));
    assert_eq!(named("q8").unwrap(), Some(Precision::Bytes));
    assert_eq!(named("q4").unwrap_err().kind(), ErrorKind::InvalidValue);
}

/// LoRAs are given by file, each with a scale or applied once, and several at a time.
#[test]
fn loras_are_files_with_scales() {
    let asked = |args: &[&str]| -> Vec<(String, f32)> {
        let loras = Cli::try_parse_from(args).unwrap().asked().loras;
        let each = loras
            .iter()
            .map(|lora| (lora.path.display().to_string(), lora.scale));
        each.collect()
    };
    assert_eq!(asked(&["yas"]), []);
    let two = [("a.gguf".to_owned(), 1.0), ("b.gguf".to_owned(), 0.5)];
    assert_eq!(asked(&["yas", "--lora", "a.gguf,b.gguf:0.5"]), two);
    assert_eq!(
        asked(&["yas", "--lora", "a.gguf", "--lora", "b.gguf:0.5"]),
        two
    );
}

/// Shared weights are named by where `share-weights` says they are.
#[cfg(feature = "share-weights")]
#[test]
fn shared_weights_are_named_by_their_path() {
    let asked = |args: &[&str]| Cli::try_parse_from(args).unwrap().asked().shared_weights;
    let given = asked(&["yas", "--shared-weights", "/proc/7/fd/3"]);
    assert_eq!(given, Some("/proc/7/fd/3".into()));
}
