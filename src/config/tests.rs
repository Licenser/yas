use super::{ConfigError, of_one_model, parse_with, takes_settings, usual};
use crate::cli::Cli;
use clap::{Arg, CommandFactory};
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::{env, fs};
use tempfile::TempDir;

/// A folder with the settings `text`.
fn settings(text: &str) -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, text).unwrap();
    (dir, path)
}

/// What is asked for by `args`, with the settings at `path`.
fn asked(args: &[&str], path: Option<&Path>) -> Result<String, ConfigError> {
    let args: Vec<_> = args.iter().map(OsString::from).collect();
    parse_with(&args, path.map(Path::to_owned)).map(|cli| format!("{cli:?}"))
}

/// An option of each command that takes settings, with a value as in the settings and as on the command line.
const OPTIONS: [(&str, &str, &str, &str); 33] = [
    ("run", "host", "\"0.0.0.0\"", "0.0.0.0"),
    ("run", "port", "8083", "8083"),
    ("run", "api-key", "\"secret\"", "secret"),
    ("run", "gpu", "[1, \"all\"]", "1,all"),
    ("run", "draft-card", "1", "1"),
    ("run", "slots", "7", "7"),
    ("run", "max-context", "8192", "8192"),
    ("run", "cache-ram", "\"8GB\"", "8GB"),
    ("run", "cache-precision", "\"q8\"", "q8"),
    (
        "run",
        "with-scissors",
        "[\"f16\", \"connections\"]",
        "f16,connections",
    ),
    ("run", "f16-products", "true", "true"),
    ("run", "no-ada", "true", "true"),
    ("run", "no-blackwell", "true", "true"),
    ("run", "no-rdna4", "true", "true"),
    ("run", "fp8-products", "true", "true"),
    (
        "run",
        "hold-settings",
        "[\"split_a_matrix_by_columns=off\", \"delta_net_in_chunks=48\"]",
        "split_a_matrix_by_columns=off,delta_net_in_chunks=48",
    ),
    ("run", "rounded-connections", "true", "true"),
    ("run", "expert-ram", "\"4GiB\"", "4GiB"),
    ("run", "expert-bonus", "0.25", "0.25"),
    ("run", "free-memory", "\"10GiB\"", "10GiB"),
    (
        "run",
        "free-vram",
        "[\"1=300MB\", \"0=1GB\"]",
        "1=300MB,0=1GB",
    ),
    ("run", "full-drafter-precision", "true", "true"),
    ("run", "gui", "\"/gui\"", "/gui"),
    ("run", "log", "\"/log\"", "/log"),
    ("run", "catalog", "{ local = \"/c.toml\" }", "local=/c.toml"),
    ("run", "hub-cache", "\"/hub\"", "/hub"),
    ("tune", "loss-limit", "0.3", "0.3"),
    ("profile", "output", "\"/profile.json\"", "/profile.json"),
    ("profile", "thorough", "true", "true"),
    ("profile", "tests", "\"/tests\"", "/tests"),
    ("profile", "part", "\"/part\"", "/part"),
    ("install", "hub-cache", "\"/hub\"", "/hub"),
    ("discover", "model-folder", "\"/models\"", "/models"),
];

/// Every option but those of one model does the same in the settings as on the command line, which goes first.
#[test]
fn every_general_option_can_be_a_setting() {
    let command = Cli::command();
    let taking = command
        .get_subcommands()
        .filter(|command| takes_settings(command));
    let options = taking.flat_map(|command| command.get_arguments().filter_map(Arg::get_long));
    let general = options.filter(|key| *key != "config" && !of_one_model(key));
    // Only builds for repeated tests have it.
    let general: BTreeSet<_> = general.filter(|key| *key != "shared-weights").collect();
    let tried: BTreeSet<_> = OPTIONS.iter().map(|(_, key, ..)| *key).collect();
    assert_eq!(general, tried);

    for (command, key, value, text) in OPTIONS {
        let setting = if key == "catalog" { "catalogs" } else { key };
        let (_dir, path) = settings(&format!("{setting} = {value}"));
        let plain = ["yas", command, "m"];
        let option = format!("--{key}={text}");
        let given = asked(&["yas", command, "m", &option], None).unwrap();
        assert_eq!(asked(&plain, Some(&path)).unwrap(), given, "{key}");
        assert_ne!(asked(&plain, None).unwrap(), given, "{key}");
    }
    let (_dir, path) = settings("port = 1\ngpu = [0, 1]\nfull-drafter-precision = true");
    let over = [
        "yas",
        "run",
        "--port=2",
        "--gpu=2",
        "--full-drafter-precision=false",
    ];
    assert_eq!(
        asked(&over, Some(&path)).unwrap(),
        asked(&over, None).unwrap()
    );
}

/// All settings are checked whatever is asked for, and what is wrong is told with its file and its key.
#[test]
fn wrong_settings_are_refused() {
    for (text, expected) in [
        ("prot = 1", "no setting `prot`"),
        ("config = \"x\"", "no setting `config`"),
        ("help = true", "no setting `help`"),
        ("drafter = \"d.gguf\"", "`drafter` belongs to one model"),
        ("model = \"m\"", "`model` belongs to one model"),
        ("port = 99999", "`port`: invalid value '99999'"),
        ("port = [1]", "`port`: takes one value"),
        ("port = { a = 1 }", "`port`: takes no table"),
        ("port = \"8083\"", "`port`: takes no string"),
        ("gpu = \"0,1\"", "`gpu`: takes no string"),
        ("gpu = [-1]", "`gpu`: invalid value '-1'"),
        ("api-key = 1", "`api-key`: takes no integer"),
        (
            "cache-precision = \"q9\"",
            "`cache-precision`: invalid value 'q9'",
        ),
        ("slots = 0", "`slots`: invalid value '0'"),
        (
            "free-memory = 10",
            "`free-memory`: invalid value '10' for '--free-memory <SIZE>': the unit is missing",
        ),
        ("catalog = \"c.toml\"", "no setting `catalog`"),
        ("catalogs = \"c.toml\"", "`catalogs`: takes no string"),
        (
            "[catalogs]\nMine = \"c.toml\"",
            "`catalogs`: `Mine` is not a key",
        ),
        ("[catalogs]\n\"a=b\" = \"c.toml\"", "`a=b` is not a key"),
        (
            "[catalogs]\nlocal = 1",
            "`catalogs`: `local` takes no integer",
        ),
        (
            "[catalogs]\nlocal = \"ftp://x/c.toml\"",
            "`ftp://x/c.toml` is no web address",
        ),
        ("port 1", "cannot be read"),
    ] {
        let (_dir, path) = settings(text);
        for args in [["yas", "run", "m"], ["yas", "install", "m"]] {
            let error = asked(&args, Some(&path)).unwrap_err().to_string();
            assert!(error.contains(expected), "{text}: {error}");
            assert!(error.contains("config.toml"), "{text}: {error}");
        }
        assert!(asked(&["yas", "models"], Some(&path)).is_ok(), "takes none");
    }
}

/// A file that is asked for has to be there, and goes in place of the usual one.
#[test]
fn another_file_can_be_named() {
    let (dir, usual) = settings("port = 1");
    let other = dir.path().join("other.toml");
    let named = format!("--config={}", other.display());
    let args = ["yas", "run", &named];
    let absent = asked(&args, Some(&usual)).unwrap_err();
    assert!(matches!(absent, ConfigError::Io { .. }));
    fs::write(&other, "slots = 9").unwrap();
    let found = asked(&args, Some(&usual)).unwrap();
    let given = asked(&["yas", "run", &named, "--slots=9"], None).unwrap();
    assert_eq!(found, given);
    assert!(asked(&["yas", "run"], Some(&dir.path().join("absent.toml"))).is_ok());
}

/// Paths are the same wherever yas is started: from the folder of the settings, or from the user's home.
#[test]
fn paths_go_from_the_settings() {
    let (dir, path) = settings(
        "log = \"yas.jsonl\"\ngui = \"~/gui\"\n\
         [catalogs]\nhome = \"~/c.toml\"\nweb = \"https://x/c.toml\"",
    );
    let log = format!("--log={}", dir.path().join("yas.jsonl").display());
    let gui = format!("--gui={}", env::home_dir().unwrap().join("gui").display());
    let home = format!(
        "--catalog=home={}",
        env::home_dir().unwrap().join("c.toml").display()
    );
    let web = "--catalog=web=https://x/c.toml";
    let given = asked(&["yas", "run", &log, &gui, &home, web], None).unwrap();
    assert_eq!(asked(&["yas", "run"], Some(&path)).unwrap(), given);
}

#[test]
fn settings_are_kept_in_the_users_folder() {
    let at = |named: Option<&str>, home: Option<&str>| {
        usual(named.map(Into::into), home.map(Into::into))
    };
    let own = Some("/home/me/.config/yas/config.toml".into());
    assert_eq!(
        at(Some("/etc/x"), Some("/home/me")),
        Some("/etc/x/yas/config.toml".into())
    );
    assert_eq!(at(None, Some("/home/me")), own);
    assert_eq!(at(Some("x"), Some("/home/me")), own);
    assert_eq!(at(None, None), None);
}

/// The part that yas writes itself sets no option, whatever stands in it.
#[test]
fn what_yas_keeps_of_the_cards_is_no_option() {
    let line = "port = 8083\n";
    let args = ["yas", "run", "model.gguf"];
    let (_dir, plain) = settings(line);
    for part in [
        "[kernels.\"NVIDIA A40\"]\ndriver = \"1\"\n",
        "kernels = 5\n",
    ] {
        let (_dir, path) = settings(&format!("{line}{part}"));
        assert_eq!(
            asked(&args, Some(&path)).unwrap(),
            asked(&args, Some(&plain)).unwrap()
        );
    }
}
