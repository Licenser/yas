use super::Cli;
use clap::{CommandFactory, Parser};

/// The options of a run and those of its parts go together.
#[test]
fn the_options_do_not_clash() {
    Cli::command().debug_assert();
}

/// Options behind `--` are those of the models' runs.
#[test]
fn options_for_the_models_stand_last() {
    let cli = Cli::parse_from([
        "blackwell-profile",
        "--model",
        "a",
        "--model",
        "b",
        "--",
        "--slots",
        "2",
    ]);
    assert_eq!(cli.asked.models.len(), 2);
    assert_eq!(cli.asked.options, ["--slots", "2"]);
    assert!(cli.step.is_none());
}
