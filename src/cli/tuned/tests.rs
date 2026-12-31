use super::{Tuned, forget, path};
use crate::cli::Scissors;
use crate::losses::{Nats, Steered};
use std::fs;

/// What a model was tuned in, with a bonus of `share` where there is one.
fn tuned(share: Option<&str>) -> Tuned {
    Tuned {
        with_scissors: vec![Scissors::F16, Scissors::Experts],
        experts: share.map(|share| Steered {
            bonus: share.parse().unwrap(),
            loss: Nats(0.021),
        }),
    }
}

/// What tuning found is there at the next start, in place of what it found before, until it is forgotten; other models
/// have files of their own.
#[test]
fn what_tuning_found_is_kept_until_it_is_forgotten() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("new");
    let [one, two] = ["one", "two"].map(|name| path(&folder, name));
    assert_eq!(Tuned::read(&one), None);
    for found in [tuned(Some("0.1")), tuned(None), tuned(Some("0.3"))] {
        found.write(&one).unwrap();
        assert_eq!(Tuned::read(&one), Some(found));
    }
    assert_eq!(Tuned::read(&two), None);
    assert!(fs::read_to_string(&one).unwrap().contains("bonus = 0.3\n"));
    assert!(forget(&one).unwrap());
    assert!(!forget(&one).unwrap());
    assert_eq!(Tuned::read(&one), None);
}

/// A file that cannot be read has the model run as if it was not tuned, and stays as it is.
#[test]
fn a_damaged_file_is_left_aside() {
    let dir = tempfile::tempdir().unwrap();
    let path = path(dir.path(), "one");
    for text in [
        "with-scissors = [",
        "with-scissors = [\"glue\"]\n",
        "with-scissors = [\"all\"]\n[experts]\nbonus = 2\nloss = 0\n",
    ] {
        fs::write(&path, text).unwrap();
        assert_eq!(Tuned::read(&path), None, "{text}");
        assert_eq!(fs::read_to_string(&path).unwrap(), text);
    }
}
