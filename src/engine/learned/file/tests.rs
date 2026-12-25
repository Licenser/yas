use super::{Counted, File, FileError, name};
use crate::experts::profile::Profile;
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

/// Two layers of two experts, drafted for by `drafter` with one layer.
fn counted(drafter: Option<&str>) -> Counted {
    Counted {
        model: "model".into(),
        layers: 2,
        experts: 2,
        drafter: drafter.map(|name| (name.into(), 1)),
    }
}

fn profile(rows: &[[u32; 2]]) -> Profile {
    Profile::of_rows(2, rows.iter().map(<[u32; 2]>::as_slice))
}

/// The model's picks outlast a change of its drafter, and each drafter finds its own again.
#[test]
fn each_drafter_has_its_own_picks_beside_the_models() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("yas/profiles");
    let open = |drafter| File::open(&folder, counted(drafter)).unwrap();
    let (mut file, found) = open(Some("a"));
    assert_eq!(found, None);
    file.write(&profile(&[[1, 2], [3, 4], [5, 6]])).unwrap();
    assert_eq!(open(None).1, Some(profile(&[[1, 2], [3, 4]])));

    let (mut file, found) = open(Some("b"));
    assert_eq!(found, Some(profile(&[[1, 2], [3, 4]])));
    file.write(&profile(&[[2, 2], [3, 4], [7, 8]])).unwrap();
    assert_eq!(open(Some("a")).1, Some(profile(&[[2, 2], [3, 4], [5, 6]])));
    assert_eq!(open(Some("b")).1, Some(profile(&[[2, 2], [3, 4], [7, 8]])));
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
}

/// A file that cannot be used is told from one that is not there.
#[test]
fn a_file_of_no_use_says_why() {
    let dir = tempfile::tempdir().unwrap();
    let (mut file, _) = File::open(dir.path(), counted(None)).unwrap();
    file.write(&profile(&[[1, 2], [3, 4]])).unwrap();
    let path = file.path().to_owned();
    let why = |text: String| {
        fs::write(&path, text).unwrap();
        File::open(dir.path(), counted(None)).err().unwrap()
    };
    assert!(matches!(why("{\"picks\"".into()), FileError::Damaged(_)));
    let newer = json!({"picks": {"version": 2, "hot": []}});
    assert!(matches!(why(newer.to_string()), FileError::Version));
    let other = json!({"picks": {"version": 1, "model": [[1, 2]], "drafters": {}}});
    assert!(matches!(why(other.to_string()), FileError::Shape));
}

/// What another version of yas keeps in the file stays in it.
#[test]
fn sections_yas_does_not_know_are_kept() {
    let dir = tempfile::tempdir().unwrap();
    let (mut file, _) = File::open(dir.path(), counted(None)).unwrap();
    let other = json!({"version": 7, "held": [1.5]});
    fs::write(file.path(), json!({"other": other}).to_string()).unwrap();
    let found;
    (file, found) = File::open(dir.path(), counted(None)).unwrap();
    assert_eq!(found, None);
    file.write(&profile(&[[1, 2], [3, 4]])).unwrap();
    let written: Value = serde_json::from_slice(&fs::read(file.path()).unwrap()).unwrap();
    assert_eq!(written["other"], other);
}

proptest! {
    /// A profile is read as it was written, layers it does not reach without picks.
    #[test]
    fn a_profile_is_read_as_written(rows in vec(any::<[u32; 2]>(), 0..=3)) {
        let dir = tempfile::tempdir().unwrap();
        let (mut file, _) = File::open(dir.path(), counted(Some("a"))).unwrap();
        file.write(&profile(&rows)).unwrap();
        let mut whole = rows;
        whole.resize(3, [0, 0]);
        let (_, found) = File::open(dir.path(), counted(Some("a"))).unwrap();
        prop_assert_eq!(found, Some(profile(&whole)));
    }
}

#[test]
fn a_model_is_named_by_its_file_whichever_shard_it_is() {
    for (path, expected) in [
        ("a/V4.1-IQ2_XXS-00001-of-00007.gguf", "V4.1-IQ2_XXS"),
        ("Nano-Compact.strata", "Nano-Compact"),
        ("best-of-2.gguf", "best-of-2"),
        ("one-of-many.gguf", "one-of-many"),
    ] {
        assert_eq!(name(Path::new(path)), expected);
    }
}

/// A file that its owner alone may read, as settings with a key are, stays so.
#[test]
#[cfg(unix)]
fn a_replaced_file_keeps_who_may_read_it() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "before").unwrap();
    for mode in [0o600, 0o640] {
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
        super::replace(&path, b"after").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"after");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            mode
        );
    }
}
