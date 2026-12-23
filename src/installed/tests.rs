use super::{Entry, Installed, InstalledError, ModelName};
use std::fs;
use std::path::Path;

fn name(text: &str) -> ModelName {
    text.parse().unwrap()
}

/// An entry with a file for every option, none of them there.
fn whole(root: &Path) -> Entry {
    Entry {
        model: root.join("m-00001-of-00002.gguf"),
        drafter: Some(root.join("d.gguf")),
        own_drafts: false,
        tables: vec![root.join("t1.gguf"), root.join("t2.gguf")],
        lora: vec![
            format!("{}:0.5", root.join("l.gguf").display())
                .parse()
                .unwrap(),
        ],
        chat_template: Some(root.join("c.jinja")),
    }
}

#[test]
fn a_model_is_found_as_it_was_added_until_it_is_removed() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().join("yas/models"));
    assert_eq!(installed.names().unwrap(), []);
    let entry = whole(Path::new("/models"));
    let path = installed.add(&name("b.1"), entry.clone()).unwrap();
    installed.add(&name("a"), entry.clone()).unwrap();
    assert_eq!(installed.names().unwrap(), [name("a"), name("b.1")]);
    assert_eq!(installed.find(&name("b.1")).unwrap(), Some(entry.clone()));

    fs::write(&path, fs::read_to_string(&path).unwrap() + "# mine\n").unwrap();
    let again = installed.add(&name("b.1"), entry);
    assert!(matches!(again, Err(InstalledError::There(_))));
    assert!(fs::read_to_string(&path).unwrap().ends_with("# mine\n"));

    installed.remove(&name("b.1")).unwrap();
    assert_eq!(installed.find(&name("b.1")).unwrap(), None);
    let gone = installed.remove(&name("b.1"));
    assert!(matches!(gone, Err(InstalledError::Unknown(_))));
}

/// A file written by hand needs only the model, its paths go from the folder, and a key that is no option's is
/// told.
#[test]
fn a_model_may_be_written_by_hand() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let write = |text: &str| fs::write(installed.path(&name("mine")), text).unwrap();
    write("# the small one\nmodel = \"m.gguf\"\nown-drafts = true\nlora = [\"l.gguf:2\"]\n");
    let found = installed.find(&name("mine")).unwrap().unwrap();
    assert_eq!(found.model, dir.path().join("m.gguf"));
    assert!(found.own_drafts);
    let lora = &found.lora[0];
    assert_eq!((&lora.path, lora.scale), (&dir.path().join("l.gguf"), 2.0));
    write("model = \"m.gguf\"\ndraftr = \"d.gguf\"\n");
    let error = installed.find(&name("mine")).unwrap_err().to_string();
    assert!(error.contains("draftr"), "{error}");
}

#[test]
fn files_that_are_not_there_are_named() {
    let dir = tempfile::tempdir().unwrap();
    let entry = whole(dir.path());
    assert_eq!(entry.missing().len(), 6);
    fs::write(&entry.model, "").unwrap();
    fs::write(&entry.lora[0].path, "").unwrap();
    let missing = entry.missing();
    assert_eq!(missing.len(), 4);
    assert!(!missing.contains(&entry.model));
}

/// No name leads out of the folder or reads as an option.
#[test]
fn names_are_plain() {
    for text in ["qwen4", "ds4.1-flash", "Nano_95B"] {
        assert_eq!(name(text).to_string(), text);
    }
    for text in ["", ".", "..", "../a", "a/b", "-a", ".a", "a b"] {
        assert!(text.parse::<ModelName>().is_err(), "{text:?}");
    }
}
