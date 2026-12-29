use super::{About, AskedLora, Entry, Family, Installed, InstalledError, LoraEntry, ModelName};
use crate::lora::Source;
use serde::de::IgnoredAny;
use std::fs;
use std::path::Path;

fn name(text: &str) -> ModelName {
    text.parse().unwrap()
}

/// An entry with a file for every option, none of them there.
fn whole(root: &Path) -> Entry {
    Entry {
        model: root.join("m-00001-of-00002.gguf"),
        family: Some("Large M".parse().unwrap()),
        about: About {
            bytes: Some(7),
            ..About::default()
        },
        drafter: Some(root.join("d.gguf")),
        own_drafts: IgnoredAny,
        tables: vec![root.join("t1.gguf"), root.join("t2.gguf")],
        lora: vec![Source {
            path: root.join("l.gguf"),
            scale: 0.5,
        }],
        chat_template: Some(root.join("c.jinja")),
        mmproj: Some(root.join("e.gguf")),
    }
}

#[test]
fn a_model_is_found_as_it_was_added_until_it_is_removed() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().join("yas"));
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
    assert!(matches!(gone, Err(InstalledError::Absent(_))));
}

/// A file written by hand needs only the model, its paths go from the folder, and a key that is no option's is
/// told.
#[test]
fn a_model_may_be_written_by_hand() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let folder = dir.path().join("models");
    fs::create_dir(&folder).unwrap();
    let write = |text: &str| fs::write(installed.path(&name("mine")), text).unwrap();
    write("# the small one\nmodel = \"m.gguf\"\n[[lora]]\npath = \"l.gguf\"\nscale = 2\n");
    let found = installed.find(&name("mine")).unwrap().unwrap();
    assert_eq!(found.model, folder.join("m.gguf"));
    let lora = &found.lora[0];
    assert_eq!((&lora.path, lora.scale), (&folder.join("l.gguf"), 2.0));
    write("model = \"m.gguf\"\ndraftr = \"d.gguf\"\n");
    let error = installed.find(&name("mine")).unwrap_err().to_string();
    assert!(error.contains("draftr"), "{error}");
}

/// A file of yas 0.3.7 that has its model draft with the model's own layer loads as one that does not say so, and what is
/// written of it does not either.
#[test]
fn a_file_may_ask_for_own_drafts() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    fs::create_dir(dir.path().join("models")).unwrap();
    let find = |more: &str| {
        let text = format!("model = \"/m.gguf\"\n{more}");
        fs::write(installed.path(&name("mine")), text).unwrap();
        installed.find(&name("mine")).unwrap().unwrap()
    };
    let (asking, plain) = (find("own-drafts = true\n"), find(""));
    assert_eq!(asking, plain);
    let path = installed.add(&name("new"), asking).unwrap();
    assert!(!fs::read_to_string(path).unwrap().contains("own-drafts"));
}

/// A model that gets a drafter and an image encoder keeps the rest of its file as it was written, but for what is told
/// beside its bytes.
#[test]
fn a_file_written_by_hand_stays_so_when_completed() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    fs::create_dir(dir.path().join("models")).unwrap();
    let path = installed.path(&name("mine"));
    for (about, after) in [
        ("", ""),
        (
            "[about] # by me\nbytes = 7\n",
            "[about] # by me\nbytes = 9\nbits-per-weight = 4.25\n",
        ),
        (
            "[about]\nlicense = \"MIT\"\n",
            "[about]\nlicense = \"MIT\"\n",
        ),
    ] {
        let mine = "# the small one\nmodel = \"m.gguf\" # beside this\n";
        fs::write(&path, format!("{mine}{about}")).unwrap();
        let mut entry = installed.find(&name("mine")).unwrap().unwrap();
        entry.drafter = Some("/d.gguf".into());
        entry.mmproj = Some("/i.gguf".into());
        entry.about.bytes = Some(9);
        entry.about.bits_per_weight = Some(serde_json::from_str("4.25").unwrap());
        installed.complete(&name("mine"), entry).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let given = "drafter = \"/d.gguf\"\nmmproj = \"/i.gguf\"\n";
        assert_eq!(text, format!("{mine}{given}{after}"));
    }
}

/// A model gets a family where its file names none, and keeps the one that is there.
#[test]
fn a_file_written_by_hand_keeps_its_family() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    fs::create_dir(dir.path().join("models")).unwrap();
    let path = installed.path(&name("mine"));
    for (family, after) in [
        ("", "family = \"M\"\n"),
        ("family = \"N\" # mine\n", "family = \"N\" # mine\n"),
    ] {
        let model = "model = \"m.gguf\"\n";
        fs::write(&path, format!("{model}{family}")).unwrap();
        let mut entry = installed.find(&name("mine")).unwrap().unwrap();
        entry.family = Some("M".parse().unwrap());
        installed.complete(&name("mine"), entry).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text, format!("{model}{after}"));
    }
}

/// A LoRA is listed apart from the models, but shares their names, so that a name is of one thing alone.
#[test]
fn a_lora_and_a_model_never_share_a_name() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let lora = LoraEntry {
        lora: "/l.gguf".into(),
        scale: 0.5,
        family: "m".parse().unwrap(),
    };
    installed.add(&name("m"), whole(dir.path())).unwrap();
    installed.add_lora(&name("l"), lora.clone()).unwrap();
    let there = [
        installed.add_lora(&name("m"), lora.clone()),
        installed.add(&name("l"), whole(dir.path())),
    ];
    assert!((there.iter()).all(|added| matches!(added, Err(InstalledError::There(_)))));
    assert_eq!(installed.names().unwrap(), [name("m")]);
    assert_eq!(installed.lora_names().unwrap(), [name("l")]);
    assert_eq!(installed.find_lora(&name("l")).unwrap(), Some(lora));
    installed.remove(&name("l")).unwrap();
    assert_eq!(installed.lora_names().unwrap(), []);
    assert_eq!(installed.names().unwrap(), [name("m")]);
}

/// A LoRA written by hand applies once over unless it says otherwise, its scale gives way to the asked one, and it goes only with its family; what is no name is a file.
#[test]
fn a_lora_is_asked_for_by_name_or_file() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    fs::create_dir(dir.path().join("loras")).unwrap();
    let write = |scale: &str| {
        let text = format!("lora = \"l.gguf\"\nfamily = \"m\"\n{scale}");
        fs::write(installed.lora_path(&name("pi")), text).unwrap();
    };
    let ask = |path: &str, scale, model: Option<&str>| {
        installed.lora(path.as_ref(), scale, model.map(name).as_ref())
    };
    let file = |scale| Source {
        path: dir.path().join("loras/l.gguf"),
        scale,
    };
    write("");
    assert_eq!(ask("pi", None, Some("m")).unwrap(), file(1.0));
    write("scale = 0.5");
    assert_eq!(ask("pi", None, None).unwrap(), file(0.5));
    assert_eq!(ask("pi", Some(3.0), None).unwrap(), file(3.0));
    let client = |scale, model: &str| {
        let id = name("pi");
        installed.asked_lora(&AskedLora { id, scale }, &name(model))
    };
    assert_eq!(client(None, "m").unwrap(), file(0.5));
    assert_eq!(client(Some(3.0), "m").unwrap(), file(3.0));
    let other = client(None, "n");
    assert!(matches!(other, Err(InstalledError::NotFor { .. })));
    let other = ask("pi", None, Some("n"));
    assert!(matches!(other, Err(InstalledError::NotFor { .. })));
    let unknown = ask("tau", None, Some("m"));
    assert!(matches!(unknown, Err(InstalledError::UnknownLora(_))));
    let given = ask("/x.gguf", Some(2.0), Some("n")).unwrap();
    assert_eq!(
        (given.path.as_path(), given.scale),
        (Path::new("/x.gguf"), 2.0)
    );
}

/// The versions of a family share its LoRAs, and a model without a family is one of its own.
#[test]
fn a_lora_goes_with_every_version_of_its_family() {
    let dir = tempfile::tempdir().unwrap();
    let installed = Installed(dir.path().to_owned());
    let family = |text: &str| text.parse::<Family>().unwrap();
    for (model, its) in [
        ("small", Some("Qwen4 35B")),
        ("large", Some("Qwen4 35B")),
        ("other", None),
    ] {
        let entry = Entry {
            model: "/m.gguf".into(),
            family: its.map(family),
            ..Entry::default()
        };
        installed.add(&name(model), entry).unwrap();
    }
    let lora = LoraEntry {
        lora: "/l.gguf".into(),
        scale: 1.0,
        family: family("Qwen4 35B"),
    };
    installed.add_lora(&name("pi"), lora).unwrap();
    let goes = |model| installed.lora("pi".as_ref(), None, Some(&name(model)));
    assert!(goes("small").is_ok() && goes("large").is_ok());
    assert!(matches!(goes("other"), Err(InstalledError::NotFor { .. })));
    let spelt = |text| installed.family(&family(text)).unwrap();
    assert_eq!(spelt("qwen4 35b"), Some(family("Qwen4 35B")));
    assert_eq!(spelt("other"), Some(family("other")));
    assert_eq!(spelt("Qwen4"), None);
    for text in ["", " ", "a,b"] {
        assert!(text.parse::<Family>().is_err(), "{text:?}");
    }
}

/// A version is what is left of the file's name without its family's and its part's number, and never nothing.
#[test]
fn a_version_is_what_sets_a_file_apart() {
    let cases = [
        (
            "Qwen3.8 Flash Next",
            "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003",
            "UD-IQ2_XS",
        ),
        ("qwen4 35b a3b", "Qwen4-35B-A3B-UD-Q4_K_XL", "UD-Q4_K_XL"),
        (
            "Mistral 5 Nano",
            "NemoChonk-Nano-Compact",
            "NemoChonk-Nano-Compact",
        ),
        ("Qwen4", "Qwen4", "Qwen4"),
        ("Qwen4", "Qwen4-out-of-7", "out-of-7"),
    ];
    for (family, file, version) in cases {
        let family: Family = family.parse().unwrap();
        let path = Path::new("/models").join(format!("{file}.gguf"));
        assert_eq!(family.version(&path).as_deref(), Some(version), "{file}");
    }
}

#[test]
fn files_that_are_not_there_are_named() {
    let dir = tempfile::tempdir().unwrap();
    let entry = whole(dir.path());
    assert_eq!(entry.missing().len(), 7);
    fs::write(&entry.model, "").unwrap();
    fs::write(&entry.lora[0].path, "").unwrap();
    let missing = entry.missing();
    assert_eq!(missing.len(), 5);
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
