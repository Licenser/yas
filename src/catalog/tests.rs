use super::{Catalog, CatalogError, Fault, File, Hex, Item, Key, Repo, RepoPath, Sha256, size};
use crate::download::tests::{Fixture, Manner};
use crate::installed::About;
use proptest::prelude::*;
use semver::Version;
use std::collections::HashMap;
use std::fs;
use toml::Table;

/// A family with one of everything, each of one file, `more` added to its model.
fn one_of_each(more: &str) -> String {
    let files = |bytes: usize| {
        let (commit, sum) = ("0a".repeat(20), "0b".repeat(32));
        format!(
            "made-by = \"me\"\nrepo = \"me/m\"\ncommit = \"{commit}\"\n\
             files = [{{ path = \"a/{bytes}.gguf\", bytes = {bytes}, sha256 = \"{sum}\" }}]\n"
        )
    };
    let [model, lora, drafter, tables] = [1000, 1, 100, 10].map(files);
    format!(
        "[m]\nname = \"Large M\"\ntrained-by = \"M\"\nlicense = \"MIT\"\ncontext = 8\n\
         [m.model.small]\nname = \"S\"\nyas = {{ min = \"0.2.0\", tested = \"0.3.0\" }}\n{more}\n{model}\
         [m.lora.l]\nname = \"L\"\n{lora}\
         [m.drafter.d]\nname = \"D\"\n{drafter}\
         [m.tables.t]\nname = \"T\"\n{tables}"
    )
}

fn fault(text: &str) -> Fault {
    match text.parse::<Catalog>() {
        Err(CatalogError::Wrong { fault, .. }) => fault,
        other => panic!("{other:?}"),
    }
}

/// Every field of the catalog that yas is built with is one that yas reads, each file is the same wherever it is
/// named, and no model claims a yas later than this one.
#[test]
fn the_built_in_catalog_is_sound() {
    let catalog = Catalog::built_in().unwrap();
    let written: Table = super::BUILT_IN.parse().unwrap();
    assert_eq!(Table::try_from(&catalog).unwrap(), written);
    let yas = Version::parse(env!("CARGO_PKG_VERSION")).unwrap();
    let mut known = HashMap::<String, &File>::new();
    for family in catalog.families.values() {
        for (key, model) in &family.models {
            assert!(model.yas.min <= model.yas.tested, "{key}");
            assert!(model.yas.tested <= yas, "{key}");
        }
        let models = family.models.values().map(|model| &model.own);
        let others = [&family.loras, &family.drafters, &family.tables];
        for files in models.chain(others.into_iter().flat_map(|files| files.values())) {
            for file in &files.files {
                let place = format!("{}/{}/{}", files.repo, files.commit, file.path);
                let before = known.insert(place, file);
                assert!(before.is_none_or(|before| before == file), "{}", file.path);
            }
        }
    }
}

/// A model runs with its own files and those that it names of its family, and with nothing else.
#[test]
fn a_model_comes_with_what_it_names() {
    for (more, bytes) in [
        ("", 1000),
        ("own-drafts = true", 1000),
        ("drafter = \"d\"", 1100),
        ("tables = \"t\"", 1010),
        ("drafter = \"d\"\ntables = \"t\"", 1110),
    ] {
        let catalog: Catalog = one_of_each(more).parse().unwrap();
        let offer = catalog.named(&"m.small".parse().unwrap()).unwrap();
        assert_eq!(size(offer.parts()).0, bytes, "{more}");
    }
}

/// A file is known by the name and the size of a model's first file, wherever it lies, and what the catalog tells of
/// it goes before what the file does, but for what only the file knows.
#[test]
fn a_model_is_known_by_its_first_file() {
    let catalog: Catalog = one_of_each("").parse().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, bytes: u64| {
        let path = dir.path().join(name);
        fs::File::create(&path).unwrap().set_len(bytes).unwrap();
        path
    };
    assert!(catalog.find(&file("1000.gguf", 999)).is_none());
    assert!(catalog.find(&file("other.gguf", 1000)).is_none());
    assert!(catalog.find(&file("100.gguf", 100)).is_none(), "a drafter");
    assert!(catalog.find(&dir.path().join("absent.gguf")).is_none());
    let offer = catalog.find(&file("1000.gguf", 1000)).unwrap();
    let mut about = About {
        version: Some("1000".into()),
        bytes: Some(7),
        ..About::default()
    };
    let some = |text: &str| Some(text.to_owned());
    let expected = About {
        version: some("S"),
        trained_by: some("M"),
        made_by: some("me"),
        license: some("MIT"),
        context: None,
        bytes: Some(7),
    };
    offer.tell(&mut about);
    assert_eq!(about, expected);
}

/// A name leads to the model or the LoRA that the catalog has by it, and any other to nothing.
#[test]
fn what_is_installed_goes_by_its_family_and_key() {
    let catalog: Catalog = one_of_each("").parse().unwrap();
    let named = |text: &str| {
        catalog
            .named(&text.parse().unwrap())
            .map(|offer| offer.item)
    };
    assert!(matches!(named("m.small"), Some(Item::Model(model)) if model.own.name == "S"));
    assert!(matches!(named("m.l"), Some(Item::Lora(lora)) if lora.name == "L"));
    for text in [
        "m",
        "small",
        "m.d",
        "m.t",
        "m.large",
        "n.small",
        "m.small.x",
    ] {
        assert!(named(text).is_none(), "{text}");
    }
}

/// Without the newest catalog yas goes by its own, and tells why.
#[test]
fn the_built_in_catalog_serves_where_the_newest_is_not_to_be_had() {
    let content = one_of_each("");
    let published = Fixture::new(Manner::plain(content.as_bytes()));
    let (catalog, failure) = Catalog::newest(published.url()).unwrap();
    assert_eq!(catalog, content.parse().unwrap());
    assert!(failure.is_none());
    let torn = Fixture::new(Manner::plain(b"[torn"));
    let (catalog, failure) = Catalog::newest(torn.url()).unwrap();
    assert_eq!(catalog, Catalog::built_in().unwrap());
    assert!(failure.is_some());
}

#[test]
fn what_does_not_hold_together_is_refused() {
    let wrong = |more: &str| fault(&one_of_each(more));
    // A LoRA and a drafter of one key are of different kinds.
    for more in ["drafter = \"l\"", "tables = \"d\""] {
        assert!(matches!(wrong(more), Fault::Absent { .. }), "{more}");
    }
    let two = wrong("drafter = \"d\"\nown-drafts = true");
    assert!(matches!(two, Fault::TwoDrafters(_)));
    let twice = one_of_each("").replace("m.lora.l", "m.lora.small");
    assert!(matches!(fault(&twice), Fault::Twice(_)));
    let start = one_of_each("");
    let (before, files) = start.rsplit_once("files = ").unwrap();
    assert!(files.starts_with('['));
    assert!(matches!(
        fault(&format!("{before}files = []")),
        Fault::NoFiles(_)
    ));
}

/// A later catalog may tell more of a model than this yas reads.
#[test]
fn fields_of_later_catalogs_are_passed_over() {
    let later = one_of_each("speed = { a40 = 7 }").parse::<Catalog>();
    assert_eq!(later.unwrap(), one_of_each("").parse().unwrap());
}

/// No text of the catalog leads out of the folder or the repository that it is put into.
#[test]
fn texts_that_lead_elsewhere_are_refused() {
    let path = |text: &str| RepoPath::try_from(text.to_owned()).is_ok();
    assert!(path("m.gguf") && path("UD-Q4_K_XL/m-00001-of-00002.gguf"));
    for text in [
        "", "/m", "../m", "a/../m", "a//m", "a/", "a\\m", "a?b", "a#b", "a%2e",
    ] {
        assert!(!path(text), "{text:?}");
    }
    let repo = |text: &str| Repo::try_from(text.to_owned()).is_ok();
    assert!(repo("me/Qwen3.8-GGUF"));
    for text in ["", "me", "me/", "me/../m", "me/m/x", "../m"] {
        assert!(!repo(text), "{text:?}");
    }
    let key = |text: &str| Key::try_from(text.to_owned()).is_ok();
    assert!(key("mistral-5-nano"));
    for text in ["", "a.b", "a/b", "-a", "A"] {
        assert!(!key(text), "{text:?}");
    }
}

proptest! {
    /// The digits of any bytes are read as those bytes, and no other count of digits is read.
    #[test]
    fn digits_are_read_as_their_bytes(bytes: [u8; 32]) {
        let text = Hex(bytes).to_string();
        prop_assert_eq!(Sha256::try_from(text.clone()).unwrap(), Hex(bytes));
        prop_assert!(Hex::<20>::try_from(text.clone()).is_err());
        prop_assert!(Sha256::try_from(text[1..].to_owned()).is_err());
        let signed = format!("+{}", &text[1..]);
        prop_assert!(Sha256::try_from(signed).is_err());
    }
}
