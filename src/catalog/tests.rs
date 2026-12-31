use super::{
    Catalog, CatalogError, Catalogs, Fault, File, Hex, Item, Key, Repo, RepoPath, Sha256, size,
};
use crate::installed::About;
use crate::losses::Steered;
use crate::model_files::fixture::model;
use crate::model_files::{ModelFiles, Value};
use proptest::prelude::*;
use semver::Version;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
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
    let [model, lora, drafter, tables, encoder] = [1000, 1, 100, 10, 10_000].map(files);
    format!(
        "[m]\nname = \"Large M\"\ntrained-by = \"M\"\nlicense = \"MIT\"\ncontext = 8\n\
         [m.model.small]\nname = \"S\"\nyas = {{ min = \"0.2.0\", tested = \"0.3.0\" }}\n{more}\n{model}\
         [m.lora.l]\nname = \"L\"\ndoes = \"rhymes\"\nlicense = \"BSD\"\n\
         yas = {{ min = \"0.2.0\", tested = \"0.3.0\" }}\n{lora}\
         [m.drafter.d]\nname = \"D\"\n{drafter}\
         [m.tables.t]\nname = \"T\"\n{tables}\
         [m.mmproj.i]\nname = \"I\"\n{encoder}"
    )
}

fn fault(text: &str) -> Fault {
    match text.parse::<Catalog>() {
        Err(CatalogError::Wrong { fault, .. }) => fault,
        other => panic!("{other:?}"),
    }
}

/// What `catalog` tells, as it would be written.
fn told(catalog: &Catalog) -> Table {
    toml::to_string(catalog).unwrap().parse().unwrap()
}

/// Every field of the catalog that yas is built with is one that yas reads, but for that by which yas 0.3.7, which gets
/// this catalog too, drafts with a model's own layer. Each file is the same wherever it is named, and no model or LoRA
/// claims a yas later than this one.
#[test]
fn the_built_in_catalog_is_sound() {
    let catalog = Catalog::built_in().unwrap();
    let mut written: Table = super::BUILT_IN.parse().unwrap();
    let mut own = Vec::new();
    for (_, family) in &mut written {
        for (key, model) in family["model"].as_table_mut().unwrap() {
            let asked = model.as_table_mut().unwrap().remove("own-drafts");
            own.extend(asked.map(|asked| (key.clone(), asked)));
        }
    }
    let mistral =
        ["maya-l", "maya-m", "maya-s"].map(|key| (key.to_owned(), toml::Value::from(true)));
    assert_eq!(own, mistral);
    assert_eq!(told(&catalog), written);
    let yas = Version::parse(env!("CARGO_PKG_VERSION")).unwrap();
    let mut known = HashMap::<String, &File>::new();
    for family in catalog.families.values() {
        assert!(family.shape.is_some(), "{}", family.name);
        let models = (family.models.iter()).map(|(key, model)| (key, &model.yas));
        let loras = (family.loras.iter()).map(|(key, lora)| (key, &lora.yas));
        for (key, its) in models.chain(loras) {
            assert!(its.min <= its.tested, "{key}");
            assert!(its.tested <= yas, "{key}");
        }
        let models = family.models.values().map(|model| &model.own);
        let loras = family.loras.values().map(|lora| &lora.own);
        let others = [&family.drafters, &family.tables, &family.mmprojs];
        let others = others.into_iter().flat_map(|files| files.values());
        for files in models.chain(loras).chain(others) {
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
        ("drafter = \"d\"", 1100),
        ("tables = \"t\"", 1010),
        ("mmproj = \"i\"", 11_000),
        ("drafter = \"d\"\ntables = \"t\"", 1110),
    ] {
        let catalogs = catalogs(&[(None, &one_of_each(more))]);
        let offer = catalogs.named(&"m.small".parse().unwrap()).unwrap();
        assert_eq!(size(offer.parts()).0, bytes, "{more}");
    }
}

/// A catalog tells the bonus of a model that has one, as it is written, and none for any other.
#[test]
fn a_model_comes_with_its_bonus() {
    let of = |more: &str, name: &str| {
        let text = one_of_each(more);
        let catalog: Catalog = text.parse().unwrap();
        assert_eq!(told(&catalog), text.parse().unwrap());
        let catalogs = catalogs(&[(None, &text)]);
        catalogs.named(&name.parse().unwrap()).unwrap().steered()
    };
    let steered = "steered = { bonus = 0.1, loss = 0.03 }";
    let expected = Steered {
        bonus: "0.1".parse().unwrap(),
        loss: "0.03".parse().unwrap(),
    };
    assert_eq!(of(steered, "m.small"), Some(expected));
    assert_eq!(of("", "m.small"), None);
    assert_eq!(of(steered, "m.l"), None);
}

/// A file is known by the name and the size of a model's first file, wherever it lies, in every catalog that has it, and
/// what the catalog tells of it goes before what the file does, but for what only the file knows.
#[test]
fn a_model_is_known_by_its_first_file() {
    let text = one_of_each("");
    let catalogs = catalogs(&[(None, &text), (Some("local"), &text)]);
    let find = |file: &Path| catalogs.of(file).next();
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, bytes: u64| {
        let path = dir.path().join(name);
        fs::File::create(&path).unwrap().set_len(bytes).unwrap();
        path
    };
    assert!(find(&file("1000.gguf", 999)).is_none());
    assert!(find(&file("other.gguf", 1000)).is_none());
    assert!(find(&file("100.gguf", 100)).is_none(), "a drafter");
    assert!(find(&dir.path().join("absent.gguf")).is_none());
    let known = file("1000.gguf", 1000);
    let names = catalogs.of(&known).map(|offer| offer.name.to_string());
    assert!(names.eq(["m.small", "local.m.small"]));
    let offer = find(&known).unwrap();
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
        bits_per_weight: None,
    };
    offer.tell(&mut about);
    assert_eq!(about, expected);
}

/// A file that no catalog has is of the family whose architecture and sizes it states, and of none where a name is
/// asked for that it lacks or where families are alike.
#[test]
fn a_family_is_known_by_its_shape() {
    let shaped = |more: &str| {
        let shape = format!("context = 8\nshape = {{ architecture = \"a\", width = 4{more} }}");
        one_of_each("").replace("context = 8", &shape)
    };
    let file = |architecture: &str, width, experts: Option<u32>| {
        let sizes = [("embedding_length", Some(width)), ("expert_count", experts)];
        let sizes = sizes
            .into_iter()
            .filter_map(|(key, size)| Some((format!("{architecture}.{key}"), Value::U32(size?))));
        let name = Value::String(architecture.to_owned());
        let settings = [("general.architecture".to_owned(), name)];
        model(&settings.into_iter().chain(sizes).collect::<Vec<_>>(), &[])
    };
    let of = |catalogs: &Catalogs, file: &ModelFiles| {
        let family = catalogs.family_of(file.metadata(), Path::new("/1214/m-0901.gguf"));
        family.map(ToString::to_string)
    };
    let large = Some("Large M".to_owned());
    let one = |more: &str| catalogs(&[(None, &shaped(more))]);
    let experts = one(", experts = 2");
    assert_eq!(of(&experts, &file("a", 4, Some(2))), large);
    for other in [
        file("b", 4, Some(2)),
        file("a", 5, Some(2)),
        file("a", 4, Some(3)),
        file("a", 4, None),
    ] {
        assert_eq!(of(&experts, &other), None);
    }
    let dense = file("a", 4, None);
    assert_eq!(of(&one(""), &dense), large);
    assert_eq!(of(&one(", named = \"0901\""), &dense), large);
    assert_eq!(
        of(&one(", named = \"1214\""), &dense),
        None,
        "its folder's name"
    );
    assert_eq!(of(&catalogs(&[(None, &one_of_each(""))]), &dense), None);
    let own = shaped("");
    let same = own.replace("Large M", "large m");
    let other = own.replace("Large M", "N");
    assert_eq!(
        of(&catalogs(&[(None, &own), (Some("b"), &same)]), &dense),
        large
    );
    assert_eq!(
        of(&catalogs(&[(None, &own), (Some("b"), &other)]), &dense),
        None
    );
}

/// A name leads to the model or the LoRA that the catalog has by it, and any other to nothing.
#[test]
fn what_is_installed_goes_by_its_family_and_key() {
    let catalogs = catalogs(&[(None, &one_of_each(""))]);
    let named = |text: &str| {
        catalogs
            .named(&text.parse().unwrap())
            .map(|offer| offer.item)
    };
    assert!(matches!(named("m.small"), Some(Item::Model(model)) if model.own.name == "S"));
    assert!(matches!(named("m.l"), Some(Item::Lora(lora)) if lora.own.name == "L"));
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

/// Catalogs by their names, each `named` or yas's own.
pub(crate) fn catalogs(all: &[(Option<&str>, &str)]) -> Catalogs {
    let all = all.iter().map(|(name, text)| {
        let name = name.map(|name| Key::try_from(name.to_owned()).unwrap());
        (name, text.parse().unwrap())
    });
    Catalogs(all.collect())
}

/// A family has its versions of all catalogs together, by size and the LoRAs last, each of which is installed by a name
/// of its own that leads back to it.
#[test]
fn catalogs_are_joined_by_family() {
    let own = one_of_each("");
    let others = own.replace("1000", "500").replace("Large M", "large m");
    let more = own.replace("[m", "[n").replace("Large M", "N");
    let joined = catalogs(&[(None, &own), (Some("local"), &others), (Some("web"), &more)]);
    let offers = joined.offers();
    let names = offers.iter().map(|(family, offers)| {
        let names = offers.iter().map(|offer| offer.name.to_string());
        (family.name.to_string(), names.collect::<Vec<_>>())
    });
    let expected = [
        (
            "Large M",
            vec!["local.m.small", "m.small", "m.l", "local.m.l"],
        ),
        ("N", vec!["web.n.small", "web.n.l"]),
    ];
    let expected = expected.map(|(family, names)| {
        let names: Vec<_> = names.into_iter().map(String::from).collect();
        (family.to_owned(), names)
    });
    assert_eq!(names.collect::<Vec<_>>(), expected);
    for offer in offers.iter().flat_map(|(_, offers)| offers) {
        let found = joined.named(&offer.name).unwrap();
        assert_eq!((found.catalog, found.own()), (offer.catalog, offer.own()));
    }
}

#[test]
fn what_does_not_hold_together_is_refused() {
    let wrong = |more: &str| fault(&one_of_each(more));
    // A LoRA and a drafter of one key are of different kinds.
    for more in ["drafter = \"l\"", "tables = \"d\"", "mmproj = \"t\""] {
        assert!(matches!(wrong(more), Fault::Absent { .. }), "{more}");
    }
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
