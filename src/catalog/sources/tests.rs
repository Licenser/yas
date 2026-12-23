use super::{Source, SourceError, Sources};
use crate::catalog::{Catalog, Catalogs};
use crate::download::tests::{Fixture, Manner};
use std::fs;

fn sources(given: &[&str]) -> Result<Sources, SourceError> {
    let given = given.iter().map(|text| text.parse());
    Sources::new(given.collect::<Result<_, _>>()?)
}

/// A name and an address or a file make a source, and nothing else does.
#[test]
fn a_source_is_a_name_and_a_place() {
    for text in [
        "local=c.toml",
        "a-1=/x/a=b.toml",
        "web=https://x.org/c.toml?a=b,c",
    ] {
        assert!(text.parse::<Source>().is_ok(), "{text}");
    }
    for text in [
        "",
        "c.toml",
        "local=",
        "=c.toml",
        "Mine=c.toml",
        "a.b=c.toml",
        "a=ftp://x/c.toml",
        "a=https://",
    ] {
        assert!(text.parse::<Source>().is_err(), "{text}");
    }
    let twice = sources(&["a=x", "yas=x", "a=y"]);
    assert!(matches!(twice, Err(SourceError::Twice(name)) if name.0 == "a"));
}

/// Yas's own catalog is at hand unless another is to go in its place.
#[test]
fn the_built_in_catalog_is_at_hand() {
    let at_hand = |given: &[&str]| sources(given).unwrap().at_hand().unwrap();
    let own = Catalogs::built_in().unwrap();
    assert_eq!(at_hand(&["local=c.toml"]), own);
    assert_eq!(at_hand(&["yas=c.toml"]), Catalogs::default());
}

/// Each catalog that can be had is as it now is; of the others stays what is at hand, and what is wrong is told of
/// each by its name.
#[test]
fn a_catalog_that_cannot_be_had_stays_as_it_was() {
    let text = toml::to_string(&Catalog::built_in().unwrap()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("c.toml");
    let web = Fixture::new(Manner::plain(text.as_bytes()));
    let (torn, absent) = (
        Fixture::new(Manner::plain(b"[torn")),
        Fixture::new(Manner::absent()),
    );
    let read = |yas: &Fixture, held: &Catalogs| {
        let (yas, file) = (
            format!("yas={}", yas.url()),
            format!("local={}", file.display()),
        );
        let (catalogs, lacks) = sources(&[&yas, &file]).unwrap().read(held);
        let names = catalogs
            .0
            .keys()
            .map(|name| name.as_ref().map(|name| name.0.clone()));
        let told = lacks.iter().map(ToString::to_string);
        (
            names.collect::<Vec<_>>(),
            told.collect::<Vec<_>>(),
            catalogs,
        )
    };
    let (own, local) = (None, Some("local".to_owned()));

    let (names, told, held) = read(&web, &Catalogs::default());
    assert_eq!(names, [None]);
    assert!(
        told[0].starts_with("the catalog local is missing: "),
        "{told:?}"
    );
    fs::write(&file, &text).unwrap();
    let (names, told, held) = read(&torn, &held);
    assert_eq!(names, [own.clone(), local.clone()]);
    assert!(
        told[0].starts_with("the catalog yas may be out of date: it cannot be read"),
        "{told:?}"
    );
    fs::write(&file, "[torn").unwrap();
    let (names, told, _) = read(&absent, &held);
    assert_eq!(names, [own, local]);
    assert_eq!(told.len(), 2);
    assert!(
        told[0].starts_with("the catalog yas may be out of date: it cannot be fetched"),
        "{told:?}"
    );
}
