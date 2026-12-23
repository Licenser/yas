use super::{AGAIN, Action, Arrived, Downloads, LOOK, Now, RENEW, Row, Unfit, fetch, in_words};
use crate::catalog::{Catalog, Hex, RepoPath};
use crate::download::DownloadError;
use crate::download::tests::{Fixture, Manner};
use crate::gpu::Bytes;
use crate::installed::{Entry, Installed, ModelName};
use proptest::prelude::*;
use sha2::Digest;
use std::convert::Infallible;
use std::fs;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

/// What every file of the hub holds.
const CONTENT: &[u8] = b"weights";

/// Downloads of a family with three models, one for a later yas and one larger than any disk, and a LoRA, from a hub
/// that has them.
fn downloads() -> (Fixture, Downloads) {
    let server = Fixture::new(Manner::plain(CONTENT));
    let sum = Hex::<32>(sha2::Sha256::digest(CONTENT).into());
    let files = |name: &str, bytes: usize| {
        let commit = "0a".repeat(20);
        format!(
            "name = \"{name}\"\nmade-by = \"me\"\nrepo = \"me/{name}\"\ncommit = \"{commit}\"\n\
             files = [{{ path = \"{name}.gguf\", bytes = {bytes}, sha256 = \"{sum}\" }}]\n"
        )
    };
    let model = |name: &str, min: &str, bytes: usize| {
        let yas = format!("yas = {{ min = \"{min}\", tested = \"{min}\" }}");
        format!("[m.model.{name}]\n{yas}\n{}", files(name, bytes))
    };
    let text = [
        "[m]\nname = \"M\"\ntrained-by = \"M\"\nlicense = \"MIT\"\ncontext = 8\n".into(),
        model("small", "0.1.0", CONTENT.len()),
        model("late", "99.0.0", CONTENT.len() + 1),
        model("huge", "0.1.0", 1 << 60),
        format!("[m.lora.l]\n{}", files("l", CONTENT.len())),
    ];
    let catalog: Catalog = text.concat().parse().unwrap();
    let installed = Installed(server.dir.path().join("installed"));
    let downloads = Downloads::new(catalog, None, installed, server.hub.clone());
    (server, downloads)
}

fn name(text: &str) -> ModelName {
    text.parse().unwrap()
}

/// The row of what is called `id`.
fn row(downloads: &Downloads, id: &str) -> Row {
    let shown = downloads.shown().unwrap();
    let mut rows = shown.families.into_iter().flat_map(|family| family.offers);
    rows.find(|row| row.id == name(id)).unwrap()
}

/// How `id` stands, and what can be done with it.
fn stand(downloads: &Downloads, id: &str) -> (String, Option<Action>) {
    let row = row(downloads, id);
    (row.told, row.action)
}

/// Installs `id` as `under`, from where its download is.
fn install(downloads: &Downloads, id: &str, under: &str) {
    let catalog = downloads.catalog();
    let offer = catalog.named(&name(id)).unwrap();
    let own = offer.own();
    let entry = Entry {
        model: downloads.hub.place(own, &own.files[0].path),
        ..Entry::default()
    };
    downloads.installed.add(&name(under), entry).unwrap();
}

/// What is asked for waits, is downloaded once however often it is asked for, and then is installed.
#[test]
fn what_is_asked_for_gets_installed() {
    let (server, downloads) = downloads();
    let small = name("m.small");
    assert_eq!(
        stand(&downloads, "m.small"),
        (String::new(), Some(Action::Download))
    );
    for _ in 0..2 {
        downloads.order(&small, Action::Download).unwrap();
        assert_eq!(
            stand(&downloads, "m.small"),
            ("waiting".into(), Some(Action::Stop))
        );
    }
    downloads.next(|_, offer, hub| {
        assert_eq!(offer.name, small);
        let place = hub.place(offer.own(), &offer.own().files[0].path);
        assert_eq!(fs::read(place).unwrap(), CONTENT);
        downloads.order(&small, Action::Download).unwrap();
        assert_eq!(
            stand(&downloads, "m.small"),
            ("0.0 GB".into(), Some(Action::Stop))
        );
        install(&downloads, "m.small", "m.small");
        Ok::<_, Infallible>(())
    });
    assert!(downloads.state().waiting.is_empty());
    assert_eq!(stand(&downloads, "m.small"), ("installed".into(), None));
    assert!(downloads.order(&small, Action::Download).is_err());
    assert_eq!(server.requests(), 1);
}

/// A download can be stopped while it waits and while it runs, and goes on from what arrived.
#[test]
fn a_stopped_download_goes_on_later() {
    let (_server, downloads) = downloads();
    let small = name("m.small");
    downloads.order(&small, Action::Download).unwrap();
    downloads.order(&small, Action::Stop).unwrap();
    assert!(downloads.state().waiting.is_empty());

    downloads.state().now = Some(Now::new(small.clone()));
    assert_eq!(stand(&downloads, "m.small").1, Some(Action::Stop));
    downloads.order(&small, Action::Stop).unwrap();
    let catalog = downloads.catalog();
    let ended = downloads.fetch(&catalog, &small);
    assert!(matches!(
        ended,
        Err(Unfit::Download(DownloadError::Stopped))
    ));
    let (told, action) = stand(&downloads, "m.small");
    assert_eq!(
        (told.as_str(), action),
        ("0.0 GB downloaded", Some(Action::Continue))
    );
    // It may be asked for again before the thread that downloads has noticed.
    downloads.order(&small, Action::Continue).unwrap();
    assert_eq!(stand(&downloads, "m.small").0, "waiting");
}

/// What went wrong is told until it is tried again.
#[test]
fn a_failure_is_told() {
    let (_server, downloads) = downloads();
    let small = name("m.small");
    downloads.order(&small, Action::Download).unwrap();
    downloads.next(|_, _, _| Err("torn"));
    let failed = row(&downloads, "m.small");
    assert_eq!(failed.failure.as_deref(), Some("torn"));
    assert_eq!(failed.action, Some(Action::Continue));
    downloads.order(&small, Action::Continue).unwrap();
    assert_eq!(row(&downloads, "m.small").failure, None);
}

/// What cannot be installed is never downloaded, and its row tells why.
#[test]
fn what_cannot_run_is_not_offered() {
    let (server, downloads) = downloads();
    for (id, told) in [
        ("m.late", "needs yas 99.0.0"),
        ("m.huge", "no room for 1152921.5 TB"),
        ("m.l", "needs a M model"),
    ] {
        assert_eq!(stand(&downloads, id), (told.into(), None));
        assert!(
            downloads.order(&name(id), Action::Download).is_err(),
            "{id}"
        );
    }
    let absent = downloads.order(&name("m.absent"), Action::Download);
    assert!(matches!(absent, Err(Unfit::NotInCatalog(_))));
    assert!(downloads.state().waiting.is_empty());

    // The user's own copy, under a name and in a family of the user's.
    let own = server.dir.path().join("small.gguf");
    fs::write(&own, CONTENT).unwrap();
    let entry = Entry {
        model: own,
        family: Some("M".parse().unwrap()),
        ..Entry::default()
    };
    downloads.installed.add(&name("mine"), entry).unwrap();
    assert_eq!(stand(&downloads, "m.small"), ("installed".into(), None));
    assert_eq!(stand(&downloads, "m.l").1, Some(Action::Download));
}

/// The newest catalog takes the place of the one at hand, which stays, with a note, where the newest cannot be used.
#[test]
fn the_newest_catalog_is_used_where_it_can_be() {
    let (_server, mut downloads) = downloads();
    let published = toml::to_string(&*downloads.catalog()).unwrap();
    let published = published
        .replace("[m.", "[newer.")
        .replace("[m]", "[newer]");
    let first = |downloads: &Downloads| {
        let shown = downloads.shown().unwrap();
        (
            shown.families[0].offers[0].id.to_string(),
            shown.note.is_some(),
        )
    };
    for (manner, id, note) in [
        (Manner::absent(), "m.small", true),
        (Manner::plain(b"[torn"), "m.small", true),
        (Manner::plain(published.as_bytes()), "newer.small", false),
        (Manner::plain(b"[torn"), "newer.small", true),
    ] {
        let server = Fixture::new(manner);
        downloads.newest = Some(server.url().to_owned());
        downloads.fetch_newest();
        assert_eq!(first(&downloads), (id.into(), note));
    }
}

/// The newest catalog is asked for once in a while, sooner after a failure, and never where another was chosen.
#[test]
fn the_newest_catalog_is_not_asked_for_at_every_look() {
    let (server, mut downloads) = downloads();
    let start = Instant::now();
    assert!(!downloads.due(start));
    downloads.newest = Some(server.url().to_owned());
    assert!(downloads.due(start));
    assert!(!downloads.due(start + AGAIN));
    assert!(downloads.due(start + RENEW));
    downloads.fetch_newest();
    assert!(downloads.held().failure.is_some());
    assert!(downloads.due(start + RENEW + AGAIN));
}

#[test]
fn time_is_told_in_minutes() {
    for (seconds, told) in [
        (0, "1 min"),
        (60, "1 min"),
        (61, "2 min"),
        (3_600, "1 h"),
        (5_000, "1 h 24 min"),
    ] {
        assert_eq!(in_words(Duration::from_secs(seconds)), told);
    }
}

/// `missing` bytes of a download that are yet to arrive, the last of what is here read from disk if `checking`.
fn arrived(path: &RepoPath, missing: usize, checking: bool) -> Arrived<'_> {
    Arrived {
        path,
        done: Bytes(1_500_000_000),
        total: Bytes(0),
        missing: Bytes(missing),
        checking,
    }
}

proptest! {
    /// The time left goes by what arrived in the last while: neither what came before at another pace nor what was
    /// read from disk counts.
    #[test]
    fn the_time_left_goes_by_the_latest_pace(
        read in 0_usize..100,
        before in 1_usize..1000,
        pace in 1_usize..1000,
        rest in 0_usize..100_000,
    ) {
        let path = RepoPath::try_from(String::from("m")).unwrap();
        let mut now = Now::new(name("m"));
        let mut time = Instant::now();
        let mut missing = rest + 20 * (before + pace);
        for _ in 0..read {
            now.see(time, arrived(&path, missing, true));
            prop_assert_eq!(now.told(time), "checking, 1.5 GB");
            time += LOOK;
        }
        now.see(time, arrived(&path, missing, false));
        prop_assert_eq!(now.told(time), "1.5 GB");
        for step in [before, pace] {
            for _ in 0..20 {
                time += LOOK;
                missing -= step;
                now.see(time, arrived(&path, missing, false));
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "the numbers are small")]
        let expected = rest as f64 / pace as f64;
        let left = now.left(time).unwrap().as_secs_f64();
        prop_assert!((left - expected).abs() <= expected * 1e-6 + 1e-6, "{} {}", left, expected);
    }
}

/// While a download goes on after a stop, what is told to be missing falls only as something arrives.
#[test]
fn what_was_here_is_checked_and_does_not_count_as_arriving() {
    let (_server, downloads) = downloads();
    let catalog = downloads.catalog();
    let offer = catalog.named(&name("m.small")).unwrap();
    let mut told = Vec::new();
    let stopped = fetch(&offer, &downloads.hub, |arrived| {
        told.push((arrived.done, arrived.missing, arrived.checking));
        ControlFlow::Break(())
    });
    assert!(stopped.is_err());
    fetch(&offer, &downloads.hub, |arrived| {
        told.push((arrived.done, arrived.missing, arrived.checking));
        ControlFlow::Continue(())
    })
    .unwrap();
    let whole = Bytes(CONTENT.len());
    assert_eq!(told, [(whole, Bytes(0), false), (whole, Bytes(0), true)]);
}
