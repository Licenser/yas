use super::{
    AGAIN, Action, Arrived, Downloads, LOOK, Now, RENEW, Row, Shown, Unfit, fetch, in_bytes,
    in_words,
};
use crate::catalog::{Hex, RepoPath, Sources};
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

/// Downloads of a family with three models, one for a later yas and one larger than any disk, and two LoRAs, one for a
/// later yas, from a hub that has them.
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
    let yas = |min: &str| format!("yas = {{ min = \"{min}\", tested = \"{min}\" }}");
    let model = |name: &str, min: &str, bytes: usize| {
        format!("[m.model.{name}]\n{}\n{}", yas(min), files(name, bytes))
    };
    let lora = |name: &str, min: &str| {
        let own = format!("does = \"rhymes\"\nlicense = \"BSD\"\n{}", yas(min));
        format!("[m.lora.{name}]\n{own}\n{}", files(name, CONTENT.len()))
    };
    let text = [
        "[m]\nname = \"M\"\ntrained-by = \"M\"\nlicense = \"MIT\"\ncontext = 8\n".into(),
        model("small", "0.1.0", CONTENT.len()),
        model("late", "99.0.0", CONTENT.len() + 1),
        model("huge", "0.1.0", 1 << 60),
        lora("l", "0.1.0"),
        lora("late-l", "99.0.0"),
    ];
    let file = server.dir.path().join("catalog.toml");
    fs::write(&file, text.concat()).unwrap();
    let source = format!("yas={}", file.display()).parse().unwrap();
    let sources = Sources::new(vec![source]).unwrap();
    let installed = Installed(server.dir.path().join("installed"));
    let catalogs = sources.at_hand().unwrap();
    let downloads = Downloads::new(catalogs, sources, installed, server.hub.clone());
    downloads.read_catalogs();
    (server, downloads)
}

fn name(text: &str) -> ModelName {
    text.parse().unwrap()
}

/// The row of what is called `id`, among the models or the LoRAs.
fn row(downloads: &Downloads, id: &str) -> Row {
    let shown = downloads.shown().unwrap();
    let models = shown.families.into_iter().flat_map(|its| its.offers);
    let loras = shown.loras.into_iter().flat_map(|its| its.offers);
    let mut rows = models.map(|its| its.row).chain(loras.map(|its| its.row));
    rows.find(|row| row.id == name(id)).unwrap()
}

/// Installs the user's own copy of the small model, under a name and in a family of the user's.
fn add_own(server: &Fixture, downloads: &Downloads) {
    let own = server.dir.path().join("small.gguf");
    fs::write(&own, CONTENT).unwrap();
    let entry = Entry {
        model: own,
        family: Some("M".parse().unwrap()),
        ..Entry::default()
    };
    downloads.installed.add(&name("mine"), entry).unwrap();
}

/// How `id` stands, and what can be done with it.
fn stand(downloads: &Downloads, id: &str) -> (String, Option<Action>) {
    let row = row(downloads, id);
    (row.told, row.action)
}

/// Installs `id` as `under`, from where its download is.
fn install(downloads: &Downloads, id: &str, under: &str) {
    let catalogs = downloads.catalogs();
    let offer = catalogs.named(&name(id)).unwrap();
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
    downloads.next(|offer, hub| {
        assert_eq!(offer.name, small);
        let place = hub.place(offer.own(), &offer.own().files[0].path);
        assert_eq!(fs::read(place).unwrap(), CONTENT);
        downloads.order(&small, Action::Download).unwrap();
        assert_eq!(
            stand(&downloads, "m.small"),
            ("0.0 MB".into(), Some(Action::Stop))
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
    let catalogs = downloads.catalogs();
    let ended = downloads.fetch(&catalogs, &small);
    assert!(matches!(
        ended,
        Err(Unfit::Download(DownloadError::Stopped))
    ));
    let (told, action) = stand(&downloads, "m.small");
    assert_eq!(
        (told.as_str(), action),
        ("0.0 MB downloaded", Some(Action::Continue))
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
    downloads.next(|_, _| Err("torn"));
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
        ("m.late-l", "needs yas 99.0.0"),
        ("m.huge", "no room for 1152921.5 TB"),
        ("m.l", ""),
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

    add_own(&server, &downloads);
    assert_eq!(stand(&downloads, "m.small"), ("installed".into(), None));
    assert_eq!(stand(&downloads, "m.l").1, Some(Action::Download));
}

/// LoRAs are listed apart from the models, with what they do, and with what is missing while there is no model for them.
#[test]
fn loras_have_a_list_of_their_own() {
    let (server, downloads) = downloads();
    let ids = |shown: &Shown| -> [Vec<String>; 2] {
        let models = shown.families.iter().flat_map(|its| &its.offers);
        let loras = shown.loras.iter().flat_map(|its| &its.offers);
        [
            models.map(|its| its.row.id.to_string()).collect(),
            loras.map(|its| its.row.id.to_string()).collect(),
        ]
    };
    let shown = downloads.shown().unwrap();
    let [models, loras] = ids(&shown);
    assert_eq!(models, ["m.small", "m.late", "m.huge"]);
    assert_eq!(loras, ["m.l", "m.late-l"]);
    let its = &shown.loras[0];
    let first = &its.offers[0];
    assert_eq!((&*first.does, &*first.license), ("rhymes", "BSD"));
    assert!(its.lacks.is_some());
    add_own(&server, &downloads);
    assert!(downloads.shown().unwrap().loras[0].lacks.is_none());
}

/// A size has a digit after the point in the largest unit that it fills.
#[test]
fn sizes_are_told_in_units_that_fit() {
    for (bytes, told) in [
        (205_792, "0.2 MB"),
        (13_768_288, "13.8 MB"),
        (38_245_170_000, "38.2 GB"),
        (1_500_000_000_000, "1.5 TB"),
    ] {
        assert_eq!(in_bytes(Bytes(bytes)), told);
    }
}

/// A page has the catalogs as they were last read, with a note on each that could not be.
#[test]
fn a_page_shows_the_catalogs_as_they_are() {
    let (server, downloads) = downloads();
    let file = server.dir.path().join("catalog.toml");
    let text = fs::read_to_string(&file).unwrap();
    let shown = || {
        let shown = downloads.shown().unwrap();
        let id = shown.families[0].offers[0].row.id.to_string();
        (id, shown.notes.len())
    };
    assert_eq!(shown(), ("m.small".into(), 0));
    for (text, id, notes) in [
        (text.replace("[m", "[newer"), "newer.small", 0),
        ("[torn".into(), "newer.small", 1),
        (text, "m.small", 0),
    ] {
        fs::write(&file, text).unwrap();
        downloads.read_catalogs();
        assert_eq!(shown(), (id.into(), notes));
    }
}

/// The catalogs are read once in a while, and sooner where one could not be had.
#[test]
fn the_catalogs_are_not_read_at_every_look() {
    let (server, downloads) = downloads();
    let start = Instant::now();
    assert!(downloads.due(start));
    assert!(!downloads.due(start + AGAIN));
    assert!(downloads.due(start + RENEW));
    fs::remove_file(server.dir.path().join("catalog.toml")).unwrap();
    downloads.read_catalogs();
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
    let catalogs = downloads.catalogs();
    let offer = catalogs.named(&name("m.small")).unwrap();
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
