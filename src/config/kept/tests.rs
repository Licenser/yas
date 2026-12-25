use super::Kept;
use crate::gpu::{Identity, Kind, Launched, Soonest, TileShape};
use crate::quant::WeightType;
use crate::quant::stq::Rate;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// A folder with the settings `text`.
fn settings(text: &str) -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, text).unwrap();
    (dir, path)
}

fn card(name: &str, driver: &str, build: &str) -> Identity {
    let [name, driver, build] = [name, driver, build].map(str::to_owned);
    Identity {
        name,
        driver,
        build,
    }
}

/// The soonest forms of one matrix of each of `rows` rows, and of as many in STQ.
fn timed(rows: &[u32]) -> BTreeMap<TileShape, Soonest> {
    let of = |rows: u32, launched, kind| {
        let shape = TileShape {
            launched,
            kind,
            rows,
            columns: 3072,
            parts: 1,
        };
        let other = match kind {
            Kind::Stq(_) => "halves",
            Kind::Rows(_) => "ldmatrix",
        };
        let forms = toml::Value::try_from([(1, "words"), (4, other)]).unwrap();
        (shape, forms.try_into().unwrap())
    };
    let in_stq = Kind::Stq(Rate::new(42).unwrap());
    let kinds = [
        (Launched::Alone, Kind::Rows(WeightType::S8_K)),
        (Launched::Together, in_stq),
    ];
    let of_all = |&rows: &u32| kinds.map(|(launched, kind)| of(rows, launched, kind));
    rows.iter().flat_map(of_all).collect()
}

/// What the settings at `path` keep of `card`.
fn kept(path: &Path, card: &Identity) -> BTreeMap<TileShape, Soonest> {
    Kept::open(path.to_owned()).of(card).collect()
}

/// What was timed is there at the next start, for that card with that driver and those kernels alone, and is
/// replaced once either changed.
#[test]
fn what_was_timed_holds_for_the_same_card_driver_and_kernels() {
    let (_dir, path) = settings("");
    let card_now = card("NVIDIA A40", "620.73.04", "0a");
    let mut file = Kept::open(path.clone());
    file.keep(&card_now, timed(&[9216, 3072])).unwrap();
    assert_eq!(
        file.of(&card_now).collect::<BTreeMap<_, _>>(),
        timed(&[9216, 3072])
    );
    assert_eq!(kept(&path, &card_now), timed(&[9216, 3072]));
    let changed = [
        card("NVIDIA L40", "620.73.04", "0a"),
        card("NVIDIA A40", "621.0", "0a"),
        card("NVIDIA A40", "620.73.04", "0b"),
    ];
    for other in &changed {
        assert_eq!(kept(&path, other), BTreeMap::new(), "{other:?}");
    }
    file.keep(&changed[2], timed(&[512])).unwrap();
    assert_eq!(kept(&path, &changed[2]), timed(&[512]));
    assert_eq!(kept(&path, &card_now), BTreeMap::new());
}

/// Shapes that another model brings, and those that another yas wrote meanwhile, go beside those there; so do
/// other cards.
#[test]
fn missing_shapes_go_beside_those_there() {
    let (_dir, path) = settings("");
    let [first, second] =
        ["NVIDIA A40", "NVIDIA GeForce RTX 2080 Ti"].map(|name| card(name, "1", "0a"));
    let mut files = [(); 2].map(|()| Kept::open(path.clone()));
    files[0].keep(&first, timed(&[9216])).unwrap();
    files[1].keep(&first, timed(&[3072])).unwrap();
    files[1].keep(&second, timed(&[512])).unwrap();
    assert_eq!(kept(&path, &first), timed(&[9216, 3072]));
    assert_eq!(kept(&path, &second), timed(&[512]));
}

/// The user's own lines stay as they were written, and a file and folder that are missing are made.
#[test]
fn the_rest_of_the_settings_stays() {
    let mine = "# Mine\nport = 8083   # not 4242\n\n[catalogs]\nlocal = \"catalog.toml\"\n";
    let (dir, path) = settings(mine);
    let a40 = card("NVIDIA A40", "620.73.04", "0a");
    for path in [path, dir.path().join("new/yas/config.toml")] {
        let before = fs::read_to_string(&path).unwrap_or_default();
        let mut file = Kept::open(path.clone());
        for rows in [[9216], [3072]] {
            file.keep(&a40, timed(&rows)).unwrap();
        }
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(&before), "{text}");
        assert_eq!(kept(&path, &a40), timed(&[9216, 3072]), "{text}");
        assert_eq!(text.matches("[kernels.").count(), 1, "{text}");
        assert!(text.contains("\ntiles = [\n    { launched"), "{text}");
    }
}

/// A part that cannot be read keeps nothing and is written anew; a card that can be read stays.
#[test]
fn a_part_that_cannot_be_read_is_written_anew() {
    let a40 = card("NVIDIA A40", "1", "0a");
    for part in [
        "kernels = 5\n",
        "[kernels]\n\"NVIDIA A40\" = \"fast\"\n",
        "[kernels.\"NVIDIA A40\"]\ndriver = \"1\"\nbuild = \"0a\"\n",
        "[kernels.\"NVIDIA A40\"]\ndriver = \"1\"\nbuild = \"0a\"\ntiles = [{ type = \"Q9_Z\" }]\n",
        "[kernels.\"NVIDIA A40\"]\ndriver = \"1\"\nbuild = \"0a\"\ntiles = [\
         { launched = \"alone\", type = \"S8_K\", rows = 1, columns = 32, parts = 1, forms = [[1, \"none\"]] }]\n",
    ] {
        let (_dir, path) = settings(&format!("port = 8083\n{part}"));
        assert_eq!(kept(&path, &a40), BTreeMap::new(), "{part}");
        Kept::open(path.clone()).keep(&a40, timed(&[9216])).unwrap();
        assert_eq!(kept(&path, &a40), timed(&[9216]), "{part}");
        assert!(
            fs::read_to_string(&path)
                .unwrap()
                .starts_with("port = 8083\n")
        );
    }
    let (_dir, path) = settings("[kernels.\"NVIDIA A40\"]\ndriver = 1\n");
    let other = card("NVIDIA L40", "1", "0a");
    Kept::open(path.clone())
        .keep(&other, timed(&[512]))
        .unwrap();
    assert_eq!(kept(&path, &other), timed(&[512]));
}
