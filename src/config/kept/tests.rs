use super::{Kept, New, TimedModel};
use crate::alone::prices::{Price, Product};
use crate::backend::ReadShape;
use crate::gpu::{Choice, Identity, Kind, Launched, Ranked, Soonest, TileShape, Way, Written};
use crate::model_files::NumberFormat;
use crate::quant::WeightType;
use crate::quant::exl3::Bits;
use crate::quant::stq::Rate;
use crate::tokens::TokenCount;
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

/// The soonest forms of one matrix of each of `rows` rows, and of as many in STQ and in EXL3.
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
        let forms = [(1, vec!["words"]), (4, vec![other, "words"])];
        let forms = toml::Value::try_from(forms).unwrap();
        (shape, forms.try_into().unwrap())
    };
    let in_stq = Kind::Stq(Rate::new(42).unwrap().into());
    let in_exl3 = Kind::Stq(Bits::new(12).unwrap().into());
    let kinds = [
        (Launched::Alone, Kind::Rows(WeightType::S8_K)),
        (Launched::Together, in_stq),
        (Launched::Together, in_exl3),
    ];
    let of_all = |&rows: &u32| kinds.map(|(launched, kind)| of(rows, launched, kind));
    rows.iter().flat_map(of_all).collect()
}

/// [`timed`] as a card gives it.
fn tiles(rows: &[u32]) -> New {
    New {
        tiles: timed(rows),
        ..New::default()
    }
}

/// What the settings at `path` keep of `card`.
fn kept(path: &Path, card: &Identity) -> BTreeMap<TileShape, Soonest> {
    Kept::open(path.to_owned()).tiles_of(card).collect()
}

/// What was timed is there at the next start, for that card with that driver and those kernels alone, and is
/// replaced once either changed.
#[test]
fn what_was_timed_holds_for_the_same_card_driver_and_kernels() {
    let (_dir, path) = settings("");
    let card_now = card("NVIDIA A40", "620.73.04", "0a");
    let mut file = Kept::open(path.clone());
    file.keep(&card_now, tiles(&[9216, 3072])).unwrap();
    assert_eq!(
        file.tiles_of(&card_now).collect::<BTreeMap<_, _>>(),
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
    file.keep(&changed[2], tiles(&[512])).unwrap();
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
    files[0].keep(&first, tiles(&[9216])).unwrap();
    files[1].keep(&first, tiles(&[3072])).unwrap();
    files[1].keep(&second, tiles(&[512])).unwrap();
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
            file.keep(&a40, tiles(&rows)).unwrap();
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
        Kept::open(path.clone()).keep(&a40, tiles(&[9216])).unwrap();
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
        .keep(&other, tiles(&[512]))
        .unwrap();
    assert_eq!(kept(&path, &other), timed(&[512]));
}

/// The choices of every kind are there at the next start beside the tiles, those timed with further counts of tokens go
/// beside the others, and a model counts as timed with the options that it was timed with alone.
#[test]
fn choices_go_beside_those_there() {
    let kind = Kind::Rows(WeightType::Q4_K);
    let (rows, columns) = (2048, 2048);
    let read = |write| Choice::StreamRead {
        shape: ReadShape {
            down: WeightType::Q4_K,
            copies: 4,
            dim: 2048,
            rank: 256,
            apart: true,
        },
        up: WeightType::Q5_K,
        write,
        router: write.map(|_| WeightType::Q8_0),
    };
    let choices = [
        Choice::FewTokens {
            launched: Launched::Together,
            kind,
            rows,
            columns,
        },
        Choice::SpreadBlocks {
            kind,
            rows,
            columns,
        },
        Choice::FirstChunk {
            kind,
            rows,
            columns,
        },
        Choice::SpreadLoads {
            kind: WeightType::IQ3_S,
            rows,
            columns,
            grouped: true,
        },
        read(None),
        read(Some(Written::Summed)),
        read(Some(Written::Parts(8))),
        Choice::SharedExpert {
            kind,
            rows,
            columns,
            experts: 128,
            picks: 8,
        },
    ];
    let ranked = |tokens: u32| Ranked {
        tokens: TokenCount(tokens),
        ways: vec![Way::UpTo12Warps, Way::ByColumns],
        begun: Way::ByColumns,
    };
    let model = |fp8_products| TimedModel {
        model: "Qwen4".to_owned(),
        context: TokenCount(4096),
        f16_products: false,
        fp8_products,
    };
    let new = |tokens: &[u32], fp8_products| New {
        choices: choices
            .iter()
            .map(|&choice| (choice, tokens.iter().map(|&count| ranked(count)).collect()))
            .collect(),
        model: Some(model(fp8_products)),
        ..New::default()
    };
    let (_dir, path) = settings("");
    let a40 = card("NVIDIA A40", "1", "0a");
    let mut file = Kept::open(path.clone());
    file.keep(&a40, tiles(&[9216])).unwrap();
    // What passes timed before others had no room.
    let part = New {
        model: None,
        ..new(&[1], false)
    };
    file.keep(&a40, part).unwrap();
    let there = Kept::open(path.clone());
    assert_eq!(there.choices_of(&a40).count(), choices.len());
    assert!(!there.has_timed(&a40, &model(false)));
    file.keep(&a40, new(&[1, 16], false)).unwrap();
    assert!(!Kept::open(path.clone()).has_timed(&a40, &model(true)));
    file.keep(&a40, new(&[2, 16], true)).unwrap();
    let there = Kept::open(path.clone());
    let want = [1, 2, 16].map(ranked).to_vec();
    assert_eq!(
        there.choices_of(&a40).collect::<Vec<_>>(),
        choices.map(|choice| (choice, want.clone()))
    );
    assert_eq!(kept(&path, &a40), timed(&[9216]));
    assert!(
        [false, true]
            .iter()
            .all(|&fp8| there.has_timed(&a40, &model(fp8)))
    );
    assert!(!there.has_timed(&card("NVIDIA A40", "2", "0a"), &model(true)));
}

/// The prices of products are there at the next start beside what else was timed, a new one in place of the last.
#[test]
fn prices_go_beside_those_there() {
    let (_dir, path) = settings("");
    let card = card("NVIDIA A40", "CUDA 13.4", "build A");
    let [dense, other] = [NumberFormat::Q4_K, NumberFormat::Q8_K].map(Product::Dense);
    let price = |start| Price {
        start,
        each_gib: 1500.5,
    };
    let mut kept = Kept::open(path.clone());
    kept.keep(&card, tiles(&[512])).unwrap();
    for prices in [
        vec![(dense, price(3.0))],
        vec![(other, price(4.0)), (dense, price(5.0))],
    ] {
        let new = New {
            prices,
            ..New::default()
        };
        kept.keep(&card, new).unwrap();
    }
    let kept = Kept::open(path);
    assert_eq!(kept.price_of(&card, &dense), Some(price(5.0)));
    assert_eq!(kept.price_of(&card, &other), Some(price(4.0)));
    assert_eq!(
        kept.price_of(&card, &Product::DenseRead(NumberFormat::Q4_K)),
        None
    );
    assert_eq!(kept.tiles_of(&card).count(), 3);
}
