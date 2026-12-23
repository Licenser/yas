use super::super::tests::live;
use super::super::{Linked, Names, Scene, What, scene};
use super::{Coming, DOTS, Load, loading};
use crate::flow::{Flows, Now};
use crate::live::pool_of;
use crate::units::{Bytes, MoveCount, Rate, Seconds};
use proptest::collection::vec;
use proptest::prelude::*;

const GB: u64 = 1_000_000_000;

fn coming(done: u64, total: u64, rate: Option<f64>) -> Coming {
    Coming {
        done: Bytes(done),
        total: Bytes(total),
        rate: rate.map(Rate),
    }
}

/// Weights of up to a TB, of which some have come, at up to 40 GB/s.
fn weights() -> impl Strategy<Value = Coming> {
    let total = prop_oneof![Just(0), 1..=1000 * GB];
    let rate = proptest::option::of(0.0..4e10_f64);
    (total, 0.0..=1.0_f64, rate).prop_map(|(total, share, rate)| {
        let done = (total as f64 * share) as u64;
        coming(done.min(total), total, rate)
    })
}

fn load() -> impl Strategy<Value = Load> {
    let cards = vec(weights(), 0..5);
    (weights(), weights(), cards).prop_map(|(read, memory, cards)| Load {
        step: "reading the weights".to_owned(),
        read,
        left: None,
        memory,
        cards: (0..).zip(cards).collect(),
    })
}

/// The labels of the parts, then those of the links that have one.
fn labels(scene: &Scene) -> Vec<String> {
    let parts = scene.components.iter().map(|part| &part.label);
    let links = scene.links.iter().filter_map(|link| link.label.as_ref());
    parts
        .chain(links)
        .map(|label| label.lines.join(" / "))
        .collect()
}

#[test]
fn a_load_shows_what_has_come_and_how_fast() {
    let scene = loading(&Load {
        step: "reading the weights".to_owned(),
        read: coming(52 * GB, 80 * GB, Some(5.1e9)),
        left: Some(Seconds(5.4)),
        memory: coming(3 * GB / 2, 4 * GB, None),
        cards: vec![
            (1, coming(31 * GB, 41 * GB, Some(3.9e9))),
            (0, coming(0, 0, None)),
        ],
    });
    assert_eq!(
        scene.summary,
        "reading the weights · 52 of 80 GB · 5.10 GB/s · about 6 s left"
    );
    let want = [
        "Disk",
        "RAM  1.5 of 4.0 GB",
        "VRAM  31 of 41 GB",
        "VRAM",
        "CPU",
        "GPU 1",
        "GPU 0",
        "5.10 GB/s",
        "3.90 GB/s",
    ];
    assert_eq!(labels(&scene), want);
}

/// A step without weights under way is told alone, and what is not known is left out.
#[test]
fn a_load_tells_only_what_it_knows() {
    let told = |read: Coming, left: Option<f64>| {
        let load = Load {
            step: "a step".to_owned(),
            read,
            left: left.map(Seconds),
            memory: Coming::default(),
            cards: Vec::new(),
        };
        loading(&load).summary
    };
    assert_eq!(told(coming(0, 0, None), None), "a step");
    assert_eq!(
        told(coming(GB / 5, GB / 2, None), None),
        "a step · 200 of 500 MB"
    );
    let slow = told(coming(0, 600 * GB, Some(1e9)), Some(600.0));
    assert_eq!(slow, "a step · 0 of 600 GB · 1.00 GB/s · about 10 min left");
    let begun = told(coming(0, 600 * GB, Some(1e9)), None);
    assert_eq!(begun, "a step · 0 of 600 GB · 1.00 GB/s");
    assert_eq!(told(coming(GB, GB, None), None), "a step · 1.0 of 1.0 GB");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// A load is drawn on the machine that GLADOS's work is drawn on after it: each part and link is of the same kind, in
    /// the same place.
    #[test]
    fn a_load_is_drawn_where_the_work_is_drawn_after_it(load in load()) {
        let machine = live(load.cards.len());
        let now = Now { taken: Vec::new(), running: Vec::new(), reading: MoveCount(0) };
        let work = scene(&machine, &Names::of(&machine), &Flows::default(), &now, false);
        let drawn = loading(&load);
        let parts = |scene: &Scene| -> Vec<_> {
            scene.components.iter().map(|part| (part.look, part.picture)).collect()
        };
        let links = |scene: &Scene| -> Vec<_> {
            scene.links.iter().map(|link| (link.ends, link.curve)).collect()
        };
        prop_assert_eq!(parts(&drawn), parts(&work));
        prop_assert_eq!(links(&drawn), links(&work));
    }

    /// Each memory's bar is the share of its own weights that has come, and only a link over which weights come has dots
    /// and a speed.
    #[test]
    fn bars_and_links_go_by_what_comes(load in load()) {
        let scene = loading(&load);
        let mut shares = vec![None, load.memory.share()];
        shares.extend(load.cards.iter().map(|(_, coming)| coming.share()));
        shares.resize(scene.components.len(), None);
        let bars: Vec<_> = scene.components.iter().map(|part| part.bar.map(|bar| bar.share)).collect();
        prop_assert_eq!(bars, shares);
        let pool = |id: super::super::ComponentId| match scene.components[id.0 as usize].what {
            What::Disk { pool, .. } | What::Memory { pool, .. } | What::Device { pool, .. } => pool,
        };
        for link in &scene.links {
            let Linked::Weights { rate, dots } = link.what else {
                prop_assert!(link.label.is_none());
                continue;
            };
            let to = pool(link.ends[1]);
            let cards = load.cards.iter().enumerate();
            let mut card = cards.filter(|(card, _)| pool_of(*card) == to).map(|(_, (_, its))| its);
            let want = card.next().unwrap_or(&load.read).rate.filter(|rate| rate.0 > 0.0);
            prop_assert_eq!(rate, want);
            prop_assert_eq!(link.label.is_some(), want.is_some());
            prop_assert!(dots <= DOTS && (dots > 0) == want.is_some());
        }
    }
}
