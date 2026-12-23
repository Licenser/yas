use super::super::tests::machines;
use super::super::{Component, Names, Scene, What, scene};
use super::{Frame, LETTERING, Label, Look, PAD};
use crate::flow::{By, Flows, Now};
use crate::machine::Machine;
use crate::units::{Bytes, DeviceId, LaneId, MoveCount, Seconds};
use proptest::collection::vec;
use proptest::prelude::*;

/// A machine with names of up to forty characters for its parts.
fn named() -> impl Strategy<Value = (Machine, Names)> {
    machines().prop_flat_map(|machine| {
        let name = || "[A-Za-z0-9 ·]{1,40}";
        let names = (
            vec(name(), machine.pools.len()),
            vec(name(), machine.lanes.len()),
            vec(name(), machine.devices.len()),
        );
        let names = names.prop_map(|(pools, lanes, devices)| Names {
            pools,
            lanes,
            devices,
        });
        (Just(machine), names)
    })
}

/// Every label of the scene: the parts' and the links'.
fn labels(scene: &Scene) -> Vec<&Label> {
    let parts = scene.components.iter().map(|part| &part.label);
    parts
        .chain(scene.links.iter().filter_map(|link| link.label.as_ref()))
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// On any machine, however long its names and figures, every label holds its text in the
    /// lettering, no label meets another label or a picture, and all lie within the drawing. A graphics card holds its
    /// own memory and what runs from it, and meets nothing else.
    #[test]
    fn labels_hold_their_text_and_meet_nothing(
        (machine, names) in named(),
        moves in vec((0_u16..16, 0_u64..1 << 36), 0..12),
        runs in vec((0_u16..4, 0_u64..1 << 34), 0..6),
        ticks in 0_u32..2048,
    ) {
        let mut flows = Flows::default();
        let lanes = machine.lanes.len() as u16;
        for (lane, bytes) in moves {
            flows.moved(LaneId(lane % lanes), By::Plan, Bytes(bytes));
        }
        for (device, bytes) in runs {
            let device = device % machine.devices.len() as u16;
            flows.ran(DeviceId(device), Bytes(bytes), None);
        }
        flows.stepped(Seconds(f64::from(ticks) / 1024.0), Seconds(0.0));
        let now = Now { taken: Vec::new(), running: Vec::new(), reading: MoveCount(0) };
        let scene = scene(&machine, &names, &flows, &now, false);

        let labels = labels(&scene);
        let pictures: Vec<Frame> = scene.components.iter().map(|part| part.picture).collect();
        let drawing = Frame { x: 0.0, y: 0.0, width: scene.size.x, height: scene.size.y };
        for label in &labels {
            let widest = label.lines.iter().map(|line| line.chars().count()).max().unwrap_or(0);
            let text = Frame {
                x: label.frame.x + PAD,
                y: label.frame.y + PAD,
                width: widest as f64 * LETTERING.advance,
                height: label.lines.len() as f64 * LETTERING.line,
            };
            prop_assert!(text.right() <= label.frame.right() && text.bottom() <= label.frame.bottom(), "{:?}", label);
            let inside = drawing.x <= label.frame.x && drawing.y <= label.frame.y;
            prop_assert!(inside && label.frame.right() <= drawing.right() && label.frame.bottom() <= drawing.bottom(), "{:?}", label);
            for picture in &pictures {
                prop_assert!(!label.frame.meets(picture), "{:?} on {:?}", label, picture);
            }
        }
        for (at, one) in labels.iter().enumerate() {
            for other in &labels[at + 1..] {
                prop_assert!(!one.frame.meets(&other.frame), "{:?} on {:?}", one, other);
            }
        }
        for picture in &pictures {
            prop_assert!(picture.right() <= drawing.right() && picture.bottom() <= drawing.bottom());
        }
        for (at, one) in pictures.iter().enumerate() {
            prop_assert!(pictures[at + 1..].iter().all(|other| !one.meets(other)), "{:?}", one);
        }

        let pool = |part: &Component| match part.what {
            What::Disk { pool, .. } | What::Memory { pool, .. } | What::Device { pool, .. } => pool,
        };
        let memories: Vec<_> = scene.components.iter().filter(|part| part.look == Look::Chips).collect();
        prop_assert_eq!(scene.cards.len(), memories.len());
        for (at, (card, memory)) in scene.cards.iter().zip(memories).enumerate() {
            for part in &scene.components {
                for frame in [part.picture, part.label.frame] {
                    let holds = card.x < frame.x && card.y < frame.y && frame.right() < card.right() && frame.bottom() < card.bottom();
                    let own = pool(part) == pool(memory);
                    prop_assert!(if own { holds } else { !card.meets(&frame) }, "{:?} and {:?}", card, part);
                }
            }
            let links = scene.links.iter().filter_map(|link| link.label.as_ref());
            let mut others = links.map(|label| &label.frame).chain(&scene.cards[at + 1..]);
            prop_assert!(others.all(|other| !card.meets(other)), "{:?}", card);
            prop_assert!(card.x >= 0.0 && card.y >= 0.0 && card.right() <= drawing.right() && card.bottom() <= drawing.bottom());
        }
    }
}
