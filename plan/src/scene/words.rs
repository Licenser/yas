//! The words and figures of the scene's labels and hover panels.

use super::drawing::Words;
use super::{Component, Link, Linked, Scene, Source, What};
use crate::units::{Bytes, PerSecond, Rate, Saturation, Share};

/// Gives each part and link of `scene`, of GLADOS's work, what its hover panel says; gives the words of the labels.
pub(super) fn tell(scene: &mut Scene) -> Words {
    let timed = scene.steps_per_second.is_some();
    let parts = scene.components.iter();
    let names: Vec<String> = parts.map(|part| part.name.clone()).collect();
    for part in &mut scene.components {
        part.hover = component_hover(part, &names, timed);
    }
    for link in &mut scene.links {
        link.hover = link_hover(link, &names, timed);
    }
    let parts = scene.components.iter();
    let links = scene.links.iter();
    Words {
        parts: parts
            .map(|part| [part.name.clone(), state(part, timed)])
            .collect(),
        links: links.map(|link| link_lines(link, timed)).collect(),
    }
}

/// The lines of a queue's label: its name and how busy it was, and what moved over it.
fn link_lines(link: &Link, timed: bool) -> Vec<[String; 2]> {
    let Linked::Queue { name, ways, .. } = &link.what else {
        return Vec::new();
    };
    let flows = ways.iter().flat_map(|way| [way.plan, way.picks]).flatten();
    let moved = flows
        .map(|flow| flow.bytes.0)
        .reduce(|all, bytes| all + bytes);
    let moved = moved.map_or("no steps".to_owned(), |bytes| rate(Rate(bytes)));
    vec![
        [name.clone(), busy(link.saturation, timed)],
        [String::new(), moved],
    ]
}

/// A saturation as a percentage, or that there is none.
fn percent(saturation: Option<Saturation>) -> String {
    saturation.map_or("no saturation".to_owned(), |saturation| {
        format!("{:.0}%", saturation.0 * 100.0)
    })
}

/// How busy something was, as `saturation` tells: without one, whether that is as no time was `timed`.
fn busy(saturation: Option<Saturation>, timed: bool) -> String {
    match saturation {
        None if timed => "not measured".to_owned(),
        saturation => percent(saturation),
    }
}

/// How busy `part` was, or how full; a memory without places for experts is unused.
fn state(part: &Component, timed: bool) -> String {
    match part.what {
        What::Memory { .. } if part.saturation.is_none() => "unused".to_owned(),
        _ => busy(part.saturation, timed),
    }
}

/// Bytes a second in gigabytes or megabytes.
pub(super) fn rate(rate: Rate) -> String {
    match rate.0 {
        bytes if bytes >= 1e9 => format!("{:.2} GB/s", bytes / 1e9),
        bytes => format!("{:.0} MB/s", bytes / 1e6),
    }
}

/// What the answer under way does, `tokens` a second where it writes, and the share of the passes' time `waited`.
pub(super) fn summary(reading: bool, tokens: Option<PerSecond>, waited: Option<Share>) -> String {
    let does = match tokens {
        _ if reading => "reading the prompt".to_owned(),
        Some(tokens) => format!("{} tok/s", figure(tokens)),
        None => return "idle".to_owned(),
    };
    match waited {
        Some(waited) => {
            let percent = waited.0 * 100.0;
            format!("{does} · waited for moves {percent:.0}% of the time")
        }
        None => does,
    }
}

fn gib(bytes: Bytes) -> String {
    format!("{:.1} GiB", bytes.0 as f64 / f64::from(1u32 << 30))
}

fn each(per: PerSecond) -> String {
    format!("{}/s", figure(per))
}

fn figure(per: PerSecond) -> String {
    match per.0 {
        many if many >= 10.0 => format!("{many:.0}"),
        few => format!("{few:.1}"),
    }
}

/// What a part's hover panel says, `names` naming every component; `timed` tells whether any time passed.
fn component_hover(part: &Component, names: &[String], timed: bool) -> Vec<String> {
    let of = match part.source {
        Source::Timed => "as timed",
        Source::Modelled => "by GLADOS's model",
        Source::Held => "of its places",
    };
    let mut lines = vec![format!("{}: {} {of}", part.name, state(part, timed))];
    match part.what {
        What::Disk { reading, .. } => lines.push(format!("{} reads under way", reading.0)),
        What::Memory {
            taken,
            places,
            drops,
            ..
        } => {
            lines.push(format!("holds {} of {}", gib(taken), gib(places)));
            if let Some(drops) = drops {
                lines.push(format!("drops {} experts", each(drops)));
            }
        }
        What::Device { pool, .. } => {
            let pool = names.get(usize::from(pool.0)).map_or("?", String::as_str);
            lines.push(format!("runs the experts {pool} holds"));
        }
    }
    lines
}

/// What the hover panel of a link of GLADOS's work says, as [`component_hover`].
fn link_hover(link: &Link, names: &[String], timed: bool) -> Vec<String> {
    let name = |id: super::ComponentId| names.get(id.0 as usize).map_or("?", String::as_str);
    match &link.what {
        Linked::Weights { .. } => Vec::new(),
        Linked::Runs => {
            let [device, pool] = link.ends.map(name);
            vec![format!(
                "{device} runs from {pool}: {}",
                busy(link.saturation, timed)
            )]
        }
        Linked::Queue {
            name: queue,
            running,
            ways,
        } => {
            let mut lines = vec![
                format!("{queue}: {}", busy(link.saturation, timed)),
                format!("{} copies running", running.0),
            ];
            for way in ways {
                lines.push(format!(
                    "{} → {}, {}",
                    name(way.from),
                    name(way.to),
                    way.rate.map_or_else(
                        || "speed not measured".to_owned(),
                        |most| format!("at most {}", rate(most))
                    )
                ));
                let moved = |by: &str, flow: Option<super::Flowing>| match flow {
                    Some(flow) => format!("  {by}: {}, {}", rate(flow.bytes), each(flow.moves)),
                    None => format!("  {by}: no steps"),
                };
                lines.push(moved("plan", way.plan));
                lines.push(moved("picks", way.picks));
                if let Some(waits) = way.slot_waits.filter(|waits| waits.0 > 0.0) {
                    lines.push(format!("  waited for a slot {}", each(waits)));
                }
            }
            lines
        }
    }
}
