use super::{Lay, Placed, Ran};
use std::collections::BTreeMap;
#[cfg(feature = "probes")]
use std::collections::BTreeSet;
use std::ffi::CStr;
use std::fs;

/// The scripts that read the probes: the lanes of work, the crew's rows, the experts that change places, how the
/// experts on no card are split, where the picked experts lay and ran, which were picked, and the time
/// by region.
#[cfg(feature = "probes")]
const SCRIPTS: [&str; 7] = [
    include_str!("../../tools/trace/lanes.bt"),
    include_str!("../../tools/trace/rows.bt"),
    include_str!("../../tools/trace/experts.bt"),
    include_str!("../../tools/trace/split.bt"),
    include_str!("../../tools/trace/places.bt"),
    include_str!("../../tools/trace/picks.bt"),
    include_str!("../../tools/trace/regions.bt"),
];

/// The `yas` probes in this binary's `stapsdt` notes, each name with its number of arguments.
fn probes() -> BTreeMap<String, usize> {
    let elf = fs::read("/proc/self/exe").unwrap();
    let int = |at: usize, size: usize| {
        let bytes = &elf[at..at + size];
        bytes.iter().rev().fold(0, |n, &b| n << 8 | usize::from(b))
    };
    let (sections, size, count, names) = (int(0x28, 8), int(0x3a, 2), int(0x3c, 2), int(0x3e, 2));
    let header = |i: usize| sections + i * size;
    let strings = int(header(names) + 24, 8);
    let name = |i| CStr::from_bytes_until_nul(&elf[strings + int(header(i), 4)..]).unwrap();
    let Some(notes) = (0..count).find(|&i| name(i) == c".note.stapsdt") else {
        return BTreeMap::new();
    };
    let mut at = int(header(notes) + 24, 8);
    let end = at + int(header(notes) + 32, 8);
    let mut found = BTreeMap::new();
    while at < end {
        let (name_size, desc_size) = (int(at, 4), int(at + 4, 4));
        let desc = at + 12 + name_size.next_multiple_of(4);
        // The probe's address, the base it is relative to and its semaphore come first.
        let mut fields = elf[desc + 24..desc + desc_size].split(|&b| b == 0);
        let mut field = || String::from_utf8(fields.next().unwrap().to_vec()).unwrap();
        let (provider, probe, args) = (field(), field(), field());
        if provider == "yas" {
            let args = args.split_whitespace().count();
            let known = found.insert(probe.clone(), args);
            assert!(
                known.is_none_or(|n| n == args),
                "{probe} takes {args} arguments"
            );
        }
        at = desc + desc_size.next_multiple_of(4);
    }
    found
}

/// The script's code without its strings, comments and the line that names its interpreter.
#[cfg(feature = "probes")]
fn code(script: &str) -> String {
    let mut code = String::new();
    let of_code = |line: &&str| !line.trim_start().starts_with("//") && !line.starts_with("#!");
    for line in script.lines().filter(of_code) {
        let (mut quoted, mut escaped) = (false, false);
        for c in line.chars() {
            match (quoted, escaped, c) {
                (true, false, '\\') => escaped = true,
                (true, true, _) => escaped = false,
                (_, false, '"') => quoted = !quoted,
                (false, _, c) => code.push(c),
                (true, false, _) => {}
            }
        }
        code.push('\n');
    }
    code
}

/// Each probe `script` attaches to by name, with how many of its arguments it reads.
#[cfg(feature = "probes")]
fn attached(script: &str) -> BTreeMap<String, usize> {
    let mut blocks = Vec::new();
    let (mut head, mut body, mut depth) = (String::new(), String::new(), 0);
    for c in code(script).chars() {
        match (c, depth) {
            ('{', 0) => depth = 1,
            ('}', 1) => {
                blocks.push((std::mem::take(&mut head), std::mem::take(&mut body)));
                depth = 0;
            }
            (c, 0) => head.push(c),
            (c, _) => {
                depth += usize::from(c == '{');
                depth -= usize::from(c == '}');
                body.push(c);
            }
        }
    }
    let mut attached = BTreeMap::new();
    for (head, body) in blocks {
        let read = body
            .match_indices("arg")
            .filter_map(|(at, _)| {
                let digits = body[at + 3..].split(|c: char| !c.is_ascii_digit()).next()?;
                digits.parse::<usize>().ok().map(|n| n + 1)
            })
            .max()
            .unwrap_or(0);
        let names = head.split(',').filter_map(|point| {
            let name = point
                .split_whitespace()
                .next()?
                .strip_prefix("usdt:*:yas:")?;
            (!name.contains('*')).then(|| name.to_owned())
        });
        for name in names {
            assert!(
                attached.insert(name.clone(), read).is_none(),
                "{name} twice"
            );
        }
    }
    attached
}

#[cfg(feature = "probes")]
#[test]
fn work_that_starts_is_done_and_work_that_is_done_started() {
    let probes = probes();
    let pairs = probes
        .keys()
        .filter_map(|name| match name.rsplit_once('_') {
            Some((kind, "start")) => Some((name, format!("{kind}_done"))),
            Some((kind, "done")) => Some((name, format!("{kind}_start"))),
            _ => None,
        });
    for (name, partner) in pairs {
        assert!(probes.contains_key(&partner), "{name} without {partner}");
    }
}

#[cfg(feature = "probes")]
#[test]
fn the_scripts_read_every_probe_by_its_arguments() {
    let probes = probes();
    let mut read = BTreeSet::new();
    for (name, args) in SCRIPTS.into_iter().flat_map(attached) {
        let has = probes.get(&name).copied();
        assert!(
            has.is_some_and(|has| args <= has),
            "{name} has {has:?} arguments"
        );
        read.insert(name);
    }
    assert!(read.iter().eq(probes.keys()), "{read:?} of {probes:?}");
}

/// A build without the `probes` feature carries no probe for a tracer to attach to.
#[cfg(not(feature = "probes"))]
#[test]
fn a_build_without_the_feature_carries_no_probes() {
    assert_eq!(probes(), BTreeMap::new());
}

/// Picked experts count by the place that ran them, the host those no card ran, and those that lay
/// in more than one place apart: on several cards, on a card and in memory too, and those of them
/// the pass's card ran. One copied over from memory lay in one place.
#[test]
fn picked_experts_count_by_where_they_lay_and_ran() {
    let lay = |here, others, memory, ran| Lay {
        here,
        others,
        memory,
        ran,
    };
    let placed = Placed::of([
        lay(true, 0, false, Ran::Here),
        lay(true, 1, true, Ran::Here),
        lay(false, 2, false, Ran::Other),
        lay(false, 1, true, Ran::Other),
        lay(false, 0, true, Ran::Host),
        lay(false, 0, true, Ran::Here),
    ]);
    let expected = Placed {
        picked: 6,
        here: 3,
        other: 2,
        doubled: 3,
        cards: 2,
        backed: 2,
        doubled_here: 1,
    };
    assert_eq!(placed, expected);
    assert_eq!(Placed::of([]), Placed::default());
}
