use super::{Copied, LATEST, LONGEST, RUN, Text};
use crate::tokens::{Position, TokenCount, TokenId};
use proptest::collection::vec;
use proptest::prelude::*;

fn tokens(ids: &[u32]) -> Vec<TokenId> {
    ids.iter().copied().map(TokenId).collect()
}

/// What `text` and `chain` copy by its definition: every earlier place looked at, the latest first.
fn scanned(text: &[TokenId], chain: &[TokenId], most: usize) -> Option<Copied> {
    let whole = [text, chain].concat();
    let run = whole.len().checked_sub(RUN)?;
    let same = |at: &usize| whole[at - RUN..*at] == whole[run..];
    let places = (RUN..=text.len()).rev().filter(|at| *at < whole.len());
    let mut best: Option<(usize, usize)> = None;
    for at in places.filter(same).take(LATEST) {
        let mut matched = RUN;
        while matched < LONGEST.min(at)
            && whole[at - matched - 1] == whole[whole.len() - matched - 1]
        {
            matched += 1;
        }
        if best.is_none_or(|(longest, _)| matched > longest) {
            best = Some((matched, at));
        }
    }
    let (matched, at) = best.filter(|_| most > 0)?;
    let mut copied = whole.clone();
    for from in at..at + most {
        copied.push(copied[from]);
    }
    Some(Copied {
        matched: TokenCount::of(matched),
        tokens: copied.split_off(whole.len()),
    })
}

/// What comes over a text.
#[derive(Clone, Debug)]
enum Event {
    Read(Vec<u32>),
    /// Reads again so many tokens from a place of the text.
    Again(usize, usize),
    /// Goes back by so many tokens.
    Back(usize),
    /// Asks what follows a chain, for so many tokens.
    Ask(Vec<u32>, usize),
}

fn events() -> impl Strategy<Value = Vec<Event>> {
    let few = 0..3_u32;
    let event = prop_oneof![
        3 => vec(few.clone(), 0..12).prop_map(Event::Read),
        2 => (0..99_usize, 1..50_usize).prop_map(|(from, count)| Event::Again(from, count)),
        1 => (0..60_usize).prop_map(Event::Back),
        4 => (vec(few, 0..6), 0..9_usize).prop_map(|(chain, most)| Event::Ask(chain, most)),
    ];
    vec(event, 1..40)
}

/// However a text grew and went back, it copies what a search of all of it finds.
#[test]
fn a_text_copies_what_a_search_of_it_finds() {
    proptest!(|(events in events())| {
        let (mut text, mut all) = (Text::default(), Vec::new());
        for event in events {
            match event {
                Event::Read(read) => {
                    text.read(&tokens(&read));
                    all.extend(tokens(&read));
                }
                Event::Again(from, count) => {
                    let again: Vec<_> = all.iter().skip(from).take(count).copied().collect();
                    text.read(&again);
                    all.extend(again);
                }
                Event::Back(by) => {
                    all.truncate(all.len().saturating_sub(by));
                    text.go_back(Position::after(all.len()));
                }
                Event::Ask(chain, most) => {
                    let chain = tokens(&chain);
                    prop_assert_eq!(text.after(&chain, most), scanned(&all, &chain, most));
                }
            }
        }
    });
}

/// A text that repeats itself is copied on past its end, however short what it repeats.
#[test]
fn a_repeating_text_is_copied_past_its_end() {
    proptest!(|(period in vec(0..9_u32, 1..12), times in 2..5_usize, most in 1..20_usize)| {
        let period = tokens(&period);
        let line: Vec<_> = period.iter().cycle().copied().take(period.len() * times + RUN + most).collect();
        let (read, next) = line.split_at(period.len() * times + RUN);
        let mut text = Text::default();
        text.read(read);
        let copied = text.after(&[], most).unwrap();
        prop_assert_eq!(copied.tokens, next);
    });
}

/// A copy to put away holds the same tokens, and copies the same once back.
#[test]
fn a_text_put_away_copies_the_same() {
    let read = tokens(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 4]);
    let mut text = Text::default();
    text.read(&read);
    let before = text.after(&[], 2);
    let mut back = text.bare();
    assert_eq!(back.after(&[], 2), before);
    assert_eq!(before.unwrap().tokens, tokens(&[5, 6]));
}
