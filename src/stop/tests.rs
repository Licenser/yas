use super::{Passed, StopFilter};
use proptest::collection::vec;
use proptest::prelude::*;

/// Where text ends: just before the earliest occurrence of any stop sequence.
fn first_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// `text` cut into pieces at the char boundaries nearest to `cuts`.
fn pieces(text: &str, cuts: &[usize]) -> Vec<String> {
    let mut at: Vec<usize> = cuts
        .iter()
        .map(|&c| {
            (0..=c.min(text.len()))
                .rev()
                .find(|&i| text.is_char_boundary(i))
                .unwrap()
        })
        .collect();
    at.extend([0, text.len()]);
    at.sort_unstable();
    at.windows(2).map(|w| text[w[0]..w[1]].to_owned()).collect()
}

#[test]
fn a_stop_split_over_pieces_ends_the_text_before_it() {
    let mut filter = StopFilter::new(["\nUser:".to_owned()]);
    assert_eq!(
        filter.push("The answer is 42."),
        Passed::Text("The answer is 42.".into())
    );
    assert_eq!(filter.push("\nUs"), Passed::Text(String::new()));
    assert_eq!(filter.push("ually"), Passed::Text("\nUsually".into()));
    assert_eq!(
        filter.push(" not.\nUser: more"),
        Passed::Stopped(" not.".into())
    );
}

#[test]
fn without_stops_text_passes_at_once() {
    let mut filter = StopFilter::new([String::new()]);
    assert_eq!(filter.push("any <text"), Passed::Text("any <text".into()));
    assert_eq!(filter.finish(), Passed::Text(String::new()));
}

/// A stop sequence that starts earlier ends the text, though one inside it is whole first.
#[test]
fn the_stop_that_starts_first_ends_the_text() {
    let stops = ["\n".to_owned(), "a\n\n".to_owned()];
    let mut filter = StopFilter::new(stops.clone());
    assert_eq!(filter.push("中a\n"), Passed::Text("中".into()));
    assert_eq!(filter.push("\n"), Passed::Stopped(String::new()));
    let mut ended = StopFilter::new(stops);
    assert_eq!(ended.push("中a\n"), Passed::Text("中".into()));
    assert_eq!(ended.finish(), Passed::Stopped("a".into()));
}

proptest! {
    /// However the text arrives, what passes is the text up to the first stop sequence.
    #[test]
    fn passed_text_is_the_text_before_the_first_stop(
        text in "[ab中\n]{0,24}",
        stops in vec("[ab中\n]{0,3}", 0..4),
        cuts in vec(0..30_usize, 0..8),
    ) {
        let mut filter = StopFilter::new(stops.clone());
        let mut passed = String::new();
        let mut stopped = false;
        for piece in pieces(&text, &cuts) {
            match filter.push(&piece) {
                Passed::Text(t) => passed.push_str(&t),
                Passed::Stopped(t) => {
                    passed.push_str(&t);
                    stopped = true;
                    break;
                }
            }
        }
        if !stopped {
            match filter.finish() {
                Passed::Text(t) => passed.push_str(&t),
                Passed::Stopped(t) => {
                    passed.push_str(&t);
                    stopped = true;
                }
            }
        }
        let end = first_stop(&text, &stops);
        prop_assert_eq!(stopped, end.is_some());
        prop_assert_eq!(passed, &text[..end.unwrap_or(text.len())]);
    }

    /// Text is held back only while it may still grow into a stop sequence.
    #[test]
    fn only_a_possible_start_of_a_stop_is_held(
        text in "[ab中\n]{0,24}",
        stops in vec("[ab中\n]{1,3}", 1..4),
        cuts in vec(0..30_usize, 0..8),
    ) {
        let mut filter = StopFilter::new(stops.clone());
        let (mut seen, mut passed) = (String::new(), 0);
        for piece in pieces(&text, &cuts) {
            seen.push_str(&piece);
            let Passed::Text(t) = filter.push(&piece) else { break };
            passed += t.len();
            let held = &seen[passed..];
            prop_assert!(
                held.is_empty() || stops.iter().any(|s| s.len() > held.len() && s.starts_with(held)),
                "holding {:?} for stops {:?}", held, stops
            );
        }
    }
}
