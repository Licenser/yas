use super::{After, Following};
use crate::tokens::TokenCount;
use proptest::collection::vec;
use proptest::prelude::*;
use std::time::{Duration, Instant};

/// The fewest tokens of a long read.
const LONG: TokenCount = TokenCount(1_024);

/// A request: the gap before it in milliseconds, the tokens it read and answered, and how its answer ended.
type Request = (u64, u32, u32, After);

/// Up to 24 requests, gaps from none to a few minutes.
fn requests() -> impl Strategy<Value = Vec<Request>> {
    let after = prop::sample::select(After::ALL.to_vec());
    vec((0_u64..200_000, 0_u32..10_000, 0_u32..2_000, after), 0..24)
}

/// What follows the answers of `requests`, served in turn from a load at `start`, each answer taking no time.
fn served(start: Instant, requests: &[Request]) -> Following {
    let mut following = Following::new(start, LONG);
    let mut at = start;
    for &(gap, read, answered, ended) in requests {
        at += Duration::from_millis(gap);
        let began = following.began(at);
        following.ended(began, TokenCount(read), TokenCount(answered), ended, at);
    }
    following
}

/// The requests of `requests` that follow an answer that ended as `after`, the first one following the load.
fn after(requests: &[Request], after: After) -> Vec<Request> {
    let before = [After::Load]
        .into_iter()
        .chain(requests.iter().map(|&(_, _, _, ended)| ended));
    let paired = before.zip(requests.iter().copied());
    paired
        .filter(|&(before, _)| before == after)
        .map(|(_, request)| request)
        .collect()
}

proptest! {
    /// What follows each way an answer ends is learned only from the requests that came after such an answer.
    #[test]
    fn each_ending_learns_from_the_requests_after_it(requests in requests()) {
        let following = served(Instant::now(), &requests);
        for way in After::ALL {
            let its = after(&requests, way);
            let followed = following.after(way);
            prop_assert_eq!(followed.requests, its.len() as u64);
            let reads = its.iter().map(|&(_, read, _, _)| f64::from(read));
            let (least, most) = reads.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, m), r| (l.min(r), m.max(r)));
            if !its.is_empty() {
                prop_assert!(least <= followed.read() && followed.read() <= most, "{} of {}..{}", followed.read(), least, most);
            }
            let long: Vec<u32> = its.iter().map(|&(_, read, _, _)| read).filter(|&read| read >= LONG.0).collect();
            prop_assert_eq!(followed.long, long.len() as u64);
            let sum: u64 = long.iter().copied().map(u64::from).sum();
            prop_assert_eq!(followed.long_read, sum);
        }
    }

    /// The work done before the next request is at most what the gaps allow, less the longer the work takes, and
    /// never less where every gap is longer.
    #[test]
    fn the_work_done_in_the_gaps_grows_with_them(requests in requests(), takes in 1_u64..100_000, more in 1_u64..100_000) {
        let longer: Vec<Request> = requests.iter().map(|&(gap, read, answered, ended)| (gap + more, read, answered, ended)).collect();
        let (following, later) = (served(Instant::now(), &requests), served(Instant::now(), &longer));
        let ms = Duration::from_millis;
        for way in After::ALL {
            let followed = following.after(way);
            let done = followed.done(ms(takes));
            let gaps: Vec<u64> = after(&requests, way).iter().map(|&(gap, _, _, _)| gap).collect();
            let allowed = gaps.iter().map(|&gap| (ms(gap).as_secs_f64() / ms(takes).as_secs_f64()).min(1.0));
            let allowed = allowed.sum::<f64>() / f64::from(u32::try_from(gaps.len().max(1)).unwrap_or(u32::MAX));
            prop_assert!((0.0..=1.0).contains(&done), "{}", done);
            prop_assert!(gaps.is_empty() || done <= allowed + f64::EPSILON, "{} done of {} allowed", done, allowed);
            prop_assert!(followed.done(ms(takes + more)) <= done);
            prop_assert!(later.after(way).done(ms(takes)) >= done);
        }
    }

    /// At least half the requests after an ending came within the span given for them, and fewer than half within
    /// half of it, where that is more than the first doubling.
    #[test]
    fn half_the_requests_came_within_the_span_given(requests in requests()) {
        let following = served(Instant::now(), &requests);
        for way in After::ALL {
            let gaps: Vec<u64> = after(&requests, way).iter().map(|&(gap, _, _, _)| gap).collect();
            let Some(within) = following.after(way).half_within() else {
                prop_assert!(gaps.is_empty());
                continue;
            };
            let within = u64::try_from(within.as_millis()).unwrap_or(u64::MAX);
            let came = |by: u64| gaps.iter().filter(|&&gap| gap < by).count() * 2;
            prop_assert!(came(within) >= gaps.len());
            if within > 2 {
                prop_assert!(came(within / 2) < gaps.len());
            }
        }
    }
}

/// A request follows the answer before it, the first one the load, after the time since that ended.
#[test]
fn a_request_follows_the_answer_before_it() {
    let start = Instant::now();
    let mut following = Following::new(start, LONG);
    let first = following.began(start + Duration::from_millis(5));
    assert_eq!(first, (After::Load, Duration::from_millis(5)));
    let end = start + Duration::from_secs(2);
    following.ended(
        first,
        TokenCount(30),
        TokenCount(200),
        After::ToolCalls,
        end,
    );
    let second = following.began(end + Duration::from_secs(3));
    assert_eq!(second, (After::ToolCalls, Duration::from_secs(3)));
}
