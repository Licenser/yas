use super::{CoreWaits, waited};
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

#[test]
fn a_wait_is_the_second_count_of_its_line() {
    assert_eq!(waited("2597585 7820 2\n"), Some(Duration::from_nanos(7820)));
    assert_eq!(waited("2597585"), None);
    assert_eq!(waited(""), None);
}

/// Two busy threads on one core wait for each other, and a wait told once is not told again.
#[test]
fn threads_that_share_a_core_wait_for_it() {
    let Some(core) = core_affinity::get_core_ids().and_then(|cores| cores.last().copied()) else {
        return;
    };
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            core_affinity::set_for_current(core);
            while !done.load(Ordering::Relaxed) {
                spin_loop();
            }
        });
        let waiting = scope.spawn(|| {
            core_affinity::set_for_current(core);
            let waits = CoreWaits::of_this_thread();
            let told = waits.map(|mut waits| {
                let mut all = Duration::ZERO;
                while all.is_zero() {
                    all += waits.since();
                }
                (all, waits.told)
            });
            done.store(true, Ordering::Relaxed);
            told
        });
        if let Some((all, counted)) = waiting.join().unwrap() {
            assert!(all <= counted, "{all:?} of {counted:?}");
        }
    });
}
