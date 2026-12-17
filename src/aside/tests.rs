use super::Aside;
use std::sync::mpsc::{channel, sync_channel};
use std::sync::{Arc, Mutex};

/// A value is handed over while the thread is still at the one before, and dropping the thread
/// waits until it has done all of them, in turn.
#[test]
fn values_are_handed_over_at_once_and_all_done_at_the_end() {
    let done = Arc::new(Mutex::new(Vec::new()));
    let (go, gate) = sync_channel::<()>(0);
    let (at, reached) = channel();
    let seen = Arc::clone(&done);
    let aside = Aside::start("test", move |values| {
        for value in values {
            at.send(value).unwrap();
            gate.recv().unwrap();
            seen.lock().unwrap().push(value);
        }
    })
    .unwrap();
    aside.hand(1);
    assert_eq!(reached.recv(), Ok(1));
    // The thread stands at the gate with the first value.
    aside.hand(2);
    aside.hand(3);
    assert!(done.lock().unwrap().is_empty());
    for _ in 0..3 {
        // The gate takes one of these for each value.
        let go = go.clone();
        std::thread::spawn(move || go.send(()));
    }
    drop(aside);
    assert_eq!(*done.lock().unwrap(), [1, 2, 3]);
}
