//! Work a thread of its own does, so that the thread that has it done does not wait for it.

#[cfg(test)]
mod tests;

use std::io;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{self, JoinHandle};

/// A thread that works on the values handed to it, in turn. Dropped, it waits for the last of them.
pub struct Aside<T> {
    /// The way to the thread, which ends once it is closed.
    values: Option<Sender<T>>,
    thread: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Aside<T> {
    /// Starts the thread `name`, which does `work` on the values it receives. It runs on the CPUs
    /// of the thread that starts it, so that one starts it before it is pinned.
    ///
    /// # Errors
    ///
    /// When the system cannot start a thread.
    pub fn start(name: &str, work: impl FnOnce(Receiver<T>) + Send + 'static) -> io::Result<Self> {
        let (values, received) = channel();
        let thread = thread::Builder::new()
            .name(name.into())
            .spawn(move || work(received))?;
        Ok(Self {
            values: Some(values),
            thread: Some(thread),
        })
    }

    /// Hands `value` to the thread, without waiting for it.
    pub fn hand(&self, value: T) {
        let sent = self.values.as_ref().map(|values| values.send(value));
        if !matches!(sent, Some(Ok(()))) {
            tracing::warn!("a thread beside the engine's has stopped and does no more work");
        }
    }
}

impl<T> Drop for Aside<T> {
    fn drop(&mut self) {
        self.values = None;
        if let Some(thread) = self.thread.take() {
            // One that panicked has told so itself.
            let _ = thread.join();
        }
    }
}
