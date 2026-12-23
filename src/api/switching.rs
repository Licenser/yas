//! Which installed model answers, as clients ask.

use crate::installed::{Installed, ModelName};
use tokio::sync::{mpsc, oneshot};

/// The installed models, and the way to have another of them answer.
pub struct Models {
    pub(super) installed: Option<Installed>,
    switches: mpsc::Sender<Switch>,
}

/// A client's wish that the installed model `name` answers from now on.
pub struct Switch {
    pub name: ModelName,
    reply: oneshot::Sender<Result<(), Refusal>>,
}

/// Why a switch does not begin, which leaves the model that answers.
#[derive(Debug, thiserror::Error)]
pub enum Refusal {
    #[error("another model is being loaded")]
    Busy,
    #[error("{0}")]
    Unfit(String),
}

impl Models {
    /// The models of `installed`, and the receiver of the switches between them.
    #[must_use]
    pub fn new(installed: Option<Installed>) -> (Self, mpsc::Receiver<Switch>) {
        let (switches, asked) = mpsc::channel(1);
        let models = Self {
            installed,
            switches,
        };
        (models, asked)
    }

    /// Asks for a switch to `name`; what became of it, or nothing where the server is ending.
    pub(super) async fn switch(&self, name: ModelName) -> Option<Result<(), Refusal>> {
        let (reply, replied) = oneshot::channel();
        self.switches.send(Switch { name, reply }).await.ok()?;
        replied.await.ok()
    }
}

impl Switch {
    /// Tells the client whether the switch begins.
    pub fn answer(self, begins: Result<(), Refusal>) {
        // A send that fails finds the client gone, with no one left to tell.
        let _ = self.reply.send(begins);
    }
}
