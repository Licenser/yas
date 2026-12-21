//! Plans for moving experts between a machine's memories, the executor that runs them, and a
//! simulator to try them on.
//!
//! - [`plan`]: what a plan is, and the transition to it.
//! - [`planner`]: makes both as a pure function of the machine, the model, where the experts lie and how
//!   hot they are. [`example`] only builds examples.
//! - [`executor`]: the one executor. Events go in, actions to start come out; it does no I/O.
//! - [`sim`]: feeds the executor events from a modelled machine and records a [`trace`].
//! - [`heat`]: the picks each expert got of late, for a planner to go by.
//! - [`flow`]: what moves and the devices' runs came to over steps, for a view of GLADOS's work.
//! - [`scene`]: that view: the machine's parts, the links between them and how busy each was.
//! - [`recording`]: picks and drafts recorded from a model that ran, to play back in the simulator.
//! - `program`: a step as text, with what came of it.
//! - [`page`]: the HTML page that shows a trace.
//!
//! Not modelled yet: prefill, drafting and conversation caches.
//!
//! Plans are not checked for whether each move's space is freed by something earlier in the plan
//! order. That rule is not clear for cyclic plans: where two experts take turns in one slot, each
//! frees the space the other's move takes, so whichever is earlier in the plan has its space freed
//! by the later one, in every cycle. What "earlier" should mean there is an open question. The
//! simulator fails on a plan that leaves a layer waiting for ever.

pub mod drafting;
pub mod example;
pub mod executor;
pub mod flow;
pub mod heat;
pub mod live;
pub mod machine;
pub mod model;
pub mod page;
pub mod plan;
pub mod planner;
#[cfg(feature = "program")]
pub mod program;
pub mod recording;
mod roles;
pub mod scene;
pub mod sim;
pub mod trace;
pub mod units;
