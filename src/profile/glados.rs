//! What GLADOS plans by: the places for experts, how fast work goes between and in them, and how often each expert is
//! picked.

use crate::drafting::DraftTook;
use crate::experts::Lanes;
use crate::experts::places::Places;
use crate::stats::{Board, Experts, Heat, Placement, Took};
use serde::Serialize;
use serde_json::json;
use yas_plan::live::{self, LiveError, Setup};

/// What GLADOS plans by.
#[derive(Debug, Serialize)]
pub(super) struct Glados {
    /// Whether one place runs all experts, so that none ever moves.
    settled: bool,
    /// As of the end of the profile, with what the reads of long prompts timed.
    pub(super) lanes: Lanes,
    /// The machine and the model as `plan-view --setup` takes them, their picks those of the question's answer.
    setup: Option<Setup>,
    /// Why there is no setup.
    lacks: Option<String>,
}

impl Glados {
    /// What `places` tell, where `sampling` followed a step's logits and drafts took what `drafting` says.
    pub(super) fn of(places: &Places, sampling: Option<Took>, drafting: Option<DraftTook>) -> Self {
        let board = Board::new();
        board.placement(Placement::of(places, places.places()));
        let experts = board.experts(Some(Heat::Steps));
        let lanes = places.lanes();
        let (setup, lacks) = match setup(&lanes, sampling, drafting, &experts) {
            Ok(setup) => (Some(setup), None),
            Err(lack) => (None, Some(lack.to_string())),
        };
        Self {
            settled: places.are_settled(),
            lanes,
            setup,
            lacks,
        }
    }
}

/// The setup that `plan-view --yas` would make of a server that tells this.
pub(super) fn setup(
    lanes: &Lanes,
    sampling: Option<Took>,
    drafting: Option<DraftTook>,
    experts: &Experts,
) -> Result<Setup, LiveError> {
    let stats = json!({"lanes": lanes, "sampling": sampling, "drafting": drafting});
    let experts = serde_json::to_string(experts)?;
    Ok(live::setup(&stats.to_string(), &experts)?.setup)
}
