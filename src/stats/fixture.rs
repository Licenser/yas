//! A placement of experts for tests.

use super::Placement;
use crate::experts::{Contents, PlaceId};
use crate::gpu::{Bytes, Ordinal};
use crate::stats::ExpertCount;

/// Two layers of four experts on the GPUs CUDA numbers 3 and 0, placed by a profile; the session
/// picked one expert of the first layer, in steps. Every expert has ten bytes, and the host has copies of two.
pub fn placement() -> Placement {
    let [first, second, host] = [0, 1, 2].map(PlaceId);
    let held = |(copies, bytes)| Contents {
        copies: ExpertCount(copies),
        bytes: Bytes(bytes),
    };
    Placement {
        cards: vec![Ordinal(3), Ordinal(0)],
        places: vec![
            vec![first, host, first, second],
            vec![first, host, host, first],
        ],
        contents: [(0, 40), (0, 10), (2, 50), (0, 0)].map(held).into(),
        profile: Some(vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.25, 0.25, 0.5, 0.0]]),
        session: vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4]],
        steps: vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4]],
        passes: vec![vec![0.0; 4], vec![0.0; 4]],
    }
}
