//! A placement of experts for tests.

use super::Placement;
use crate::experts::PlaceId;
use crate::gpu::Ordinal;

/// Two layers of four experts on the GPUs CUDA numbers 3 and 0, placed by a profile; the session
/// picked one expert of the first layer, in steps.
pub fn placement() -> Placement {
    let [first, second, host] = [0, 1, 2].map(PlaceId);
    Placement {
        cards: vec![Ordinal(3), Ordinal(0)],
        places: vec![
            vec![first, host, first, second],
            vec![first, host, host, first],
        ],
        sizes: Vec::new(),
        profile: Some(vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.25, 0.25, 0.5, 0.0]]),
        session: vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4]],
        steps: vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4]],
        passes: vec![vec![0.0; 4], vec![0.0; 4]],
    }
}
