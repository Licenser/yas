//! A placement of experts for tests.

use super::Placement;
use crate::deepseek41::model::Place;

/// Two layers of four experts on the GPUs CUDA numbers 3 and 0, placed by a profile; the session
/// picked one expert of the first layer.
pub fn placement() -> Placement {
    Placement {
        gpus: vec![3, 0],
        places: vec![
            vec![Place::Gpu, Place::Host, Place::Gpu, Place::Cache(1)],
            vec![Place::Kept, Place::Host, Place::Host, Place::Gpu],
        ],
        profile: Some(vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.25, 0.25, 0.5, 0.0]]),
        session: vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0; 4]],
    }
}
