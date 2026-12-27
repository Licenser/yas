use super::OnGpu;
use crate::gpu::{During, Ordinal};
use serde_json::json;

/// The file names a GPU whose clocks are unknown, and tells that no sample stands behind them.
#[test]
fn unknown_clocks_are_null_in_the_file() {
    let of = OnGpu {
        gpu: Ordinal(1),
        during: During::default(),
    };
    let told = json!({
        "gpu": 1, "samples": 0, "sm_mhz": null, "least_sm_mhz": null, "memory_mhz": null, "watts": null,
        "celsius": null, "held_by": null,
    });
    assert_eq!(serde_json::to_value(of).unwrap(), told);
}
