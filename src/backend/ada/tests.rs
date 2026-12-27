use crate::gpu::{LaunchConfig, own_ada};
use crate::kernels::ada::tests::E4M3_DIFFERS;

/// Every f32 converts to the same E4M3 value and code as in the steps that round on the other architectures, and only
/// NaN gives NaN. A card that stands in for an Ada card converts by the steps of NVIDIA's header.
#[test]
fn every_float_converts_to_e4m3_as_in_steps() {
    let Some(gpu) = own_ada() else { return };
    let check = gpu.function(E4M3_DIFFERS).unwrap();
    let mut found = gpu.upload(&[0, 0, 0, u32::MAX]).unwrap();
    let config = LaunchConfig {
        grid_dim: (4096, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch = gpu.launcher(&check);
    launch.arg(&mut found);
    // SAFETY: the kernel adds to four numbers, which `found` holds.
    unsafe { launch.launch(config) }.unwrap();
    let [values, codes, numbers, least] = gpu.download(&found).unwrap()[..] else {
        panic!("four numbers");
    };
    assert_eq!(
        [values, codes, numbers],
        [0; 3],
        "other values, other codes and NaN made numbers, the first of {}",
        f32::from_bits(least)
    );
}
