use super::{GpuTables, Rope};
use crate::deepseek41::config::Yarn;
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::gpu::Gpu;
use crate::tokens::Position;
use cudarc::driver::DevicePtr;
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::LazyLock;

/// The GPU with the most memory, shared by the tests of this process.
static GPU: LazyLock<Gpu> = LazyLock::new(|| Gpu::new(Gpu::roomiest().unwrap()).unwrap());

/// DeepSeek-V4.1-Flash's settings.
fn flash(kind: &str) -> Rope {
    match kind {
        "window" => Rope::new(64, 10000.0, None),
        _ => Rope::new(
            64,
            160_000.0,
            Some(&Yarn {
                factor: 16.0,
                original_context: 65536,
                beta_fast: 32.0,
                beta_slow: 1.0,
            }),
        ),
    }
}

#[test]
fn rotations_match_the_reference() {
    let reference = Reference::open("ops.gguf");
    let positions = reference.ints("rope.positions");
    for kind in ["window", "compressed"] {
        let rope = flash(kind);
        let input = reference.floats(&format!("rope.{kind}.input"));
        let rotated = reference.floats(&format!("rope.{kind}.rotated"));
        let inverse = reference.floats(&format!("rope.{kind}.inverse"));
        for (i, &p) in positions.iter().enumerate() {
            let rotation = rope.at(Position(u32::try_from(p).unwrap()));
            let row = i * 64..(i + 1) * 64;
            let mut x = input[row.clone()].to_vec();
            rotation.apply(&mut x);
            assert_close(&x, &rotated[row.clone()], 1e-5, &format!("{kind} at {p}"));
            let mut x = input[row.clone()].to_vec();
            rotation.undo(&mut x);
            assert_close(&x, &inverse[row], 1e-5, &format!("{kind} undone at {p}"));
        }
    }
}

#[test]
fn position_zero_leaves_values_alone() {
    let x: Vec<f32> = (0..64_u8).map(|i| f32::from(i) - 31.5).collect();
    let mut y = x.clone();
    flash("compressed").at(Position(0)).apply(&mut y);
    assert_eq!(x, y);
}

proptest! {
    /// A rotation turns each pair without stretching it, and undoing it turns it back.
    #[test]
    fn rotations_turn_pairs_and_undo(x in vec(-10.0_f32..10.0, 64), p in 0_u32..2_000_000) {
        let rotation = flash("compressed").at(Position(p));
        let mut y = x.clone();
        rotation.apply(&mut y);
        for (a, b) in x.as_chunks::<2>().0.iter().zip(y.as_chunks::<2>().0) {
            prop_assert!((a[0].hypot(a[1]) - b[0].hypot(b[1])).abs() <= 1e-4);
        }
        rotation.undo(&mut y);
        for (a, b) in x.iter().zip(&y) {
            prop_assert!((a - b).abs() <= 1e-4, "{a} vs {b}");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Whatever a pass's layers ask for, each gets its rope's table at its positions, and a rope
    /// asked again at the same positions, by another layer, gets the same upload.
    #[test]
    fn a_pass_uploads_each_ropes_table_once(
        asks in vec((any::<bool>(), 0_u32..3, 1_usize..4), 1..12),
    ) {
        let mut tables = GpuTables::default();
        let mut last = [None, None];
        for (compressed, start, tokens) in asks {
            let rope = flash(if compressed { "compressed" } else { "window" });
            let rows = tables.of(&GPU, &rope, Position(start), tokens).unwrap();
            let (at, read) = rows.device_ptr(rows.stream());
            drop(read);
            let got = GPU.download(rows).unwrap();
            let want = rope.table(Position(start), tokens);
            prop_assert_eq!(bits(&got), bits(&want));
            let last = &mut last[usize::from(compressed)];
            if let Some((asked, was)) = *last && asked == (start, tokens) {
                prop_assert_eq!(at, was, "uploaded again");
            }
            *last = Some(((start, tokens), at));
        }
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
