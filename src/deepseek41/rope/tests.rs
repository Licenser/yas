use super::Rope;
use crate::deepseek41::config::Yarn;
use crate::deepseek41::fixture::{Reference, assert_close};
use crate::tokens::Position;
use proptest::collection::vec;
use proptest::prelude::*;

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
