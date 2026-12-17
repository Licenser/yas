use super::{TensorError, Tensors};
use crate::gguf::{GgmlType, Shape, TensorRef};
use proptest::prelude::*;

/// The tensors that are all the f32 tensor `bytes` of `shape`.
fn one<'a>(shape: &'a Shape, bytes: &'a [u8]) -> Tensors<'a> {
    let tensor = TensorRef {
        kind: GgmlType::F32,
        shape,
        bytes,
    };
    Tensors::found_by(Box::new(move |_| Some(tensor)))
}

proptest! {
    /// Matrices stacked and those laid one after another in one matrix read as the same matrices.
    #[test]
    fn stacks_read_alike_in_either_layout(
        [cols, rows, count] in [1..5_usize, 1..5, 1..5],
    ) {
        let bytes: Vec<u8> = (0..=250).cycle().take(4 * cols * rows * count).collect();
        let [c, r, n] = [cols, rows, count].map(|n| n as u64);
        let (stacked, flat) = (Shape::from(vec![c, r, n]), Shape::from(vec![c, r * n]));
        let read = |shape: &Shape| -> Vec<(usize, usize, Vec<u8>)> {
            let matrices = one(shape, &bytes).stack("m", cols, rows, count).unwrap();
            let seen = matrices.iter().map(|m| (m.cols(), m.rows(), m.bytes().to_vec()));
            seen.collect()
        };
        prop_assert_eq!(read(&stacked).len(), count);
        prop_assert_eq!(read(&stacked), read(&flat));
    }

    /// A table holds as many rows as it has, and is refused when those a model reads pass its end.
    #[test]
    fn a_table_short_of_the_rows_read_is_named(rows in 1..6_usize, reach in 0..8_usize) {
        let bytes = vec![0; 4 * 3 * rows];
        let shape = Shape::from(vec![3, rows as u64]);
        match one(&shape, &bytes).table("t", 3, reach) {
            Ok(table) => prop_assert!(table.rows() == rows && reach <= rows),
            Err(TensorError::Short { name, rows: held, reach: read }) => {
                prop_assert_eq!((name.as_str(), held, read), ("t", rows, reach));
                prop_assert!(reach > rows);
            }
            Err(other) => prop_assert!(false, "{other}"),
        }
    }
}

#[test]
fn a_table_of_another_width_is_named_with_its_shape() {
    let shape = Shape::from(vec![3, 2]);
    let error = one(&shape, &[0; 24]).table("t", 4, 1).map(drop);
    assert_eq!(
        error.unwrap_err().to_string(),
        "tensor t is [3, 2], where the model's settings make it [4, 2]"
    );
}
