use super::{TensorError, Tensors};
use crate::gguf::fixture::{model, spec};
use crate::gguf::{GgmlType, Shape, TensorRef};
use crate::gpu::Bytes;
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

    /// The rows of two tensors follow each other in the matrix that joins them: as they are stored
    /// where the tensors share a type, else as the f32 values they hold.
    #[test]
    fn joined_tensors_hold_the_rows_of_both(
        [cols, first, second] in [1..5_usize, 1..5, 1..5],
        kinds in prop::array::uniform2(prop::sample::select(vec![GgmlType::F32, GgmlType::BF16])),
    ) {
        let values = |rows: usize, from: f32| -> Vec<f32> {
            (0..cols * rows).map(|i| from + f32::from(u8::try_from(i).unwrap())).collect()
        };
        let stored = |kind, values: &[f32]| -> Vec<u8> {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes());
            match kind {
                GgmlType::F32 => bytes.collect(),
                _ => values.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect(),
            }
        };
        let rows = [first, second];
        let values = [values(first, 0.0), values(second, 100.0)];
        let bytes = [0, 1].map(|i| stored(kinds[i], &values[i]));
        let shapes = rows.map(|rows| Shape::from(vec![cols as u64, rows as u64]));
        let tensors = Tensors::found_by(Box::new(|name| {
            let i = ["a", "b"].iter().position(|known| *known == name)?;
            Some(TensorRef { kind: kinds[i], shape: &shapes[i], bytes: &bytes[i] })
        }));
        let parts = [("a".to_owned(), first), ("b".to_owned(), second)];
        let (shape, joined) = tensors
            .joined(cols, &parts, |m| ((m.cols(), m.rows()), m.bytes().to_vec()))
            .unwrap();
        prop_assert_eq!(shape, (cols, first + second));
        let alike = kinds[0] == kinds[1];
        prop_assert_eq!(tensors.alike(["a", "b"]), alike);
        let kind = if alike { kinds[0] } else { GgmlType::F32 };
        prop_assert_eq!(joined, stored(kind, &values.concat()));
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

/// Joining tensors notes the bytes they take in the files, whatever type they are joined in.
#[test]
fn joined_tensors_leave_the_files() {
    let values = |count: usize| vec![0; 4 * count];
    let tensors = [
        spec("a", GgmlType::BF16, &[3, 2], vec![0; 12]),
        spec("b", GgmlType::F32, &[3, 4], values(12)),
        spec("c", GgmlType::F32, &[3, 1], values(3)),
    ];
    let gguf = model(&[], &tensors);
    let parts = [("a".to_owned(), 2), ("b".to_owned(), 4)];
    let joined = Tensors::new(&gguf).joined(3, &parts, |matrix| matrix.bytes().len());
    assert_eq!(joined.unwrap(), 4 * 3 * 6);
    assert_eq!(gguf.read_in_place(), Bytes(4 * 3));
}
