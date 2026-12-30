use super::{TensorError, Tensors, of_experts};
use crate::gpu::Bytes;
use crate::lora::Loras;
use crate::lora::fixture::{Pair, settings, source, stored};
use crate::matrix::{Matrix, Resident};
use crate::model_files::fixture::{model, spec};
use crate::model_files::{ModelFiles, NumberFormat, Shape, Source, TensorRef};
use crate::quant::exl3::Ring;
use crate::quant::fixture::drawn_stq;
use crate::quant::stq::Rate;
use crate::weights::{Weights, read_in};
use proptest::collection::vec;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::iter;

/// Experts' matrices are known in either layout, and no other of a layer's networks is taken for one.
#[test]
fn experts_are_known_stacked_and_apart() {
    let experts = [
        "blk.3.ffn_up_exps.weight",
        "blk.3.ffn_up.0.weight",
        "blk.40.ffn_down.255.weight",
    ];
    assert!(experts.into_iter().all(of_experts));
    let others = [
        "token_embd.weight",
        "blk.3.attn_q.weight",
        "blk.3.ffn_up.weight",
        "blk.3.ffn_up_shexp.weight",
        "blk.3.ffn_gate_inp.weight",
        "blk.3.exp_probs_b.bias",
    ];
    assert!(!others.into_iter().any(of_experts));
}

/// The tensors that are all the f32 tensor `bytes` of `shape`.
fn one<'a>(shape: &'a Shape, bytes: &'a [u8]) -> Tensors<'a> {
    let tensor = TensorRef {
        kind: NumberFormat::F32,
        shape,
        source: Source::Mapped(bytes),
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
        kinds in prop::array::uniform2(prop::sample::select(vec![NumberFormat::F32, NumberFormat::BF16])),
    ) {
        let values = |rows: usize, from: f32| -> Vec<f32> {
            (0..cols * rows).map(|i| from + f32::from(u8::try_from(i).unwrap())).collect()
        };
        let stored = |kind, values: &[f32]| -> Vec<u8> {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes());
            match kind {
                NumberFormat::F32 => bytes.collect(),
                _ => values.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect(),
            }
        };
        let rows = [first, second];
        let values = [values(first, 0.0), values(second, 100.0)];
        let bytes = [0, 1].map(|i| stored(kinds[i], &values[i]));
        let shapes = rows.map(|rows| Shape::from(vec![cols as u64, rows as u64]));
        let tensors = Tensors::found_by(Box::new(|name| {
            let i = ["a", "b"].iter().position(|known| *known == name)?;
            Some(TensorRef { kind: kinds[i], shape: &shapes[i], source: Source::Mapped(&bytes[i]) })
        }));
        let parts = [("a".to_owned(), first), ("b".to_owned(), second)];
        let (shape, joined) = tensors
            .joined(cols, &parts, |m| ((m.cols(), m.rows()), m.bytes().to_vec()))
            .unwrap();
        prop_assert_eq!(shape, (cols, first + second));
        let alike = kinds[0] == kinds[1];
        prop_assert_eq!(tensors.alike(["a", "b"]), alike);
        let kind = if alike { kinds[0] } else { NumberFormat::F32 };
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
        spec("a", NumberFormat::BF16, &[3, 2], vec![0; 12]),
        spec("b", NumberFormat::F32, &[3, 4], values(12)),
        spec("c", NumberFormat::F32, &[3, 1], values(3)),
    ];
    let gguf = model(&[], &tensors);
    let parts = [("a".to_owned(), 2), ("b".to_owned(), 4)];
    let joined = Tensors::new(&gguf).joined(3, &parts, |matrix| matrix.bytes().len());
    assert_eq!(joined.unwrap(), 4 * 3 * 6);
    assert_eq!(gguf.read_in_place(), Bytes(4 * 3));
}

/// Small integers, `count` of them.
fn integers(count: usize) -> impl Strategy<Value = Vec<f32>> {
    vec((-3_i8..=3).prop_map(f32::from), count)
}

proptest! {
    /// A matrix that holds the rows of two tensors takes on the changes to either and to the whole,
    /// each in the rows it is to.
    #[test]
    fn a_joined_matrix_changes_with_its_parts(
        (cols, above, below, base, x, pairs) in [1_usize..5, 1..5, 1..5]
            .prop_flat_map(|[cols, above, below]| {
                let pair = |name: &'static str, rows: usize| {
                    let pair = (integers(cols), integers(rows)).prop_map(move |(down, up)| Pair {
                        name: name.to_owned(),
                        dims: [vec![cols, 1], vec![1, rows]],
                        values: [down, up],
                    });
                    prop::option::of(pair)
                };
                let rows = above + below;
                let pairs = (pair("whole", rows), pair("a", above), pair("b", below));
                (Just(cols), Just(above), Just(below), integers(cols * rows), integers(cols), pairs)
            }),
    ) {
        let rows = above + below;
        let dot = |row: &[f32]| row.iter().zip(&x).map(|(w, x)| w * x).sum::<f32>();
        let mut want: Vec<f32> = base.chunks_exact(cols).map(dot).collect();
        let changed = [(pairs.0, 0), (pairs.1, 0), (pairs.2, above)];
        let changed = changed.into_iter().filter_map(|(pair, first)| Some((pair?, first)));
        let changed: Vec<(Pair, usize)> = changed.collect();
        for (pair, first) in &changed {
            let low = dot(&pair.values[0]);
            for (want, up) in want[*first..].iter_mut().zip(&pair.values[1]) {
                *want += up * low;
            }
        }
        let specs: Vec<_> = changed.iter().flat_map(|(pair, _)| pair.specs(NumberFormat::F32)).collect();
        let loras = Loras::open(&[source(&settings("tiny", None), &specs, 1.0)], "tiny").unwrap();
        let tensors = Tensors::found_by(Box::new(|_| None)).with_loras(Some(&loras));
        let bytes = stored(NumberFormat::F32, &base);
        let matrix = Matrix::new(NumberFormat::F32, &[cols as u64, rows as u64], &bytes).unwrap();
        let parts = [("whole", 0..rows), ("a", 0..above), ("b", above..rows)];
        let weights = Weights::Host(Resident::copy(matrix));
        let weights = tensors.changed(weights, &parts).unwrap();
        prop_assert_eq!(matches!(weights, Weights::Changed(_)), !changed.is_empty());
        let mut got = vec![f32::NAN; rows];
        weights.apply(&x, &mut got);
        prop_assert_eq!(got, want);
        tensors.check_loras().unwrap();
    }
}

/// The products of a token of ones with `weights`, read into memory from `gguf`.
fn products<'a>(gguf: &'a ModelFiles, mut weights: Weights<'a>) -> Vec<f32> {
    read_in(gguf, iter::once(weights.place_change(None).unwrap())).unwrap();
    let mut out = vec![f32::NAN; weights.rows()];
    weights.apply(&vec![1.0; weights.cols()], &mut out);
    out
}

/// Matrices a model multiplies with take on a LoRA's change, stacked ones too; a tensor read as
/// anything else is named as one that cannot.
#[test]
fn only_matrices_to_multiply_with_take_on_changes() {
    let gguf = model(&[], &[spec("m", NumberFormat::F32, &[2, 4], vec![0; 32])]);
    let pair = Pair {
        name: "m".to_owned(),
        dims: [vec![2, 1], vec![1, 4]],
        values: [vec![1.0, 2.0], vec![1.0, 2.0, 3.0, 4.0]],
    };
    let source = source(&settings("tiny", None), &pair.specs(NumberFormat::F32), 1.0);
    let with_loras = |read: &dyn Fn(&Tensors)| {
        let loras = Loras::open(std::slice::from_ref(&source), "tiny").unwrap();
        let tensors = Tensors::new(&gguf).with_loras(Some(&loras));
        read(&tensors);
        tensors.check_loras().map_err(|error| error.to_string())
    };
    with_loras(&|tensors| {
        let weights = tensors.weights("m", 2, 4).unwrap();
        assert_eq!(products(&gguf, weights), [3.0, 6.0, 9.0, 12.0]);
    })
    .unwrap();
    with_loras(&|tensors| {
        let stacked = tensors.stacked_weights("m", 2, 2, 2).unwrap();
        let products: Vec<_> = (stacked.into_iter())
            .map(|weights| products(&gguf, weights))
            .collect();
        assert_eq!(products, [[3.0, 6.0], [9.0, 12.0]]);
    })
    .unwrap();
    let others: [&dyn Fn(&Tensors); 4] = [
        &|tensors| assert_eq!(tensors.matrix("m", 2, 4).unwrap().rows(), 4),
        &|tensors| assert_eq!(tensors.stack("m", 2, 2, 2).unwrap().len(), 2),
        &|tensors| assert_eq!(tensors.floats("m", &[2, 4]).unwrap().len(), 8),
        &|tensors| assert_eq!(tensors.table("m", 2, 4).unwrap().rows(), 4),
    ];
    for read in others {
        let error = with_loras(read).unwrap_err();
        assert!(
            error.contains("changes m, which yas cannot change"),
            "{error}"
        );
    }
}

/// A matrix in STQ takes its scales from the tensor beside its weights, and without them is told by their name.
#[test]
fn a_matrix_in_stq_reads_the_scales_beside_it() {
    let mut rng = StdRng::seed_from_u64(1);
    let rate = Rate::new(48).unwrap();
    let [tiles, scales] = drawn_stq(1.0, rate, [256, 128], &mut rng);
    let weight = spec("ffn.0.weight", NumberFormat::STQ(rate), &[256, 128], tiles);
    let beside = spec("ffn.0.scales", NumberFormat::F16, &[384], scales);
    let whole = model(&[], &[weight.clone(), beside.clone()]);
    let stacked = Tensors::new(&whole).stacked_weights("ffn_exps.weight", 256, 128, 1);
    let matrix = stacked.unwrap()[0].mapped().unwrap();
    assert!(matrix.parts().eq([&weight.data[..], &beside.data]));
    let alone = model(&[], &[weight]);
    let missing = Tensors::new(&alone).weights("ffn.0.weight", 256, 128);
    assert!(matches!(missing, Err(TensorError::Missing(names)) if names == ["ffn.0.scales"]));
}

/// Rows in EXL3 are read with the biases of the heads that go with them, and named where a model has no use for them or
/// reads no biases.
#[test]
fn rows_in_exl3_come_with_the_biases_of_their_heads() {
    let kind = NumberFormat::EXL3R(Ring::new(8, 160).unwrap());
    let biases: Vec<f32> = (0_u8..4).flat_map(|head| [f32::from(head); 160]).collect();
    let held = [
        ("t.weight", kind, vec![160, 3], vec![0; 3 * 162]),
        (
            "t.head_bias",
            NumberFormat::F32,
            vec![160, 4],
            stored(NumberFormat::F32, &biases),
        ),
        ("alone.weight", kind, vec![160, 3], vec![0; 3 * 162]),
        (
            "plain.weight",
            NumberFormat::F32,
            vec![160, 3],
            vec![0; 3 * 640],
        ),
    ];
    let held = held.map(|(name, kind, dims, bytes)| (name, kind, Shape::from(dims), bytes));
    let tensors = Tensors::found_by(Box::new(|name| {
        let (_, kind, shape, bytes) = held.iter().find(|(known, ..)| *known == name)?;
        Some(TensorRef {
            kind: *kind,
            shape,
            source: Source::Mapped(bytes),
        })
    }));
    let read = |name| tensors.table_of_heads(name, 160, 3, 4);
    let (table, added) = read("t.weight").unwrap();
    assert_eq!((table.rows(), added), (3, biases));
    assert_eq!(read("plain.weight").unwrap().1, [0.0; 0]);
    let why = |error: Option<TensorError>| error.unwrap().to_string();
    assert_eq!(
        why(read("alone.weight").err()),
        "the model has no tensor alone.head_bias"
    );
    assert_eq!(
        why(tensors.table("t.weight", 160, 3).err()),
        "tensor t.weight is in EXL3R_8, whose rows lack biases that yas knows no tensor of for this model"
    );
    assert_eq!(
        why(tensors.embedding("t.weight", 160).err()),
        "tensor t.weight: EXL3R_8 values are looked up, not multiplied"
    );
}
