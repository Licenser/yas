use super::fixture::{Pair, settings, source};
use super::{Loras, Source};
use crate::model_files::fixture::{Spec, model, spec};
use crate::model_files::{NumberFormat, Value};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;

/// Small integers, `count` of them, which every type of float holds.
fn integers(count: usize) -> impl Strategy<Value = Vec<f32>> {
    vec((-3_i8..=3).prop_map(f32::from), count)
}

/// A file's change to the `count` matrices of `rows` rows of `cols` values in a tensor: its pair of
/// halves, one for each matrix or one for all, its alpha, its scale and the type it is stored in.
fn file(
    [cols, rows, count]: [usize; 3],
) -> impl Strategy<Value = (Pair, Option<f32>, f32, NumberFormat)> {
    (1_u8..4, any::<bool>()).prop_flat_map(move |(width, each)| {
        let rank = usize::from(width);
        let (down, up) = if each {
            (vec![cols, rank, count], vec![rank, rows, count])
        } else {
            (vec![cols, rank], vec![rank, rows * count])
        };
        let values = [&down, &up].map(|dims| integers(dims.iter().product()));
        let pair = values.prop_map(move |values| Pair {
            name: "m.weight".to_owned(),
            dims: [down.clone(), up.clone()],
            values,
        });
        let alphas = [0.5, 1.0, 2.0].map(|alpha| Some(alpha * f32::from(width)));
        let alpha = select([&alphas[..], &[None, Some(0.0)]].concat());
        let kinds = vec![NumberFormat::F32, NumberFormat::F16, NumberFormat::BF16];
        (
            pair,
            alpha,
            select(vec![-1.0, 0.5, 1.0, 3.0]),
            select(kinds),
        )
    })
}

proptest! {
    /// Each matrix of a tensor changes by the sum over the files of the product of its halves,
    /// times the file's alpha over the rank, where it sets one, and the scale asked for.
    #[test]
    fn changes_are_the_scaled_products_of_every_file(
        (shape, files) in [1_usize..5, 1..5, 1..4]
            .prop_flat_map(|shape| (Just(shape), vec(file(shape), 1..4))),
    ) {
        let [cols, rows, count] = shape;
        let mut want = vec![0.0; cols * rows * count];
        let mut sources = Vec::new();
        for (pair, alpha, scale, kind) in &files {
            sources.push(source(&settings("tiny", *alpha), &pair.specs(*kind), *scale));
            let rank = pair.dims[0][1];
            let width = f32::from(u8::try_from(rank).unwrap());
            let own = alpha.filter(|alpha| *alpha != 0.0);
            let own = own.map_or(1.0, |alpha| alpha / width);
            let each = pair.dims[0].len() == 3;
            for (i, want) in want.iter_mut().enumerate() {
                let (col, row) = (i % cols, i / cols);
                let down = if each { row / rows * rank * cols } else { 0 };
                let product = (0..rank).map(|r| {
                    pair.values[1][row * rank + r] * pair.values[0][down + r * cols + col]
                });
                *want += scale * own * product.sum::<f32>();
            }
        }
        let loras = Loras::open(&sources, "tiny").unwrap();
        let changes = loras.changes("m.weight", shape).unwrap().unwrap();
        prop_assert_eq!(changes.len(), count);
        let mut got = Vec::with_capacity(want.len());
        for change in &changes {
            prop_assert_eq!(change.up.len(), rows * change.rank);
            for up in change.up.chunks_exact(change.rank) {
                got.extend((0..cols).map(|col| {
                    let down = change.down.iter().skip(col).step_by(cols);
                    up.iter().zip(down).map(|(up, down)| up * down).sum::<f32>()
                }));
            }
        }
        prop_assert_eq!(got, want);
        prop_assert!(loras.changes("other.weight", shape).unwrap().is_none());
    }
}

proptest! {
    /// By the headers a LoRA fits wherever the model's load takes its changes on, and nowhere else but where only the
    /// load can tell: a tensor stored as a vector, or a change to a stack where the tensor is stored as one matrix.
    #[test]
    fn a_lora_fits_by_the_headers_as_it_does_in_the_load(
        shape in [1_usize..4, 1..4, 1..4],
        (pair, ..) in [1_usize..4, 1..4, 1..4].prop_flat_map(file),
        flat in any::<bool>(),
    ) {
        let [cols, rows, count] = shape;
        let dims = if flat { vec![cols, rows * count] } else { shape.to_vec() };
        let dims: Vec<u64> = dims.into_iter().map(|n| n as u64).collect();
        let kind = NumberFormat::F32;
        let tensor = spec("m.weight", kind, &dims, vec![0; 4 * cols * rows * count]);
        let source = source(&settings("tiny", None), &pair.specs(kind), 1.0);
        let loras = Loras::open(&[source], "tiny").unwrap();
        let fits = loras.fit(&model(&[], &[tensor])).is_ok();
        let taken = loras.changes("m.weight", shape).is_ok();
        prop_assert!(fits || !taken);
        let stacked = pair.dims[0].get(2).is_some_and(|&pairs| pairs > 1);
        let certain = match dims.iter().rposition(|&dim| dim != 1) {
            None | Some(0) => false,
            Some(1) => !stacked,
            Some(_) => true,
        };
        prop_assert!(!certain || fits == taken);
    }
}

/// A change to a matrix of two rows of three values.
fn pair() -> Pair {
    Pair {
        name: "m.weight".to_owned(),
        dims: [vec![3, 1], vec![1, 2]],
        values: [vec![1.0; 3], vec![1.0; 2]],
    }
}

/// `settings` with `value` at `key`.
fn with(key: &str, value: Value) -> Vec<(String, Value)> {
    let mut all = settings("tiny", None);
    all.retain(|(known, _)| known != key);
    all.push((key.to_owned(), value));
    all
}

/// The settings and tensors of a LoRA file, and what it is refused for.
type Refused<'t> = (Vec<(String, Value)>, Vec<Spec>, &'t str);

#[test]
fn a_file_that_is_no_whole_lora_for_the_model_is_refused_by_its_fault() {
    let text = |value: &str| Value::String(value.to_owned());
    let halves = pair().specs(NumberFormat::F32);
    let norm = spec("n.weight", NumberFormat::F32, &[3], vec![0; 12]);
    let plain = || settings("tiny", None);
    let cases: [Refused; 7] = [
        (
            with("general.type", text("model")),
            halves.to_vec(),
            "its general.type is model, not adapter",
        ),
        (
            with("adapter.type", text("loop")),
            halves.to_vec(),
            "its adapter.type is loop, not lora",
        ),
        (
            with("general.architecture", text("large")),
            halves.to_vec(),
            "its general.architecture is large, not tiny",
        ),
        (
            with("adapter.lora.alpha", text("much")),
            halves.to_vec(),
            "metadata `adapter.lora.alpha` is not a float",
        ),
        (
            with(
                "adapter.alora.invocation_tokens",
                Value::Array(vec![Value::U32(1)]),
            ),
            halves.to_vec(),
            "applies only from certain tokens on",
        ),
        (
            plain(),
            [&halves[..], &[norm]].concat(),
            "holds n.weight, which is no low-rank change",
        ),
        (
            plain(),
            halves[1..].to_vec(),
            "holds half a change to m.weight",
        ),
    ];
    for (settings, tensors, fault) in cases {
        let source = source(&settings, &tensors, 1.0);
        let error = Loras::open(&[source], "tiny").unwrap_err().to_string();
        assert!(error.contains(fault), "{error}, not {fault}");
    }
}

#[test]
fn a_change_of_another_shape_is_refused_with_both_shapes() {
    let source = source(
        &settings("tiny", None),
        &pair().specs(NumberFormat::F32),
        1.0,
    );
    let loras = Loras::open(&[source], "tiny").unwrap();
    for matrix in [[3, 3, 1], [2, 2, 1], [3, 2, 2]] {
        let error = loras.changes("m.weight", matrix).unwrap_err().to_string();
        let fault =
            format!("changes m.weight by [3] and [1, 2], which do not fit the model's {matrix:?}");
        assert!(error.contains(&fault), "{error}, not {fault}");
    }
}

/// A change to a tensor the model has not is named before the load, and one to a tensor that is no matrix left to
/// the load.
#[test]
fn a_lora_for_another_model_does_not_fit() {
    let kind = NumberFormat::F32;
    let source = source(&settings("tiny", None), &pair().specs(kind), 1.0);
    let loras = Loras::open(&[source], "tiny").unwrap();
    let with = |name, dims: &[u64]| {
        let count = usize::try_from(dims.iter().product::<u64>()).unwrap();
        model(&[], &[spec(name, kind, dims, vec![0; 4 * count])])
    };
    let error = loras.fit(&with("n.weight", &[3, 2])).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("m.weight, which the model does not have")
    );
    loras.fit(&with("m.weight", &[3, 2])).unwrap();
    loras.fit(&with("m.weight", &[3])).unwrap();
}

/// Every change is taken on, or the tensor it is to is named: one the model has not, or reads as
/// other than a matrix it multiplies with. One the model never reads is let be.
#[test]
fn changes_the_model_does_not_take_on_are_named() {
    let loras = || {
        let source = source(
            &settings("tiny", None),
            &pair().specs(NumberFormat::F32),
            1.0,
        );
        Loras::open(&[source], "tiny").unwrap()
    };
    let error = |loras: &Loras, has: bool| loras.check(|_| has).unwrap_err().to_string();
    let unread = loras();
    assert!(error(&unread, false).contains("changes m.weight, which the model does not have"));
    unread.check(|_| true).unwrap();
    let read = loras();
    read.note_read("m.weight");
    assert!(error(&read, true).contains("changes m.weight, which yas cannot change"));
    read.changes("m.weight", [3, 2, 1]).unwrap();
    read.check(|_| true).unwrap();
    read.check(|_| false).unwrap();
}

#[test]
fn a_source_is_a_path_with_or_without_a_scale() {
    let cases = [
        ("/a/b.gguf", "/a/b.gguf", 1.0),
        ("/a/b.gguf:0.5", "/a/b.gguf", 0.5),
        ("b:-2", "b", -2.0),
        ("a:b.gguf", "a:b.gguf", 1.0),
        ("a:2:3", "a:2", 3.0),
        ("a:nan", "a:nan", 1.0),
        (":2", ":2", 1.0),
    ];
    for (text, path, scale) in cases {
        let want = Source {
            path: path.into(),
            scale,
        };
        assert_eq!(text.parse(), Ok(want), "{text}");
    }
}
