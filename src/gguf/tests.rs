use super::{
    GgmlType, Gguf, GgufError, Location, Metadata, MetadataError, Problem, READ_AHEAD, Value,
};
use crate::gpu::Bytes;
use proptest::collection::{hash_map, hash_set, vec};
use proptest::prelude::*;
use proptest::sample::{Index, select};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// A tensor to write into a test file.
#[derive(Clone, Debug)]
struct Spec {
    name: String,
    kind: GgmlType,
    dims: Vec<u64>,
    data: Vec<u8>,
    /// Offset to record in place of the aligned one the writer would choose.
    offset: Option<u64>,
}

fn spec(name: &str, kind: GgmlType, dims: &[u64], data: Vec<u8>) -> Spec {
    Spec {
        name: name.into(),
        kind,
        dims: dims.to_vec(),
        data,
        offset: None,
    }
}

/// The GGUF value type id of `value`.
fn tag(value: &Value) -> u32 {
    match value {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put_u64(out: &mut Vec<u8>, n: usize) {
    out.extend(u64::try_from(n).unwrap().to_le_bytes());
}

fn put_string(out: &mut Vec<u8>, text: &str) {
    put_u64(out, text.len());
    out.extend(text.as_bytes());
}

fn put_value(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::U8(v) => out.push(*v),
        Value::I8(v) => out.extend(v.to_le_bytes()),
        Value::U16(v) => out.extend(v.to_le_bytes()),
        Value::I16(v) => out.extend(v.to_le_bytes()),
        Value::U32(v) => out.extend(v.to_le_bytes()),
        Value::I32(v) => out.extend(v.to_le_bytes()),
        Value::F32(v) => out.extend(v.to_le_bytes()),
        Value::Bool(v) => out.push(u8::from(*v)),
        Value::String(v) => put_string(out, v),
        Value::Array(items) => {
            out.extend(items.first().map_or(0, tag).to_le_bytes());
            put_u64(out, items.len());
            for item in items {
                put_value(out, item);
            }
        }
        Value::U64(v) => out.extend(v.to_le_bytes()),
        Value::I64(v) => out.extend(v.to_le_bytes()),
        Value::F64(v) => out.extend(v.to_le_bytes()),
    }
}

/// A GGUF v3 file holding `metadata` and `tensors`, laid out as the format prescribes.
fn gguf(metadata: &[(String, Value)], tensors: &[Spec]) -> Vec<u8> {
    let alignment = metadata
        .iter()
        .find_map(|(key, value)| match (key.as_str(), value) {
            ("general.alignment", Value::U32(n)) => Some(usize::try_from(*n).unwrap()),
            _ => None,
        })
        .unwrap_or(32);
    let mut out = b"GGUF".to_vec();
    out.extend(3_u32.to_le_bytes());
    put_u64(&mut out, tensors.len());
    put_u64(&mut out, metadata.len());
    for (key, value) in metadata {
        put_string(&mut out, key);
        out.extend(tag(value).to_le_bytes());
        put_value(&mut out, value);
    }
    let mut next = 0;
    let mut offsets = vec![];
    for tensor in tensors {
        put_string(&mut out, &tensor.name);
        out.extend(u32::try_from(tensor.dims.len()).unwrap().to_le_bytes());
        for dim in &tensor.dims {
            out.extend(dim.to_le_bytes());
        }
        out.extend(tensor.kind.0.to_le_bytes());
        let offset = tensor.offset.map_or(next, |o| usize::try_from(o).unwrap());
        put_u64(&mut out, offset);
        offsets.push(offset);
        next = (offset + tensor.data.len()).next_multiple_of(alignment);
    }
    if !tensors.is_empty() {
        out.resize(out.len().next_multiple_of(alignment), 0);
        let start = out.len();
        for (tensor, offset) in tensors.iter().zip(offsets) {
            out.resize(start + offset, 0);
            out.extend(&tensor.data);
        }
    }
    out
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

fn problem(result: Result<Gguf, GgufError>) -> Problem {
    match result {
        Err(GgufError::Invalid { problem, .. }) => problem,
        Err(other) => panic!("expected an invalid file, got {other}"),
        Ok(_) => panic!("expected an invalid file, got a model"),
    }
}

#[test]
fn block_layouts_follow_the_ggml_block_structs() {
    let expected = [
        (GgmlType::F32, 1, 4),
        (GgmlType::F16, 1, 2),
        (GgmlType::BF16, 1, 2),
        (GgmlType::I32, 1, 4),
        (GgmlType::I64, 1, 8),
        // d, qs[32]
        (GgmlType::Q8_0, 32, 2 + 32),
        // d, dmin, scales[12], qs[128]
        (GgmlType::Q4_K, 256, 2 + 2 + 12 + 128),
        // d, dmin, scales[12], qh[32], qs[128]
        (GgmlType::Q5_K, 256, 2 + 2 + 12 + 32 + 128),
        // ql[128], qh[64], scales[16], d
        (GgmlType::Q6_K, 256, 128 + 64 + 16 + 2),
        // d, qs[32] as u16
        (GgmlType::IQ2_XXS, 256, 2 + 64),
        // d, qs[32] as u16, scales[8]
        (GgmlType::IQ2_XS, 256, 2 + 64 + 8),
        // qs[32], qh[16], scales[8]
        (GgmlType::IQ1_M, 256, 32 + 16 + 8),
        // d, qs[16]
        (GgmlType::IQ4_NL, 32, 2 + 16),
        // e, qs[16]
        (GgmlType::MXFP4, 32, 1 + 16),
    ];
    for (kind, block, bytes) in expected {
        let layout = kind.layout().unwrap();
        assert_eq!((layout.block, layout.bytes), (block, bytes), "{kind}");
    }
}

fn float32() -> impl Strategy<Value = f32> {
    use proptest::num::f32::{INFINITE, NEGATIVE, NORMAL, POSITIVE, SUBNORMAL, ZERO};
    POSITIVE | NEGATIVE | NORMAL | SUBNORMAL | ZERO | INFINITE
}

fn float64() -> impl Strategy<Value = f64> {
    use proptest::num::f64::{INFINITE, NEGATIVE, NORMAL, POSITIVE, SUBNORMAL, ZERO};
    POSITIVE | NEGATIVE | NORMAL | SUBNORMAL | ZERO | INFINITE
}

/// A value of one scalar or string type, picked by `kind`.
fn leaf(kind: u8) -> BoxedStrategy<Value> {
    match kind {
        0 => any::<u8>().prop_map(Value::U8).boxed(),
        1 => any::<i8>().prop_map(Value::I8).boxed(),
        2 => any::<u16>().prop_map(Value::U16).boxed(),
        3 => any::<i16>().prop_map(Value::I16).boxed(),
        4 => any::<u32>().prop_map(Value::U32).boxed(),
        5 => any::<i32>().prop_map(Value::I32).boxed(),
        6 => float32().prop_map(Value::F32).boxed(),
        7 => any::<bool>().prop_map(Value::Bool).boxed(),
        8 => ".{0,12}".prop_map(Value::String).boxed(),
        9 => any::<u64>().prop_map(Value::U64).boxed(),
        10 => any::<i64>().prop_map(Value::I64).boxed(),
        _ => float64().prop_map(Value::F64).boxed(),
    }
}

/// An array of one element type, as GGUF requires.
fn leaf_array() -> impl Strategy<Value = Value> {
    (0..12_u8).prop_flat_map(|kind| vec(leaf(kind), 0..4).prop_map(Value::Array))
}

fn value() -> impl Strategy<Value = Value> {
    prop_oneof![
        (0..12_u8).prop_flat_map(leaf),
        leaf_array(),
        vec(leaf_array(), 0..3).prop_map(Value::Array),
    ]
}

const TYPES: [GgmlType; 14] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::I32,
    GgmlType::I64,
    GgmlType::Q8_0,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ2_XXS,
    GgmlType::IQ2_XS,
    GgmlType::IQ1_M,
    GgmlType::IQ4_NL,
    GgmlType::MXFP4,
];

/// A tensor of any known type, whole blocks along its first dimension, filled with any bytes.
fn tensor(name: String) -> impl Strategy<Value = Spec> {
    (select(TYPES.to_vec()), 1..3_usize, vec(1..4_u64, 0..3)).prop_flat_map(
        move |(kind, blocks, outer)| {
            let layout = kind.layout().unwrap();
            let mut dims = vec![u64::try_from(layout.block * blocks).unwrap()];
            dims.extend(outer);
            let rows: u64 = dims[1..].iter().product();
            let len = blocks * layout.bytes * usize::try_from(rows).unwrap();
            let name = name.clone();
            vec(any::<u8>(), len).prop_map(move |data| spec(&name, kind, &dims, data))
        },
    )
}

fn file() -> impl Strategy<Value = (Vec<(String, Value)>, Vec<Spec>)> {
    let metadata = (
        hash_map("test\\.[a-z_]{1,12}", value(), 0..6),
        prop_oneof![Just(None), select(vec![1_u32, 8, 32, 64]).prop_map(Some)],
    )
        .prop_map(|(pairs, alignment)| {
            let mut metadata: Vec<(String, Value)> = pairs.into_iter().collect();
            if let Some(alignment) = alignment {
                metadata.push(("general.alignment".into(), Value::U32(alignment)));
            }
            metadata
        });
    let tensors = hash_set("[a-z_.]{1,16}", 0..5)
        .prop_flat_map(|names| names.into_iter().map(tensor).collect::<Vec<_>>());
    (metadata, tensors)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn files_read_as_written((metadata, tensors) in file()) {
        let dir = tempfile::tempdir().unwrap();
        let model = Gguf::open(&write(dir.path(), "m.gguf", &gguf(&metadata, &tensors))).unwrap();
        for (key, value) in &metadata {
            prop_assert_eq!(model.metadata().get(key), Some(value));
        }
        prop_assert_eq!(model.tensors().count(), tensors.len());
        for spec in &tensors {
            let tensor = model.tensor(&spec.name).unwrap();
            prop_assert_eq!(tensor.kind, spec.kind);
            prop_assert_eq!(tensor.shape.dims(), &spec.dims[..]);
            prop_assert_eq!(tensor.bytes, &spec.data[..]);
        }
    }

    #[test]
    fn every_truncation_is_refused((metadata, tensors) in file(), cut in any::<Index>()) {
        let bytes = gguf(&metadata, &tensors);
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "m.gguf", &bytes[..cut.index(bytes.len())]);
        prop_assert!(Gguf::open(&path).is_err());
    }

    /// Damaged files end in an error or a model, never in a panic or a huge allocation.
    #[test]
    fn corruption_never_panics(
        (metadata, tensors) in file(),
        damage in vec((any::<Index>(), any::<u8>()), 1..8),
    ) {
        let mut bytes = gguf(&metadata, &tensors);
        for (at, byte) in damage {
            let at = at.index(bytes.len());
            bytes[at] = byte;
        }
        let dir = tempfile::tempdir().unwrap();
        let _ = Gguf::open(&write(dir.path(), "m.gguf", &bytes));
    }
}

/// A tensor is read ahead where half of the memory available holds it, from wherever it lies in
/// its shard; a name the model lacks reads nothing.
#[test]
fn a_tensor_is_read_ahead_where_half_the_memory_holds_it() {
    let dir = tempfile::tempdir().unwrap();
    let long = vec![1.0; READ_AHEAD / size_of::<f32>() + 1];
    let tensors = [f32_tensor("short", &[2.0]), f32_tensor("long", &long)];
    let model = Gguf::open(&write(dir.path(), "model.gguf", &gguf(&[], &tensors))).unwrap();
    let bytes = long.len() * size_of::<f32>();
    for (name, available, read) in [
        ("long", 2 * bytes, true),
        ("long", 2 * bytes - 1, false),
        ("short", 2 * bytes, true),
        ("absent", 2 * bytes, false),
    ] {
        let reading = model.read_ahead(name, Bytes(available));
        assert_eq!(reading.is_some(), read, "{name} in {available}");
        if let Some(reading) = reading {
            reading.join().unwrap().unwrap();
        }
    }
}

/// Another file's layer takes the place of the model's, also where they name other tensors, and
/// nothing else of that file does.
#[test]
fn a_layer_is_replaced_as_a_whole_by_another_files() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, tensors: &[Spec]| write(dir.path(), name, &gguf(&[], tensors));
    let own = ["blk.1.a", "blk.1.b", "blk.10.a", "output"].map(|name| f32_tensor(name, &[1.0]));
    let new = ["blk.1.a", "blk.1.c", "output"].map(|name| f32_tensor(name, &[2.0]));
    let (own, new) = (file("own.gguf", &own), file("new.gguf", &new));
    let mut model = Gguf::open(&own).unwrap();
    model.replace(&new, "blk.1.").unwrap();
    let value =
        |name| (model.tensor(name)).map(|t| f32::from_le_bytes(t.bytes.try_into().unwrap()));
    assert_eq!(value("blk.1.a"), Some(2.0));
    assert_eq!(value("blk.1.b"), None);
    assert_eq!(value("blk.1.c"), Some(2.0));
    assert_eq!(value("blk.10.a"), Some(1.0));
    assert_eq!(value("output"), Some(1.0));
}

/// A file without the layer is turned down by name, and the model keeps its own.
#[test]
fn a_file_without_the_layer_replaces_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let file =
        |name: &str, tensor| write(dir.path(), name, &gguf(&[], &[f32_tensor(tensor, &[1.0])]));
    let mut model = Gguf::open(&file("own.gguf", "blk.1.a")).unwrap();
    let refused = model
        .replace(&file("new.gguf", "blk.2.a"), "blk.1.")
        .unwrap_err();
    assert!(refused.to_string().contains("new.gguf"), "{refused}");
    assert!(refused.to_string().contains("`blk.1.`"), "{refused}");
    assert!(model.tensor("blk.1.a").is_some());
}

#[test]
fn malformed_files_are_refused_with_the_reason() {
    let dir = tempfile::tempdir().unwrap();
    let q8 = |dims: &[u64], len| spec("t", GgmlType::Q8_0, dims, vec![0; len]);
    let mut version_1 = gguf(&[], &[]);
    version_1[4] = 1;
    let mut misaligned = q8(&[32], 34);
    misaligned.offset = Some(8);

    let cases: [(&str, Vec<u8>, Problem); 7] = [
        ("magic", b"GGJT\x03\0\0\0".to_vec(), Problem::Magic),
        ("version", version_1, Problem::Version(1)),
        (
            "unknown type",
            gguf(&[], &[spec("t", GgmlType(1000), &[4], vec![0; 4])]),
            Problem::UnknownType {
                tensor: "t".into(),
                kind: GgmlType(1000),
            },
        ),
        (
            "partial block",
            gguf(&[], &[q8(&[16], 17)]),
            Problem::Shape { tensor: "t".into() },
        ),
        (
            "five dimensions",
            gguf(&[], &[q8(&[32, 1, 1, 1, 1], 34)]),
            Problem::Dims {
                tensor: "t".into(),
                count: 5,
            },
        ),
        (
            "misaligned",
            gguf(&[], &[misaligned]),
            Problem::Misaligned { tensor: "t".into() },
        ),
        (
            "repeated name",
            gguf(&[], &[q8(&[32], 34), q8(&[32], 34)]),
            Problem::Repeated { tensor: "t".into() },
        ),
    ];
    for (name, bytes, expected) in cases {
        let path = write(dir.path(), "m.gguf", &bytes);
        assert_eq!(problem(Gguf::open(&path)), expected, "{name}");
    }

    let bad_alignment = [("general.alignment".into(), Value::U32(24))];
    let path = write(dir.path(), "m.gguf", &gguf(&bad_alignment, &[]));
    assert_eq!(problem(Gguf::open(&path)), Problem::Alignment(24));
}

/// Shard `no` (from 0) of a split of `count` shards, as llama.cpp's gguf-split writes them.
fn shard(
    no: u16,
    count: u16,
    total: i32,
    metadata: &[(String, Value)],
    tensors: &[Spec],
) -> Vec<u8> {
    let mut all = metadata.to_vec();
    all.push(("split.no".into(), Value::U16(no)));
    all.push(("split.count".into(), Value::U16(count)));
    all.push(("split.tensors.count".into(), Value::I32(total)));
    gguf(&all, tensors)
}

fn f32_tensor(name: &str, values: &[f32]) -> Spec {
    let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    spec(
        name,
        GgmlType::F32,
        &[u64::try_from(values.len()).unwrap()],
        data,
    )
}

fn three_shards(dir: &Path) -> Vec<PathBuf> {
    let name = [("general.name".into(), Value::String("split".into()))];
    let a = f32_tensor("a", &[1.0, 2.0]);
    let b = f32_tensor("b", &[3.0]);
    let c = f32_tensor("c", &[4.0, 5.0, 6.0]);
    vec![
        write(dir, "m-00001-of-00003.gguf", &shard(0, 3, 3, &name, &[a])),
        write(dir, "m-00002-of-00003.gguf", &shard(1, 3, 3, &[], &[b])),
        write(dir, "m-00003-of-00003.gguf", &shard(2, 3, 3, &[], &[c])),
    ]
}

#[test]
fn a_split_model_reads_as_one_from_any_shard() {
    let dir = tempfile::tempdir().unwrap();
    for path in three_shards(dir.path()) {
        let model = Gguf::open(&path).unwrap();
        assert_eq!(model.metadata().str("general.name").unwrap(), "split");
        let mut names: Vec<&str> = model.tensors().map(|(name, _)| name).collect();
        names.sort_unstable();
        assert_eq!(names, ["a", "b", "c"]);
        let c = model.tensor("c").unwrap();
        assert_eq!(c.bytes, &f32_tensor("c", &[4.0, 5.0, 6.0]).data[..]);
    }
}

/// Any of the shards after the first may be absent: the model opens from every shard on disk with
/// the tensors those hold, names the absent ones, and counts its files as `locate` does.
#[test]
fn later_shards_may_be_absent() {
    let names = ["a", "b", "c"];
    for gone in [&[][..], &[1], &[2], &[1, 2]] {
        let dir = tempfile::tempdir().unwrap();
        let paths = three_shards(dir.path());
        for &no in gone {
            fs::remove_file(&paths[no]).unwrap();
        }
        let kept: Vec<usize> = (0..3).filter(|no| !gone.contains(no)).collect();
        let kept_paths: Vec<&Path> = kept.iter().map(|&no| paths[no].as_path()).collect();
        let gone_paths: Vec<PathBuf> = gone.iter().map(|&no| paths[no].clone()).collect();
        for &from in &kept {
            let model = Gguf::open(&paths[from]).unwrap();
            assert_eq!(model.absent().is_some(), !gone.is_empty(), "{gone:?}");
            if let Some(absent) = model.absent() {
                assert_eq!(absent.paths, gone_paths);
                assert_eq!(absent.shards, 3);
                assert_eq!(absent.total, Some(3));
                assert_eq!(absent.present, u64::try_from(kept.len()).unwrap());
            }
            assert_eq!(model.paths().collect::<Vec<_>>(), kept_paths);
            let mut held: Vec<&str> = model.tensors().map(|(name, _)| name).collect();
            held.sort_unstable();
            assert_eq!(held, kept.iter().map(|&no| names[no]).collect::<Vec<_>>());
            for (name, tensor) in model.tensors() {
                let Location { file, at } = model.locate(tensor.bytes).unwrap();
                let at = usize::try_from(at).unwrap();
                let file = fs::read(kept_paths[file]).unwrap();
                assert_eq!(&file[at..at + tensor.bytes.len()], tensor.bytes, "{name}");
            }
        }
    }
}

#[test]
fn absent_shards_are_told_by_count_tensors_and_name() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    fs::remove_file(&paths[2]).unwrap();
    assert_eq!(
        Gguf::open(&paths[0]).unwrap().absent().unwrap().to_string(),
        "1 of 3 shards is not on disk, with 1 of the model's 3 tensors: m-00003-of-00003.gguf"
    );
    fs::remove_file(&paths[1]).unwrap();
    assert_eq!(
        Gguf::open(&paths[0]).unwrap().absent().unwrap().to_string(),
        "2 of 3 shards are not on disk, with 2 of the model's 3 tensors: \
         m-00002-of-00003.gguf, m-00003-of-00003.gguf"
    );

    let untold = [
        ("split.no".into(), Value::U16(0)),
        ("split.count".into(), Value::U16(2)),
    ];
    let path = write(dir.path(), "u-00001-of-00002.gguf", &gguf(&untold, &[]));
    assert_eq!(
        Gguf::open(&path).unwrap().absent().unwrap().to_string(),
        "1 of 2 shards is not on disk: u-00002-of-00002.gguf"
    );
}

#[test]
fn a_first_shard_not_on_disk_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    fs::remove_file(&paths[0]).unwrap();
    match Gguf::open(&paths[1]) {
        Err(GgufError::Io { path, source }) => {
            assert_eq!(
                (path, source.kind()),
                (paths[0].clone(), ErrorKind::NotFound)
            );
        }
        other => panic!("expected the first shard, got {:?}", other.err()),
    }
}

#[test]
fn shards_on_disk_that_cannot_be_read_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    fs::write(&paths[1], b"no model").unwrap();
    match Gguf::open(&paths[0]) {
        Err(GgufError::Invalid { path, problem }) => {
            assert_eq!((path, problem), (paths[1].clone(), Problem::Magic));
        }
        other => panic!("expected an invalid shard, got {:?}", other.err()),
    }

    let paths = three_shards(dir.path());
    fs::remove_file(&paths[2]).unwrap();
    std::os::unix::fs::symlink(dir.path().join("elsewhere.gguf"), &paths[2]).unwrap();
    match Gguf::open(&paths[0]) {
        Err(GgufError::Io { path, source }) => {
            assert_eq!(
                (path, source.kind()),
                (paths[2].clone(), ErrorKind::NotFound)
            );
        }
        other => panic!("expected the dangling link, got {:?}", other.err()),
    }
}

#[test]
fn shards_on_disk_hold_at_most_the_splits_total() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    fs::remove_file(&paths[2]).unwrap();
    let (b, c, d) = (
        f32_tensor("b", &[3.0]),
        f32_tensor("c", &[4.0]),
        f32_tensor("d", &[5.0]),
    );
    fs::write(&paths[1], shard(1, 3, 3, &[], &[b.clone(), c.clone()])).unwrap();
    let model = Gguf::open(&paths[0]).unwrap();
    assert_eq!(model.absent().unwrap().present, 3);

    fs::write(&paths[1], shard(1, 3, 3, &[], &[b, c, d])).unwrap();
    assert_eq!(
        problem(Gguf::open(&paths[0])),
        Problem::Split {
            key: "split.tensors.count",
            expected: 3,
            found: 4
        }
    );
}

#[test]
fn shards_that_disagree_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    let b = f32_tensor("b", &[3.0]);
    fs::write(&paths[1], shard(1, 4, 3, &[], &[b])).unwrap();
    assert_eq!(
        problem(Gguf::open(&paths[0])),
        Problem::Split {
            key: "split.count",
            expected: 3,
            found: 4
        }
    );

    let paths = three_shards(dir.path());
    let b = f32_tensor("b", &[3.0]);
    fs::write(&paths[1], shard(2, 3, 3, &[], &[b])).unwrap();
    assert_eq!(
        problem(Gguf::open(&paths[0])),
        Problem::Split {
            key: "split.no",
            expected: 1,
            found: 2
        }
    );

    let paths = three_shards(dir.path());
    let a = f32_tensor("a", &[1.0, 2.0]);
    fs::write(&paths[0], shard(0, 3, 4, &[], &[a])).unwrap();
    assert_eq!(
        problem(Gguf::open(&paths[0])),
        Problem::Split {
            key: "split.tensors.count",
            expected: 4,
            found: 3
        }
    );
}

/// Every part of every tensor reads from its file as its mapping shows it, whichever shard holds it.
#[test]
fn parts_of_tensors_lie_in_their_files_where_they_are_mapped() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    let model = Gguf::open(&paths[0]).unwrap();
    assert_eq!(model.paths().collect::<Vec<_>>(), paths);
    let files: Vec<Vec<u8>> = paths
        .iter()
        .map(|path| std::fs::read(path).unwrap())
        .collect();
    for (name, tensor) in model.tensors() {
        let bytes = tensor.bytes;
        for start in 0..bytes.len() {
            for end in start + 1..=bytes.len() {
                let Location { file, at } = model.locate(&bytes[start..end]).unwrap();
                let at = usize::try_from(at).unwrap();
                let held = &files[file][at..at + end - start];
                assert_eq!(held, &bytes[start..end], "{name}: {start}..{end}");
            }
        }
    }
}

#[test]
fn bytes_outside_the_models_files_lie_nowhere() {
    let dir = tempfile::tempdir().unwrap();
    let model = Gguf::open(&three_shards(dir.path())[0]).unwrap();
    assert_eq!(model.locate(&[1; 4]), None);
}

#[test]
fn add_brings_in_the_tensors_of_another_file() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    let table = write(
        dir.path(),
        "table-00004-of-00005.gguf",
        &shard(3, 5, 9, &[], &[f32_tensor("table", &[7.0])]),
    );
    let mut model = Gguf::open(&paths[0]).unwrap();
    model.add(&table).unwrap();
    assert_eq!(model.tensors().count(), 4);
    assert!(
        !model.looked_in(&table),
        "before a tensor of it is asked for"
    );
    assert_eq!(
        model.tensor("table").unwrap().bytes,
        &7.0_f32.to_le_bytes()[..]
    );
    assert!(model.looked_in(&table));
    assert!(!model.looked_in(&paths[0]));
    assert_eq!(model.metadata().str("general.name").unwrap(), "split");

    let again = write(
        dir.path(),
        "again.gguf",
        &gguf(&[], &[f32_tensor("a", &[0.0])]),
    );
    match model.add(&again) {
        Err(GgufError::Duplicate {
            name,
            first,
            second,
        }) => {
            assert_eq!(
                (name.as_str(), first, second),
                ("a", paths[0].clone(), again)
            );
        }
        other => panic!("expected a duplicate, got {other:?}"),
    }
}

/// An integer value, with what it reads as through `Metadata::u64`.
fn integer() -> impl Strategy<Value = (Value, Option<u64>)> {
    prop_oneof![
        any::<u8>().prop_map(|v| (Value::U8(v), Some(u64::from(v)))),
        any::<i8>().prop_map(|v| (Value::I8(v), u64::try_from(v).ok())),
        any::<u16>().prop_map(|v| (Value::U16(v), Some(u64::from(v)))),
        any::<i16>().prop_map(|v| (Value::I16(v), u64::try_from(v).ok())),
        any::<u32>().prop_map(|v| (Value::U32(v), Some(u64::from(v)))),
        any::<i32>().prop_map(|v| (Value::I32(v), u64::try_from(v).ok())),
        any::<u64>().prop_map(|v| (Value::U64(v), Some(v))),
        any::<i64>().prop_map(|v| (Value::I64(v), u64::try_from(v).ok())),
    ]
}

proptest! {
    #[test]
    fn any_non_negative_integer_reads_as_u64((value, expected) in integer()) {
        let metadata: Metadata = [("k".to_owned(), value)].into_iter().collect();
        match expected {
            Some(n) => prop_assert_eq!(metadata.u64("k").unwrap(), n),
            None => prop_assert!(metadata.u64("k").is_err()),
        }
    }
}

proptest! {
    /// An array reads element by element as the same values would one at a time.
    #[test]
    fn integer_arrays_read_as_u64s(items in vec(integer(), 0..8)) {
        let (values, expected): (Vec<Value>, Vec<Option<u64>>) = items.into_iter().unzip();
        let metadata: Metadata = [("k".to_owned(), Value::Array(values))].into_iter().collect();
        match expected.into_iter().collect::<Option<Vec<u64>>>() {
            Some(numbers) => prop_assert_eq!(metadata.u64s("k").unwrap(), numbers),
            None => prop_assert!(metadata.u64s("k").is_err()),
        }
    }
}

#[test]
fn float_arrays_read_as_f32s() {
    let metadata: Metadata = [
        (
            "floats".to_owned(),
            Value::Array(vec![Value::F32(1.5), Value::F64(-0.25)]),
        ),
        (
            "mixed".to_owned(),
            Value::Array(vec![Value::F32(1.5), Value::U8(1)]),
        ),
        ("scalar".to_owned(), Value::F32(1.0)),
    ]
    .into_iter()
    .collect();
    assert_eq!(metadata.f32s("floats").unwrap(), [1.5, -0.25]);
    assert!(matches!(
        metadata.f32s("mixed"),
        Err(MetadataError::Type { key, .. }) if key == "mixed"
    ));
    assert!(matches!(
        metadata.f32s("scalar"),
        Err(MetadataError::Type { .. })
    ));
    assert!(matches!(
        metadata.u64s("floats"),
        Err(MetadataError::Type { .. })
    ));
}

#[test]
fn metadata_errors_name_the_key() {
    let metadata: Metadata = [
        ("text".to_owned(), Value::String("x".into())),
        ("float".to_owned(), Value::F64(0.5)),
    ]
    .into_iter()
    .collect();
    assert_eq!(metadata.f32("float").unwrap(), 0.5);
    assert!(matches!(
        metadata.u64("text"),
        Err(MetadataError::Type { key, .. }) if key == "text"
    ));
    assert!(matches!(
        metadata.str("absent"),
        Err(MetadataError::Missing { key }) if key == "absent"
    ));
}
