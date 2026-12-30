use super::fixture::{Spec, gguf, list_expert, model, spec};
use super::{
    FileError, GgufProblem, Listing, Location, MakeError, Metadata, MetadataError, ModelFiles,
    NumberFormat, Order, Pace, Problem, READ_AHEAD, Rate, Shape, Value, shares,
};
use crate::gpu::Bytes;
use crate::quant::exl3::Bits;
use crate::quant::fixture::drawn_packed;
use crate::quant::packed::{Packed, Side};
use proptest::collection::{hash_map, hash_set, vec};
use proptest::prelude::*;
use proptest::sample::{Index, select};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::fs;
use std::io::ErrorKind;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;
use std::time::Duration;

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

fn problem(result: Result<ModelFiles, FileError>) -> Problem {
    match result {
        Err(FileError::Invalid { problem, .. }) => problem,
        Err(other) => panic!("expected an invalid file, got {other}"),
        Ok(_) => panic!("expected an invalid file, got a model"),
    }
}

#[test]
fn block_layouts_follow_the_ggml_block_structs() {
    let expected = [
        (NumberFormat::F32, 1, 4),
        (NumberFormat::F16, 1, 2),
        (NumberFormat::BF16, 1, 2),
        (NumberFormat::I32, 1, 4),
        (NumberFormat::I64, 1, 8),
        // d, qs[16]
        (NumberFormat::Q4_0, 32, 2 + 16),
        // d, m, qs[16]
        (NumberFormat::Q4_1, 32, 2 + 2 + 16),
        // d, qh[4], qs[16]
        (NumberFormat::Q5_0, 32, 2 + 4 + 16),
        // d, m, qh[4], qs[16]
        (NumberFormat::Q5_1, 32, 2 + 2 + 4 + 16),
        // d, qs[16]
        (NumberFormat::Q2_0, 64, 2 + 16),
        // d, scales[4], qs[256]
        (NumberFormat::S8_K, 256, 2 + 4 + 256),
        // d, scales[4], ql[128], qh[64]
        (NumberFormat::S6_K, 256, 2 + 4 + 128 + 64),
        // d, scales[4], ql[64], qh[32]
        (NumberFormat::S3_K, 256, 2 + 4 + 64 + 32),
        // d, scales[4], qs[32] as u16
        (NumberFormat::S2_E8P, 256, 2 + 4 + 64),
        // d, qs[32]
        (NumberFormat::Q8_0, 32, 2 + 32),
        // d as f32, qs[256]
        (NumberFormat::Q8_F32, 256, 4 + 256),
        // d, dmin, scales[12], qs[128]
        (NumberFormat::Q4_K, 256, 2 + 2 + 12 + 128),
        // d, dmin, scales[12], qh[32], qs[128]
        (NumberFormat::Q5_K, 256, 2 + 2 + 12 + 32 + 128),
        // ql[128], qh[64], scales[16], d
        (NumberFormat::Q6_K, 256, 128 + 64 + 16 + 2),
        // d, qs[32] as u16
        (NumberFormat::IQ2_XXS, 256, 2 + 64),
        // d, qs[32] as u16, scales[8]
        (NumberFormat::IQ2_XS, 256, 2 + 64 + 8),
        // qs[32], qh[16], scales[8]
        (NumberFormat::IQ1_M, 256, 32 + 16 + 8),
        // d, qs[16]
        (NumberFormat::IQ4_NL, 32, 2 + 16),
        // d, scales_h, scales_l[4], qs[128]
        (NumberFormat::IQ4_XS, 256, 2 + 2 + 4 + 128),
        // e, qs[16]
        (NumberFormat::MXFP4, 32, 1 + 16),
        // e[4], qs[128]
        (NumberFormat::MXFP8, 128, 4 + 128),
        // d as f32, scales[8], qs[64]
        (NumberFormat::NVFP4, 128, 4 + 8 + 64),
        // scales[2], levels[64]
        (NumberFormat::HC8, 64, 2 * 2 + 64),
        // levels[32], middle, unit, scales[8], words[8][4]
        (NumberFormat::T4_K, 256, 32 + 4 + 4 + 8 + 8 * 16),
        // levels[64], middle, unit, scales[8], path[8], uppers[8][4]
        (NumberFormat::T5_K, 256, 64 + 4 + 4 + 8 + 32 + 8 * 16),
    ];
    for (kind, block, bytes) in expected {
        let layout = kind.layout();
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

const TYPES: [NumberFormat; 21] = [
    NumberFormat::F32,
    NumberFormat::F16,
    NumberFormat::BF16,
    NumberFormat::I32,
    NumberFormat::I64,
    NumberFormat::Q8_0,
    NumberFormat::Q4_K,
    NumberFormat::Q5_K,
    NumberFormat::Q6_K,
    NumberFormat::IQ2_XXS,
    NumberFormat::IQ2_XS,
    NumberFormat::IQ1_M,
    NumberFormat::IQ4_NL,
    NumberFormat::IQ4_XS,
    NumberFormat::Q4_0,
    NumberFormat::Q4_1,
    NumberFormat::Q5_0,
    NumberFormat::Q5_1,
    NumberFormat::Q2_0,
    NumberFormat::F8_E4M3,
    NumberFormat::MXFP4,
];

/// A tensor of any known type, whole blocks along its first dimension, filled with any bytes.
fn tensor(name: String) -> impl Strategy<Value = Spec> {
    (select(TYPES.to_vec()), 1..3_usize, vec(1..4_u64, 0..3)).prop_flat_map(
        move |(kind, blocks, outer)| {
            let layout = kind.layout();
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
        let model = ModelFiles::open(&write(dir.path(), "m.gguf", &gguf(&metadata, &tensors))).unwrap();
        for (key, value) in &metadata {
            prop_assert_eq!(model.metadata().get(key), Some(value));
        }
        prop_assert_eq!(model.tensors().count(), tensors.len());
        for spec in &tensors {
            let tensor = model.tensor(&spec.name).unwrap();
            prop_assert_eq!(tensor.kind, spec.kind);
            let dims = tensor.shape.dims();
            prop_assert_eq!(dims, &spec.dims[..dims.len()]);
            prop_assert!(spec.dims[dims.len()..].iter().all(|left_out| *left_out == 1));
            prop_assert_eq!(tensor.mapped().unwrap(), &spec.data[..]);
        }
    }

    #[test]
    fn every_truncation_is_refused((metadata, tensors) in file(), cut in any::<Index>()) {
        let bytes = gguf(&metadata, &tensors);
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "m.gguf", &bytes[..cut.index(bytes.len())]);
        prop_assert!(ModelFiles::open(&path).is_err());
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
        let _ = ModelFiles::open(&write(dir.path(), "m.gguf", &bytes));
    }
}

proptest! {
    /// Where the rate rises with the readers up to `side` of them, they settle where doubling them would
    /// gain less than a quarter, and at fewer than twice `side`, also after rounds that memory held.
    #[test]
    fn readers_settle_where_more_gain_little(side in 1..200_usize, held in 0..20_usize) {
        let rate = |readers: usize, times: usize| Rate {
            bytes: (times * readers.min(side)) << 20,
            took: Duration::from_secs(1),
        };
        let mut pace = Pace::new();
        for round in 0..held + 30 {
            let times = if round < held { 20 } else { 1 };
            pace.after(rate(pace.readers, times));
        }
        prop_assert!(pace.settled);
        prop_assert!(4 * side < 5 * pace.readers && pace.readers < 2 * side);
    }

    /// The shares of a run of bytes follow one another from its start to its end, at most as many as
    /// asked for, each of whole pieces but the last: so every byte is read once, by one thread.
    #[test]
    fn shares_cover_a_run_of_bytes_once(start in 0..1_usize << 40, len in 0..64 * READ_AHEAD, most in 1..32_usize) {
        let shares: Vec<_> = shares(start..start + len, most).collect();
        prop_assert!(shares.len() <= most);
        prop_assert!(shares.iter().all(|share| !share.is_empty()));
        let mut at = start;
        for (i, share) in shares.iter().enumerate() {
            prop_assert_eq!(share.start, at);
            prop_assert!(i + 1 == shares.len() || share.len() % READ_AHEAD == 0);
            at = share.end;
        }
        prop_assert_eq!(at, start + len);
    }
}

/// A tensor's bytes are read ahead from wherever they lie in its shard and counted, those outside the
/// model's files never.
#[test]
fn a_tensors_bytes_are_read_ahead() {
    let dir = tempfile::tempdir().unwrap();
    let long = vec![1.0; READ_AHEAD / size_of::<f32>() + 1];
    let tensors = [f32_tensor("short", &[2.0]), f32_tensor("long", &long)];
    let model = ModelFiles::open(&write(dir.path(), "model.gguf", &gguf(&[], &tensors))).unwrap();
    let mut all = 0;
    for name in ["short", "long"] {
        let bytes = model.tensor(name).unwrap().mapped().unwrap();
        model.read_ahead(bytes).unwrap().join().unwrap().unwrap();
        all += bytes.len();
    }
    assert!(model.read_ahead(&[0; 4]).is_none());
    let tables = model.progress().snapshot().tables;
    assert_eq!((tables.done, tables.total), (Bytes(all), Bytes(all)));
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
    let mut model = ModelFiles::open(&own).unwrap();
    model.replace(&new, "blk.1.").unwrap();
    let value = |name| {
        (model.tensor(name)).map(|t| f32::from_le_bytes(t.mapped().unwrap().try_into().unwrap()))
    };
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
    let mut model = ModelFiles::open(&file("own.gguf", "blk.1.a")).unwrap();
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
    let q8 = |dims: &[u64], len| spec("t", NumberFormat::Q8_0, dims, vec![0; len]);
    let mut version_1 = gguf(&[], &[]);
    version_1[4] = 1;
    let mut misaligned = q8(&[32], 34);
    misaligned.offset = Some(8);

    let mut unknown = gguf(&[], &[spec("t", NumberFormat::F32, &[4], vec![0; 16])]);
    // The id follows the 24 bytes of the header, the name, the count of dimensions and the one there is.
    unknown[45..49].copy_from_slice(&1000_u32.to_le_bytes());

    let cases: [(&str, Vec<u8>, Problem); 7] = [
        ("magic", b"GGJT\x03\0\0\0".to_vec(), Problem::Container),
        ("version", version_1, GgufProblem::Version(1).into()),
        (
            "unknown type",
            unknown,
            GgufProblem::UnknownType {
                tensor: "t".into(),
                id: 1000,
            }
            .into(),
        ),
        (
            "partial block",
            gguf(&[], &[q8(&[16], 17)]),
            GgufProblem::Shape { tensor: "t".into() }.into(),
        ),
        (
            "five dimensions",
            gguf(&[], &[q8(&[32, 1, 1, 1, 1], 34)]),
            GgufProblem::Dims {
                tensor: "t".into(),
                count: 5,
            }
            .into(),
        ),
        (
            "misaligned",
            gguf(&[], &[misaligned]),
            GgufProblem::Misaligned { tensor: "t".into() }.into(),
        ),
        (
            "repeated name",
            gguf(&[], &[q8(&[32], 34), q8(&[32], 34)]),
            GgufProblem::Repeated { tensor: "t".into() }.into(),
        ),
    ];
    for (name, bytes, expected) in cases {
        let path = write(dir.path(), "m.gguf", &bytes);
        assert_eq!(problem(ModelFiles::open(&path)), expected, "{name}");
    }

    let bad_alignment = [("general.alignment".into(), Value::U32(24))];
    let path = write(dir.path(), "m.gguf", &gguf(&bad_alignment, &[]));
    assert_eq!(
        problem(ModelFiles::open(&path)),
        GgufProblem::Alignment(24).into()
    );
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
        NumberFormat::F32,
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

/// A model goes by the name in its metadata, and one without by its file's, less what numbers a shard.
#[test]
fn a_model_has_its_own_name_or_its_files() {
    let dir = tempfile::tempdir().unwrap();
    let named = three_shards(dir.path()).remove(0);
    assert_eq!(ModelFiles::open(&named).unwrap().name(), "split");
    let tensor = f32_tensor("a", &[1.0, 2.0]);
    let split = shard(0, 1, 1, &[], slice::from_ref(&tensor));
    for (file, name) in [("a.b-00001-of-00001.gguf", "a.b"), ("a.b-c.gguf", "a.b-c")] {
        let path = write(dir.path(), file, &split);
        assert_eq!(ModelFiles::open(&path).unwrap().name(), name);
    }
}

#[test]
fn a_split_model_reads_as_one_from_any_shard() {
    let dir = tempfile::tempdir().unwrap();
    for path in three_shards(dir.path()) {
        let model = ModelFiles::open(&path).unwrap();
        assert_eq!(model.metadata().str("general.name").unwrap(), "split");
        let mut names: Vec<&str> = model.tensors().map(|(name, _)| name).collect();
        names.sort_unstable();
        assert_eq!(names, ["a", "b", "c"]);
        let c = model.tensor("c").unwrap();
        assert_eq!(
            c.mapped().unwrap(),
            &f32_tensor("c", &[4.0, 5.0, 6.0]).data[..]
        );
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
            let model = ModelFiles::open(&paths[from]).unwrap();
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
                let Location { file, at } = model.locate(tensor.mapped().unwrap()).unwrap();
                let at = usize::try_from(at).unwrap();
                let file = fs::read(kept_paths[file]).unwrap();
                assert_eq!(
                    &file[at..at + tensor.mapped().unwrap().len()],
                    tensor.mapped().unwrap(),
                    "{name}"
                );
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
        ModelFiles::open(&paths[0])
            .unwrap()
            .absent()
            .unwrap()
            .to_string(),
        "1 of 3 shards is not on disk, with 1 of the model's 3 tensors: m-00003-of-00003.gguf"
    );
    fs::remove_file(&paths[1]).unwrap();
    assert_eq!(
        ModelFiles::open(&paths[0])
            .unwrap()
            .absent()
            .unwrap()
            .to_string(),
        "2 of 3 shards are not on disk, with 2 of the model's 3 tensors: \
         m-00002-of-00003.gguf, m-00003-of-00003.gguf"
    );

    let untold = [
        ("split.no".into(), Value::U16(0)),
        ("split.count".into(), Value::U16(2)),
    ];
    let path = write(dir.path(), "u-00001-of-00002.gguf", &gguf(&untold, &[]));
    assert_eq!(
        ModelFiles::open(&path)
            .unwrap()
            .absent()
            .unwrap()
            .to_string(),
        "1 of 2 shards is not on disk: u-00002-of-00002.gguf"
    );
}

#[test]
fn a_first_shard_not_on_disk_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let paths = three_shards(dir.path());
    fs::remove_file(&paths[0]).unwrap();
    match ModelFiles::open(&paths[1]) {
        Err(FileError::Io { path, source }) => {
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
    match ModelFiles::open(&paths[0]) {
        Err(FileError::Invalid { path, problem }) => {
            assert_eq!((path, problem), (paths[1].clone(), Problem::Container));
        }
        other => panic!("expected an invalid shard, got {:?}", other.err()),
    }

    let paths = three_shards(dir.path());
    fs::remove_file(&paths[2]).unwrap();
    std::os::unix::fs::symlink(dir.path().join("elsewhere.gguf"), &paths[2]).unwrap();
    match ModelFiles::open(&paths[0]) {
        Err(FileError::Io { path, source }) => {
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
    let model = ModelFiles::open(&paths[0]).unwrap();
    assert_eq!(model.absent().unwrap().present, 3);

    fs::write(&paths[1], shard(1, 3, 3, &[], &[b, c, d])).unwrap();
    assert_eq!(
        problem(ModelFiles::open(&paths[0])),
        Problem::Split {
            what: "tensors",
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
        problem(ModelFiles::open(&paths[0])),
        Problem::Split {
            what: "shards",
            expected: 3,
            found: 4
        }
    );

    let paths = three_shards(dir.path());
    let b = f32_tensor("b", &[3.0]);
    fs::write(&paths[1], shard(2, 3, 3, &[], &[b])).unwrap();
    assert_eq!(
        problem(ModelFiles::open(&paths[0])),
        Problem::Split {
            what: "shard number",
            expected: 1,
            found: 2
        }
    );

    let paths = three_shards(dir.path());
    let a = f32_tensor("a", &[1.0, 2.0]);
    fs::write(&paths[0], shard(0, 3, 4, &[], &[a])).unwrap();
    assert_eq!(
        problem(ModelFiles::open(&paths[0])),
        Problem::Split {
            what: "tensors",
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
    let model = ModelFiles::open(&paths[0]).unwrap();
    assert_eq!(model.paths().collect::<Vec<_>>(), paths);
    let files: Vec<Vec<u8>> = paths
        .iter()
        .map(|path| std::fs::read(path).unwrap())
        .collect();
    for (name, tensor) in model.tensors() {
        let bytes = tensor.mapped().unwrap();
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
    let model = ModelFiles::open(&three_shards(dir.path())[0]).unwrap();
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
    let mut model = ModelFiles::open(&paths[0]).unwrap();
    model.add(&table).unwrap();
    assert_eq!(model.tensors().count(), 4);
    assert!(
        !model.looked_in(&table),
        "before a tensor of it is asked for"
    );
    assert_eq!(
        model.tensor("table").unwrap().mapped().unwrap(),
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
        Err(FileError::Duplicate {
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

/// A listing of tensors made of others, of the model at `path`.
fn made(path: &Path, make: impl Fn(&mut Listing, &Listing)) -> ModelFiles {
    let mut model = ModelFiles::open(path).unwrap();
    let mut listing = Listing::default();
    make(&mut listing, &model.tensors);
    model.tensors = listing;
    model
}

proptest! {
    /// Rows put together are the rows of their tensors in the order told, in a file where they lie one
    /// after another there.
    #[test]
    fn rows_put_together_keep_their_bytes_and_order(
        cuts in (1_usize..5, 1_usize..5).prop_flat_map(|(a, b)| {
            vec((any::<bool>(), 0..a.min(b), 1..=a.min(b)), 1..6).prop_map(move |runs| ([a, b], runs))
        }),
    ) {
        const COLS: usize = 32;
        let (rows, runs) = cuts;
        let row = NumberFormat::Q8_0.layout().bytes;
        let data = rows.map(|rows| (0..rows * row).map(|i| u8::try_from((i * 7 + rows) % 251).unwrap()).collect::<Vec<u8>>());
        let tensors: Vec<Spec> = ["a", "b"].iter().zip(rows).zip(&data)
            .map(|((name, rows), data)| {
                spec(name, NumberFormat::Q8_0, &[COLS as u64, rows as u64], data.clone())
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "m.gguf", &gguf(&[], &tensors));
        let runs: Vec<(usize, Range<usize>)> = runs.into_iter()
            .map(|(second, from, len)| (usize::from(second), from..(from + len).min(rows[usize::from(second)])))
            .collect();
        let named: Vec<_> = runs.iter().map(|(of, rows)| (["a", "b"][*of], rows.clone())).collect();
        let model = made(&path, |listing, of| listing.rows("t".into(), of, &named).unwrap());
        let tensor = model.tensor("t").unwrap();
        let want: Vec<u8> = runs.iter()
            .flat_map(|(of, rows)| data[*of][rows.start * row..rows.end * row].to_vec())
            .collect();
        prop_assert_eq!(&*tensor.bytes(), &want[..]);
        let total: usize = runs.iter().map(|(_, rows)| rows.len()).sum();
        prop_assert_eq!(tensor.shape, &Shape::from(vec![COLS as u64, total as u64]));
        let follow = runs.windows(2).all(|pair| pair[0].0 == pair[1].0 && pair[0].1.end == pair[1].1.start);
        prop_assert!(!follow || tensor.mapped().is_some());
    }
}

/// A matrix of tiles goes by another name with the scales beside it, whole or not at all.
#[test]
fn a_matrix_of_tiles_is_named_with_its_scales() {
    let kind = NumberFormat::EXL3(Bits::new(8).unwrap());
    let weight = spec("a.weight", kind, &[256, 128], vec![1; 256 * 128 / 2]);
    let scales = spec("a.scales", NumberFormat::F16, &[384], vec![2; 768]);
    let mut model = model(&[], &[weight.clone(), scales.clone()]);
    let mut listing = Listing::default();
    let of = &model.tensors;
    listing.take("b.weight".into(), of, "a.weight");
    let whole = listing.rows("c.weight".into(), of, &[("a.weight", 0..128)]);
    whole.unwrap();
    for part in [0..64, 64..128] {
        let refused = listing.rows("d.weight".into(), of, &[("a.weight", part)]);
        assert!(matches!(refused, Err(MakeError::Rows(name)) if name == "a.weight"));
    }
    model.tensors = listing;
    assert_eq!(model.tensors().count(), 4);
    for name in ["b", "c"] {
        for (end, spec) in [("weight", &weight), ("scales", &scales)] {
            let tensor = model.tensor(&format!("{name}.{end}")).unwrap();
            assert_eq!(*tensor.bytes(), *spec.data);
        }
    }
}

#[test]
fn values_are_made_of_the_decoded_values_of_others() {
    let dir = tempfile::tempdir().unwrap();
    let half = [1.0_f32, -2.0]
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes());
    let tensors = [
        spec("a", NumberFormat::F16, &[2], half.collect()),
        f32_tensor("b", &[10.0, 20.0]),
    ];
    let path = write(dir.path(), "m.gguf", &gguf(&[], &tensors));
    let model = made(&path, |listing, of| {
        let add = |of: &[Vec<f32>]| of[0].iter().zip(&of[1]).map(|(a, b)| a + b).collect();
        listing
            .values("sum".into(), of, &["a", "b"], vec![2], Arc::new(add))
            .unwrap();
        listing
            .values("none".into(), of, &["a", "c"], vec![2], Arc::new(add))
            .unwrap();
        listing.take("other".into(), of, "b");
    });
    let sum = model.tensor("sum").unwrap();
    assert_eq!(&*sum.bytes(), &f32_tensor("", &[11.0, 18.0]).data[..]);
    assert!(
        model.tensor("none").is_none(),
        "made of a tensor that is not there"
    );
    assert_eq!(
        &*model.tensor("other").unwrap().bytes(),
        &tensors[1].data[..]
    );
    // Only what a file holds stays read there.
    assert_eq!(model.read_in_place(), Bytes(8));
}

#[test]
fn rows_that_do_not_fit_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let tensors = [
        spec("a", NumberFormat::F32, &[2, 2], vec![0; 16]),
        spec("b", NumberFormat::F16, &[2, 2], vec![0; 8]),
    ];
    let path = write(dir.path(), "m.gguf", &gguf(&[], &tensors));
    made(&path, |listing, of| {
        for runs in [&[("a", 0..3)][..], &[("a", 0..1), ("b", 0..1)]] {
            let refused = listing.rows("t".into(), of, runs).unwrap_err();
            assert_eq!(refused, MakeError::Rows(runs.last().unwrap().0.into()));
        }
    });
}

/// The matrices of a packed expert are told in blocks, and the bytes they share count once.
#[test]
fn packed_experts_are_told_as_matrices() {
    let shape = [256, 512];
    let expert = drawn_packed(shape, &mut StdRng::seed_from_u64(33));
    let tensor = spec(
        "e",
        NumberFormat::I8,
        &[expert.len() as u64],
        expert.clone(),
    );
    let mut model = model(&[], &[tensor]);
    let sides = [(Side::Up, "up"), (Side::Down, "down")]
        .map(|(side, name)| (Packed::new(side, shape).unwrap(), name));
    let matrices = sides.map(|(packed, name)| (name.to_owned(), Order::Packed(packed)));
    list_expert(&mut model, "e", &matrices);
    for (packed, name) in sides {
        let mut blocks = vec![0; packed.unpacked()];
        packed.unpack(&expert, &mut blocks).unwrap();
        let tensor = model.tensor(name).unwrap();
        assert!(tensor.bytes() == blocks);
        assert_eq!((tensor.size(), tensor.mapped()), (blocks.len(), None));
    }
    assert_eq!(model.read_in_place(), Bytes(expert.len()));
}
