use super::{JOINT_TABLE, Lack, before_settings};
use crate::model::load::Architecture;
use crate::model::load::tests::{file, split};
use crate::model_files::fixture::{Spec, gguf, parts};
use crate::model_files::{ModelFiles, Value};
use crate::{nemochonk, qwen4};
use std::fs;
use std::path::PathBuf;
use tempfile::TempDir;

/// What `files` lack of their model.
fn lack(files: &ModelFiles) -> Option<Lack> {
    Architecture::of(files.metadata()).unwrap().lack(files)
}

/// The tables that `files` lack, where that is all.
fn tables(files: &ModelFiles) -> Vec<String> {
    match lack(files) {
        Some(Lack::Tables(names)) => names,
        other => panic!("{other:?}"),
    }
}

/// A next-token layer by itself is told from the model it drafts for.
#[test]
fn a_drafters_file_is_no_model() {
    let qwen4 = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    for whole in [&qwen4, &*nemochonk::fixture::LEVELLED_LOGIT] {
        let [trunk, layer] = split(whole);
        assert!(matches!(before_settings(&layer), Some(Lack::Model)));
        for model in [whole, &trunk] {
            assert!(before_settings(model).is_none() && lack(model).is_none());
        }
    }
}

/// The tiny `DeepSeek` in a file for its settings, one for each of `shards` and one for what these leave, and the
/// files' paths.
fn sharded(shards: &[&dyn Fn(&str) -> bool]) -> (TempDir, Vec<PathBuf>) {
    let (settings, mut rest) = parts(&ModelFiles::open(&file("tiny.gguf")).unwrap());
    let total = i32::try_from(rest.len()).unwrap();
    let mut held: Vec<Vec<Spec>> = vec![Vec::new()];
    for of in shards {
        let (own, others) = rest.into_iter().partition(|tensor| of(&tensor.name));
        held.push(own);
        rest = others;
    }
    held.push(rest);
    let (dir, count) = (
        tempfile::tempdir().unwrap(),
        u16::try_from(held.len()).unwrap(),
    );
    let written = (0..).zip(&held).map(|(no, tensors)| {
        let mut settings = if no == 0 {
            settings.clone()
        } else {
            Vec::new()
        };
        settings.extend([
            ("split.no".into(), Value::U16(no)),
            ("split.count".into(), Value::U16(count)),
            ("split.tensors.count".into(), Value::I32(total)),
        ]);
        let path = dir
            .path()
            .join(format!("m-{:05}-of-{count:05}.gguf", no + 1));
        fs::write(&path, gguf(&settings, tensors)).unwrap();
        path
    });
    let paths = written.collect();
    (dir, paths)
}

/// A split without its tables' shard lacks the tables until other files bring them, and one without another shard
/// lacks that, whatever is added.
#[test]
fn a_split_lacks_what_no_file_holds() {
    let is_table = |name: &str| name.contains("engram_embd");
    let (_dir, paths) = sharded(&[&is_table, &|name| name.starts_with("blk.7.")]);
    let [first, tables_at, layer, _] = &paths[..] else {
        panic!("{paths:?}");
    };
    assert!(lack(&ModelFiles::open(first).unwrap()).is_none());
    let elsewhere = tables_at.with_file_name("tables.gguf");
    fs::rename(tables_at, &elsewhere).unwrap();
    let mut files = ModelFiles::open(first).unwrap();
    let names = [1, 4].map(|layer| format!("blk.{layer}.engram_embd.weight"));
    assert_eq!(tables(&files), names);
    files.add(&elsewhere).unwrap();
    assert!(lack(&files).is_none());
    fs::remove_file(layer).unwrap();
    let mut files = ModelFiles::open(first).unwrap();
    files.add(&elsewhere).unwrap();
    assert!(matches!(lack(&files), Some(Lack::Shards(_))));
}

/// Files with the engram layers' tables as one lack none of them.
#[test]
fn a_joint_table_is_every_layers() {
    let (settings, tensors) = parts(&ModelFiles::open(&file("tiny.gguf")).unwrap());
    let is_table = |tensor: &Spec| tensor.name.contains("engram_embd");
    let (mut own, mut tensors): (Vec<_>, Vec<_>) = tensors.into_iter().partition(is_table);
    let mut joint = own.swap_remove(0);
    JOINT_TABLE.clone_into(&mut joint.name);
    let without = crate::model_files::fixture::model(&settings, &tensors);
    assert_eq!(tables(&without).len(), 2);
    tensors.push(joint);
    let files = crate::model_files::fixture::model(&settings, &tensors);
    assert!(lack(&files).is_none());
}

/// Tables that a file leaves to another are told where no shard is missing.
#[test]
fn a_file_without_its_table_says_so() {
    let whole = qwen4::fixture::tiny(qwen4::fixture::LEVELS, qwen4::fixture::VOCAB);
    let (settings, mut tensors) = parts(&whole);
    tensors.retain(|tensor| tensor.name != qwen4::model::TABLE);
    let files = crate::model_files::fixture::model(&settings, &tensors);
    assert_eq!(tables(&files), [qwen4::model::TABLE]);
}
