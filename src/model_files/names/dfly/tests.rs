use crate::hy::draft::{ARCHITECTURE, DraftSettings};
use crate::hy::fixture::{DRAFTER, TINY};
use crate::model_files::fixture::{Spec, model, spec};
use crate::model_files::{ModelFiles, Value};

/// The settings and tensors of the tiny model's drafter.
pub(in crate::model_files::names) fn parts() -> (Vec<(String, Value)>, Vec<Spec>) {
    let tensors = DRAFTER.tensors().map(|(name, tensor)| {
        let (dims, bytes) = (tensor.shape.dims(), tensor.bytes().into_owned());
        spec(name, tensor.kind, dims, bytes)
    });
    (DRAFTER.metadata().pairs().collect(), tensors.collect())
}

/// Asserts that `files` give the settings and the values of the tiny model's drafter.
fn assert_same_drafter(files: &ModelFiles) {
    let (_, config) = &*TINY;
    let settings = |files: &ModelFiles| DraftSettings::from_metadata(files.metadata(), config);
    assert_eq!(settings(files).unwrap(), settings(&DRAFTER).unwrap());
    for (name, tensor) in DRAFTER.tensors() {
        let read = files.tensor(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(read.shape, tensor.shape, "{name}");
        assert_eq!(read.bytes(), tensor.bytes(), "{name}");
    }
}

/// A drafter by ISTA's names, without the settings that its files leave out, is the one it was made from.
#[test]
fn istas_drafter_is_read() {
    let (mut settings, mut tensors) = parts();
    let left_out = [
        "sample_from_anchor",
        "has_logit_correction",
        "has_hidden_correction",
        "confidence_head_with_lc",
        "max_draft_tokens",
        "logit_correction_num_slots",
        "logit_correction_length",
    ];
    settings.retain(|(key, _)| !left_out.iter().any(|name| key.ends_with(name)));
    let (_, config) = &*TINY;
    let drafts = DraftSettings::from_metadata(DRAFTER.metadata(), config)
        .unwrap()
        .drafts;
    let block = u32::try_from(drafts + 1).unwrap();
    settings.push((format!("{ARCHITECTURE}.block_size"), Value::U32(block)));
    for tensor in &mut tensors {
        let name = tensor.name.replace("slot_scale", "scale");
        tensor.name = name.replace("dfly_logit_correction_", "dfly_correction_");
    }
    assert_same_drafter(&model(&settings, &tensors));
}
