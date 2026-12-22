use crate::model_files::{ModelFiles, NumberFormat};
use crate::quant::{WeightType, rounding};
use crate::qwen4::fixture::{FLOATS, LEVELS, VOCAB, tiny};
use std::collections::HashMap;
use std::fs;

/// Every tensor's type and bytes, by name.
fn held(gguf: &ModelFiles) -> HashMap<String, (NumberFormat, Vec<u8>)> {
    (gguf.tensors())
        .map(|(name, tensor)| (name.to_owned(), (tensor.kind, tensor.bytes().into_owned())))
        .collect()
}

/// The experts under a prefix become what rounding their bytes gives, in the same shape, and every other
/// tensor stays; loads and disk reads find the new bytes in the file that `locate` and `paths` name.
#[test]
fn the_experts_named_are_rounded_and_read_as_a_file() {
    for kinds in [FLOATS, LEVELS] {
        let mut gguf = tiny(kinds, VOCAB);
        let before = held(&gguf);
        let shapes: HashMap<String, Vec<u64>> = (gguf.tensors())
            .map(|(name, tensor)| (name.to_owned(), tensor.shape.dims().to_vec()))
            .collect();
        let saved = gguf.round_experts("blk.1.").unwrap().unwrap();
        let (mut whole, mut rounded) = (0, 0);
        let paths: Vec<_> = gguf.paths().collect();
        for (name, tensor) in gguf.tensors() {
            let (kind, bytes) = &before[name];
            assert_eq!(tensor.shape.dims(), shapes[name], "{name}");
            if !(name.starts_with("blk.1.") && name.contains("_exps.")) {
                assert_eq!(
                    (tensor.kind, &*tensor.bytes()),
                    (*kind, &bytes[..]),
                    "{name}"
                );
                continue;
            }
            let mut want = vec![0; tensor.size()];
            rounding::to_q2_0(WeightType::of(*kind).unwrap(), bytes, &mut want).unwrap();
            assert_eq!(
                (tensor.kind, &*tensor.bytes()),
                (NumberFormat::Q2_0, &want[..]),
                "{name}"
            );
            let place = gguf.locate(tensor.mapped().unwrap()).unwrap();
            let at = usize::try_from(place.at).unwrap();
            assert_eq!(
                fs::read(paths[place.file]).unwrap()[at..at + want.len()],
                want
            );
            (whole, rounded) = (whole + bytes.len(), rounded + want.len());
        }
        assert!(rounded > 0 && rounded < whole);
        assert_eq!((saved.before.0, saved.after.0), (whole, rounded));
        assert_eq!(
            gguf.round_experts("blk.1.").unwrap(),
            None,
            "already as coarse"
        );
        assert_eq!(
            gguf.round_experts("blk.99.").unwrap(),
            None,
            "no such layer"
        );
    }
}
