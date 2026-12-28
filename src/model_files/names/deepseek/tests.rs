use crate::model_files::fixture::model;
use crate::vision::fixture::deepseeks_parts;

/// The value that the file has for each input of a token's patches is read for that input: `value` of `patch`, which
/// the file counts value by value and yas patch by patch. The other tensors are those of the file.
#[test]
fn a_tokens_patches_are_joined_one_after_another() {
    let (settings, tensors) = deepseeks_parts();
    let files = model(&settings, &tensors);
    let (patches, dim) = (9, 64);
    for tensor in tensors {
        let got = files.tensor(&tensor.name).unwrap().bytes();
        if tensor.name != "mm.1.weight" {
            assert!(*got == *tensor.data, "{}", tensor.name);
            continue;
        }
        let (own, _) = got.as_chunks::<2>();
        let (held, _) = tensor.data.as_chunks::<2>();
        let rows = own
            .chunks_exact(patches * dim)
            .zip(held.chunks_exact(patches * dim));
        assert_eq!(rows.len(), 128);
        for (own, held) in rows {
            for (at, value) in own.iter().enumerate() {
                let (patch, of_patch) = (at / dim, at % dim);
                assert_eq!(
                    *value,
                    held[of_patch * patches + patch],
                    "{patch}, {of_patch}"
                );
            }
        }
    }
}
