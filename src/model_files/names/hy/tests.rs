use crate::model_files::fixture::model;
use crate::vision::fixture::hys_parts;

/// A block's queries, keys and values are the rows of one product, and what is added to them follows in the same order.
#[test]
fn queries_keys_and_values_are_one_product() {
    let (settings, tensors) = hys_parts();
    let files = model(&settings, &tensors);
    let held = |name: &str| {
        &tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap()
            .data
    };
    for part in ["weight", "bias"] {
        for block in 0..2 {
            let own = files
                .tensor(&format!("v.blk.{block}.attn_qkv.{part}"))
                .unwrap();
            let apart =
                ["q", "k", "v"].map(|of| held(&format!("v.blk.{block}.attn_{of}.{part}")).clone());
            assert_eq!(*own.bytes(), apart.concat(), "{part} of block {block}");
        }
    }
}

/// The value that the file has at each place of a token's square, channel by channel, is read for the channel of the
/// patch at that place.
#[test]
fn a_tokens_patches_are_joined_one_after_another() {
    let (settings, tensors) = hys_parts();
    let files = model(&settings, &tensors);
    let (patches, dim) = (4, 64);
    let held = tensors
        .iter()
        .find(|tensor| tensor.name == "mm.0.weight")
        .unwrap();
    let own = files.tensor("mm.0.weight").unwrap();
    assert_eq!(own.shape.dims(), [patches as u64 * dim as u64; 2]);
    let (bytes, (held, _)) = (own.bytes(), held.data.as_chunks::<2>());
    let (own, _) = bytes.as_chunks::<2>();
    for (at, value) in own.iter().enumerate() {
        let (row, patch, channel) = (at / (patches * dim), at / dim % patches, at % dim);
        assert_eq!(
            *value,
            held[(row * dim + channel) * patches + patch],
            "{row}, {patch}, {channel}"
        );
    }
}
