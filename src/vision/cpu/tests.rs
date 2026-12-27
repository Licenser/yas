use crate::fixture::assert_close;
use crate::model_files::ModelFiles;
use crate::tensors::Tensors;
use crate::vision::Encoder;
use crate::vision::patches::Patches;
use std::path::Path;

/// The file and the rows in it are those that `testdata/generate.py` writes.
#[test]
fn a_pictures_rows_are_those_of_transformers() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vision/testdata/tiny.gguf");
    let files = ModelFiles::open(&file).unwrap();
    let mut encoder = Encoder::open(&files).unwrap();
    encoder.read(&files).unwrap();
    let (rows, columns, patch) = (4, 6, encoder.config.patch);
    let tensors = Tensors::new(&files);
    let picture = tensors.floats("reference.picture", &[rows * columns * 3 * patch * patch]);
    let byte = |&value: &f32| (0..=255_u8).find(|&byte| f32::from(byte) >= value).unwrap();
    let patches = Patches {
        rows,
        columns,
        bytes: picture.unwrap().iter().map(byte).collect(),
    };
    let tokens = rows * columns / encoder.config.merge.pow(2);
    let want = tensors.floats("reference.rows", &[encoder.config.out, tokens]);
    assert_close(&encoder.rows(&patches), &want.unwrap(), 2e-5, "rows");
}
