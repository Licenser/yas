use crate::fixture::assert_close;
use crate::model_files::ModelFiles;
use crate::tensors::Tensors;
use crate::vision::Encoder;
use crate::vision::patches::Patches;
use std::path::Path;

/// Checks the rows that the encoder in the file `name` of `testdata` makes of the picture in the file `reference`
/// against those beside it.
fn check(name: &str, reference: &str) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vision/testdata");
    let [files, reference] =
        [name, reference].map(|name| ModelFiles::open(&folder.join(name)).unwrap());
    let mut encoder = Encoder::open(&files).unwrap();
    encoder.read(&files).unwrap();
    let (rows, columns, patch) = (4, 6, encoder.config.patch);
    let tensors = Tensors::new(&reference);
    let picture = tensors.floats("reference.picture", &[rows * columns * 3 * patch * patch]);
    let byte = |&value: &f32| (0..=255_u8).find(|&byte| f32::from(byte) >= value).unwrap();
    let patches = Patches {
        rows,
        columns,
        bytes: picture.unwrap().iter().map(byte).collect(),
    };
    let tokens = rows * columns / encoder.config.merge.pow(2);
    let want = tensors.floats("reference.rows", &[encoder.config.out, tokens]);
    assert_close(&encoder.rows(&patches), &want.unwrap(), 2e-5, name);
}

/// The file and the rows in it are those that `testdata/generate.py` writes.
#[test]
fn a_pictures_rows_are_those_of_transformers() {
    check("tiny.gguf", "tiny.gguf");
}

/// The files are those that `testdata/generate_mistral.py` writes.
#[test]
fn mistrals_rows_of_a_picture_are_those_of_transformers() {
    check("tiny-mistral.gguf", "tiny-mistral-rows.gguf");
}
