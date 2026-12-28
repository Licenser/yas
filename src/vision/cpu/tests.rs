use crate::fixture::assert_close;
use crate::lookup::given::{Breaks, Grid};
use crate::model_files::ModelFiles;
use crate::tensors::Tensors;
use crate::vision::Encoder;
use crate::vision::patches::Patches;
use std::path::Path;

/// Checks the rows that the encoder in the file `name` of `testdata` makes of the picture in the file `reference`, of
/// `rows` by `columns` patches, against those beside it.
fn check(name: &str, reference: &str, [rows, columns]: [usize; 2]) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vision/testdata");
    let [files, reference] =
        [name, reference].map(|name| ModelFiles::open(&folder.join(name)).unwrap());
    let mut encoder = Encoder::open(&files).unwrap();
    encoder.read(&files).unwrap();
    let (patch, merge) = (encoder.config.patch, encoder.config.merge);
    let tensors = Tensors::new(&reference);
    let picture = tensors.floats("reference.picture", &[rows * columns * 3 * patch * patch]);
    let byte = |&value: &f32| (0..=255_u8).find(|&byte| f32::from(byte) >= value).unwrap();
    let patches = Patches {
        rows,
        columns,
        bytes: picture.unwrap().iter().map(byte).collect(),
    };
    let grid = Grid {
        rows: rows.div_ceil(merge),
        columns: columns.div_ceil(merge),
        breaks: if encoder.marks.is_some() {
            Breaks::Given
        } else {
            Breaks::None
        },
    };
    let want = tensors.floats("reference.rows", &[encoder.config.out, grid.tokens()]);
    assert_close(&encoder.rows(&patches), &want.unwrap(), 2e-5, name);
}

/// The file and the rows in it are those that `testdata/generate.py` writes.
#[test]
fn a_pictures_rows_are_those_of_transformers() {
    check("tiny.gguf", "tiny.gguf", [4, 6]);
}

/// The files are those that `testdata/generate_mistral.py` writes.
#[test]
fn mistrals_rows_of_a_picture_are_those_of_transformers() {
    check("tiny-mistral.gguf", "tiny-mistral-rows.gguf", [4, 6]);
}

/// The file and the rows in it are those that `testdata/generate_deepseek.py` writes, the learned ones among them; the
/// picture ends within its last tokens.
#[test]
fn deepseeks_rows_of_a_picture_are_those_of_its_own_code() {
    check("tiny-deepseek.gguf", "tiny-deepseek.gguf", [4, 5]);
}
