//! The tiny model of `testdata/generate.py`, and what Transformers made of it.

use super::config::Config;
use crate::model_files::ModelFiles;
use crate::tensors::Tensors;
use crate::tokens::TokenId;
use std::path::Path;
use std::sync::LazyLock;

/// The model's files and settings.
pub static TINY: LazyLock<(ModelFiles, Config)> = LazyLock::new(|| {
    let files = open("tiny.gguf");
    let config = Config::from_metadata(files.metadata()).unwrap();
    (files, config)
});

/// The tokens that Transformers read, and the logits it gave after each, one token's after another's.
pub static LOGITS: LazyLock<(Vec<TokenId>, Vec<f32>)> = LazyLock::new(|| {
    let files = open("logits.gguf");
    let tensors = Tensors::new(&files);
    let shape = |name| {
        let dims = files.tensor(name).unwrap().shape.dims().iter();
        dims.map(|&n| usize::try_from(n).unwrap())
            .collect::<Vec<_>>()
    };
    let ids = tensors.integers("tokens", &shape("tokens")).unwrap();
    let ids = ids
        .into_iter()
        .map(|id| TokenId(u32::try_from(id).unwrap()));
    (
        ids.collect(),
        tensors.floats("logits", &shape("logits")).unwrap(),
    )
});

fn open(name: &str) -> ModelFiles {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/glm/testdata");
    ModelFiles::open(&data.join(name)).unwrap()
}
