//! The tiny model of `testdata/generate.py` and its drafter, and what their references made of them.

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

/// The drafter's file.
pub static DRAFTER: LazyLock<ModelFiles> = LazyLock::new(|| open("dfly.gguf"));

/// What the drafter's reference makes of the first `read` of the tokens.
pub struct Block {
    pub read: usize,
    /// The token that the model picks after them, and the drafts of those after it.
    pub anchor: TokenId,
    pub drafts: Vec<TokenId>,
    /// By draft, the chance that it and those before it hit, as the confidence head tells it.
    pub chances: Vec<f32>,
    /// The same as the product of the drafts' shares of the softmax.
    pub shares: Vec<f32>,
}

/// Blocks after several of the tokens.
pub static BLOCKS: LazyLock<Vec<Block>> = LazyLock::new(|| {
    let files = open("drafts.gguf");
    let tensors = Tensors::new(&files);
    let dims = files.tensor("chances").unwrap().shape.dims();
    let [drafts, blocks] = [dims[0], dims[1]].map(|n| usize::try_from(n).unwrap());
    let read = tensors.integers("read", &[blocks]).unwrap();
    let ids = tensors.integers("drafts", &[drafts + 1, blocks]).unwrap();
    let floats = |name| tensors.floats(name, &[drafts, blocks]).unwrap();
    let (chances, shares) = (floats("chances"), floats("shares"));
    let ids: Vec<TokenId> = (ids.iter())
        .map(|id| TokenId(u32::try_from(*id).unwrap()))
        .collect();
    let each = read.iter().zip(ids.chunks(drafts + 1));
    each.zip(chances.chunks(drafts).zip(shares.chunks(drafts)))
        .map(|((read, ids), (chances, shares))| Block {
            read: usize::try_from(*read).unwrap(),
            anchor: ids[0],
            drafts: ids[1..].to_vec(),
            chances: chances.to_vec(),
            shares: shares.to_vec(),
        })
        .collect()
});

fn open(name: &str) -> ModelFiles {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/hy/testdata");
    ModelFiles::open(&data.join(name)).unwrap()
}
