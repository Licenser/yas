//! The tiny model of `testdata/generate.py` and its drafter, and what their references made of them.

use super::config::Config;
use crate::lookup::given::{Breaks, Given, Grid};
use crate::model_files::ModelFiles;
use crate::tensors::Tensors;
use crate::tokens::{Position, TokenId};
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
    (tokens(&files), floats(&files, "logits"))
});

/// What Transformers made of the same tokens with a picture among them.
pub struct Pictured {
    pub tokens: Vec<TokenId>,
    /// The token of its rows, and what they enter as.
    pub picture: TokenId,
    pub given: Given,
    pub logits: Vec<f32>,
}

pub static PICTURED: LazyLock<Pictured> = LazyLock::new(|| {
    let files = open("pictured.gguf");
    let (tokens, picture) = (tokens(&files), TokenId(1));
    let start = tokens.iter().position(|&token| token == picture).unwrap();
    let grid = Grid {
        rows: 3,
        columns: 5,
        breaks: Breaks::None,
    };
    let mut given = Given::default();
    let at = [start, start + grid.tokens()].map(Position::after);
    given.give_in(grid, at[0]..at[1], floats(&files, "rows").into());
    Pictured {
        tokens,
        picture,
        given,
        logits: floats(&files, "logits"),
    }
});

/// The tokens that `files` hold.
fn tokens(files: &ModelFiles) -> Vec<TokenId> {
    let ids = Tensors::new(files).integers("tokens", &shape(files, "tokens"));
    let ids = ids.unwrap().into_iter();
    ids.map(|id| TokenId(u32::try_from(id).unwrap())).collect()
}

/// The values of the tensor `name` of `files`.
fn floats(files: &ModelFiles, name: &str) -> Vec<f32> {
    let tensors = Tensors::new(files);
    tensors.floats(name, &shape(files, name)).unwrap()
}

fn shape(files: &ModelFiles, name: &str) -> Vec<usize> {
    let dims = files.tensor(name).unwrap().shape.dims().iter();
    dims.map(|&n| usize::try_from(n).unwrap()).collect()
}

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
