//! A tiny model of each architecture, for tests of what serves any model.

use super::{Drafting, Model};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model as DeepSeek;
use crate::deepseek41::model::draft::Drafter;
use crate::drafting::Verify;
use crate::gguf::Value;
use crate::gpu::{Gpu, own_of_each_architecture};
use crate::payoff::Rule;
use crate::qwen4::fixture::{Kinds, LEVELS, VOCAB, tiny};
use crate::qwen4::model::Model as Qwen4;
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::metadata;
use crate::tokens::{TokenCount, TokenId};
use std::slice;
use std::sync::{LazyLock, Mutex, PoisonError};

/// The context the tiny models answer in.
pub(crate) const CONTEXT: TokenCount = TokenCount(64);

/// A tiny model, and what drafts beside it.
pub(crate) struct Tiny<'a> {
    /// The model and where it runs, for the output of a test that fails.
    name: String,
    pub(crate) model: Model<'a>,
    /// The drafter of a model that has no drafts of its own.
    drafter: Option<Drafter<'a>>,
}

impl<'a> Tiny<'a> {
    /// A drafting that reads up to three drafts a step.
    pub(crate) fn drafting(&self) -> Option<Drafting<'_, 'a>> {
        let rule = Rule::Set(Verify::Fixed(3));
        Drafting::of(&self.model, self.drafter.as_ref(), rule, CONTEXT)
    }
}

/// Qwen4's models of [`tiny`] with `kinds` and `vocab`, whole on a GPU of each architecture. One
/// test at a time runs one, as a model has its GPU for itself.
pub(crate) fn qwen4(kinds: Kinds, vocab: usize) -> Vec<Mutex<Tiny<'static>>> {
    let gguf = Box::leak(Box::new(tiny(kinds, vocab)));
    let load = |gpu: Gpu| {
        let gpu = Box::leak(Box::new(gpu));
        let model = Qwen4::load(gguf, slice::from_ref(gpu), true, None).unwrap();
        Mutex::new(Tiny {
            name: format!("Qwen4's model on {:?}", gpu.architecture()),
            model: Model::Qwen4(Box::new(model)),
            drafter: None,
        })
    };
    own_of_each_architecture().map(load).collect()
}

/// The models of [`qwen4`] that the tests share.
pub(crate) static QWEN4: LazyLock<Vec<Mutex<Tiny>>> = LazyLock::new(|| qwen4(LEVELS, VOCAB));

/// Runs `check` with each tiny model in turn: `DeepSeek`'s on the CPU, Qwen4's on the GPUs.
pub(crate) fn on_each(check: impl Fn(&mut Tiny)) {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let config = tiny.config();
    let model = DeepSeek::load(tiny.gguf(), tiny.config(), &[], CONTEXT, None);
    let model = model.unwrap();
    let drafter = Drafter::load(draft.gguf(), &config, model.vocab(), None).unwrap();
    let mut tiny = Tiny {
        name: "DeepSeek's model on the CPU".into(),
        model: Model::DeepSeek(Box::new(model)),
        drafter: Some(drafter),
    };
    println!("with {}", tiny.name);
    check(&mut tiny);
    each_of(&QWEN4, check);
}

/// Runs `check` with each of `models` in turn.
pub(crate) fn each_of(models: &[Mutex<Tiny<'static>>], check: impl Fn(&mut Tiny)) {
    for shared in models {
        let mut tiny = shared.lock().unwrap_or_else(PoisonError::into_inner);
        println!("with {}", tiny.name);
        check(&mut tiny);
    }
}

/// The tokens of the ids `raw`.
pub(crate) fn ids(raw: &[u32]) -> Vec<TokenId> {
    raw.iter().copied().map(TokenId).collect()
}

/// `<think>` in [`thinker`]'s vocabulary.
pub(crate) const BEGIN: TokenId = TokenId(6);
/// `</think>` in [`thinker`]'s vocabulary.
pub(crate) const END: TokenId = TokenId(40);

/// The fixture's tokenizer with `<think>` at [`BEGIN`] and `</think>` at [`END`], which the tiny
/// models' vocabularies hold.
pub(crate) fn thinker() -> Tokenizer {
    let metadata = metadata(|pairs| {
        for (key, value) in pairs {
            if let ("tokenizer.ggml.tokens" | "tokenizer.ggml.token_type", Value::Array(tokens)) =
                (*key, value)
            {
                // Where the fixture's own vocabulary holds the two.
                tokens.swap(BEGIN.0 as usize, 740);
                tokens.swap(END.0 as usize, 741);
            }
        }
    });
    Tokenizer::from_metadata(&metadata).unwrap()
}
