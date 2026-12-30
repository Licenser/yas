//! A tiny model of each architecture, for tests of what serves any model.

use super::{Drafting, Model, Network};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model as DeepSeek;
use crate::deepseek41::model::draft::{Drafter, vocabulary};
use crate::experts::places::{Places, Settings};
use crate::experts::{DECODED, Picks, PlaceId};
use crate::fixture::assert_close;
use crate::gpu::{Gpu, opened_for_models, own_of_each_architecture};
use crate::model_files::Value;
use crate::payoff::{Chooser, Plan};
use crate::qwen4::config::Config;
use crate::qwen4::fixture::{Kinds, LEVELS, STEPS, VOCAB, among, tiny};
use crate::qwen4::model::Model as Qwen4;
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::metadata;
use crate::tokens::{TokenCount, TokenId};
use std::slice;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

/// The context the tiny models answer in.
pub(crate) const CONTEXT: TokenCount = TokenCount(64);

/// A tiny model, and what drafts beside it.
pub(crate) struct Tiny<'a> {
    /// The model and where it runs, for the output of a test that fails.
    name: String,
    pub(crate) model: Model<'a>,
    /// The drafter of a model that has no drafts of its own.
    pub(crate) drafter: Option<Network<'a>>,
    /// How many layers the model has, those of what drafts beside it left out.
    layers: usize,
    /// How many experts a token picks in each of them.
    used: usize,
    /// How far its logits lie apart, relative to the larger of 1 and their size, when the same
    /// tokens are read in other passes.
    rounding: f32,
}

/// How far each step drafts in the tests that draft.
pub(crate) const READS: Plan = Plan::Count(3);

/// The drafting of `model` beside `drafter`, each step as far as [`READS`], or none `with_drafts` unset.
pub(crate) fn drafts_of<'d, 'a>(
    model: &Model,
    drafter: Option<&'d Network<'a>>,
    with_drafts: bool,
) -> Option<Drafting<'d, 'a>> {
    let drafting = || Drafting::of(model, drafter, Chooser::Always(READS), CONTEXT);
    with_drafts.then(drafting).flatten()
}

impl Tiny<'_> {
    /// Whether its logits are the same bits in whatever passes it reads.
    pub(crate) fn exact(&self) -> bool {
        self.rounding == 0.0
    }

    /// Asserts `got` are the logits `want`, up to what reading in other passes rounds otherwise.
    pub(crate) fn assert_agree(&self, got: &[f32], want: &[f32], what: &str) {
        assert_close(got, want, self.rounding, what);
    }

    /// How many tokens each of the model's layers ran since the model's picks were last taken, in passes of a few
    /// tokens; `None` of a model with every expert on one GPU, which counts no picks.
    pub(crate) fn ran(&self) -> Option<usize> {
        let places = self.model.places();
        let mut lie = places.places().into_iter().flatten();
        if !places.cards().is_empty() && lie.all(|place| place == PlaceId(0)) {
            return None;
        }
        let picked = |picks: &Vec<Picks>| picks.iter().map(|picks| picks.0 as usize).sum::<usize>();
        let each = self.used * DECODED.0 as usize;
        let ran: Vec<usize> = (places.take_picks()[..self.layers].iter())
            .map(|picks| picked(picks) / each)
            .collect();
        assert!(ran.windows(2).all(|pair| pair[0] == pair[1]), "{ran:?}");
        ran.first().copied()
    }
}

/// Qwen4's models of [`tiny`] with `kinds` and `vocab`, whole on a GPU of each architecture models
/// run on. One test at a time runs one, as a model has its GPU for itself.
pub(crate) fn qwen4(kinds: Kinds, vocab: usize) -> Vec<Mutex<Tiny<'static>>> {
    let gguf = Box::leak(Box::new(tiny(kinds, vocab)));
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let load = |gpu: Gpu| {
        let gpu = Box::leak(Box::new(gpu));
        let model = Qwen4::load(gguf, slice::from_ref(gpu), true, None).unwrap();
        Mutex::new(Tiny {
            name: format!("Qwen4's model on {:?}", gpu.architecture()),
            model: Model::Qwen4(Box::new(model)),
            drafter: None,
            layers: config.layers.len(),
            used: config.moe.used,
            rounding: STEPS,
        })
    };
    opened_for_models().into_iter().map(load).collect()
}

/// The models of [`qwen4`] that the tests share.
pub(crate) static QWEN4: LazyLock<Vec<Mutex<Tiny>>> = LazyLock::new(|| qwen4(LEVELS, VOCAB));

/// The files of `DeepSeek`'s tiny model and of its drafter, whose experts are fewer, wider and of
/// another type.
pub(crate) fn deepseek41_files() -> [Reference; 2] {
    let tiny = Reference::open("tiny.gguf");
    [tiny, Reference::drafter_of_other_experts()]
}

/// `DeepSeek`'s tiny model of [`deepseek41_files`] on `gpus`, or on the CPU without one, and its
/// drafter, among the same places.
pub(crate) fn deepseek41<'a>([tiny, draft]: &'a [Reference; 2], gpus: &'a [Gpu]) -> Tiny<'a> {
    let config = tiny.config();
    let places = Places::new(gpus, Settings::default()).unwrap();
    let (vocab, shared) = (vocabulary(tiny.gguf()), Arc::clone(&places));
    let drafter = Drafter::load_among(draft.gguf(), &config, vocab, None, None, shared).unwrap();
    let model = DeepSeek::load_among(tiny.gguf(), None, tiny.config(), CONTEXT, places).unwrap();
    let place = gpus.first().map(Gpu::architecture);
    Tiny {
        name: format!("DeepSeek's model on {place:?}"),
        model: Model::DeepSeek(Box::new(model)),
        drafter: Some(Network::DeepSeek(Box::new(drafter))),
        layers: config.layers.len(),
        used: config.moe.used,
        rounding: 0.0,
    }
}

/// Runs `check` with each tiny model in turn: `DeepSeek`'s on the CPU, Qwen4's on the GPUs.
pub(crate) fn on_each(check: impl Fn(&mut Tiny)) {
    let files = deepseek41_files();
    let mut tiny = deepseek41(&files, &[]);
    println!("with {}", tiny.name);
    check(&mut tiny);
    each_of(&QWEN4, check);
}

/// Runs `check` with each tiny model and what drafts for it loaded anew, where the host has a part in
/// their passes and so counts their picks: `DeepSeek`'s on the CPU, Qwen4's on a GPU of each
/// architecture with half of its experts, the others in memory.
pub(crate) fn on_each_counting(check: impl Fn(&mut Tiny)) {
    check(&mut deepseek41(&deepseek41_files(), &[]));
    let gguf = tiny(LEVELS, VOCAB);
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let experts = config.layers.len() * config.moe.experts;
    for gpu in own_of_each_architecture() {
        check(&mut Tiny {
            name: "Qwen4's model".into(),
            model: Model::Qwen4(Box::new(among(
                &gguf,
                slice::from_ref(&gpu),
                true,
                experts / 2,
                0,
            ))),
            drafter: None,
            layers: config.layers.len(),
            used: config.moe.used,
            rounding: STEPS,
        });
    }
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
