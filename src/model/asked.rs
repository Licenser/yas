//! Everything the command line asks of a model, in one value, and what a model answers to it.

#[cfg(test)]
pub(crate) mod tests;

use crate::attention::kept::Precision;
use crate::engine::Slots;
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, BytesError, Held, Ordinal, OwnKernels};
use crate::lora;
use crate::tokens::TokenCount;
use std::fmt;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::str::FromStr;

/// GPUs an option names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Named {
    One(Ordinal),
    /// Every one that yas has kernels for and that is not named beside it.
    All,
}

/// Why a name is none of a GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("neither the ordinal of a GPU nor `all`")]
pub struct NoGpuName;

impl FromStr for Named {
    type Err = NoGpuName;

    fn from_str(name: &str) -> Result<Self, NoGpuName> {
        match name {
            "all" => Ok(Self::All),
            _ => name.parse().map(Self::One).map_err(|_| NoGpuName),
        }
    }
}

/// The memory of a GPU, or of each that is not named beside it, that yas does not use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeVram {
    pub on: Named,
    pub unused: Bytes,
}

/// Why a text is no memory of GPUs to leave unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FreeVramError {
    #[error(transparent)]
    Gpu(#[from] NoGpuName),
    #[error(transparent)]
    Size(#[from] BytesError),
}

impl FromStr for FreeVram {
    type Err = FreeVramError;

    /// Reads `<GPU>=<amount>`, or an amount alone for every GPU.
    fn from_str(text: &str) -> Result<Self, FreeVramError> {
        let (on, unused) = match text.split_once('=') {
            Some((gpu, unused)) => (gpu.parse()?, unused),
            None => (Named::All, text),
        };
        let unused = unused.parse()?;
        Ok(Self { on, unused })
    }
}

/// What `free` says to leave unused on the GPU `ordinal`: what names it, else what goes for all, the last of several.
pub(super) fn unused_on(free: &[FreeVram], ordinal: Ordinal) -> Option<Bytes> {
    let last = |on| free.iter().rfind(|free| free.on == on);
    let free = last(Named::One(ordinal)).or_else(|| last(Named::All));
    free.map(|free| free.unused)
}

/// The GPUs that `names` stand for, in their order, those that yas has kernels for being `usable`.
///
/// # Errors
///
/// Those of `usable`.
pub(super) fn ordinals<E>(
    names: &[Named],
    usable: impl Fn() -> Result<Vec<Ordinal>, E>,
) -> Result<Vec<Ordinal>, E> {
    let mut ordinals = Vec::new();
    for name in names {
        match name {
            Named::One(ordinal) => ordinals.push(*ordinal),
            Named::All => {
                let mut rest = usable()?;
                rest.retain(|&gpu| !names.contains(&Named::One(gpu)) && !ordinals.contains(&gpu));
                ordinals.extend(rest);
            }
        }
    }
    Ok(ordinals)
}

/// The GPUs among `ordinals` that `open` opens, each told with its free memory. One that is not `named` is left out where
/// it cannot be opened or has no more than `spare` free, unless none would be left.
///
/// # Errors
///
/// Those of `open` for a GPU that is `named`, or for the first where none can be used.
pub(super) fn opened<T, E: fmt::Display>(
    ordinals: impl Iterator<Item = Ordinal>,
    named: impl Fn(Ordinal) -> bool,
    open: impl Fn(Ordinal) -> Result<(Bytes, T), E>,
    spare: Bytes,
) -> Result<Vec<T>, E> {
    let (mut gpus, mut left_out) = (Vec::new(), Vec::new());
    for ordinal in ordinals {
        match open(ordinal) {
            Ok((free, gpu)) if named(ordinal) || free.0 > spare.0 => gpus.push(gpu),
            Err(err) if named(ordinal) => return Err(err),
            other => left_out.push((ordinal, other)),
        }
    }
    if gpus.is_empty() {
        let first = left_out.into_iter().next();
        return first.map(|(_, first)| Ok(first?.1)).into_iter().collect();
    }
    for (ordinal, why) in left_out {
        match why {
            Ok((free, _)) => {
                let [free, spare] = [free, spare].map(|Bytes(bytes)| bytes >> 20);
                tracing::warn!(
                    "leaving out GPU {ordinal}: {free} MiB are free there, yas needs more than {spare}"
                );
            }
            Err(err) => tracing::warn!("leaving out GPU {ordinal}: {err}"),
        }
    }
    Ok(gpus)
}

/// The most tokens that a conversation may hold, prompt and answer together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxContext(pub NonZeroU32);

impl From<MaxContext> for TokenCount {
    fn from(MaxContext(most): MaxContext) -> Self {
        Self(most.get())
    }
}

/// Everything the command line asks of a model.
#[derive(Clone, Debug)]
pub struct Asked {
    /// Files that add tensors to the model's.
    pub tables: Vec<PathBuf>,
    /// The LoRAs the model takes on, all for every request.
    pub loras: Vec<lora::Source>,
    /// The cards that the model may use.
    pub cards: Vec<Named>,
    /// A profile to place the experts by.
    pub expert_profile: Option<PathBuf>,
    /// The folder of the files in which yas keeps what it learns of each model; it learns nothing if none.
    pub profiles: Option<PathBuf>,
    /// The most host memory for experts that are on a card as well, which make way for hotter ones;
    /// as much as a few passes need if none.
    pub expert_ram: Option<Bytes>,
    /// What to leave of all the host's memory, for which the coldest experts stay on disk; a share of what is
    /// free if none.
    pub free_memory: Option<Bytes>,
    /// What to leave unused of the cards' memory.
    pub free_vram: Vec<FreeVram>,
    /// What steers an answer's picks toward the experts on the cards.
    pub expert_bonus: Option<ExpertBonus>,
    /// Which bonuses may steer picks.
    pub steers: Steers,
    /// What drafts for the model and how, none once it is known that nothing can.
    pub drafts: Option<Drafts>,
    /// How many conversations the cards keep at once.
    pub slots: Slots,
    /// The most tokens of a conversation, as many as the model reads and the cards have room for if none.
    pub max_context: Option<MaxContext>,
    /// The most host memory for conversations that left the cards, as much as they leave free if none.
    pub cache_ram: Option<Bytes>,
    /// How keys and values are kept, as the model does by default if none.
    pub cache_precision: Option<Precision>,
    /// Whether the cards may multiply f16 and BF16 matrices in f16 for fewer tokens than they do by default.
    pub f16_products: bool,
    /// Which cards run the kernels written for their architecture alone.
    pub own_kernels: OwnKernels,
    /// The settings that the cards go by at other values than yas's own.
    pub held: Vec<Held>,
    /// Whether the cards may round matrices and tokens to FP8 where they would multiply in f16.
    pub fp8_products: bool,
    /// Whether the hyper-connections run in the copies rounded to 8 bits that the file holds.
    pub rounded_connections: bool,
    /// How the ways to round that are allowed were named.
    pub roundings: Roundings,
    /// The file of the image encoder that the model is shown pictures by.
    pub mmproj: Option<PathBuf>,
    /// The memory of a running `share-weights` that keeps the weights.
    #[cfg(feature = "share-weights")]
    pub shared_weights: Option<PathBuf>,
}

/// Which bonuses may steer an answer's picks, which decides whether the start says that there is none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Steers {
    /// The one named, if any.
    #[default]
    Named,
    /// Whatever is known for the model.
    Known,
}

/// How the ways to round that a model may take were named, which decides what the start says of those without effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Roundings {
    /// One by one: each without effect is told.
    #[default]
    Listed,
    /// All at once: only that none has an effect is told.
    Any,
}

/// The drafts a model decodes with.
#[derive(Clone, Debug, PartialEq)]
pub struct Drafts {
    pub from: DraftSource,
    /// Whether the experts of the network that drafts keep the precision of its file on cards that
    /// do not hold all weights too.
    pub full_precision: bool,
    /// The card of the network that drafts.
    pub card: Option<Ordinal>,
}

/// Where the network that drafts for a model comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftSource {
    /// A drafter's file.
    File(PathBuf),
    /// The drafter or the next-token layer in the model's own file, where that holds one.
    Own,
}

/// Whether a model acts on a thing asked of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Answer {
    Acts,
    /// It cannot, and why.
    Cannot(&'static str),
}

/// A model's answer to each option that not every model can act on.
#[derive(Clone, Copy, Debug)]
pub(super) struct Answers {
    pub drafter: Answer,
    pub draft_card: Answer,
    pub own_drafts: Answer,
    pub cache_precision: Answer,
    pub f16_products: Answer,
    /// On `--no-ada` without [`Asked::fp8_products`], which Ada cards act on by kernels of their own for every model.
    pub no_ada: Answer,
    pub fp8_products: Answer,
    pub mmproj: Answer,
}

/// What the start says of an option given that the model does not act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Note {
    pub option: &'static str,
    pub why: &'static str,
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { option, why } = self;
        write!(f, "{option} does nothing: {why}")
    }
}

impl Answer {
    /// The `value` given with `option`, where the model acts on it; `notes` gets what it does not.
    fn keep<T>(self, option: &'static str, value: Option<T>, notes: &mut Vec<Note>) -> Option<T> {
        let value = value?;
        match self {
            Self::Acts => Some(value),
            Self::Cannot(why) => {
                notes.push(Note { option, why });
                None
            }
        }
    }
}

impl Asked {
    /// What the start says where picks were to be steered and no bonus is known to do so, in a model with `experts` or
    /// without.
    pub(super) fn unsteered(&self, experts: bool) -> Option<Note> {
        let told = experts || self.roundings == Roundings::Listed;
        let why = if experts {
            "no bonus is known for the model; `yas tune --with-scissors` looks for one"
        } else {
            "the model has no experts to pick from"
        };
        let lacks = self.steers == Steers::Known && self.expert_bonus.is_none();
        (lacks && told).then_some(Note {
            option: "--with-scissors=experts",
            why,
        })
    }

    /// What a model that gives `answers` and reads up to `context` tokens acts on, and what the start says of the rest.
    pub(super) fn within(self, answers: Answers, context: TokenCount) -> (Self, Vec<Note>) {
        let mut notes = Vec::new();
        let drafts = self.drafts.and_then(|drafts| {
            let (answer, option, given) = match &drafts.from {
                DraftSource::File(_) => (answers.drafter, "--drafter", true),
                DraftSource::Own => {
                    let option = "--full-drafter-precision";
                    (answers.own_drafts, option, drafts.full_precision)
                }
            };
            if let Answer::Cannot(why) = answer {
                notes.extend(given.then_some(Note { option, why }));
                return None;
            }
            let card = (answers.draft_card).keep("--draft-card", drafts.card, &mut notes);
            Some(Drafts { card, ..drafts })
        });
        let precision = answers.cache_precision;
        let mut untold = Vec::new();
        let any = self.roundings == Roundings::Any;
        let told = if any { &mut untold } else { &mut notes };
        let f16 = self.f16_products.then_some(());
        let products = (answers.f16_products).keep("--with-scissors=f16", f16, told);
        let fp8 = self.fp8_products.then_some(());
        let fp8_products = (answers.fp8_products).keep("--with-scissors=fp8", fp8, told);
        let rounds = products.or(fp8_products).is_some()
            || self.rounded_connections
            || self.expert_bonus.is_some();
        if any && !rounds {
            notes.push(Note {
                option: "--with-scissors",
                why: "yas has no faster way for the model that changes its numbers",
            });
        }
        let turned_off = fp8_products.map_or(answers.no_ada, |()| Answer::Acts);
        let no_ada = (!self.own_kernels.ada).then_some(());
        let no_ada = turned_off.keep("--no-ada", no_ada, &mut notes);
        let no_rdna4 = (!self.own_kernels.rdna4).then_some(());
        let no_rdna4 = turned_off.keep("--no-rdna4", no_rdna4, &mut notes);
        let max_context = self.max_context.and_then(|most| {
            let answer = if TokenCount::from(most) < context {
                Answer::Acts
            } else {
                Answer::Cannot("the model's own context is no longer than that")
            };
            answer.keep("--max-context", Some(most), &mut notes)
        });
        let asked = Self {
            drafts,
            max_context,
            f16_products: products.is_some(),
            own_kernels: OwnKernels {
                ada: no_ada.is_none(),
                rdna4: no_rdna4.is_none(),
                ..self.own_kernels
            },
            fp8_products: fp8_products.is_some(),
            cache_precision: precision.keep("--cache-precision", self.cache_precision, &mut notes),
            mmproj: answers.mmproj.keep("--mmproj", self.mmproj, &mut notes),
            ..self
        };
        (asked, notes)
    }
}
