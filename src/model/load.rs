//! Loads the model a file names, with everything the command line asks of it in one value.

#[cfg(test)]
mod tests;

use super::Model;
use super::asked::{Answer, Answers, Asked, DraftSource, Drafts, Ungated};
use crate::deepseek41;
use crate::deepseek41::model::draft::{Breaker, DraftSettings, Drafter, Kind, vocabulary};
use crate::deepseek41::model::{PASS, gpu_context};
use crate::engine::{Holding, Learned, LearnedError};
use crate::experts::ExpertBonus;
use crate::experts::profile::{Profile, ProfileError};
use crate::gguf::{Absent, Gguf, GgufError, Metadata, MetadataError};
use crate::gpu::{Bytes, Gpu, GpuError};
use crate::payoff::Rule;
use crate::progress::LoadProgress;
use crate::qwen4;
use crate::settings;
use crate::tokens::TokenCount;
use crate::weights::plan::Readers;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::{error, fs, io, iter};

/// Why a model cannot be loaded as asked.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("cannot open the model: {0}")]
    File(#[from] GgufError),
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("yas does not run the model's architecture {name}, only {runs}")]
    Architecture { name: String, runs: String },
    #[error("cannot read the model's configuration: {0}")]
    Config(#[source] Failure),
    #[error("cannot open the drafter: {0}")]
    DrafterFile(#[source] GgufError),
    #[error(transparent)]
    Ungated(#[from] Ungated),
    #[error("cannot read the expert profile {}: {source}", path.display())]
    ProfileFile { path: PathBuf, source: io::Error },
    #[error("the expert profile {} does not fit the model: {source}", path.display())]
    Profile { path: PathBuf, source: ProfileError },
    #[error(transparent)]
    Learned(#[from] LearnedError),
    #[error("cannot open the GPU: {0}")]
    Gpu(#[from] GpuError),
    #[error("cannot load the {network}: {source}{}", beside(absent.as_deref()))]
    Weights {
        network: &'static str,
        source: Failure,
        /// The shards of the network's file that are not on disk.
        absent: Option<Box<Absent>>,
    },
}

/// What one of the models says went wrong.
type Failure = Box<dyn error::Error + Send + Sync>;

/// `absent` as the rest of a sentence.
fn beside(absent: Option<&Absent>) -> String {
    absent.map_or_else(String::new, |absent| format!(", and {absent}"))
}

impl LoadError {
    /// `source` as the failure to load `network` from `gguf`, with the shards that are missing.
    fn weights(network: &'static str, gguf: &Gguf, source: impl Into<Failure>) -> Self {
        Self::Weights {
            network,
            source: source.into(),
            absent: gguf.absent().cloned().map(Box::new),
        }
    }
}

/// The architecture a model's file names, with its settings.
enum Architecture {
    DeepSeek(deepseek41::config::Config),
    Qwen4(qwen4::config::Config),
}

/// Reads an architecture's settings.
type Read = fn(&Metadata) -> Result<Architecture, Failure>;

/// The architectures yas runs, each by the name files give it.
const ARCHITECTURES: [(&str, Read); 2] = [
    (deepseek41::config::ARCHITECTURE, |metadata| {
        let config = deepseek41::config::Config::from_metadata(metadata)?;
        Ok(Architecture::DeepSeek(config))
    }),
    (qwen4::config::ARCHITECTURE, |metadata| {
        let config = qwen4::config::Config::from_metadata(metadata)?;
        Ok(Architecture::Qwen4(config))
    }),
];

/// The layers of routed experts a profile may count.
struct Routed {
    layers: usize,
    /// Those of the network that drafts for the model, once it is known which one does.
    beside: Option<usize>,
    /// The experts of each layer.
    experts: usize,
}

/// What a model loads with: everything asked of it that its own code acts on.
#[derive(Clone, Copy)]
struct Settings<'a, 'p> {
    cards: &'a [Gpu],
    /// The file of a drafter beside the model, and its card.
    drafter: Option<(&'a Gguf, &'a Gpu)>,
    /// Whether the model decodes with the drafts of a network in its own file.
    own_drafts: bool,
    profile: Option<&'p Profile>,
    ram: Bytes,
    bonus: Option<ExpertBonus>,
}

impl Architecture {
    /// The architecture `metadata` names.
    fn of(metadata: &Metadata) -> Result<Self, LoadError> {
        let name = metadata.str("general.architecture")?;
        let Some((_, read)) = ARCHITECTURES.iter().find(|(known, _)| *known == name) else {
            return Err(LoadError::Architecture {
                name: name.to_owned(),
                runs: ARCHITECTURES.map(|(known, _)| known).join(" and "),
            });
        };
        read(metadata).map_err(LoadError::Config)
    }

    /// What the model can do of what is `asked`, with the drafter in `drafter`, if any.
    fn answers(&self, asked: &Asked, drafter: Option<&Gguf>) -> Result<Answers, LoadError> {
        Ok(match self {
            Self::DeepSeek(config) => {
                let settings = drafter
                    .map(|gguf| drafter_settings(gguf, config))
                    .transpose()?;
                let scored = settings.is_none_or(|settings| settings.kind == Kind::DSpark);
                Answers {
                    more_cards: Answer::Acts,
                    expert_profile: Answer::Acts,
                    learned_profile: Answer::Acts,
                    expert_ram: if asked.places_by_profile() {
                        Answer::Acts
                    } else {
                        Answer::Cannot("no expert profile tells which experts make way")
                    },
                    expert_bonus: Answer::Acts,
                    drafter: Answer::Acts,
                    draft_card: Answer::Acts,
                    drafter_out: if scored {
                        Answer::Acts
                    } else {
                        Answer::Cannot("a test cannot score this drafter, which drafts on")
                    },
                    own_drafts: Answer::Cannot("the model has no next-token layer"),
                }
            }
            Self::Qwen4(config) => {
                let next = match config.next {
                    Some(_) => Answer::Acts,
                    None => Answer::Cannot("the model has no next-token layer to draft with"),
                };
                Answers {
                    more_cards: Answer::Cannot("this model runs on one GPU and the CPU"),
                    expert_profile: Answer::Acts,
                    learned_profile: Answer::Partly("this model's experts move at the next start"),
                    expert_ram: Answer::Cannot(
                        "this model's experts stay where the start puts them",
                    ),
                    expert_bonus: Answer::Cannot("this model's picks are not steered"),
                    drafter: next,
                    draft_card: Answer::Cannot("the next-token layer runs on the model's GPU"),
                    drafter_out: Answer::Cannot("a test cannot score a next-token layer"),
                    own_drafts: next,
                }
            }
        })
    }

    /// The network that drafts from the file at `path`, opened as `drafter`: beside the model, or
    /// put into the model's own file `gguf` where it is a part of the model.
    fn join(&self, gguf: &mut Gguf, path: &Path, drafter: Gguf) -> Result<Option<Gguf>, LoadError> {
        match self {
            Self::DeepSeek(_) => Ok(Some(drafter)),
            Self::Qwen4(config) => {
                let layer = format!("blk.{}.", config.layers.len());
                (gguf.replace(path, &layer)).map_err(LoadError::DrafterFile)?;
                tracing::info!("drafting with the next-token layer of {}", path.display());
                Ok(None)
            }
        }
    }

    /// The layers of routed experts of the model and of the drafter in `drafter`, if any.
    fn routed(&self, drafter: Option<&Gguf>) -> Result<Routed, LoadError> {
        Ok(match self {
            Self::DeepSeek(config) => {
                let settings = drafter
                    .map(|gguf| drafter_settings(gguf, config))
                    .transpose()?;
                Routed {
                    layers: config.layers.len(),
                    beside: settings.map(|settings| settings.stages.layers.len()),
                    experts: config.moe.experts,
                }
            }
            Self::Qwen4(config) => Routed {
                layers: config.layers.len(),
                beside: Some(usize::from(config.next.is_some())),
                experts: config.moe.experts,
            },
        })
    }

    /// The most tokens a conversation holds, as the model's settings tell before it is loaded.
    fn context(&self) -> TokenCount {
        match self {
            Self::DeepSeek(config) => gpu_context(config, PASS),
            Self::Qwen4(config) => config.context_tokens(),
        }
    }

    /// Loads the model in `gguf` and the drafter beside it with `settings`; gives the most tokens a
    /// conversation holds beside the weights too.
    fn load<'a>(
        &self,
        gguf: &'a Gguf,
        settings: Settings<'a, '_>,
    ) -> Result<(Model<'a>, Option<Drafter<'a>>, TokenCount), LoadError> {
        match self {
            Self::DeepSeek(config) => {
                let Settings {
                    cards,
                    drafter,
                    own_drafts: _,
                    profile,
                    ram,
                    bonus,
                } = settings;
                // The drafter loads first, so the model places its experts in the room it leaves.
                let draft = |(file, card)| {
                    Drafter::load_on(file, config, vocabulary(gguf), profile, card)
                        .map_err(|err| LoadError::weights("drafter", file, err))
                };
                let drafter = drafter.map(draft).transpose()?;
                let (config, readers) = (config.clone(), Readers::default());
                let model = deepseek41::model::Model::load_following(
                    gguf, config, cards, readers, PASS, profile, ram,
                );
                let mut model = model.map_err(|err| LoadError::weights("model", gguf, err))?;
                model.steer(bonus);
                Ok((Model::DeepSeek(Box::new(model)), drafter, self.context()))
            }
            Self::Qwen4(_) => {
                let Settings {
                    cards,
                    drafter: _,
                    own_drafts,
                    profile,
                    ram: _,
                    bonus: _,
                } = settings;
                let model = qwen4::model::Model::load(gguf, &cards[0], own_drafts, profile)
                    .map_err(|err| LoadError::weights("model", gguf, err))?;
                let context = self.context().min(model.context());
                Ok((Model::Qwen4(Box::new(model)), None, context))
            }
        }
    }
}

/// The settings of the drafter in `gguf` for the model `config` describes.
fn drafter_settings(
    gguf: &Gguf,
    config: &deepseek41::config::Config,
) -> Result<DraftSettings, LoadError> {
    DraftSettings::from_metadata(gguf.metadata(), config)
        .map_err(|err| LoadError::weights("drafter", gguf, err))
}

/// A model's files, opened, and what it is to load with.
pub struct Opened {
    gguf: Gguf,
    architecture: Architecture,
    /// The file of a drafter beside the model.
    drafter: Option<Gguf>,
    /// The rule the drafts are read by and the breaker that rests what drafts, with drafts.
    reads: Option<(Rule, Option<Breaker>)>,
    /// The profile that places the experts.
    profile: Option<Profile>,
    /// What is asked that the model acts on.
    asked: Asked,
}

/// The GPUs a model loads onto.
pub struct Cards {
    /// The model's, the first running the blocks.
    pub model: Vec<Gpu>,
    /// The drafter's, where it has one of its own.
    drafter: Option<Gpu>,
}

/// A loaded model, and what the engine serves it with.
pub struct Loaded<'a> {
    pub model: Model<'a>,
    pub drafter: Option<Drafter<'a>>,
    /// The rule the drafts are read by and the breaker that rests what drafts, with drafts.
    pub reads: Option<(Rule, Option<Breaker>)>,
    pub holding: Holding,
}

impl Opened {
    /// Opens the model at `path` with everything `asked` of it, says which of it the model cannot
    /// do, and gives the profile to learn, if any; the files' reads tell `progress`.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when a file cannot be read, or the model is not one yas runs as asked.
    pub fn open(
        path: &Path,
        asked: Asked,
        progress: &Arc<LoadProgress>,
    ) -> Result<(Self, Option<Learned>), LoadError> {
        let mut gguf = Gguf::open(path)?.telling(Arc::clone(progress));
        if let Some(absent) = gguf.absent() {
            tracing::warn!("{absent}");
        }
        for tables in &asked.tables {
            gguf.add(tables)?;
        }
        let architecture = Architecture::of(gguf.metadata())?;
        let drafter = match &asked.drafts {
            Some(Drafts {
                from: DraftSource::File(path),
                ..
            }) => {
                let file = Gguf::open(path).map_err(LoadError::DrafterFile)?;
                Some(file.telling(Arc::clone(progress)))
            }
            _ => None,
        };
        let answers = architecture.answers(&asked, drafter.as_ref())?;
        let (mut asked, notes) = asked.within(answers);
        for note in notes {
            tracing::warn!("{note}");
        }
        let drafter = match (&asked.drafts, drafter) {
            (
                Some(Drafts {
                    from: DraftSource::File(path),
                    ..
                }),
                Some(drafter),
            ) => architecture.join(&mut gguf, path, drafter)?,
            _ => None,
        };
        let reads = asked.drafts.as_ref().map(Drafts::read_by).transpose()?;
        let (learned, profile) = profiles(&asked, &architecture.routed(drafter.as_ref())?)?;
        if asked.cards.is_empty() {
            let (roomiest, all) = (Gpu::roomiest()?, Gpu::count()?);
            if all > 1 {
                tracing::info!("using GPU {roomiest}, the roomiest of {all}; --gpu names others");
            }
            asked.cards.push(roomiest);
        }
        let opened = Self {
            gguf,
            architecture,
            drafter,
            reads,
            profile,
            asked,
        };
        Ok((opened, learned))
    }

    /// The model's metadata.
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        self.gguf.metadata()
    }

    /// The most tokens a conversation holds, as the model's settings tell before it is loaded.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        self.architecture.context()
    }

    /// Opens the GPUs on this thread, where their contexts are then current.
    ///
    /// # Errors
    ///
    /// [`LoadError::Gpu`] when one cannot be opened.
    pub fn cards(&self) -> Result<Cards, LoadError> {
        let model = (self.asked.cards.iter().copied())
            .map(Gpu::new)
            .collect::<Result<Vec<_>, _>>()?;
        let own = (self.asked.drafts.as_ref())
            .and_then(|drafts| drafts.card)
            .filter(|ordinal| !self.asked.cards.contains(ordinal));
        let drafter = own.map(Gpu::new).transpose()?;
        Ok(Cards { model, drafter })
    }

    /// Loads the model onto `cards`.
    ///
    /// # Errors
    ///
    /// [`LoadError::Weights`] when its weights are not what its settings say, or cannot be read or
    /// placed.
    pub fn load<'a>(&'a self, cards: &'a Cards) -> Result<Loaded<'a>, LoadError> {
        let named = self.asked.drafts.as_ref().and_then(|drafts| drafts.card);
        let shared = (cards.model.iter()).find(|card| Some(card.ordinal()) == named);
        let card = (cards.drafter.as_ref())
            .or(shared)
            .unwrap_or(&cards.model[0]);
        if self.drafter.is_some() {
            tracing::info!("drafting on GPU {}", card.ordinal());
        }
        let settings = Settings {
            cards: &cards.model,
            drafter: self.drafter.as_ref().map(|gguf| (gguf, card)),
            own_drafts: self.reads.is_some() && self.drafter.is_none(),
            profile: self.profile.as_ref(),
            ram: self.asked.expert_ram.unwrap_or(Bytes(0)),
            bonus: self.asked.expert_bonus,
        };
        let (model, drafter, context) = self.architecture.load(&self.gguf, settings)?;
        self.tell_unused(&model);
        let holding = Holding {
            context,
            slots: self.asked.slots,
            saved: self.asked.cache_ram,
        };
        Ok(Loaded {
            model,
            drafter,
            reads: self.reads.clone(),
            holding,
        })
    }

    /// Says which options the load of `model` made no use of, and which settings of its files.
    fn tell_unused(&self, model: &Model) {
        for file in iter::once(&self.gguf).chain(&self.drafter) {
            settings::tell_unread(file.metadata());
        }
        for tables in &self.asked.tables {
            if !self.gguf.looked_in(tables) {
                let path = tables.display();
                tracing::warn!("--tables {path} does nothing: the model reads no tensor of it");
            }
        }
        if self.asked.learned_profile.is_some() && model.picked().is_empty() {
            tracing::warn!("--learned-profile does nothing: every expert is on the GPU");
        }
    }
}

/// The profile to learn and the profile that places the experts, as `asked`, for the experts of
/// `routed`.
fn profiles(
    asked: &Asked,
    routed: &Routed,
) -> Result<(Option<Learned>, Option<Profile>), LoadError> {
    let fits = |profile: &Profile| {
        profile.fits(routed.layers, routed.beside)?;
        let more = profile.layers() - routed.layers;
        if routed.beside.is_none() && more > 0 {
            tracing::info!(
                "the expert profile counts {more} layers more than the model has, as for a drafter"
            );
        }
        Ok(())
    };
    let shipped = match &asked.expert_profile {
        Some(path) => {
            let bytes = fs::read(path).map_err(|source| LoadError::ProfileFile {
                path: path.clone(),
                source,
            })?;
            let unfit = |source| LoadError::Profile {
                path: path.clone(),
                source,
            };
            let profile = Profile::from_bytes(&bytes, routed.experts).map_err(unfit)?;
            fits(&profile).map_err(unfit)?;
            Some(profile)
        }
        None => None,
    };
    let Some(path) = &asked.learned_profile else {
        return Ok((None, shipped));
    };
    let (learned, profile) = Learned::open(path, shipped, routed.experts)?;
    if let Some(profile) = &profile {
        fits(profile).map_err(LearnedError::Profile)?;
    }
    Ok((Some(learned), profile))
}
