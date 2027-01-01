//! Loads the model a file names, with everything the command line asks of it in one value.

mod lack;
#[cfg(feature = "share-weights")]
mod shared;
#[cfg(test)]
pub(crate) mod tests;

pub use lack::{Kind, Lack};

use super::asked::{
    self, Answer, Answers, Asked, DraftSource, Drafts, MaxContext, Named, Note, Roundings,
};
use super::cards::{Room, Routing, TokenWork, measured};
use super::{Model, Network};
use crate::attention::kept::Precision;
use crate::config::{Kept, TimedModel};
use crate::deepseek41;
use crate::deepseek41::model::PASS;
use crate::deepseek41::model::draft::{DraftSettings, Drafter, vocabulary};
use crate::drafting::dflash2::{self, Dflash2};
use crate::engine::{Counted, Encoding, Holding, Learned, name};
use crate::experts::limits::SPARE;
use crate::experts::places::{Places, Settings};
use crate::experts::profile::{Profile, ProfileError};
use crate::glm;
use crate::gpu::{Bytes, Gpu, GpuError, Ordinal, multiplies_experts_in_fp8, multiplies_in_fp8};
use crate::host;
use crate::hy;
use crate::lookup::remembered::Remembered;
use crate::lora::{LoraError, Loras};
use crate::model_files::{
    Absent, BitsPerWeight, FileError, Metadata, MetadataError, ModelFiles, NumberFormat, Saved,
    TensorRef,
};
use crate::nemochonk;
use crate::progress::{LoadProgress, Phase};
use crate::prompt::pictures::Sight;
use crate::quant::WeightType;
use crate::qwen4;
use crate::qwen4::memory::Drafted;
use crate::settings;
use crate::tensors::{dense_in_tiles, of_experts};
use crate::tokens::{PictureTokens, TokenCount};
use crate::vision;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use std::{error, fs, io, iter, mem};
use yas_plan::homes::Homes;

/// Why a model cannot be loaded as asked.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("cannot open the model: {0}")]
    File(#[from] FileError),
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("yas does not run the model's architecture {name}, only {runs}")]
    Architecture { name: String, runs: String },
    #[error("cannot read the model's configuration: {0}")]
    Config(#[source] Failure),
    #[error("cannot open the drafter: {0}")]
    DrafterFile(#[source] FileError),
    #[error("cannot open the image encoder: {0}")]
    EncoderFile(#[source] FileError),
    #[error(
        "the image encoder is of another model: it makes rows of {out} values, and the model reads {dim}"
    )]
    EncoderWidth { out: usize, dim: usize },
    #[error(transparent)]
    Lora(#[from] LoraError),
    #[error("cannot read the expert profile {}: {source}", path.display())]
    ProfileFile { path: PathBuf, source: io::Error },
    #[error("the expert profile {} does not fit the model: {source}", path.display())]
    Profile { path: PathBuf, source: ProfileError },
    #[cfg(feature = "share-weights")]
    #[error(transparent)]
    Shared(#[from] crate::shared::SharedError),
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
    /// `source` as the failure to load `network` from `files`, with the shards that are missing.
    fn weights(network: &'static str, files: &ModelFiles, source: impl Into<Failure>) -> Self {
        Self::Weights {
            network,
            source: source.into(),
            absent: files.absent().cloned().map(Box::new),
        }
    }
}

/// The architecture a model's file names, with its settings.
enum Architecture {
    DeepSeek(deepseek41::config::Config),
    Qwen4(qwen4::config::Config),
    NemoChonk(nemochonk::config::Config),
    Glm(glm::config::Config),
    Hy(hy::config::Config),
}

/// An image encoder beside a model, which was looked through as the model was opened.
struct Beside {
    files: ModelFiles,
    config: vision::config::Config,
    /// The tokens that the model has for a picture.
    tokens: PictureTokens,
}

impl Beside {
    /// The image encoder in `files` for a model whose rows have `dim` values and which has `tokens` for a picture.
    fn of(files: ModelFiles, dim: usize, tokens: PictureTokens) -> Result<Self, LoadError> {
        let encoder = vision::Encoder::open(&files);
        let encoder = encoder.map_err(|err| LoadError::weights("image encoder", &files, err))?;
        let config = encoder.config;
        if config.out != dim {
            let out = config.out;
            return Err(LoadError::EncoderWidth { out, dim });
        }
        Ok(Self {
            files,
            config,
            tokens,
        })
    }
}

/// Reads an architecture's settings.
type Read = fn(&Metadata) -> Result<Architecture, Failure>;

/// One part in this many of the free memory is left free, unless told how much.
const PARTS: usize = 20;

/// What weights may take of the memory that is `free` out of the `total`: all but a share of it, and where `kept` is set
/// all but that of the total, of which other programs may hold a part. As these may hold more, the smaller of `kept`
/// and the share is left of what is free.
fn room_for_weights(kept: Option<Bytes>, free: Bytes, total: Bytes) -> Bytes {
    let share = free.0 / PARTS;
    let most = kept.map_or(usize::MAX, |kept| total.0.saturating_sub(kept.0));
    let least = kept.map_or(share, |kept| kept.0.min(share));
    Bytes(free.0.saturating_sub(least).min(most))
}

/// The bytes of the weights in `gguf` that run on the cards where they fit: all but the tables that
/// tokens look rows up in.
fn on_cards(gguf: &ModelFiles) -> Bytes {
    let run = gguf
        .tensors()
        .filter(|(name, _)| !name.ends_with("embd.weight"));
    Bytes(run.map(|(_, tensor)| tensor.size()).sum())
}

/// Whether `weights` fit in the `free` memory of the cards, beside the `room` of the longest pass on the
/// first and what experts leave free on the others.
fn all_fit(weights: Bytes, room: Bytes, free: &[Bytes]) -> bool {
    let beside = iter::once(room).chain(iter::repeat(SPARE));
    let left = free
        .iter()
        .zip(beside)
        .map(|(free, beside)| free.0.saturating_sub(beside.0));
    weights.0 <= left.sum()
}

/// The architectures yas runs, each by the name files give it.
const ARCHITECTURES: [(&str, Read); 5] = [
    (deepseek41::config::ARCHITECTURE, |metadata| {
        let config = deepseek41::config::Config::from_metadata(metadata)?;
        Ok(Architecture::DeepSeek(config))
    }),
    (qwen4::config::ARCHITECTURE, |metadata| {
        let config = qwen4::config::Config::from_metadata(metadata)?;
        Ok(Architecture::Qwen4(config))
    }),
    (nemochonk::config::ARCHITECTURE, |metadata| {
        let config = nemochonk::config::Config::from_metadata(metadata)?;
        Ok(Architecture::NemoChonk(config))
    }),
    (glm::config::ARCHITECTURE, |metadata| {
        let config = glm::config::Config::from_metadata(metadata)?;
        Ok(Architecture::Glm(config))
    }),
    (hy::config::ARCHITECTURE, |metadata| {
        let config = hy::config::Config::from_metadata(metadata)?;
        Ok(Architecture::Hy(config))
    }),
];

/// The layers of routed experts a profile may count.
struct Routed {
    layers: usize,
    /// Those of the network that drafts for the model, once it is known which one does.
    beside: Option<usize>,
    /// The experts of each layer, as a profile's file counts them.
    experts: usize,
    /// The most experts of a layer of either network.
    widest: usize,
    /// How many experts of a layer a token of the model picks.
    picks: usize,
}

/// Why a model that has no drafts of its own decodes without any.
const LACKS_DRAFTER: &str =
    "the model drafts only with a drafter, which its file lacks and no `--drafter` gives";

/// The networks that draft for a model.
#[derive(Clone, Copy)]
struct Drafting<'a> {
    /// The file of a drafter beside the model, and its card.
    drafter: Option<(&'a ModelFiles, &'a Gpu)>,
    /// Whether the model decodes with the drafts of a network in its own file.
    own: bool,
}

impl Architecture {
    /// The architecture `metadata` names.
    fn of(metadata: &Metadata) -> Result<Self, LoadError> {
        let name = metadata.str("general.architecture")?;
        let Some((_, read)) = ARCHITECTURES.iter().find(|(known, _)| *known == name) else {
            return Err(LoadError::Architecture {
                name: name.to_owned(),
                runs: ARCHITECTURES.map(|(known, _)| known).join(", "),
            });
        };
        read(metadata).map_err(LoadError::Config)
    }

    /// The architecture, with a next-token layer only where `files` hold its tensors, as some files' settings count one
    /// that was left out.
    fn held_by(mut self, files: &ModelFiles) -> Self {
        let held = self.next_layer().is_some_and(|layer| {
            let start = format!("blk.{layer}.nextn.");
            files.names().any(|name| name.starts_with(&start))
        });
        match &mut self {
            Self::Qwen4(config) if !held => (config.next, config.unused) = (None, 0),
            Self::NemoChonk(config) => config.next &= held,
            Self::Glm(config) => config.next &= held,
            Self::Qwen4(_) | Self::DeepSeek(_) | Self::Hy(_) => {}
        }
        self
    }

    /// The architecture, its next-token layer that of the file `drafter` where it drafts with one, which has to continue
    /// the model's layers.
    fn drafted_by(self, drafter: &ModelFiles) -> Result<Self, LoadError> {
        if self.reads_blocks_of(drafter) {
            return Ok(self);
        }
        let joined = match self {
            Self::Qwen4(config) => config.with_next_of(drafter.metadata()).map(Self::Qwen4),
            Self::NemoChonk(config) => {
                (config.with_next_of(drafter.metadata())).map(Self::NemoChonk)
            }
            Self::Glm(config) => config.with_next_of(drafter.metadata()).map(Self::Glm),
            Self::DeepSeek(_) | Self::Hy(_) => return Ok(self),
        };
        joined.map_err(|err| LoadError::weights("drafter", drafter, err))
    }

    /// The architecture, its keys and values kept in `precision`.
    fn keeping(self, precision: Precision) -> Self {
        match self {
            Self::Qwen4(mut config) => {
                config.attention.kept = precision;
                Self::Qwen4(config)
            }
            Self::NemoChonk(mut config) => {
                config.kept = precision;
                Self::NemoChonk(config)
            }
            Self::DeepSeek(_) | Self::Glm(_) | Self::Hy(_) => self,
        }
    }

    /// The architecture, reading no more than `most` tokens of a conversation.
    fn capped(mut self, most: MaxContext) -> Self {
        let context = match &mut self {
            Self::DeepSeek(config) => &mut config.context,
            Self::Qwen4(config) => &mut config.context,
            Self::NemoChonk(config) => &mut config.context,
            Self::Glm(config) => &mut config.context,
            Self::Hy(config) => &mut config.context,
        };
        *context = (*context).min(TokenCount::from(most).0 as usize);
        self
    }

    /// The architecture, its matrices stored as `files` hold them.
    fn stored_as(mut self, files: &ModelFiles) -> Self {
        let (in_stq, dense) = match &mut self {
            Self::DeepSeek(config) => (&mut config.moe.in_stq, &mut config.dense_in_tiles),
            Self::Qwen4(config) => (&mut config.moe.in_stq, &mut config.dense_in_tiles),
            Self::NemoChonk(config) => (&mut config.moe.in_stq, &mut config.dense_in_tiles),
            Self::Glm(config) => (&mut config.moe.in_stq, &mut config.dense_in_tiles),
            Self::Hy(config) => (&mut config.moe.in_stq, &mut config.dense_in_tiles),
        };
        *in_stq = files.in_stq();
        *dense = dense_in_tiles(files);
        self
    }

    /// The number of the next-token layer, where the model can have one: that after its own.
    fn next_layer(&self) -> Option<usize> {
        match self {
            Self::DeepSeek(_) | Self::Hy(_) => None,
            Self::Qwen4(config) => Some(config.layers.len()),
            Self::NemoChonk(config) => Some(config.layers.len()),
            Self::Glm(config) => Some(config.layers.len()),
        }
    }

    /// Whether the file `drafter` holds a network beside the model that drafts blocks of tokens for it, and no next-token
    /// layer.
    // TODO: DFlash 2 for Mistral 5 Nano, once a drafter of its is published.
    fn reads_blocks_of(&self, drafter: &ModelFiles) -> bool {
        matches!(self, Self::Qwen4(_)) && dflash2::Settings::are_in(drafter.metadata())
    }

    /// What the model can do of what may be asked of it, with the drafter in `drafter`, if any, and its answer
    /// on [`Asked::f16_products`] and [`Asked::fp8_products`].
    fn answers(
        &self,
        drafter: Option<&ModelFiles>,
        [halves, fp8]: [Answer; 2],
    ) -> Result<Answers, LoadError> {
        Ok(match self {
            Self::DeepSeek(config) => {
                drafter
                    .map(|files| drafter_settings(files, config))
                    .transpose()?;
                Answers {
                    drafter: Answer::Acts,
                    draft_card: Answer::Acts,
                    own_drafts: match drafter {
                        Some(_) => Answer::Acts,
                        None => Answer::Cannot(LACKS_DRAFTER),
                    },
                    cache_precision: Answer::Cannot("the model rounds its own keys to 4 bits"),
                    f16_products: halves,
                    no_ada: Answer::Acts,
                    fp8_products: fp8,
                    mmproj: shown(config.picture.is_some()),
                }
            }
            Self::Qwen4(config) => {
                let mmproj = shown(config.ple.picture.is_some());
                let beside = drafter.is_some_and(|files| self.reads_blocks_of(files));
                drafting_itself(config.next.is_some() || beside, mmproj, [halves, fp8])
            }
            Self::NemoChonk(config) => {
                drafting_itself(config.next, shown(config.picture.is_some()), [halves, fp8])
            }
            Self::Glm(config) => {
                let mmproj = Answer::Cannot("yas shows GLM-5.4 no pictures yet");
                Answers {
                    // TODO: keep its keys in 8 and 4 bits too.
                    cache_precision: Answer::Cannot("yas keeps the keys of GLM-5.4 in f16"),
                    ..drafting_itself(config.next, mmproj, [halves, fp8])
                }
            }
            Self::Hy(config) => {
                if let Some(files) = drafter {
                    hy::draft::DraftSettings::from_metadata(files.metadata(), config)
                        .map_err(|err| LoadError::weights("drafter", files, err))?;
                }
                let mmproj = shown(config.picture.is_some());
                Answers {
                    drafter: Answer::Acts,
                    draft_card: Answer::Cannot("the draft stages read keys on the model's GPU"),
                    own_drafts: match drafter {
                        Some(_) => Answer::Acts,
                        None => Answer::Cannot(LACKS_DRAFTER),
                    },
                    // TODO: keep its keys in 8 and 4 bits too.
                    cache_precision: Answer::Cannot("yas keeps the keys of Hy4.1 Flash in f16"),
                    ..drafting_itself(false, mmproj, [halves, fp8])
                }
            }
        })
    }

    /// The image encoder that shows the model pictures, where it can be shown any: the one in the file at `path`, if
    /// one is given, or else the model's `own`.
    fn shown_by(
        &self,
        path: Option<&Path>,
        own: Option<ModelFiles>,
    ) -> Result<Option<Beside>, LoadError> {
        let alone = |row| PictureTokens { row, ends: None };
        let (dim, tokens) = match self {
            Self::DeepSeek(config) => (config.dim, config.picture.map(alone)),
            Self::Qwen4(config) => (config.dim, config.ple.picture.map(alone)),
            Self::NemoChonk(config) => (config.dim, config.picture),
            // TODO: show it pictures, whose encoder comes in a file of its own.
            Self::Glm(config) => (config.dim, None),
            Self::Hy(config) => (config.dim, config.picture.map(alone)),
        };
        let Some(tokens) = tokens else {
            return Ok(None);
        };
        if let Some(path) = path {
            let files = ModelFiles::open(path).map_err(LoadError::EncoderFile)?;
            return Beside::of(files, dim, tokens).map(Some);
        }
        let own = own.map(|files| Beside::of(files, dim, tokens));
        Ok(own.and_then(|beside| {
            let told = |err: &_| tracing::warn!("the model is shown no pictures: {err}");
            beside.inspect_err(told).ok()
        }))
    }

    /// The drafter `own` of the model's own file, where the model can draft with it.
    fn own_drafter(&self, own: Option<ModelFiles>) -> Option<ModelFiles> {
        let own = own?;
        match self {
            Self::DeepSeek(config) => {
                let told = |err: &_| tracing::warn!("the model decodes without its drafter: {err}");
                let settings = drafter_settings(&own, config).inspect_err(told);
                settings.is_ok().then_some(own)
            }
            // Its own next-token layer drafts where there is one: a step with it takes less time.
            Self::Qwen4(config) => {
                let config =
                    (config.next.is_none()).then_some([config.layers.len(), config.dim])?;
                let told = |err: &_| tracing::warn!("the model decodes without its drafter: {err}");
                let settings = dflash2::Settings::from_metadata(own.metadata(), config);
                settings.inspect_err(told).is_ok().then_some(own)
            }
            Self::NemoChonk(_) | Self::Glm(_) | Self::Hy(_) => None,
        }
    }

    /// The network beside the model that drafts for it, from the source `from`: the opened `drafter`, if one was, or
    /// none where the model itself drafts.
    fn drafting(
        &self,
        files: &mut ModelFiles,
        from: &DraftSource,
        drafter: Option<ModelFiles>,
    ) -> Result<Option<ModelFiles>, LoadError> {
        match (from, drafter) {
            (DraftSource::File(path), Some(drafter)) => self.join(files, path, drafter),
            (_, Some(drafter)) => {
                tracing::info!("drafting with the drafter in the model's own file");
                Ok(Some(drafter))
            }
            (_, None) => {
                tracing::info!("drafting with the model's own next-token layer");
                Ok(None)
            }
        }
    }

    /// The network that drafts from the file at `path`, opened as `drafter`: beside the model, or
    /// put into the model's own file `files` where it is a part of the model.
    fn join(
        &self,
        files: &mut ModelFiles,
        path: &Path,
        drafter: ModelFiles,
    ) -> Result<Option<ModelFiles>, LoadError> {
        let Some(layer) = self
            .next_layer()
            .filter(|_| !self.reads_blocks_of(&drafter))
        else {
            return Ok(Some(drafter));
        };
        (files.replace(path, &format!("blk.{layer}."))).map_err(LoadError::DrafterFile)?;
        tracing::info!("drafting with the next-token layer of {}", path.display());
        Ok(None)
    }

    /// Rounds the experts of the network that drafts: those of `drafter`, or of the model's own
    /// next-token layer in `files`.
    fn round_drafter(
        &self,
        files: &mut ModelFiles,
        drafter: Option<&mut ModelFiles>,
    ) -> Result<(), LoadError> {
        let saved = match (drafter, self.next_layer()) {
            (Some(drafter), _) => drafter.round_experts(""),
            (None, Some(layer)) => files.round_experts(&format!("blk.{layer}.")),
            (None, None) => Ok(None),
        };
        if let Some(Saved { before, after }) = saved.map_err(LoadError::DrafterFile)? {
            tracing::info!(
                "drafting with experts rounded to 2 bits, {} MiB instead of {}; \
                 --full-drafter-precision keeps the file's",
                after.0 >> 20,
                before.0 >> 20
            );
        }
        Ok(())
    }

    /// The layers of routed experts of the model and of the drafter in `drafter`, if any.
    fn routed(&self, drafter: Option<&ModelFiles>) -> Result<Routed, LoadError> {
        Ok(match self {
            Self::DeepSeek(config) => {
                let settings = drafter
                    .map(|files| drafter_settings(files, config))
                    .transpose()?;
                let (model, stages) = (&config.moe, settings.map(|settings| settings.stages));
                Routed {
                    layers: config.layers.len(),
                    beside: stages.as_ref().map(|stages| stages.layers.len()),
                    experts: model.experts,
                    widest: stages.map_or(model.experts, |of| of.moe.experts.max(model.experts)),
                    picks: model.used,
                }
            }
            Self::Qwen4(config) => Routed {
                layers: config.layers.len(),
                beside: Some(usize::from(config.next.is_some())),
                experts: config.moe.experts,
                widest: config.moe.experts,
                picks: config.moe.used,
            },
            Self::NemoChonk(config) => Routed {
                layers: config.routed_layers(),
                beside: Some(usize::from(config.next)),
                experts: config.moe.experts,
                widest: config.moe.experts,
                picks: config.moe.used,
            },
            Self::Glm(config) => Routed {
                layers: config.routed().count(),
                beside: Some(usize::from(config.next)),
                experts: config.moe.experts,
                widest: config.moe.experts,
                picks: config.moe.used,
            },
            Self::Hy(config) => Routed {
                layers: config.layers.len() - config.dense(),
                beside: Some(0),
                experts: config.moe.experts,
                widest: config.moe.experts,
                picks: config.moe.used,
            },
        })
    }

    /// What the longest pass of the model and its conversation take of the card that runs the blocks.
    fn room(&self) -> Bytes {
        match self {
            Self::DeepSeek(config) => deepseek41::model::room(config, PASS),
            Self::Qwen4(config) => qwen4::model::room(config),
            Self::NemoChonk(config) => nemochonk::model::room(config),
            Self::Glm(config) => glm::model::room(config),
            Self::Hy(config) => hy::model::room(config),
        }
    }

    /// The most tokens a conversation of the model holds, however much memory there is.
    fn context(&self) -> TokenCount {
        TokenCount::of(match self {
            Self::DeepSeek(config) => config.context,
            Self::Qwen4(config) => config.context,
            Self::NemoChonk(config) => config.context,
            Self::Glm(config) => config.context,
            Self::Hy(config) => config.context,
        })
    }

    /// Loads the model in `files`, changed by `loras`, and what is `drafting` for it, the experts of
    /// both among `places`.
    fn load<'a>(
        &self,
        files: &'a ModelFiles,
        loras: Option<&'a Loras>,
        drafting: Drafting<'a>,
        places: Arc<Places<'a>>,
    ) -> Result<(Model<'a>, Option<Network<'a>>), LoadError> {
        match self {
            Self::DeepSeek(config) => {
                // The drafter loads first, so the model places the experts of both in the room it
                // leaves.
                let draft = |(file, card)| {
                    let (vocab, places) = (vocabulary(files), Arc::clone(&places));
                    let head = deepseek41::load::Loader::new(files, config.clone())
                        .with_loras(loras)
                        .head()
                        .map_err(|err| LoadError::weights("model", files, err))?;
                    Drafter::load_among(file, config, vocab, Some(&head.1), Some(card), places)
                        .map_err(|err| LoadError::weights("drafter", file, err))
                };
                let drafter = drafting.drafter.map(draft).transpose()?;
                let config = config.clone();
                let model =
                    deepseek41::model::Model::load_among(files, loras, config, PASS, places);
                let model = model.map_err(|err| LoadError::weights("model", files, err))?;
                Ok((
                    Model::DeepSeek(Box::new(model)),
                    drafter.map(|it| Network::DeepSeek(Box::new(it))),
                ))
            }
            Self::Qwen4(config) => {
                // The drafter loads first, so the experts are placed in the room it leaves.
                let sizes = [config.layers.len(), config.dim, vocabulary(files)];
                let drafter = (drafting.drafter)
                    .map(|(file, card)| {
                        Dflash2::load(file, card, sizes)
                            .map_err(|err| LoadError::weights("drafter", file, err))
                    })
                    .transpose()?;
                let by = match &drafter {
                    Some(drafter) => Drafted::Beside(drafter.handed()),
                    None if drafting.own => Drafted::Next,
                    None => Drafted::No,
                };
                let config = config.clone();
                let model = qwen4::model::Model::load_among(files, loras, config, by, places)
                    .map_err(|err| LoadError::weights("model", files, err))?;
                Ok((
                    Model::Qwen4(Box::new(model)),
                    drafter.map(|it| Network::Dflash2(Box::new(it))),
                ))
            }
            Self::NemoChonk(config) => {
                let (config, own) = (config.clone(), drafting.own);
                let model = nemochonk::model::Model::load_among(files, loras, config, own, places)
                    .map_err(|err| LoadError::weights("model", files, err))?;
                Ok((Model::NemoChonk(Box::new(model)), None))
            }
            Self::Glm(config) => {
                let (config, own) = (config.clone(), drafting.own);
                let model = glm::model::Model::load_among(files, loras, config, own, places)
                    .map_err(|err| LoadError::weights("model", files, err))?;
                Ok((Model::Glm(Box::new(model)), None))
            }
            Self::Hy(config) => {
                // The drafter loads first, so the model's experts take the room it leaves.
                let draft = |(file, _)| {
                    let gpu = places.layers_on();
                    hy::draft::Drafter::load(file, config, vocabulary(files), gpu)
                        .map(|drafter| Network::Hy(Box::new(drafter)))
                        .map_err(|err| LoadError::weights("drafter", file, err))
                };
                let drafter = drafting.drafter.map(draft).transpose()?;
                let model = hy::model::Model::load_among(files, loras, config.clone(), places)
                    .map_err(|err| LoadError::weights("model", files, err))?;
                Ok((Model::Hy(Box::new(model)), drafter))
            }
        }
    }
}

/// What a model of `files` can do of [`Asked::f16_products`]: its f16, BF16, MXFP8 and HC8 matrices multiply whole
/// passes so, and those in STQ and EXL3 sum so, but the routers score in f32 and tokens look up rows of the embeddings.
fn f16_products<'a>(mut files: impl Iterator<Item = &'a ModelFiles>) -> Answer {
    let multiplies = |(name, tensor): (&str, TensorRef)| {
        matches!(
            tensor.kind,
            NumberFormat::F16
                | NumberFormat::BF16
                | NumberFormat::MXFP8
                | NumberFormat::HC8
                | NumberFormat::STQ(_)
                | NumberFormat::EXL3(_)
        ) && multiplies_passes(name, tensor)
    };
    if files.any(|file| file.tensors().any(multiplies)) {
        Answer::Acts
    } else {
        Answer::Cannot(
            "the model has no matrices in f16, BF16, MXFP8, HC8, STQ or EXL3 but its routers",
        )
    }
}

/// What a model of `files` can do of [`Asked::fp8_products`]: its matrices in STQ and EXL3, those that an Ada or
/// Blackwell card multiplies long passes with in f16, and the experts in types that a Blackwell card multiplies
/// together in FP8, multiply so, but the routers, whose picks f16 decides to the bit, and the experts in other types,
/// which take int8 tiles.
fn fp8_products<'a>(mut files: impl Iterator<Item = &'a ModelFiles>) -> Answer {
    let multiplies = |(name, tensor): (&str, TensorRef)| {
        let in_stq = tensor.kind.code().is_some();
        let kind = WeightType::of(tensor.kind);
        let multiplies = if of_experts(name) {
            multiplies_experts_in_fp8
        } else {
            multiplies_in_fp8
        };
        multiplies_passes(name, tensor) && (in_stq || kind.is_some_and(multiplies))
    };
    if files.any(|file| file.tensors().any(multiplies)) {
        Answer::Acts
    } else {
        Answer::Cannot(
            "the model has no matrices in STQ or EXL3, no experts in MXFP8 or MXFP4, and none but its routers that an Ada or Blackwell card multiplies in f16",
        )
    }
}

/// Whether the tensor `name` is a matrix that multiplies the tokens of a pass and no router.
pub(super) fn multiplies_passes(name: &str, tensor: TensorRef) -> bool {
    tensor.shape.dims().len() > 1
        && !name.ends_with("embd.weight")
        && !name.contains("ffn_gate_inp")
}

/// What a model can do that drafts with its own next-token layer, where it `has` one, and keeps its cache
/// in any precision, its answers on [`Asked::mmproj`], [`Asked::f16_products`] and [`Asked::fp8_products`] as given.
fn drafting_itself(has: bool, mmproj: Answer, [halves, fp8]: [Answer; 2]) -> Answers {
    let next = if has {
        Answer::Acts
    } else {
        Answer::Cannot("the model has no next-token layer to draft with")
    };
    Answers {
        drafter: next,
        draft_card: Answer::Cannot("the next-token layer runs on the model's GPU"),
        own_drafts: next,
        cache_precision: Answer::Acts,
        f16_products: halves,
        no_ada: Answer::Cannot(
            "without --with-scissors=fp8 only DeepSeek-V4.1 runs kernels written for Ada cards alone",
        ),
        fp8_products: fp8,
        mmproj,
    }
}

/// The answer on [`Asked::mmproj`] of a model whose file `names` the tokens of a picture or does not.
const fn shown(names: bool) -> Answer {
    if names {
        Answer::Acts
    } else {
        Answer::Cannot("the model's file names no token for a picture's rows")
    }
}

/// Says in the log what `--with-scissors=connections` did, which found `taken` matrices.
fn tell_taken(taken: usize) {
    if taken == 0 {
        let note = Note {
            option: "--with-scissors=connections",
            why: "the file holds no copies of its hyper-connections in 8 bits",
        };
        tracing::warn!("{note}");
    } else {
        tracing::info!("running {taken} matrices of the hyper-connections rounded to 8 bits");
    }
}

/// The settings of the drafter in `files` for the model `config` describes.
fn drafter_settings(
    files: &ModelFiles,
    config: &deepseek41::config::Config,
) -> Result<DraftSettings, LoadError> {
    DraftSettings::from_metadata(files.metadata(), config)
        .map_err(|err| LoadError::weights("drafter", files, err))
}

/// A model's files, opened, and what it is to load with.
pub struct Opened {
    files: ModelFiles,
    /// The LoRAs the model takes on, if any.
    loras: Option<Loras>,
    architecture: Architecture,
    /// The drafter beside the model, in a file of its own or in the model's.
    drafter: Option<ModelFiles>,
    /// The image encoder beside the model.
    encoder: Option<Beside>,
    /// The profile that places the experts.
    profile: Option<Profile>,
    /// What is asked that the model acts on.
    asked: Asked,
    /// The GPUs that the model may use.
    cards: Vec<Ordinal>,
    lack: Option<Lack>,
    /// Whether the cap on its context lowers the GPU memory kept for a conversation.
    cap_frees_memory: bool,
}

/// The GPUs a model loads onto, a drafter's own among them, and which of them runs its layers.
pub struct Cards {
    pub gpus: Vec<Gpu>,
    /// The one that runs the layers and holds the weights that every token needs, where there is one.
    layers_on: Option<Ordinal>,
}

impl Cards {
    /// The GPU that runs the layers, then the others.
    fn in_turn(&self) -> impl Iterator<Item = &Gpu> {
        let runs = |gpu: &&Gpu| Some(gpu.ordinal()) == self.layers_on;
        let layers = self.gpus.iter().filter(runs);
        layers.chain(self.gpus.iter().filter(move |gpu| !runs(gpu)))
    }

    /// Has the weights go where `homes` says, and lets go of the GPUs that get none.
    fn settle(&mut self, homes: &Homes) {
        let used = iter::once(homes.layers_on).chain(homes.beside.iter().copied());
        let mut gpus: Vec<Option<Gpu>> = mem::take(&mut self.gpus).into_iter().map(Some).collect();
        self.gpus = used.filter_map(|at| gpus[at].take()).collect();
        self.layers_on = self.gpus.first().map(Gpu::ordinal);
        for gpu in gpus.into_iter().flatten() {
            tracing::info!(
                "leaving out GPU {}: answers come sooner without it",
                gpu.ordinal()
            );
        }
    }
}

/// A loaded model, and what the engine serves it with.
pub struct Loaded<'a> {
    pub model: Model<'a>,
    pub drafter: Option<Network<'a>>,
    /// What encodes the pictures that the model is shown.
    pub encoding: Option<Encoding<'a>>,
    pub holding: Holding,
    /// The n-grams that text read most, where the model reads their rows from disk.
    pub remembered: Option<Remembered>,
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
        mut asked: Asked,
        progress: &Arc<LoadProgress>,
    ) -> Result<(Self, Option<Learned>), LoadError> {
        let mut files = ModelFiles::open(path)?.telling(Arc::clone(progress));
        if let Some(lack) = lack::before_settings(&files) {
            tracing::warn!("{}: {lack}", path.display());
        }
        for tables in &asked.tables {
            files.add(tables)?;
        }
        if asked.rounded_connections {
            let taken = files.take_rounded();
            asked.rounded_connections = taken > 0;
            if taken > 0 || asked.roundings == Roundings::Listed {
                tell_taken(taken);
            }
        } else if files.holds_rounded() {
            tracing::info!(
                "--with-scissors=connections multiplies the hyper-connections in 8 bits, their tokens too, \
                 which answers faster"
            );
        }
        let mut architecture = Architecture::of(files.metadata())?.held_by(&files);
        let lack = architecture.lack(&files);
        if let Some(lack) = &lack {
            tracing::warn!("{}: {lack}", path.display());
        }
        let loras = if asked.loras.is_empty() {
            None
        } else {
            let name = files.metadata().str("general.architecture")?;
            Some(Loras::open(&asked.loras, name)?)
        };
        let drafter = match &asked.drafts {
            Some(Drafts {
                from: DraftSource::File(path),
                ..
            }) => {
                let mut file = ModelFiles::open(path).map_err(LoadError::DrafterFile)?;
                // A model's file stands for the drafter that it holds.
                Some(file.take_drafter().unwrap_or(file))
            }
            Some(_) => architecture.own_drafter(files.take_drafter()),
            None => None,
        };
        let drafter = drafter.map(|file| file.telling(Arc::clone(progress)));
        if let Some(drafter) = &drafter {
            architecture = architecture.drafted_by(drafter)?;
        }
        let all = || {
            let own = iter::once(&files).chain(&drafter);
            own.chain(loras.iter().flat_map(Loras::files))
        };
        let products = [f16_products(all()), fp8_products(all())];
        let answers = architecture.answers(drafter.as_ref(), products)?;
        let (asked, notes) = asked.within(answers, architecture.context());
        for note in notes {
            tracing::warn!("{note}");
        }
        if let Some(precision) = asked.cache_precision {
            architecture = architecture.keeping(precision);
        }
        let uncapped = architecture.room();
        if let Some(most) = asked.max_context {
            architecture = architecture.capped(most);
        }
        let cap_frees_memory = architecture.room() < uncapped;
        let drafter = match &asked.drafts {
            Some(drafts) => architecture.drafting(&mut files, &drafts.from, drafter)?,
            None => None,
        };
        let encoder = architecture.shown_by(asked.mmproj.as_deref(), files.take_encoder())?;
        architecture = architecture.stored_as(&files);
        if let Some(loras) = &loras {
            loras.fit(&files)?;
        }
        let routed = architecture.routed(drafter.as_ref())?;
        if let Some(note) = asked.unsteered(routed.layers > 0) {
            tracing::warn!("{note}");
        }
        let (learned, profile) = profiles(path, &asked, &routed)?;
        let cards = asked::ordinals(&asked.cards, Gpu::usable)?;
        let opened = Self {
            files,
            loras,
            architecture,
            drafter,
            encoder,
            profile,
            asked,
            cards,
            lack,
            cap_frees_memory,
        };
        progress.onto(opened.ordinals().collect());
        Ok((opened, learned))
    }

    /// What drafts for it and how, if anything does.
    #[must_use]
    pub fn drafts(&self) -> Option<&Drafts> {
        self.asked.drafts.as_ref()
    }

    /// What its files lack for it to run, if anything.
    #[must_use]
    pub fn into_lack(self) -> Option<Lack> {
        self.lack
    }

    /// The files that hold the model, and those of a drafter beside it.
    pub(crate) fn files(&self) -> (&ModelFiles, Option<&ModelFiles>) {
        (&self.files, self.drafter.as_ref())
    }

    /// How the names of the tensors of its next-token layer start, where it can have one: its own, or a drafter's that
    /// joined its files.
    pub(crate) fn next_layer(&self) -> Option<String> {
        let layer = self.architecture.next_layer()?;
        Some(format!("blk.{layer}."))
    }

    /// The bits per weight of its experts, or of its layers where it has none, without the next-token layer, which only
    /// drafts.
    #[must_use]
    pub fn bits_per_weight(&self) -> Option<BitsPerWeight> {
        let next = self.next_layer();
        let answers = |name: &str| next.as_ref().is_none_or(|next| !name.starts_with(next));
        self.files.bits_per_weight(answers)
    }

    /// What names the passes in which its kernels are timed: its file, its context, and the options that allow more of
    /// them.
    #[must_use]
    pub fn timed_model(&self) -> TimedModel {
        TimedModel {
            model: self.paths().next().map_or_default(name),
            context: self.context(),
            f16_products: self.asked.f16_products,
            fp8_products: self.asked.fp8_products,
        }
    }

    /// The files the model is read from, its own first.
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        self.files.paths()
    }

    /// The model's metadata.
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        self.files.metadata()
    }

    /// The model's name, by its files.
    #[must_use]
    pub fn name(&self) -> String {
        self.files.name()
    }

    /// How the model is shown pictures, where it has an image encoder.
    #[must_use]
    pub fn sight(&self) -> Option<Sight> {
        let encoder = self.encoder.as_ref()?;
        Some(Sight::new(encoder.config.clone(), encoder.tokens))
    }

    /// The most tokens a conversation of the model holds, however much memory there is.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        self.architecture.context()
    }

    /// Whether `--max-context` leaves the experts GPU memory for good that conversations would take back.
    #[must_use]
    pub fn cap_frees_memory(&self) -> bool {
        self.cap_frees_memory
    }

    /// The GPUs the model goes to, as [`Cards`] has them.
    fn ordinals(&self) -> impl Iterator<Item = Ordinal> {
        let own = (self.asked.drafts.as_ref())
            .and_then(|drafts| drafts.card)
            .filter(|ordinal| !self.cards.contains(ordinal));
        self.cards.iter().copied().chain(own)
    }

    /// Opens the GPUs on this thread, where their contexts are then current, and says which of what was asked one
    /// cannot do. Those that `all` stands for are left out where other programs filled them.
    ///
    /// # Errors
    ///
    /// [`LoadError::Gpu`] when one that was named cannot be opened, or none.
    pub fn cards(&self) -> Result<Cards, LoadError> {
        let Asked {
            f16_products: allowed,
            own_kernels,
            fp8_products: in_fp8,
            roundings,
            ..
        } = self.asked;
        let any = roundings == Roundings::Any;
        let held = &self.asked.held;
        let open = |ordinal| {
            let card = Gpu::running(ordinal, own_kernels, held)?
                .with_f16_products(allowed)
                .with_fp8_products(in_fp8);
            if let Some(why) = card.without_fp8().filter(|_| in_fp8 && !any) {
                tracing::warn!("--with-scissors=fp8 does nothing on GPU {ordinal}: {why}");
            }
            for held in held.iter().filter(|held| !card.goes_by(held.setting)) {
                tracing::warn!(
                    "--hold-settings {held} does nothing on GPU {ordinal}: its kernels do not go by it"
                );
            }
            if allowed && !any && !card.backend().leaves_tiles() {
                tracing::warn!(
                    "--with-scissors=f16 does nothing on GPU {ordinal}: yas multiplies f16 and BF16 matrices in f32 there"
                );
            }
            let card = match asked::unused_on(&self.asked.free_vram, ordinal) {
                Some(unused) => card.using_all_but(unused),
                None => card,
            };
            Ok::<_, GpuError>((card.free()?, card))
        };
        let drafts_on = self.asked.drafts.as_ref().and_then(|drafts| drafts.card);
        let named =
            |ordinal| self.asked.cards.contains(&Named::One(ordinal)) || drafts_on == Some(ordinal);
        let cards = asked::opened(self.ordinals(), named, open, SPARE)?;
        if any && cards.is_empty() {
            tracing::warn!("--with-scissors changes no products without a GPU");
        }
        if !self.asked.free_vram.is_empty() && cards.is_empty() {
            tracing::warn!("--free-vram does nothing without a GPU");
        }
        for free in self.asked.free_vram.iter().filter(|_| !cards.is_empty()) {
            if let Named::One(ordinal) = free.on
                && !cards.iter().any(|card| card.ordinal() == ordinal)
            {
                tracing::warn!("--free-vram does nothing on GPU {ordinal}: yas does not use it");
            }
        }
        if allowed && !any && cards.is_empty() {
            tracing::warn!(
                "--with-scissors=f16 does nothing without a GPU: the CPU multiplies f16 and BF16 matrices in f32"
            );
        }
        if in_fp8 && !any && cards.is_empty() {
            tracing::warn!("--with-scissors=fp8 does nothing without a GPU");
        }
        if !held.is_empty() && cards.is_empty() {
            tracing::warn!("--hold-settings does nothing without a GPU");
        }
        let turned_off = [
            (own_kernels.ada, "--no-ada", "Ada"),
            (own_kernels.blackwell, "--no-blackwell", "Blackwell"),
        ];
        for (runs, option, name) in turned_off {
            if !runs && !cards.iter().any(|card| card.opt_out() == Some(option)) {
                tracing::warn!("{option} does nothing: no GPU of the model is of NVIDIA's {name}");
            }
        }
        // Until they are measured, the one with the most room for the weights that every token needs.
        let free = |card: &Gpu| card.free().map_or(0, |free| free.0);
        let own = cards
            .iter()
            .filter(|card| self.cards.contains(&card.ordinal()));
        Ok(Cards {
            layers_on: own.max_by_key(|card| free(card)).map(Gpu::ordinal),
            gpus: cards,
        })
    }

    /// Has the weights go where a request is calculated to be done soonest, by what each of `cards` is measured to take for
    /// the model's work: picks the one that runs the layers and drops those that would make it later. What `kept` has of
    /// the times is taken from there, and what is new is kept there.
    pub fn settle(&self, cards: &mut Cards, kept: Option<&mut Kept>) {
        if cards.gpus.len() < 2 {
            return;
        }
        let began = Instant::now();
        match self.homes(cards, kept) {
            Ok(Some(homes)) => cards.settle(&homes),
            Ok(None) => {}
            Err(err) => tracing::warn!("cannot measure the GPUs for the model's work: {err}"),
        }
        let took = began.elapsed().as_millis();
        tracing::info!("chose where the weights go in {took} ms");
    }

    /// The places of the weights among `cards` with which a request is done soonest, none where no card has the room for
    /// what every token needs.
    fn homes(&self, cards: &Cards, kept: Option<&mut Kept>) -> Result<Option<Homes>, LoadError> {
        let next = self.next_layer();
        let drafts = |name: &str| next.as_ref().is_some_and(|next| name.starts_with(next));
        // TODO: count each run of a looped layer, as `Config::runs` tells them.
        let work = TokenWork::of(&self.files, drafts);
        let measured = measured(&cards.gpus, &work, kept)?;
        measured.tell();
        let routed = self.architecture.routed(self.drafter.as_ref())?;
        let routing = Routing {
            files: &self.files,
            layers: routed.layers,
            experts: routed.experts,
            picks: routed.picks,
            profile: self.profile.as_ref(),
        };
        let drafts_on = self.asked.drafts.as_ref().and_then(|drafts| drafts.card);
        let drafter = self.drafter.iter().filter(|_| drafts_on.is_none());
        let dense = drafter
            .flat_map(ModelFiles::tensors)
            .filter(|(name, _)| !of_experts(name));
        let pass = Bytes(
            self.architecture.room().0 + dense.map(|(_, tensor)| tensor.size()).sum::<usize>(),
        );
        // What was timed on the cards leaves its memory in their pools, which counts as taken.
        cards.gpus.iter().try_for_each(Gpu::hand_back)?;
        let room = |gpu: &Gpu| {
            Ok::<_, GpuError>(Room {
                free: gpu.free()?,
                pass,
            })
        };
        let rooms = cards.gpus.iter().map(room).collect::<Result<Vec<_>, _>>()?;
        let mut choices = measured.homes(&work, &routing, drafts, &rooms);
        let ordinal = |at: &usize| cards.gpus[*at].ordinal();
        choices.retain(|(homes, _)| {
            let used = |on| {
                ordinal(&homes.layers_on) == on || homes.beside.iter().any(|at| ordinal(at) == on)
            };
            self.cards.contains(&ordinal(&homes.layers_on)) && drafts_on.is_none_or(used)
        });
        for (homes, takes) in &choices {
            let beside: Vec<_> = homes
                .beside
                .iter()
                .map(|at| ordinal(at).to_string())
                .collect();
            tracing::info!(
                "calculated for the layers on GPU {} and experts beside it on [{}]: {:.2} ms a token, {:.0} ms for the prompt",
                ordinal(&homes.layers_on),
                beside.join(", "),
                takes.step.0 * 1e3,
                takes.read.0 * 1e3,
            );
        }
        Ok(choices.into_iter().next().map(|(homes, _)| homes))
    }

    /// Rounds the experts of the network that drafts where the weights do not all fit in the `free`
    /// memory of the cards, the first running the layers, unless their full precision is asked for.
    fn round_where_short(&mut self, free: &[Bytes]) -> Result<(), LoadError> {
        let rounds = (self.asked.drafts.as_ref()).is_some_and(|drafts| !drafts.full_precision);
        let files = iter::once(&self.files).chain(&self.drafter);
        let weights = Bytes(files.map(|file| on_cards(file).0).sum());
        if rounds && !all_fit(weights, self.architecture.room(), free) {
            self.files.progress().enter(Phase::Rounding);
            (self.architecture).round_drafter(&mut self.files, self.drafter.as_mut())?;
            self.files.progress().enter(Phase::Opening);
        }
        Ok(())
    }

    /// Loads the model onto `cards`.
    ///
    /// # Errors
    ///
    /// [`LoadError::Weights`] when its weights are not what its settings say, or cannot be read or
    /// placed.
    pub fn load<'a>(&'a mut self, cards: &'a Cards) -> Result<Loaded<'a>, LoadError> {
        // What was timed on the cards before leaves its memory in their pools, which counts as taken.
        cards.gpus.iter().try_for_each(Gpu::hand_back)?;
        let free = cards
            .in_turn()
            .map(Gpu::free)
            .collect::<Result<Vec<_>, _>>()?;
        self.round_where_short(&free)?;
        #[cfg(feature = "share-weights")]
        shared::lie_in(
            self.asked.shared_weights.as_deref(),
            iter::once(&mut self.files).chain(&mut self.drafter),
        )?;
        self.place(cards)
    }

    /// Has `cards` know the launches that the model would do on them, by giving its weights their places there as a load
    /// does and freeing those again; it reads no weights.
    ///
    /// # Errors
    ///
    /// As [`Opened::load`].
    pub fn expect(&mut self, cards: &Cards) -> Result<(), LoadError> {
        (iter::once(&mut self.files).chain(&mut self.drafter)).for_each(ModelFiles::leave_unread);
        self.load(cards).map(drop)
    }

    /// Loads the model, its files as they are to be read, onto `cards`.
    fn place<'a>(&'a self, cards: &'a Cards) -> Result<Loaded<'a>, LoadError> {
        let named = self.asked.drafts.as_ref().and_then(|drafts| drafts.card);
        let layers_on = cards.in_turn().next().ok_or(GpuError::NoDevice)?;
        let card = (cards.gpus.iter()).find(|card| Some(card.ordinal()) == named);
        let card = card.unwrap_or(layers_on);
        if self.drafter.is_some() {
            tracing::info!("drafting on GPU {}", card.ordinal());
        }
        let drafting = Drafting {
            drafter: self.drafter.as_ref().map(|files| (files, card)),
            own: self.asked.drafts.is_some() && self.drafter.is_none(),
        };
        let settings = Settings {
            profile: self.profile.as_ref(),
            ram: self.asked.expert_ram,
            most: (host::lockable().zip(host::total()))
                .map(|(free, total)| room_for_weights(self.asked.free_memory, free, total)),
            bonus: self.asked.expert_bonus,
            drafts: named.filter(|_| self.drafter.is_some()),
            ..Settings::default()
        };
        let places = Places::new(cards.in_turn(), settings)?;
        let (model, drafter) =
            (self.architecture).load(&self.files, self.loras.as_ref(), drafting, places)?;
        self.tell_unused();
        for card in &cards.gpus {
            let over = card.over(Bytes(0))?.0.div_ceil(1 << 20);
            if over > 0 {
                let ordinal = card.ordinal();
                tracing::warn!(
                    "the model takes {over} MiB more of GPU {ordinal} than --free-vram lets it"
                );
            }
        }
        let remembered = (self.asked.profiles.as_ref())
            .zip(self.files.paths().next())
            .and_then(|(folder, path)| {
                let file = folder.join(format!("{}-ngrams.json", name(path)));
                Remembered::open(file, &model.lookups()?)
            });
        let context = model.context();
        if self.asked.max_context.is_some() && context < self.context() {
            tracing::warn!(
                "--max-context is {} tokens, not {}, all that the GPU has room for",
                context.0,
                self.context().0
            );
        }
        let files = iter::once(&self.files).chain(&self.drafter);
        let holding = Holding {
            context,
            slots: self.asked.slots,
            saved: self.asked.cache_ram,
            files: Bytes(files.map(|file| file.read_in_place().0).sum()),
        };
        let encoder = self.encoder.as_ref();
        let encoding =
            encoder.map(|beside| Encoding::new(&beside.files, &beside.config, Some(layers_on)));
        Ok(Loaded {
            model,
            drafter,
            encoding,
            holding,
            remembered,
        })
    }

    /// Says which options the load made no use of, and which settings of its files.
    fn tell_unused(&self) {
        let encoder = self.encoder.iter().map(|beside| &beside.files);
        for file in iter::once(&self.files).chain(&self.drafter).chain(encoder) {
            settings::tell_unread(file.metadata());
        }
        for tables in &self.asked.tables {
            if !self.files.looked_in(tables) {
                let path = tables.display();
                tracing::warn!("--tables {path} does nothing: the model reads no tensor of it");
            }
        }
    }
}

/// The profile to learn and the profile that places the experts, as `asked`, for the experts of
/// `routed` of the model at `path`.
fn profiles(
    path: &Path,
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
            Some(profile.widened(routed.widest))
        }
        None => None,
    };
    let Some(folder) = &asked.profiles else {
        return Ok((None, shipped));
    };
    let drafter = asked.drafts.as_ref().map(|drafts| match &drafts.from {
        DraftSource::File(path) => name(path),
        DraftSource::Own => "own".to_owned(),
    });
    let of = Counted {
        model: name(path),
        layers: routed.layers,
        experts: routed.widest,
        drafter: drafter.zip(routed.beside),
    };
    Ok(match Learned::open(folder, of, shipped.clone()) {
        // Steered picks are no measure of what the model picks by itself.
        Ok((_, profile)) if asked.expert_bonus.is_some() => (None, profile),
        Ok((learned, profile)) => (Some(learned), profile),
        Err(err) => {
            tracing::warn!("yas learns nothing in this run: {err}");
            (None, shipped)
        }
    })
}
