//! What `yas profile` measures of a machine and of a model on it and writes to a file, for making yas faster on
//! machines like it. It holds numbers, names that yas knows, and what [`Words`] lets through of those that the system
//! tells: no paths, prompts or answers.

mod machine;
#[cfg(test)]
mod tests;
mod text;

use crate::attention::kept::Precision;
use crate::backend::TileForm;
use crate::experts::ExpertBonus;
use crate::gpu::{Bytes, Gpu, GpuError, Ordinal, Tiled};
use crate::model::asked::{Asked, DraftSource, Drafts};
use crate::model::load::{LoadError, Opened};
use crate::model_files::{MetadataError, ModelFiles, NumberFormat};
use crate::quickest::Compared;
use crate::tokens::TokenCount;
use machine::{Machine, Words};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::Path;
use std::sync::Arc;

/// The version of the file's format, which goes up once a name in it changes its meaning.
const FORMAT: u32 = 1;

/// What the file says of itself.
const ABOUT: &str = "Written by `yas profile`, to make yas faster on machines like this one. It holds what the \
                     processor and the GPUs are, the sizes and types of the model's weights, the options given that \
                     change its speed, and how long work took. It holds no prompts, answers, paths, file names or \
                     names of users. yas sends it nowhere.";

/// Why there is no profile.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error(transparent)]
    Model(#[from] LoadError),
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("the GPU cannot finish its work: {0}")]
    Gpu(#[from] GpuError),
}

/// What was measured.
#[derive(Debug, Serialize)]
pub struct Profile {
    about: &'static str,
    format: u32,
    yas: &'static str,
    machine: Machine,
    options: Options,
    model: Weights,
    drafter: Option<Weights>,
    gpus: Vec<Card>,
}

impl Profile {
    /// Measures this machine with the model at `path` and everything `asked` of it: the forms of the kernels that it runs
    /// on its GPUs, all timed anew.
    ///
    /// # Errors
    ///
    /// [`ProfileError`] when the model cannot be opened or placed, or a GPU cannot do the work.
    pub fn take(path: &Path, asked: Asked) -> Result<Self, ProfileError> {
        let (machine, options) = (Machine::here(), Options::of(&asked));
        let (mut opened, _) = Opened::open(path, asked, &Arc::default())?;
        let (model, drafter) = opened.files();
        let (model, drafter) = (Weights::of(model)?, drafter.map(Weights::of).transpose()?);
        let cards = opened.cards()?;
        let free = cards
            .0
            .iter()
            .map(Gpu::free)
            .collect::<Result<Vec<_>, _>>()?;
        opened.expect(&cards)?;
        let gpus = cards.0.iter().zip(free);
        Ok(Self {
            about: ABOUT,
            format: FORMAT,
            yas: env!("CARGO_PKG_VERSION"),
            machine,
            options,
            model,
            drafter,
            gpus: gpus
                .map(|(gpu, free)| Card::timed(gpu, free))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Writes it to a new file at `path`.
    ///
    /// # Errors
    ///
    /// When the file is there already or cannot be written.
    pub fn write(&self, path: &Path) -> io::Result<()> {
        let mut file = File::create_new(path)?;
        file.write_all(text::of(serde_json::to_value(self)?).as_bytes())
    }
}

/// What was asked of the model that changes its speed.
#[derive(Debug, PartialEq, Serialize)]
struct Options {
    tables: usize,
    loras: usize,
    expert_profile: bool,
    expert_ram_bytes: Option<Bytes>,
    free_memory_bytes: Option<Bytes>,
    expert_bonus: Option<ExpertBonus>,
    drafts: Option<DraftsAsked>,
    slots: usize,
    max_context: Option<TokenCount>,
    cache_ram_bytes: Option<Bytes>,
    cache_precision: Option<Precision>,
    f16_products: bool,
    rounded_connections: bool,
}

/// The drafts asked for.
#[derive(Debug, PartialEq, Serialize)]
struct DraftsAsked {
    from: DraftsFrom,
    full_precision: bool,
    gpu: Option<Ordinal>,
}

/// What drafts.
#[derive(Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DraftsFrom {
    Drafter,
    OwnLayer,
}

impl Options {
    /// Those of `asked`, each named here so that one that yas gets is told or left out on purpose.
    fn of(asked: &Asked) -> Self {
        let Asked {
            tables,
            loras,
            cards: _,
            expert_profile,
            profiles: _,
            expert_ram,
            free_memory,
            expert_bonus,
            drafts,
            slots,
            max_context,
            cache_ram,
            cache_precision,
            f16_products,
            rounded_connections,
            #[cfg(feature = "share-weights")]
                shared_weights: _,
        } = asked;
        let drafts = drafts.as_ref().map(|drafts| {
            let Drafts {
                from,
                full_precision,
                card,
            } = drafts;
            DraftsAsked {
                from: match from {
                    DraftSource::File(_) => DraftsFrom::Drafter,
                    DraftSource::Own => DraftsFrom::OwnLayer,
                },
                full_precision: *full_precision,
                gpu: *card,
            }
        });
        Self {
            tables: tables.len(),
            loras: loras.len(),
            expert_profile: expert_profile.is_some(),
            expert_ram_bytes: *expert_ram,
            free_memory_bytes: *free_memory,
            expert_bonus: *expert_bonus,
            drafts,
            slots: slots.0.get(),
            max_context: max_context.map(TokenCount::from),
            cache_ram_bytes: *cache_ram,
            cache_precision: *cache_precision,
            f16_products: *f16_products,
            rounded_connections: *rounded_connections,
        }
    }
}

/// What a model's or a drafter's files hold.
#[derive(Debug, Serialize)]
struct Weights {
    architecture: Words,
    /// The start of a hash of every tensor's name, type and dimensions, the same for files alike in those.
    layout: String,
    tensors: Vec<Alike>,
}

/// The tensors of one part and type.
#[derive(Debug, PartialEq, Serialize)]
struct Alike {
    part: Part,
    #[serde(rename = "type")]
    kind: NumberFormat,
    count: usize,
    bytes: Bytes,
}

/// What tensors are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Part {
    /// The routed experts.
    Experts,
    /// Tables that tokens look rows up in.
    Tables,
    /// All that every token runs.
    Dense,
}

impl Part {
    fn of(tensor: &str) -> Self {
        if tensor.contains("_exps.") {
            Self::Experts
        } else if tensor.ends_with("embd.weight") {
            Self::Tables
        } else {
            Self::Dense
        }
    }
}

impl Weights {
    fn of(files: &ModelFiles) -> Result<Self, MetadataError> {
        let mut tensors: Vec<_> = files.tensors().collect();
        tensors.sort_unstable_by_key(|(name, _)| *name);
        let mut hash = Sha256::new();
        let mut alike: BTreeMap<(Part, String), Alike> = BTreeMap::new();
        for (name, tensor) in tensors {
            let (part, kind) = (Part::of(name), tensor.kind);
            hash.update(format!("{name} {kind} {:?}\n", tensor.shape.dims()));
            let of = alike.entry((part, kind.to_string())).or_insert(Alike {
                part,
                kind,
                count: 0,
                bytes: Bytes(0),
            });
            of.count += 1;
            of.bytes.0 += tensor.size();
        }
        let layout = hash.finalize().into_iter().take(8);
        Ok(Self {
            architecture: Words::of(files.metadata().str("general.architecture")?),
            layout: layout.fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            }),
            tensors: alike.into_values().collect(),
        })
    }
}

/// A GPU, and what its kernels took.
#[derive(Debug, Serialize)]
struct Card {
    gpu: Ordinal,
    name: Words,
    driver: Words,
    /// The architecture whose kernels it runs, and the mark of their build.
    kernels: String,
    build: Words,
    multiprocessors: u32,
    memory_bytes: Bytes,
    /// What was free of it before the model's weights.
    free_bytes: Bytes,
    /// What each form of the tiles took that many tokens are multiplied in, by the shape of the launch.
    // TODO: tell the times of the kernels with a single form too, which only a build with probes takes today.
    tiles: Vec<Compared<Tiled, TileForm>>,
    /// The shapes of matrices that it had no room to time.
    shapes_without_room: usize,
}

impl Card {
    /// `gpu`, of whose memory so much was `free`, with every form timed that it expects launches of.
    fn timed(gpu: &Gpu, free: Bytes) -> Result<Self, GpuError> {
        while gpu.time_tiles()? {}
        let identity = gpu.identity()?;
        Ok(Self {
            gpu: gpu.ordinal(),
            name: Words::of(&identity.name),
            driver: Words::of(&identity.driver),
            kernels: format!("{:?}", gpu.architecture()),
            build: Words::of(&identity.build),
            multiprocessors: gpu.multiprocessors(),
            memory_bytes: gpu.memory()?.total,
            free_bytes: free,
            tiles: gpu.compared_tiles(),
            shapes_without_room: gpu.roomless_tiles(),
        })
    }
}
