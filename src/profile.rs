//! What `yas profile` measures of a machine and of a model on it and writes to a file, for making yas faster on
//! machines like it. It holds numbers, names that yas knows, and what [`Words`] lets through of those that the system
//! tells: no paths, prompts or answers.

#[cfg(feature = "warps")]
mod apart;
mod clocks;
mod decoding;
mod glados;
mod kernels;
mod machine;
mod reading;
#[cfg(test)]
mod tests;
mod text;
#[cfg(feature = "warps")]
pub mod thorough;

use crate::attention::kept::Precision;
use crate::backend::TileForm;
use crate::experts::ExpertBonus;
use crate::gpu::{
    Bytes, Fixed, Gpu, GpuError, Held, Limits, Ordinal, OwnKernels, Tiled, TimedChoice, Watch,
};
use crate::matrix::{self, HostProduct, Threads};
use crate::model::asked::{Asked, DraftSource, Drafts, FreeVram, Named};
use crate::model::load::{Cards, LoadError, Opened};
use crate::model_files::{MetadataError, ModelFiles, NumberFormat};
use crate::payoff::Chooser;
use crate::progress::ReadSpeed;
use crate::prompt::PromptError;
use crate::quant::stq::{self, TilesTimed, Windows};
use crate::quickest::Compared;
use crate::quickest::host::{self, Taken};
use crate::replay::ready::{Opening, OpeningError};
use crate::stats::Milliseconds;
use crate::tensors::of_experts;
use crate::tokenizer::TokenizerError;
use crate::tokens::TokenCount;
use decoding::{Decoding, Question};
use glados::Glados;
use kernels::Passes;
use machine::{Machine, Words};
use reading::Reads;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// The version of the file's format, which goes up once a name in it changes its meaning.
const FORMAT: u32 = 3;

/// What the file says of itself.
const ABOUT: &str = "Written by `yas profile`, to make yas faster on machines like this one. It holds what the \
                     processor and the GPUs are, what yas's code sets for the GPUs, how long each way of \
                     their work took, the sizes and types of the model's weights, the options given that change its \
                     speed, how long work took and each kernel of it, the \
                     clocks, power and temperature of the GPUs meanwhile and what held the clocks down, and how the \
                     model answered questions that yas asked it: the tokens, and how often it picked each expert. The \
                     texts it read to be timed come with yas. It holds no prompts or answers of yours, and no paths, \
                     file names or names of users. With an expert profile, where the experts lie follows it. yas sends \
                     the file nowhere.";

/// Why there is no profile.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error(transparent)]
    Opening(#[from] OpeningError),
    #[error(transparent)]
    Model(#[from] LoadError),
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("cannot ask the model a question: {0}")]
    Prompt(#[from] PromptError),
    #[error("cannot make tokens of a text to read: {0}")]
    Text(#[from] TokenizerError),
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
    /// The network that can draft: a drafter, or the next-token layer in the model's file.
    drafter: Option<Weights>,
    load: Load,
    gpus: Vec<Card>,
    host_kernels: HostKernels,
    /// The answers to each question that fits the context.
    decoding: Vec<Decoding>,
    /// The reads of prompts, the shortest first.
    reading: Vec<Reads>,
    /// What each kernel took of passes, which this holds up.
    kernels: Vec<Passes>,
    glados: Glados,
}

/// What it took until the model could answer.
#[derive(Debug, Serialize)]
struct Load {
    /// From the start of the load to the end of the steps timed after it.
    milliseconds: Milliseconds,
    /// How fast the files were read, with each number of reads at once that was tried.
    reads: Vec<ReadSpeed>,
}

/// What the ways took that the CPU's work can go.
#[derive(Debug, Serialize)]
struct HostKernels {
    products: Vec<Compared<HostProduct, Threads>>,
    stq: Vec<Compared<TilesTimed, Windows>>,
    /// Of the kernels that have a form for each of several instruction sets.
    forms: Vec<Compared<Taken, String>>,
}

impl Profile {
    /// Measures this machine with the model at `path` and everything `asked` of it, whose prompts the chat template at
    /// `template` writes, or else its own: the ways that its kernels can go, all timed anew, and then the steps of an
    /// answer.
    ///
    /// # Errors
    ///
    /// [`ProfileError`] when the model cannot be opened or placed, or a GPU cannot do the work.
    ///
    /// # Panics
    ///
    /// When a GPU cannot run a pass of the answer.
    pub fn take(path: &Path, asked: Asked, template: Option<&Path>) -> Result<Self, ProfileError> {
        let opening = Opening::open(path, asked.clone(), template)?;
        let options = Options::of(&asked, opening.drafts());
        let machine = Machine::here();
        let ask = |question: Question| Ok((question, question.prompt(opening.prompter())?));
        let questions = Question::ALL.map(ask);
        let questions: Vec<_> = questions.into_iter().collect::<Result<_, PromptError>>()?;
        let text = reading::text(opening.tokenizer())?;
        let Prepared {
            cards,
            free,
            model,
            drafter,
        } = Prepared::new(path, asked, |_| Ok(()))?;
        let watch = Watch::on(&cards.gpus);
        let (progress, began) = (opening.progress(), Instant::now());
        let measured = opening.on(&cards, Chooser::default(), |ready| {
            let load = Load {
                milliseconds: began.elapsed().into(),
                reads: progress.reads(),
            };
            let ((question, prompt), others) = questions.split_first().expect("a question");
            let told = Decoding::of(ready, &watch, *question, prompt)?;
            // The setup is of the first answer alone, before the other prompts pick other experts.
            let mut glados = Glados::of(ready.model.places(), told.sampling, told.drafting);
            let mut decoding = vec![told.decoding];
            for (question, prompt) in others {
                if Decoding::fits(prompt, ready.model.context()) {
                    decoding.push(Decoding::of(ready, &watch, *question, prompt)?.decoding);
                }
            }
            let reading = Reads::of(ready, &watch, &text)?;
            glados.lanes = ready.model.places().lanes();
            let mut lengths: Vec<TokenCount> = reading.iter().map(|reads| reads.tokens).collect();
            lengths.dedup();
            // Last, as timing kernels holds passes up, which the other times would show.
            let answered = (prompt, &*decoding[0].answer);
            let kernels = kernels::passes(ready, &watch, answered, &text, &lengths)?;
            Ok::<_, GpuError>((load, decoding, reading, kernels, glados))
        })?;
        let (load, decoding, reading, kernels, glados) = measured?;
        let gpus = cards.gpus.iter().zip(free);
        Ok(Self {
            about: ABOUT,
            format: FORMAT,
            yas: env!("CARGO_PKG_VERSION"),
            machine,
            options,
            model,
            drafter,
            load,
            gpus: gpus
                .map(|(gpu, free)| Card::of(gpu, free, watch.limits(gpu.ordinal())))
                .collect::<Result<_, _>>()?,
            host_kernels: HostKernels {
                products: matrix::compared(),
                stq: stq::compared(),
                forms: host::compared(),
            },
            decoding,
            reading,
            kernels,
            glados,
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

/// The GPUs for a model, with the times of every way of their work that needs no pass of it.
struct Prepared {
    cards: Cards,
    /// What was free of each GPU's memory before.
    free: Vec<Bytes>,
    model: Weights,
    drafter: Option<Weights>,
}

impl Prepared {
    /// Those for the model at `path` with everything `asked` of it, once `know` told them what was timed before.
    fn new(
        path: &Path,
        asked: Asked,
        know: impl FnOnce(&[Gpu]) -> Result<(), GpuError>,
    ) -> Result<Self, ProfileError> {
        let (mut opened, _) = Opened::open(path, asked, &Arc::default())?;
        let (model, drafter) = Weights::apart(opened.files(), opened.next_layer().as_deref())?;
        let cards = opened.cards()?;
        let free = (cards.gpus.iter().map(Gpu::free)).collect::<Result<_, _>>()?;
        // Timed before the weights take the room that the largest launches need.
        opened.expect(&cards)?;
        know(&cards.gpus)?;
        for gpu in &cards.gpus {
            while gpu.time_tiles()? {}
        }
        drop(opened);
        host::time_all();
        Ok(Self {
            cards,
            free,
            model,
            drafter,
        })
    }
}

/// What was asked of the model that changes its speed, and what drafts for it.
#[derive(Debug, PartialEq, Serialize)]
struct Options {
    #[serde(flatten)]
    beside: Beside,
    expert_ram_bytes: Option<Bytes>,
    free_memory_bytes: Option<Bytes>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    free_vram: Vec<LeftOn>,
    expert_bonus: Option<ExpertBonus>,
    drafts: Option<DraftsTold>,
    slots: usize,
    max_context: Option<TokenCount>,
    cache_ram_bytes: Option<Bytes>,
    cache_precision: Option<Precision>,
    f16_products: bool,
    #[serde(flatten)]
    own_kernels: OwnKernels,
    /// The settings that the GPUs went by at other values than yas's own.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    held_settings: Vec<Held>,
    fp8_products: bool,
    rounded_connections: bool,
}

/// The memory left unused on a GPU, or on every one that no other names.
#[derive(Debug, PartialEq, Serialize)]
struct LeftOn {
    gpu: Option<Ordinal>,
    bytes: Bytes,
}

impl From<&FreeVram> for LeftOn {
    fn from(&FreeVram { on, unused }: &FreeVram) -> Self {
        let gpu = match on {
            Named::One(ordinal) => Some(ordinal),
            Named::All => None,
        };
        Self { gpu, bytes: unused }
    }
}

/// The files that go with those of the model.
#[derive(Debug, PartialEq, Serialize)]
struct Beside {
    tables: usize,
    loras: usize,
    expert_profile: bool,
    mmproj: bool,
}

/// The drafts the model decodes with.
#[derive(Debug, PartialEq, Serialize)]
struct DraftsTold {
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
    /// Those of `asked`, each named here so that one that yas gets is told or left out on purpose, of a model with
    /// these `drafts`.
    fn of(asked: &Asked, drafts: Option<&Drafts>) -> Self {
        let Asked {
            tables,
            loras,
            cards: _,
            expert_profile,
            profiles: _,
            expert_ram,
            free_memory,
            free_vram,
            expert_bonus,
            steers: _,
            drafts: _,
            slots,
            max_context,
            cache_ram,
            cache_precision,
            f16_products,
            own_kernels,
            held,
            fp8_products,
            rounded_connections,
            roundings: _,
            mmproj,
            #[cfg(feature = "share-weights")]
                shared_weights: _,
        } = asked;
        let drafts = drafts.map(|drafts| {
            let Drafts {
                from,
                full_precision,
                card,
            } = drafts;
            DraftsTold {
                from: match from {
                    DraftSource::File(_) => DraftsFrom::Drafter,
                    // TODO: tell a drafter in the model's own file from the model's own layer.
                    DraftSource::Own => DraftsFrom::OwnLayer,
                },
                full_precision: *full_precision,
                gpu: *card,
            }
        });
        Self {
            beside: Beside {
                tables: tables.len(),
                loras: loras.len(),
                expert_profile: expert_profile.is_some(),
                mmproj: mmproj.is_some(),
            },
            expert_ram_bytes: *expert_ram,
            free_memory_bytes: *free_memory,
            free_vram: free_vram.iter().map(LeftOn::from).collect(),
            expert_bonus: *expert_bonus,
            drafts,
            slots: slots.0.get(),
            max_context: max_context.map(TokenCount::from),
            cache_ram_bytes: *cache_ram,
            cache_precision: *cache_precision,
            f16_products: *f16_products,
            own_kernels: *own_kernels,
            held_settings: held.clone(),
            fp8_products: *fp8_products,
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
        if of_experts(tensor) {
            Self::Experts
        } else if tensor.ends_with("embd.weight") {
            Self::Tables
        } else {
            Self::Dense
        }
    }
}

impl Weights {
    /// Those of the model in `files`, and of the network that drafts: a drafter `beside` it, or the layer in its files
    /// whose tensors' names start with `next`.
    fn apart(
        (files, beside): (&ModelFiles, Option<&ModelFiles>),
        next: Option<&str>,
    ) -> Result<(Self, Option<Self>), MetadataError> {
        let drafts = |name: &str| next.is_some_and(|next| name.starts_with(next));
        let model = Self::of(files, |name| !drafts(name))?;
        let drafter = match beside {
            Some(drafter) => Self::of(drafter, |_| true)?,
            None => Self::of(files, drafts)?,
        };
        Ok((model, Some(drafter).filter(|of| !of.tensors.is_empty())))
    }

    /// Those of the tensors in `files` whose names are `among` them.
    fn of(files: &ModelFiles, among: impl Fn(&str) -> bool) -> Result<Self, MetadataError> {
        let mut tensors: Vec<_> = files.tensors().filter(|(name, _)| among(name)).collect();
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
    #[serde(flatten)]
    limits: Limits,
    /// What each form of the tiles took that many tokens are multiplied in, by the shape of the launch.
    tiles: Vec<Compared<Tiled, TileForm>>,
    /// The shapes of matrices that it had no room to time.
    shapes_without_room: usize,
    /// What the ways of its launches took in passes of the model, and those they take since.
    choices: Vec<TimedChoice>,
    /// What yas's code sets, with the cards that each value was timed on and whether it holds only until yas timed it.
    fixed_settings: Vec<Fixed>,
}

impl Card {
    /// `gpu`, of whose memory so much was `free` and whose clocks and power have these `limits`, with all that it timed
    /// since it was opened.
    fn of(gpu: &Gpu, free: Bytes, limits: Limits) -> Result<Self, GpuError> {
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
            limits,
            tiles: gpu.compared_tiles(),
            shapes_without_room: gpu.roomless_tiles(),
            choices: gpu.compared_choices(),
            fixed_settings: gpu.fixed_settings(),
        })
    }
}
