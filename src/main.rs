#![deny(clippy::pedantic)]

use indicatif::{DecimalBytes, HumanCount};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::ExitCode;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::sync::{self, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use std::{io, thread};
use tokio::sync::{mpsc, oneshot};
use tracing_subscriber::EnvFilter;
use yas::api::{self, Load, Models, Refusal, Switch};
use yas::calls::CallLog;
use yas::catalog::{self, CatalogError, Catalogs, Item, Offer, SourceError};
use yas::cli::{
    self, CatalogOptions, Chosen, ChosenError, Command, Manage, Parts, Profiling, Serving, Tuning,
};
use yas::config::{self, ConfigError, Kept};
use yas::console::Console;
use yas::discover::{self, DiscoverError, silently};
use yas::download::{DownloadError, Hub};
use yas::downloads::{self, Downloads, Unfit};
use yas::engine::choices::Done;
use yas::engine::{self, Engine, Job, Learned, Queue, QueueDepth, Store, Teller, Tuned};
use yas::gpu::{Bytes, GpuError};
use yas::gui::{self, Files, NoPage};
use yas::installed::{
    About, AskedLora, Entry, Family, Installed, InstalledError, LoraEntry, ModelName,
};
use yas::lora;
use yas::losses::{Nats, Search, Steered, Text, TextError};
use yas::model::Drafting;
use yas::model::load::{LoadError, Loaded, Opened};
use yas::model_files::{Metadata, MetadataError};
use yas::openai::ModelId;
use yas::payoff::Chooser;
#[cfg(feature = "warps")]
use yas::profile::thorough::{Measuring, Model, ThoroughError};
use yas::profile::{Profile, ProfileError};
use yas::progress::LoadProgress;
use yas::prompt::{Prompter, PrompterError};
use yas::replay::ready::{Opening, OpeningError};
use yas::sampler::Recommended;
use yas::server::{self, ServeError};
use yas::stats::Board;
use yas::stats::glados::Watch;
use yas::threads::{self, ThreadsError};
use yas::tokenizer::{Tokenizer, TokenizerError};
use yas::tokens::TokenCount;

/// How many jobs may wait while the engine answers another.
const WAITING: QueueDepth = QueueDepth(16);
/// How often the console's bars catch up with the load.
const TICK: Duration = Duration::from_millis(100);

fn main() -> ExitCode {
    let console = Console::stderr();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(console.clone())
        .init();
    let cli = match config::parse() {
        Ok(cli) => cli,
        Err(ConfigError::Args(err)) => err.exit(),
        Err(err) => {
            tracing::error!("{err}");
            return ExitCode::FAILURE;
        }
    };
    let done = match cli.command {
        Command::Run(serving) => run(&Arc::from(serving), &console),
        Command::Tune(tuning) => tune(&tuning),
        Command::Profile(profiling) => profile(&profiling),
        Command::Manage(asked) => manage(asked, &console),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!("{err}");
            ExitCode::FAILURE
        }
    }
}

/// Why the server did not start, or stopped.
#[derive(Debug, thiserror::Error)]
enum StartError {
    #[error(transparent)]
    Serve(#[from] ServeError),
    #[error(transparent)]
    Gui(#[from] NoPage),
    #[error("cannot start the engine's threads: {0}")]
    Threads(#[from] ThreadsError),
    #[error(transparent)]
    Chosen(#[from] ChosenError),
    #[error(transparent)]
    Installed(#[from] InstalledError),
    #[error(transparent)]
    Discover(#[from] DiscoverError),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Sources(#[from] SourceError),
    #[error(transparent)]
    Unfit(#[from] Unfit),
    #[error(transparent)]
    Download(#[from] DownloadError),
    #[error("there is no home folder to keep the installed models in")]
    NoHome,
    #[error(
        "`yas tune` keeps the times of the settings that yas goes by, so --hold-settings cannot go with it"
    )]
    Held,
    #[error(transparent)]
    Model(#[from] LoadError),
    #[error("it is no {family}, as the family's LoRA {lora} does not fit it: {source}")]
    NotOfFamily {
        family: Family,
        lora: ModelName,
        source: Box<LoadError>,
    },
    #[error("{model} cannot take the LoRA: {source}")]
    NotFor {
        model: ModelName,
        source: Box<LoadError>,
    },
    #[error("cannot read the model's metadata: {0}")]
    Metadata(#[from] MetadataError),
    #[error("cannot read the model's tokenizer: {0}")]
    Tokenizer(#[from] TokenizerError),
    #[error("cannot read the model's chat template: {0}")]
    Prompter(#[from] PrompterError),
    #[error("cannot open the call log {}: {source}", path.display())]
    Log { path: PathBuf, source: io::Error },
    #[error("cannot start a thread: {0}")]
    Spawn(#[source] io::Error),
    #[error(transparent)]
    Opening(#[from] OpeningError),
    #[error(transparent)]
    Profile(#[from] Box<ProfileError>),
    #[cfg(feature = "warps")]
    #[error(transparent)]
    Thorough(#[from] ThoroughError),
    #[cfg(not(feature = "warps"))]
    #[error(
        "--thorough needs an NVIDIA or AMD card, and this yas was built without kernels for them"
    )]
    NoCards,
    #[error("cannot write {}: {source}", path.display())]
    Output { path: PathBuf, source: io::Error },
    #[error("the settings do not hold what was timed")]
    Unkept,
    #[error("the ways that the model was tuned in cannot be kept: {source}")]
    Untuned { source: io::Error },
    #[error("the engine thread stopped while loading the model")]
    Stopped,
    #[error("the engine thread stopped, so the server has stopped too")]
    EngineStopped,
}

/// Times the kernels for the models of `tuning`, one after another; of all installed ones, passes over those that cannot
/// be loaded.
fn tune(tuning: &Tuning) -> Result<(), StartError> {
    if tuning.holds_settings() {
        return Err(StartError::Held);
    }
    let models = tuning.chosen(cli::installed().as_ref())?;
    if models.is_empty() {
        println!("no model is installed; `yas tune <file>` tunes for a model's file");
        return Ok(());
    }
    threads::start()?;
    for model in models {
        let name = match &model.name {
            Some(name) => name.to_string(),
            None => model.path.display().to_string(),
        };
        let kept = tuning.kept().ok_or(StartError::NoHome)?;
        match tune_for(&model, kept, tuning.loss_limit()) {
            Ok((Tuned { kept: false, .. }, ..)) => return Err(StartError::Unkept),
            Ok((Tuned { roomless, .. }, done, steering)) => {
                let Done { timed, changed, .. } = done;
                println!(
                    "{name}: tuned, {changed} of {timed} choices go another way than yas begins with"
                );
                if roomless > 0 {
                    println!(
                        "  the GPUs had no room to time {roomless} shapes of its matrices: free some and tune again"
                    );
                }
                if done.roomless > 0 {
                    println!(
                        "  the GPUs had no room to time its passes of {} counts of tokens: free some and tune again",
                        done.roomless
                    );
                }
                keep_ways(&model, steering.as_ref())?;
            }
            Err(err) if tuning.is_for_one() => return Err(err.into()),
            Err(err) => println!("{name}: left out, as {err}"),
        }
    }
    Ok(())
}

/// Has later runs of `model` go by the ways that change its answers and that it was tuned in, and tells of what came
/// of `steering` its picks, where that was looked for.
fn keep_ways(model: &Chosen, steering: Option<&Steering>) -> Result<(), StartError> {
    let best = match steering {
        Some(Steering::Tried(search)) => {
            println!("{search}");
            if search.best.is_none() {
                println!("  no bonus for the experts on the GPUs is worth its loss");
            }
            search.best
        }
        Some(Steering::Pointless) => {
            println!("  the GPUs run all experts it has, so there are no picks to steer");
            None
        }
        None => None,
    };
    let unwritten = |source| StartError::Untuned { source };
    let kept = model.keep_tuned(best.map(Steered::from));
    if let Some(path) = kept.map_err(unwritten)? {
        println!(
            "  `yas run` now takes the ways that --with-scissors allowed, by {}",
            path.display()
        );
    }
    Ok(())
}

/// What came of looking for a bonus that steers a model's picks.
enum Steering {
    Tried(Search),
    /// The model has no experts outside of the GPUs.
    Pointless,
}

/// Times anew what `model` runs on its GPUs, and has `kept` hold it; looks for what steers its picks at a loss of up to
/// `most` where it is allowed to.
fn tune_for(
    model: &Chosen,
    kept: Kept,
    most: Nats,
) -> Result<(Tuned, Done, Option<Steering>), OpeningError> {
    let options = &model.options;
    let (mut opened, _) = Opened::open(&model.path, model.to_tune(), &Arc::default())?;
    let store = Store {
        kept,
        model: opened.timed_model(),
    };
    let cards = opened.cards()?;
    // The tiles before the weights take the room that the largest launches need.
    opened.expect(&cards)?;
    let mut tuned = engine::tune(&cards.gpus, store.clone());
    drop(opened);
    let opening = Opening::on_threads(&model.path, model.to_tune(), options.chat_template())?;
    let texts = model
        .steers()
        .map(|only| {
            let texts = Text::all(opening.prompter(), opening.tokenizer())?;
            Ok::<_, TextError>((texts, only))
        })
        .transpose()?;
    let tuning = opening.on(&cards, Chooser::default(), |ready| {
        let passes = engine::tune_passes(ready, store)?;
        let search = |(texts, only): (Vec<Text>, _)| {
            let search = Search::of(ready, &texts, most, only)?;
            Ok::<_, GpuError>(search.map_or(Steering::Pointless, Steering::Tried))
        };
        Ok((passes, texts.map(search).transpose()?))
    });
    let ((done, kept), steering) = tuning?.map_err(LoadError::Gpu)?;
    tuned.kept &= kept;
    Ok((tuned, done, steering))
}

/// Measures this machine with the model of `profiling`, and writes what it finds to a new file, or into a folder where
/// it is to be thorough.
fn profile(profiling: &Profiling) -> Result<(), StartError> {
    if profiling.is_thorough() {
        return profile_thoroughly(profiling);
    }
    let path = profiling.output();
    let unwritten = |source| StartError::Output {
        path: path.to_owned(),
        source,
    };
    // Told before the measuring, which takes a while.
    if path.exists() {
        return Err(unwritten(ErrorKind::AlreadyExists.into()));
    }
    let chosen = profiling.chosen(cli::installed().as_ref())?;
    let options = &chosen.options;
    let profile = Profile::take(&chosen.path, options.asked(), options.chat_template());
    let profile = profile.map_err(Box::new)?;
    profile.write(path).map_err(unwritten)?;
    println!("wrote {}", path.display());
    println!("  yas sent it nowhere: look through it before you share it");
    Ok(())
}

/// Measures a card for some hours by itself and with the models of `profiling`, or does the part of that which it
/// names.
#[cfg(feature = "warps")]
fn profile_thoroughly(profiling: &Profiling) -> Result<(), StartError> {
    let models = profiling.all_chosen(cli::installed().as_ref())?.into_iter();
    let models = models.map(|chosen| Model {
        asked: chosen.options.asked(),
        template: chosen.options.chat_template().map(Path::to_owned),
        path: chosen.path,
    });
    let measuring = Measuring {
        models: models.collect(),
        output: profiling.output().to_owned(),
        gpu: profiling.gpu()?,
        tests: profiling.tests().map(Path::to_owned),
        // Those behind the name of the program and `profile`.
        arguments: std::env::args_os().skip(2).collect(),
    };
    let done = match profiling.part() {
        Some(part) => measuring.part(part),
        None => measuring.all(|line| println!("{line}")),
    };
    Ok(done?)
}

/// Tells that this build has no kernels to measure.
#[cfg(not(feature = "warps"))]
fn profile_thoroughly(_: &Profiling) -> Result<(), StartError> {
    Err(StartError::NoCards)
}

/// Does what is `asked` with the installed models and LoRAs, with downloads shown on `console`.
fn manage(asked: Manage, console: &Console) -> Result<(), StartError> {
    let installed = cli::installed().ok_or(StartError::NoHome)?;
    match asked {
        Manage::Add {
            name,
            model: Some(model),
            parts,
            family,
            ..
        } => {
            let catalogs = Catalogs::built_in()?;
            let known = catalogs.of(&model).next();
            let entry = parts.found(&installed, None)?.entry(model);
            let shown = match (&family, &known) {
                (None, None) => discover::family_of(&entry, &installed, &catalogs)?,
                _ => None,
            };
            let family = family.or(shown.clone());
            let path = add(&installed, &name, entry, family, known.as_ref())?;
            if let Some(offer) = known {
                println!(
                    "the catalog has it as {} {}",
                    offer.family.name,
                    offer.own().name
                );
            }
            if let Some(family) = shown {
                println!(
                    "it is installed as a version of {family}, whose architecture and sizes it has"
                );
            }
            println!("installed {name} in {}", path.display());
        }
        Manage::Add {
            name,
            parts,
            lora_family: Some(family),
            ..
        } => {
            let path = add_lora(&installed, &name, parts.lora_entry(family)?)?;
            println!("installed the LoRA {name} in {}", path.display());
        }
        Manage::Add { .. } => unreachable!("clap requires --model or --for"),
        Manage::Remove { name } => {
            installed.remove(&name)?;
            println!("forgot {name}; its files are where they were");
        }
        Manage::Models => list(&installed)?,
        Manage::Discover {
            folder,
            model_folder,
            cache,
            catalogs,
            ..
        } => {
            let folder = folder.or(model_folder);
            let folder = folder.or_else(|| Some(cache.hub()?.cache().to_owned()));
            discover(
                &installed,
                &folder.ok_or(StartError::NoHome)?,
                &read(&catalogs)?,
            )?;
        }
        Manage::Catalog { catalogs, .. } => list_catalogs(&read(&catalogs)?),
        Manage::Install {
            name,
            cache,
            catalogs,
            ..
        } => {
            let hub = cache.hub().ok_or(StartError::NoHome)?;
            let catalogs = read(&catalogs)?;
            let offer = downloads::offer(&catalogs, &name)?;
            downloads::check(&offer, &installed, &hub)?;
            let missing = downloads::missing(&offer, &hub);
            if missing > Bytes(0) {
                let size = DecimalBytes(missing.0 as u64);
                println!("downloading {size} to {}", hub.cache().display());
            }
            let bar = console.download();
            downloads::fetch(&offer, &hub, |arrived| {
                bar.set_length(arrived.total.0 as u64);
                bar.set_message(arrived.path.to_string());
                bar.set_position(arrived.done.0 as u64);
                ControlFlow::Continue(())
            })?;
            drop(bar);
            let path = install(&installed, &offer, &hub)?;
            println!("installed {name} in {}", path.display());
        }
    }
    Ok(())
}

/// The catalogs of `options` as they now are, as far as they can be had.
fn read(options: &CatalogOptions) -> Result<Catalogs, StartError> {
    let sources = options.sources()?;
    let (catalogs, lacks) = sources.read(&sources.at_hand()?);
    for lack in lacks {
        tracing::warn!("{lack}");
    }
    Ok(catalogs)
}

/// What the files of the `opened` model of `family` tell of it.
fn about(family: &Family, opened: &Opened) -> About {
    let (context, bits) = (opened.context(), opened.bits_per_weight());
    About::read(family, opened.metadata(), context, bits, opened.paths())
}

/// Installs the model of `entry`, `known` to a catalog as that if it is, as `name` and in `family` or that of the
/// catalog, once its files are found to go together and the family's LoRAs to fit it.
fn add(
    installed: &Installed,
    name: &ModelName,
    mut entry: Entry,
    family: Option<Family>,
    known: Option<&Offer>,
) -> Result<PathBuf, StartError> {
    let family = family.or_else(|| Some(known?.family.name.clone()));
    entry.family = match family {
        Some(family) => Some(installed.family(&family)?.unwrap_or(family)),
        None => None,
    };
    let family = entry.family(name);
    let (opened, _) = open(entry.clone())?;
    entry.about = about(&family, &opened);
    if let Some(offer) = known {
        offer.tell(&mut entry.about);
    }
    for (lora, its) in installed.lora_entries()? {
        if its.family == family {
            open_with(&entry, &its).map_err(|source| StartError::NotOfFamily {
                family: family.clone(),
                lora,
                source: Box::new(source),
            })?;
        }
    }
    Ok(installed.add(name, entry)?)
}

/// Gives the installed model `name` what `entry` has for it and its file lacks.
fn complete(installed: &Installed, name: &ModelName, mut entry: Entry) -> Result<(), StartError> {
    let family = entry.family(name);
    let (opened, _) = open(entry.clone())?;
    entry.about = about(&family, &opened);
    Ok(installed.complete(name, entry)?)
}

/// Installs the LoRA `entry` as `name`, once each installed model of its family is found to take it.
fn add_lora(
    installed: &Installed,
    name: &ModelName,
    mut entry: LoraEntry,
) -> Result<PathBuf, StartError> {
    let known = installed.family(&entry.family)?;
    entry.family = known.ok_or_else(|| InstalledError::UnknownFamily(entry.family.clone()))?;
    for (model, its) in installed.entries()? {
        if its.family(&model) == entry.family {
            open_with(&its, &entry).map_err(|source| StartError::NotFor {
                model,
                source: Box::new(source),
            })?;
        }
    }
    Ok(installed.add_lora(name, entry)?)
}

/// Opens the files of the model `entry` alone, which tells those that yas cannot run together.
fn open(entry: Entry) -> Result<(Opened, Option<Learned>), LoadError> {
    let file = entry.model.clone();
    Opened::open(&file, Parts::from(entry).opening(), &Arc::default())
}

/// Opens the files of the model `entry` with `lora` added.
fn open_with(entry: &Entry, lora: &LoraEntry) -> Result<(), LoadError> {
    let mut entry = entry.clone();
    entry.lora.push(lora::Source {
        path: lora.lora.clone(),
        scale: lora.scale,
    });
    open(entry).map(|_| ())
}

/// Notes the bits per weight of the `installed` models whose files tell their size alone.
fn note_bits(installed: &Installed) -> Result<(), StartError> {
    let lacks = |entry: &Entry| {
        let about = &entry.about;
        about.bytes.is_some() && about.bits_per_weight.is_none() && entry.missing().is_empty()
    };
    let entries = installed.entries()?.into_par_iter();
    entries
        .filter(|(_, entry)| lacks(entry))
        .for_each(|(name, entry)| {
            if let Err(err) = silently(|| complete(installed, &name, entry)) {
                tracing::warn!("cannot tell the bits per weight of {name}: {err}");
            }
        });
    Ok(())
}

/// Prints the `installed` models and LoRAs by their families, the smallest first, each with the size of all it runs
/// with, a model's bits per weight and what is missing; the models without a family come last.
fn list(installed: &Installed) -> Result<(), StartError> {
    if installed.names()?.is_empty() {
        println!("no model is installed; `yas add <name> --model <file>` installs one");
    }
    note_bits(installed)?;
    let missing = |file: &Path| format!("\n    missing: {}", file.display());
    // The order of the fields is that of the rows: the models before the LoRAs, then by size.
    let mut families =
        BTreeMap::<Family, Vec<(bool, Option<u64>, ModelName, String, String)>>::new();
    for (name, entry) in installed.entries()? {
        let gone = entry.missing().iter().map(|file| missing(file)).collect();
        let rows = families.entry(entry.family(&name)).or_default();
        let bits = entry.about.bits_per_weight.as_ref();
        let bits = bits.map_or_default(ToString::to_string);
        rows.push((false, entry.about.bytes, name, bits, gone));
    }
    for (name, entry) in installed.lora_entries()? {
        let bytes = entry.lora.metadata().map(|file| file.len()).ok();
        let scaled = entry.scale.to_bits() != lora::once().to_bits();
        let scale = scaled.then(|| format!(" at scale {}", entry.scale));
        let gone = (!entry.lora.exists()).then(|| missing(&entry.lora));
        let told = [scale, gone].into_iter().flatten().collect::<String>();
        let rows = families.entry(entry.family).or_default();
        rows.push((true, bytes, name, String::new(), format!("  LoRA{told}")));
    }
    let (others, families): (Vec<_>, Vec<_>) = families.into_iter().partition(
        |(family, rows)| matches!(&rows[..], [(_, _, name, ..)] if Family::from(name) == *family),
    );
    let others = others.into_iter().flat_map(|(_, rows)| rows).collect();
    let families = families.into_iter();
    let families = families.map(|(family, rows)| (family.to_string(), rows));
    for (title, mut rows) in families.chain([("Others".to_owned(), others)]) {
        if !rows.is_empty() {
            println!("{title}");
        }
        rows.sort();
        for (_, bytes, name, bits, told) in rows {
            let size = bytes.map(|bytes| DecimalBytes(bytes).to_string());
            println!("  {:>9}  {bits:>9}  {name}{told}", size.unwrap_or_default());
        }
    }
    Ok(())
}

/// Installs the models in `folder`, completes those installed before, and says what became of each file there.
fn discover(installed: &Installed, folder: &Path, catalogs: &Catalogs) -> Result<(), StartError> {
    tracing::info!("looking for models in {}", folder.display());
    let found = discover::discover(folder, installed, catalogs)?;
    let within = |path: &Path| {
        path.strip_prefix(folder)
            .unwrap_or(path)
            .display()
            .to_string()
    };
    let told = |entry: &Entry, itself: bool| {
        let own = itself.then(|| "\n    drafts by itself".to_owned());
        let drafter = entry.drafter.iter();
        let drafter = drafter.map(|path| format!("\n    drafter {}", within(path)));
        let tables = entry.tables.iter();
        let tables = tables.map(|path| format!("\n    tables {}", within(path)));
        let encoder = entry.mmproj.iter();
        let encoder = encoder.map(|path| format!("\n    image encoder {}", within(path)));
        let family = entry.family.iter();
        let family = family.map(|family| format!("\n    family {family}"));
        let rest: String = (own.into_iter().chain(drafter).chain(tables))
            .chain(encoder)
            .chain(family)
            .collect();
        within(&entry.model) + &rest
    };
    let (mut new, mut completed, mut unused) = (Vec::new(), Vec::new(), Vec::new());
    for (name, entry) in found.completed {
        completed.push((name.to_string(), told(&entry, false)));
        silently(|| complete(installed, &name, entry))?;
    }
    let mut joined = Vec::new();
    for (name, entry) in found.joined {
        joined.extend((entry.family.as_ref()).map(|family| (name.to_string(), family.to_string())));
        installed.complete(&name, entry)?;
    }
    let added = found.models.into_par_iter().map(|model| {
        let told = told(&model.entry, model.itself);
        let path = within(&model.entry.model);
        let offer = model.offer.as_ref();
        let family = model.entry.family.clone();
        match silently(|| add(installed, &model.name, model.entry, family, offer)) {
            Ok(_) => Ok((model.name.to_string(), told)),
            Err(err) => Err((path, err.to_string())),
        }
    });
    for added in added.collect::<Vec<_>>() {
        match added {
            Ok(model) => new.push(model),
            Err(left) => unused.push(left),
        }
    }
    let there = found.there.iter();
    let there = there.map(|(name, path)| (name.to_string(), within(path)));
    unused.extend(
        found
            .unused
            .iter()
            .map(|(path, why)| (within(path), why.to_string())),
    );
    println!("new models in {}: {}", folder.display(), new.len());
    for (title, rows) in [
        ("installed", new),
        ("installed before, now with more", completed),
        ("of a family from now on", joined),
        ("installed before", there.collect()),
        ("left out", unused),
    ] {
        if !rows.is_empty() {
            println!("{title}:");
        }
        for (name, told) in rows {
            println!("  {name}\n    {told}");
        }
    }
    Ok(())
}

/// Installs what `offer` is of, all of which `hub` has.
fn install(installed: &Installed, offer: &Offer, hub: &Hub) -> Result<PathBuf, StartError> {
    let place = |files: &catalog::Files| hub.place(files, &files.files[0].path);
    let (name, family) = (&offer.name, offer.family);
    match offer.item {
        Item::Model(model) => {
            let tables = family.tables(model).into_iter();
            let tables =
                tables.flat_map(|its| its.files.iter().map(|file| hub.place(its, &file.path)));
            let entry = Entry {
                model: place(&model.own),
                drafter: family.drafter(model).map(place),
                mmproj: family.mmproj(model).map(place),
                tables: tables.collect(),
                ..Entry::default()
            };
            add(installed, name, entry, None, Some(offer))
        }
        Item::Lora(lora) => {
            let entry = LoraEntry {
                lora: place(&lora.own),
                scale: lora::once(),
                family: family.name.clone(),
            };
            add_lora(installed, name, entry)
        }
    }
}

/// Prints the models of the `catalogs` by their families, the smallest first, then the LoRAs with what they do, each
/// with its name, who made it and the size of all it runs with.
fn list_catalogs(catalogs: &Catalogs) {
    let yas = catalog::version();
    let families: Vec<_> = catalogs
        .offers()
        .into_iter()
        .map(|(family, offers)| {
            let rows = offers.iter().map(|offer| {
                let (own, size) = (offer.own(), catalog::size(offer.parts()));
                let size = DecimalBytes(size.0 as u64).to_string();
                let lora = offer.lora();
                let lora = lora.map(|lora| format!("LoRA, {}: {}", lora.license, lora.does));
                let min = Some(offer.min()).filter(|min| **min > yas);
                let min = min.map(|min| format!("needs yas {min}"));
                let note = [min, lora].into_iter().flatten().collect::<Vec<_>>();
                let note = note.join("; ");
                let row = [
                    offer.name.to_string(),
                    own.name.clone(),
                    own.made_by.clone(),
                    size,
                ];
                (row, note)
            });
            (family, rows.collect::<Vec<_>>())
        })
        .collect();
    let rows = || families.iter().flat_map(|(_, rows)| rows);
    let width = |column: usize| rows().map(|(row, _)| row[column].len()).max().unwrap_or(0);
    let [name, version, maker, size] = [0, 1, 2, 3].map(width);
    for (family, rows) in &families {
        let (by, context, license) = (&family.trained_by, family.context.0, &family.license);
        println!(
            "{} ({by}, context up to {context} tokens, {license})",
            family.name
        );
        for ([a, b, c, d], note) in rows {
            let line = format!("  {a:name$}  {b:version$}  {c:maker$}  {d:>size$}  {note}");
            println!("{}", line.trim_end());
        }
    }
}

/// Serves the API until Ctrl-C, while the model `serving` names loads and `console` shows how far, then
/// with that model.
fn run(serving: &Arc<Serving>, console: &Console) -> Result<(), StartError> {
    let files = Files::new(serving.gui())?;
    if let Files::Dir(dir) = &files {
        tracing::info!("serving the GUI from {}", dir.display());
    }
    let runtime = server::runtime()?;
    let listener = runtime.block_on(server::bind(serving.addr()))?;
    let first = serving.chosen()?;
    threads::start()?;
    let host = Arc::new(Host {
        serving: Arc::clone(serving),
        console: console.clone(),
        load: Arc::default(),
    });
    tracing::info!("listening on {}", serving.addr());
    let (models, switches) = Models::new(cli::installed());
    let models = models.with(downloads(serving)?);
    let routes = api::router(Arc::clone(&host.load), models, serving.api_key().cloned())
        .merge(gui::router(files));
    let (report, mut reported) = oneshot::channel();
    let stopped = stopped(host, first, switches, report);
    runtime.block_on(server::serve(listener, routes, stopped))?;
    match reported.try_recv() {
        Ok(Ended::Failed(error)) => Err(error),
        Ok(Ended::Asked(Some(gone))) => {
            // The engine thread writes what it learned and logged last; another Ctrl-C leaves without it.
            runtime.block_on(async {
                tokio::select! {
                    _ = gone => {}
                    () = ctrl_c() => {}
                }
            });
            Ok(())
        }
        _ => Ok(()),
    }
}

/// What clients can have downloaded, one after another on a thread of its own, where there is a folder for it.
fn downloads(serving: &Serving) -> Result<Option<Arc<Downloads>>, StartError> {
    let Some((installed, hub)) = cli::installed().zip(serving.hub()) else {
        return Ok(None);
    };
    let sources = serving.catalogs().sources()?;
    let downloads = Downloads::new(sources.at_hand()?, sources, installed.clone(), hub);
    let downloads = Arc::new(downloads);
    let asked = Arc::clone(&downloads);
    thread::Builder::new()
        .name("download".into())
        .spawn(move || {
            threads::give_way();
            loop {
                asked.next(|offer, hub| install(&installed, offer, hub).map(drop));
            }
        })
        .map_err(StartError::Spawn)?;
    Ok(Some(downloads))
}

/// Why serving ended.
enum Ended {
    Failed(StartError),
    /// On Ctrl-C, with the receiver that completes once the engine thread is done, where a model is loaded.
    Asked(Option<Gone>),
}

/// Completes once the engine thread has written its files.
type Gone = oneshot::Receiver<()>;

/// What loads the models that answer, one after another.
struct Host {
    serving: Arc<Serving>,
    console: Console,
    load: Arc<Load>,
}

/// A model whose files are open and found fit, to be loaded.
struct Fit {
    chosen: Chosen,
    engine: Engine,
    queue: Queue<Job>,
    loading: Loading,
    progress: Arc<LoadProgress>,
    /// How long opening the files took.
    took: Duration,
}

/// A model that answers.
struct Running {
    chosen: Chosen,
    /// The engine thread, which ends once the model's memory is free.
    engine: JoinHandle<()>,
}

impl Host {
    /// Loads `first`, if any, then the models that `switches` ask for, each once the one before has gone; `gone` holds
    /// the receiver of the one that runs. Gives why no model can answer any more.
    async fn run(
        self: &Arc<Self>,
        first: Option<Chosen>,
        mut switches: mpsc::Receiver<Switch>,
        gone: &mut Option<Gone>,
    ) -> StartError {
        let mut running = None;
        if let Some(chosen) = first {
            match refusing(&mut switches, self.start(chosen, None, gone)).await {
                Ok(first) => running = Some(first),
                Err(error) => return error,
            }
        }
        loop {
            let switch = tokio::select! {
                Some(switch) = switches.recv() => switch,
                () = ended(gone) => return StartError::EngineStopped,
            };
            let next = Box::pin(self.switch(switch, running, gone));
            running = refusing(&mut switches, next).await;
        }
    }

    /// Loads the model `switch` names in place of `running`, or that again where the load fails; one that runs with the
    /// same LoRAs already runs on. Gives the model that answers then, if any.
    async fn switch(
        self: &Arc<Self>,
        switch: Switch,
        running: Option<Running>,
        gone: &mut Option<Gone>,
    ) -> Option<Running> {
        let name = switch.name.clone();
        let same = (running.as_ref()).filter(|model| model.chosen.name.as_ref() == Some(&name));
        let same = same.map(|model| model.chosen.clone());
        // The model that runs answers on until the next one's files are found fit.
        let (host, next, loras) = (Arc::clone(self), name.clone(), switch.loras.clone());
        let opened = aside(move || {
            let installed = cli::installed().ok_or(StartError::NoHome)?;
            let source = |lora: &AskedLora| installed.asked_lora(lora, &next);
            let loras = loras.map(|loras| loras.iter().map(source).collect::<Result<_, _>>());
            let before = match &same {
                Some(same) => same.clone(),
                None => host.serving.switched(&next, &installed)?,
            };
            let chosen = before.with_loras(loras.transpose()?, &installed)?;
            if same.is_some_and(|same| same.loras() == chosen.loras()) {
                return Ok(None);
            }
            host.open(chosen, Arc::default()).map(Some)
        });
        let fit = match opened.await {
            Ok(Some(fit)) => fit,
            Ok(None) => {
                switch.answer(Ok(()));
                return running;
            }
            Err(error) => {
                switch.answer(Err(Refusal::Unfit(error.to_string())));
                return running;
            }
        };
        let loras = fit.chosen.loras();
        (self.load).begin(Some(name.clone()), loras, Arc::clone(&fit.progress), None);
        switch.answer(Ok(()));
        let before = match running {
            Some(model) => Some(end(model, gone).await),
            None => None,
        };
        let error = match self.fill(fit, gone).await {
            Ok(running) => return Some(running),
            Err(error) => format!("cannot load {name}: {error}"),
        };
        tracing::error!("{error}");
        let Some(before) = before else {
            self.load.failed(error);
            return None;
        };
        match self.start(before, Some(error.clone()), gone).await {
            Ok(running) => Some(running),
            Err(again) => {
                tracing::error!("cannot load the model before again: {again}");
                self.load.failed(error);
                None
            }
        }
    }

    /// Opens and loads the model `chosen`, after the load of another failed where there is a `failure`.
    async fn start(
        self: &Arc<Self>,
        chosen: Chosen,
        failure: Option<String>,
        gone: &mut Option<Gone>,
    ) -> Result<Running, StartError> {
        let progress = Arc::<LoadProgress>::default();
        (self.load).begin(
            chosen.name.clone(),
            chosen.loras(),
            Arc::clone(&progress),
            failure,
        );
        let host = Arc::clone(self);
        let started = match aside(move || host.open(chosen, progress)).await {
            Ok(fit) => self.fill(fit, gone).await,
            Err(error) => Err(error),
        };
        started.inspect_err(|error| self.load.failed(error.to_string()))
    }

    /// Loads the model `fit`, whose engine then answers.
    async fn fill(
        self: &Arc<Self>,
        fit: Fit,
        gone: &mut Option<Gone>,
    ) -> Result<Running, StartError> {
        let host = Arc::clone(self);
        let (running, its) = aside(move || host.load(fit)).await?;
        *gone = Some(its);
        Ok(running)
    }

    /// Opens the files of the model `chosen`, whose load `progress` tells of.
    fn open(&self, chosen: Chosen, progress: Arc<LoadProgress>) -> Result<Fit, StartError> {
        let started = Instant::now();
        tracing::info!("loading {}", chosen.path.display());
        let (opened, learned) = Opened::open(&chosen.path, chosen.asked(), &progress)?;
        let metadata = opened.metadata();
        let tokenizer = Arc::new(Tokenizer::from_metadata(metadata)?);
        let log = (self.serving.log())
            .map(|path| {
                CallLog::open(path, Arc::clone(&tokenizer)).map_err(|source| StartError::Log {
                    path: path.to_owned(),
                    source,
                })
            })
            .transpose()?;
        let prompter = prompter(
            chosen.options.chat_template(),
            metadata,
            Arc::clone(&tokenizer),
            opened.context(),
        )?
        .with_sight(opened.sight());
        let id = ModelId(match &chosen.name {
            Some(name) => name.to_string(),
            None => opened.name(),
        });
        let (engine, queue) =
            Engine::new(id, prompter, Recommended::from_metadata(metadata), WAITING);
        let model = opened.timed_model();
        let store = (self.serving.kept()).map(|kept| Store { kept, model });
        let loading = Loading {
            board: Arc::clone(engine.board()),
            watch: Arc::clone(engine.watch()),
            progress: Arc::clone(&progress),
            opened,
            learned,
            log,
            store,
            tokenizer,
        };
        Ok(Fit {
            chosen,
            engine,
            queue,
            loading,
            progress,
            took: started.elapsed(),
        })
    }

    /// Loads the model `fit` on a thread of its own that then answers its jobs, and hands its engine to the API. Where
    /// that fails, the thread has ended and the model's memory is free.
    fn load(&self, fit: Fit) -> Result<(Running, Gone), StartError> {
        let started = Instant::now();
        let Fit {
            chosen,
            mut engine,
            queue,
            loading,
            progress,
            took,
        } = fit;
        let capped = loading.opened.cap_frees_memory();
        let (loaded, outcome) = sync::mpsc::sync_channel(1);
        let (alive, gone) = oneshot::channel::<()>();
        let thread = thread::Builder::new()
            .name("engine".into())
            .spawn(move || loading.run(queue, &loaded, alive))
            .map_err(StartError::Spawn)?;
        let context = match wait(&outcome, &progress, &self.console) {
            Ok(context) => context,
            Err(error) => {
                let _ = thread.join();
                return Err(error);
            }
        };
        engine.limit(context);
        engine.board().disk_reads(progress.reads());
        let seconds = (took + started.elapsed()).as_secs_f64();
        let model = &engine.model().0;
        tracing::info!(
            "loaded {model} in {seconds:.1} s, for up to {} tokens a conversation",
            context.0
        );
        if !capped {
            self.console.frame(&no_cap_needed(context));
        }
        self.load.ready(engine);
        let running = Running {
            chosen,
            engine: thread,
        };
        Ok((running, gone))
    }
}

/// What the start says of the context where no cap on the server frees GPU memory.
fn no_cap_needed(context: TokenCount) -> [String; 3] {
    [
        "NO NEED TO CAP THE CONTEXT HERE".into(),
        format!(
            "A conversation holds up to {} tokens and takes GPU",
            HumanCount(context.0.into())
        ),
        "memory only as it grows. Want less? Set it in your harness.".into(),
    ]
}

/// Waits until `model`, which gets no more requests, has answered those it has and its memory is free.
async fn end(model: Running, gone: &mut Option<Gone>) -> Chosen {
    if let Some(gone) = gone {
        let _ = gone.await;
    }
    *gone = None;
    let Running { chosen, engine } = model;
    let joined = aside(move || Ok(engine.join().is_ok())).await;
    if !matches!(joined, Ok(true)) {
        tracing::warn!("the engine thread of the model before did not end as it should");
    }
    chosen
}

/// What `work` gives, on a thread of its own, which a server that ends does not wait for.
async fn aside<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, StartError> + Send + 'static,
) -> Result<T, StartError> {
    let (told, done) = oneshot::channel();
    thread::Builder::new()
        .name("load".into())
        .spawn(move || {
            // A send that fails finds the server gone, with no one left to tell.
            let _ = told.send(work());
        })
        .map_err(StartError::Spawn)?;
    done.await.unwrap_or(Err(StartError::Stopped))
}

/// What `work` gives, while every one of `switches` is refused.
async fn refusing<T>(
    switches: &mut mpsc::Receiver<Switch>,
    work: impl Future<Output = T> + Send,
) -> T {
    let mut work = pin!(work);
    loop {
        tokio::select! {
            done = &mut work => return done,
            Some(switch) = switches.recv() => switch.answer(Err(Refusal::Busy)),
        }
    }
}

/// The prompter of the model whose metadata is `metadata`, with the chat `template` in place of the
/// model's, if one is given. Tells what of the model's answers yas cannot read.
fn prompter(
    template: Option<&Path>,
    metadata: &Metadata,
    tokenizer: Arc<Tokenizer>,
    context: TokenCount,
) -> Result<Prompter, StartError> {
    let prompter = Prompter::open(template, metadata, tokenizer, context)?;
    if prompter.form().calls().is_none() {
        tracing::warn!(
            "yas cannot read tool calls as the chat template writes them: requests with tools are \
             refused"
        );
    }
    if prompter.form().reasoning().is_none() {
        tracing::warn!("the model has no tokens that mark its reasoning: answers hold it as text");
    }
    Ok(prompter)
}

/// Waits for the engine thread to tell how the load went, drawing its `progress` on `console`: the
/// most tokens a conversation holds.
fn wait(
    load: &Receiver<Result<TokenCount, StartError>>,
    progress: &LoadProgress,
    console: &Console,
) -> Result<TokenCount, StartError> {
    let mut bars = console.load();
    loop {
        bars.show(&progress.snapshot());
        match load.recv_timeout(TICK) {
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(StartError::Stopped),
            Ok(loaded) => return loaded,
        }
    }
}

/// What the engine thread loads the model from, and reads its jobs with.
struct Loading {
    /// Where the engine thread tells what its answers came to.
    board: Arc<Board>,
    /// Where it tells a page that watches GLADOS's work what the passes come to.
    watch: Arc<Watch>,
    /// Where it tells the step the load is at.
    progress: Arc<LoadProgress>,
    opened: Opened,
    learned: Option<Learned>,
    /// Where the engine thread logs each answered request.
    log: Option<CallLog>,
    /// Where it keeps what it timed on the cards.
    store: Option<Store>,
    tokenizer: Arc<Tokenizer>,
}

impl Loading {
    /// Opens the GPUs and loads the model on this thread, so their contexts are current here;
    /// tells `loaded` how that went, then answers the jobs of `queue` while it holds `alive`.
    fn run(
        mut self,
        queue: Queue<Job>,
        loaded: &SyncSender<Result<TokenCount, StartError>>,
        alive: oneshot::Sender<()>,
    ) {
        let mut cards = match self.opened.cards() {
            Ok(cards) => cards,
            Err(err) => {
                // A send that fails finds the server gone, with no one left to tell.
                let _ = loaded.send(Err(err.into()));
                return;
            }
        };
        if let Some(store) = &self.store {
            engine::know_kernels(&cards.gpus, &store.kept);
        }
        let kept = self.store.as_mut().map(|store| &mut store.kept);
        self.opened.settle(&mut cards, kept);
        let Loaded {
            mut model,
            drafter,
            encoding,
            holding,
            remembered,
        } = match self.opened.load(&cards) {
            Ok(ready) => ready,
            Err(err) => {
                let _ = loaded.send(Err(err.into()));
                return;
            }
        };
        // Dropped before the model, whose memory takes seconds to free, also in a panic.
        let _alive = alive;
        model.places().watch(self.watch);
        // Pinned once the load's threads have started, which then keep every CPU.
        threads::keep_engine_core();
        let chooser = Chooser::default();
        let drafts = Drafting::of(&model, drafter.as_ref(), chooser, holding.context);
        let first = self.tokenizer.bos().unwrap_or(self.tokenizer.eos());
        engine::trial::after_load(&model, drafts.is_some(), first, &self.progress);
        let _ = loaded.send(Ok(holding.context));
        let teller = Teller::new(self.board, &cards.gpus);
        engine::serve(
            queue,
            &mut model,
            &self.tokenizer,
            holding,
            self.learned,
            remembered,
            self.log,
            drafts.as_ref(),
            teller,
            &cards.gpus,
            self.store,
            encoding,
        );
    }
}

/// Completes on Ctrl-C, or once `host` has no model that can answer, and tells `report` which, and the clients that
/// the server is ending.
async fn stopped(
    host: Arc<Host>,
    first: Option<Chosen>,
    switches: mpsc::Receiver<Switch>,
    report: oneshot::Sender<Ended>,
) {
    let mut gone = None;
    let ended = tokio::select! {
        () = ctrl_c() => None,
        error = host.run(first, switches, &mut gone) => Some(error),
    };
    host.load.end();
    let _ = report.send(ended.map_or(Ended::Asked(gone), Ended::Failed));
}

/// Completes once the engine thread that `gone` tells of has written its files; never without one.
async fn ended(gone: &mut Option<Gone>) {
    match gone {
        Some(gone) => {
            let _ = gone.await;
        }
        None => std::future::pending().await,
    }
}

/// Completes on Ctrl-C.
async fn ctrl_c() {
    match tokio::signal::ctrl_c().await {
        Ok(()) => tracing::info!("shutting down"),
        Err(err) => {
            // Without a signal handler the server runs until it is killed.
            tracing::error!("cannot listen for Ctrl-C: {err}");
            std::future::pending::<()>().await;
        }
    }
}
