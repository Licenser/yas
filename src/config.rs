//! The user's settings: a TOML file of yas's options by their names, which hold where neither the command line nor
//! the environment says otherwise, and a part that yas writes itself.

mod kept;
#[cfg(test)]
mod tests;

use crate::api::ApiKey;
use crate::attention::kept::Precision;
use crate::catalog::{Key, Place, Source};
use crate::cli::{Cli, Parts, Scissors};
use crate::gpu::{Bytes, Held};
use crate::model::asked::{FreeVram, Named};
use clap::{Arg, ArgAction, Args, Command, CommandFactory, FromArgMatches};
pub use kept::{KeepError, Kept, New, TimedModel};
use std::any::TypeId;
use std::ffi::OsString;
use std::io::{self, ErrorKind};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::{env, fs};
use toml::{Table, Value};

/// What the option that names the file is called.
const CONFIG: &str = "config";
/// What the section of the catalogs is called, each of which the command line takes by an option.
const CATALOGS: &str = "catalogs";

/// Why the command line and the settings are no command to follow.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error(transparent)]
    Args(#[from] clap::Error),
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("{} cannot be read: {source}", path.display())]
    Toml {
        path: PathBuf,
        source: toml::de::Error,
    },
    #[error("{}: there is no setting `{key}`; `yas run --help` lists the options", path.display())]
    Unknown { path: PathBuf, key: String },
    #[error("{}: `{key}` belongs to one model, so it cannot be set for all; give it to `yas add` or `yas run`", path.display())]
    OfOneModel { path: PathBuf, key: String },
    #[error("{}: `{key}`: {fault}", path.display())]
    Wrong {
        path: PathBuf,
        key: String,
        fault: String,
    },
}

/// Whether the option `key` says something of one model rather than of all.
fn of_one_model(key: &str) -> bool {
    let parts = Parts::augment_args(Command::new("parts"));
    let mut parts = parts.get_arguments().filter_map(Arg::get_long);
    ["model", "expert-profile"].contains(&key) || parts.any(|part| part == key)
}

/// The settings of a file.
struct Config {
    path: PathBuf,
    settings: Table,
}

impl Config {
    /// The settings in the file `named`, or where there is none, in the one at `usual` if it is there.
    fn read(named: Option<&PathBuf>, usual: Option<PathBuf>) -> Result<Option<Self>, ConfigError> {
        let Some(path) = named.cloned().or(usual) else {
            return Ok(None);
        };
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) if err.kind() == ErrorKind::NotFound && named.is_none() => return Ok(None),
            Err(source) => return Err(ConfigError::Io { path, source }),
        };
        match text.parse() {
            Ok(settings) => Ok(Some(Self { path, settings })),
            Err(source) => Err(ConfigError::Toml { path, source }),
        }
    }

    /// The subcommand `chosen` of `command` with these as the defaults of its options, all of them checked.
    fn set(&self, mut command: Command, chosen: &str) -> Result<Command, ConfigError> {
        let options = (self.settings.iter()).filter(|(key, _)| *key != kept::KERNELS);
        for (key, value) in options {
            let (path, key) = (self.path.clone(), key.clone());
            if of_one_model(&key) {
                return Err(ConfigError::OfOneModel { path, key });
            }
            let Some(option) = option(&command, &key) else {
                return Err(ConfigError::Unknown { path, key });
            };
            let texts = self.texts(&option, value);
            let texts = texts.and_then(|texts| checked(&option, texts));
            let texts = texts.map_err(|fault| ConfigError::Wrong {
                path,
                key: key.clone(),
                fault,
            })?;
            command = command.mut_subcommand(chosen, |command| {
                if command
                    .get_arguments()
                    .any(|arg| arg.get_id() == option.get_id())
                {
                    command.mut_arg(option.get_id(), |arg| arg.default_values(texts))
                } else {
                    command
                }
            });
        }
        Ok(command)
    }

    /// `value` as `option` takes it on the command line, once for each of a list.
    fn texts(&self, option: &Arg, value: &Value) -> Result<Vec<OsString>, String> {
        let several = matches!(option.get_action(), ArgAction::Append);
        match value {
            Value::Array(values) if several => {
                let texts = values.iter().map(|value| self.text(option, value));
                texts.collect()
            }
            Value::Array(_) => Err("takes one value, not a list".into()),
            Value::Table(places) if is_catalog(option) => {
                let texts = places.iter().map(|(name, place)| self.catalog(name, place));
                texts.collect()
            }
            value => Ok(vec![self.text(option, value)?]),
        }
    }

    /// The catalog `name`, which is at `place`, as its option takes it.
    fn catalog(&self, name: &str, place: &Value) -> Result<OsString, String> {
        let name = Key::try_from(name.to_owned()).map_err(|err| err.to_string())?;
        let Value::String(place) = place else {
            return Err(format!("`{name}` takes no {}", place.type_str()));
        };
        let mut text = OsString::from(format!("{name}="));
        if Place::is_address(place) {
            text.push(place);
        } else {
            text.push(self.path(place));
        }
        Ok(text)
    }

    /// The single `value` as `option` takes it.
    fn text(&self, option: &Arg, value: &Value) -> Result<OsString, String> {
        let text = match (value, is_text(option)) {
            (Value::String(text), true) => text.clone(),
            (Value::String(text), false) if is_all_gpus(option, text) => text.clone(),
            (Value::String(text), false) if is_memory(option) => text.clone(),
            (Value::Integer(number), false) => number.to_string(),
            (Value::Float(number), false) => number.to_string(),
            (Value::Boolean(on), false) => on.to_string(),
            (other, _) => return Err(format!("takes no {}", other.type_str())),
        };
        if option.get_value_parser().type_id() == TypeId::of::<PathBuf>() {
            return Ok(self.path(&text).into());
        }
        Ok(text.into())
    }

    /// The path `text`, from the folder of the settings or the user's home.
    fn path(&self, text: &str) -> PathBuf {
        if let (Some(rest), Some(home)) = (text.strip_prefix("~/"), env::home_dir()) {
            return home.join(rest);
        }
        self.path.parent().unwrap_or(Path::new("")).join(text)
    }
}

/// Whether `option` takes a catalog.
fn is_catalog(option: &Arg) -> bool {
    option.get_value_parser().type_id() == TypeId::of::<Source>()
}

/// Whether `text` names all GPUs for an `option` that takes GPUs, whose other names are numbers.
fn is_all_gpus(option: &Arg, text: &str) -> bool {
    let takes_gpus = option.get_value_parser().type_id() == TypeId::of::<Named>();
    takes_gpus && text.parse() == Ok(Named::All)
}

/// Whether `option` takes an amount of memory, a text with its unit or the number 0.
fn is_memory(option: &Arg) -> bool {
    option.get_value_parser().type_id() == TypeId::of::<Bytes>()
}

/// What `option` is called in the settings.
fn key_of(option: &Arg) -> Option<&str> {
    if is_catalog(option) {
        return Some(CATALOGS);
    }
    option.get_long()
}

/// Whether `option` takes a text, rather than numbers or a yes or no.
fn is_text(option: &Arg) -> bool {
    let taken = option.get_value_parser().type_id();
    taken == TypeId::of::<PathBuf>()
        || taken == TypeId::of::<IpAddr>()
        || taken == TypeId::of::<ApiKey>()
        || taken == TypeId::of::<Precision>()
        || taken == TypeId::of::<Held>()
        || taken == TypeId::of::<Scissors>()
        || taken == TypeId::of::<FreeVram>()
}

/// `texts` once `option` is found to take them.
fn checked(option: &Arg, texts: Vec<OsString>) -> Result<Vec<OsString>, String> {
    let alone = Command::new(CONFIG)
        .no_binary_name(true)
        .arg(option.clone());
    let long = option.get_long().unwrap_or_default();
    let given = texts.iter().map(|text| {
        let mut given = OsString::from(format!("--{long}="));
        given.push(text);
        given
    });
    match alone.try_get_matches_from(given) {
        Ok(_) => Ok(texts),
        Err(err) => {
            let told = err.to_string();
            let line = told.lines().next().unwrap_or_default();
            Err(line.trim_start_matches("error: ").to_owned())
        }
    }
}

/// The option called `key` of a subcommand of `command` that takes settings.
fn option(command: &Command, key: &str) -> Option<Arg> {
    let taking = command
        .get_subcommands()
        .filter(|command| takes_settings(command));
    let mut options = taking.flat_map(Command::get_arguments);
    let option = options.find(|arg| key_of(arg) == Some(key) && key != CONFIG);
    option.cloned()
}

/// Whether the options of `command` can come from the settings, which it then has an option to name the file of.
fn takes_settings(command: &Command) -> bool {
    command.get_arguments().any(|arg| arg.get_id() == CONFIG)
}

/// Where the user's settings are, by the folder `named` for all programs' settings or the user's `home`.
fn usual(named: Option<OsString>, home: Option<PathBuf>) -> Option<PathBuf> {
    let named = named.map(PathBuf::from).filter(|path| path.is_absolute());
    let home = home.filter(|path| path.is_absolute());
    let all = named.or_else(|| Some(home?.join(".config")))?;
    Some(all.join("yas/config.toml"))
}

/// What `args` ask for, with the settings in the file they name, or in the one at `usual` if it is there.
fn parse_with(args: &[OsString], usual: Option<PathBuf>) -> Result<Cli, ConfigError> {
    let command = Cli::command();
    let matches = command.clone().try_get_matches_from(args)?;
    let chosen = matches.subcommand().filter(|(name, _)| {
        let mut commands = command.get_subcommands();
        commands.any(|command| command.get_name() == *name && takes_settings(command))
    });
    let Some((name, given)) = chosen else {
        return Ok(Cli::from_arg_matches(&matches)?);
    };
    let Some(config) = Config::read(given.get_one(CONFIG), usual)? else {
        return Ok(Cli::from_arg_matches(&matches)?);
    };
    let matches = config.set(command, name)?.try_get_matches_from(args)?;
    tracing::info!("settings from {}", config.path.display());
    Ok(Cli::from_arg_matches(&matches)?)
}

/// What the settings in the file `named`, or in the user's own, keep of the cards, unless there is no home folder.
#[must_use]
pub fn kept(named: Option<&PathBuf>) -> Option<Kept> {
    let usual = || usual(env::var_os("XDG_CONFIG_HOME"), env::home_dir());
    named.cloned().or_else(usual).map(Kept::open)
}

/// What the command line asks for, with the user's settings.
///
/// # Errors
///
/// [`ConfigError`] when either cannot be followed.
pub fn parse() -> Result<Cli, ConfigError> {
    let args: Vec<_> = env::args_os().collect();
    parse_with(
        &args,
        usual(env::var_os("XDG_CONFIG_HOME"), env::home_dir()),
    )
}
