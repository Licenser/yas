//! The newest catalog, which is published apart from yas's releases.

use super::{Catalog, CatalogError};
use std::time::Duration;
use ureq::Agent;

/// Where it is published.
pub const NEWEST: &str = "https://raw.githubusercontent.com/Licenser/yas/main/catalog.toml";
/// How long to wait for it before the one at hand has to do.
const PATIENCE: Duration = Duration::from_secs(5);

/// Why the newest catalog is not to be had.
#[derive(Debug, thiserror::Error)]
pub enum NewestError {
    #[error("the newest catalog cannot be fetched: {0}")]
    Request(#[from] ureq::Error),
    #[error("the newest one cannot be used: {0}")]
    Catalog(#[from] CatalogError),
}

impl Catalog {
    /// The catalog that is published at `url`.
    ///
    /// # Errors
    ///
    /// [`NewestError`] when it does not arrive, or this yas cannot read it.
    pub fn fetch(url: &str) -> Result<Self, NewestError> {
        let config = Agent::config_builder().timeout_global(Some(PATIENCE));
        let agent: Agent = config.build().into();
        let text = agent.get(url).call()?.body_mut().read_to_string()?;
        Ok(text.parse()?)
    }

    /// The newest catalog, or the one that yas is built with where that cannot be had, and why it cannot.
    ///
    /// # Errors
    ///
    /// [`CatalogError`] when the one that yas is built with is wrong, which a test rules out.
    pub fn newest(url: &str) -> Result<(Self, Option<NewestError>), CatalogError> {
        match Self::fetch(url) {
            Ok(catalog) => Ok((catalog, None)),
            Err(err) => Ok((Self::built_in()?, Some(err))),
        }
    }
}
