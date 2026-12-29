//! The settings of Mistral 5 for Aether's files, which hold those of its release whole beside their own, and the image
//! encoder that lies among its tensors.

use crate::model_files::names::pictures::PARAMETERS;
use crate::model_files::{Header, Parsed, Value};
use crate::vision::config;
use serde_json::Value as Json;

/// The architecture whose settings these are.
pub(super) const ARCHITECTURE: &str = "mistral5";

/// What the names of the image encoder's tensors start with.
const PICTURES: &str = "v.";

/// The image encoder that `parameters`, those of the release, tell of, with its tensors taken out of `tensors`.
pub(super) fn encoder(tensors: &mut Vec<Parsed>, parameters: &Json) -> Option<Header> {
    let own = tensors.extract_if(.., |tensor| tensor.name.starts_with(PICTURES));
    let own: Vec<Parsed> = own.collect();
    let told = parameters
        .get("vision_encoder")
        .filter(|_| !own.is_empty())?;
    let settings = [
        ("general.architecture", config::ARCHITECTURE.to_owned()),
        (PARAMETERS, told.to_string()),
    ];
    let settings = settings.map(|(key, text)| (key.to_owned(), Value::String(text)));
    Some(Header {
        metadata: settings.into_iter().collect(),
        tensors: own,
        rounded: Vec::new(),
        encoder: None,
        drafter: None,
        part: None,
    })
}

/// Adds to `settings` the `parameters` of the release, by which yas knows the model, and names its architecture as yas
/// does.
pub(super) fn complete(settings: &mut Vec<(String, Value)>, parameters: &Json) {
    for (_, value) in (settings.iter_mut()).filter(|(key, _)| key == "general.architecture") {
        *value = Value::String("nemochonk".to_owned());
    }
    let parameters = Value::String(parameters.to_string());
    settings.push(("nemochonk.params_json".to_owned(), parameters));
}
