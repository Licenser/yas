//! The settings of Mistral 5 for Aether's files, which hold those of its release whole beside their own.

use crate::model_files::Value;
use serde_json::Value as Json;

/// The architecture whose settings these are.
pub(super) const ARCHITECTURE: &str = "mistral5";

/// Adds to `settings` the `parameters` of the release, by which yas knows the model, and names its architecture as yas
/// does.
pub(super) fn complete(settings: &mut Vec<(String, Value)>, parameters: &Json) {
    for (_, value) in (settings.iter_mut()).filter(|(key, _)| key == "general.architecture") {
        *value = Value::String("nemochonk".to_owned());
    }
    let parameters = Value::String(parameters.to_string());
    settings.push(("nemochonk.params_json".to_owned(), parameters));
}
