//! The page that shows a trace: one HTML file with its styles and script inline, no fonts and no
//! other files, that can also load any trace JSON file by a file picker or by dropping it.

#[cfg(test)]
mod tests;

use crate::trace::Trace;

const TEMPLATE: &str = include_str!("page.html");

/// Where the template takes the trace.
const SLOT: &str = "__TRACE__";

/// The page, showing `trace` at once where given, else waiting for one to be loaded.
pub fn page(trace: Option<&Trace>) -> Result<String, serde_json::Error> {
    let json = match trace {
        Some(trace) => serde_json::to_string(trace)?,
        None => "null".to_owned(),
    };
    Ok(TEMPLATE.replacen(SLOT, &script_safe(&json), 1))
}

/// `json` made safe to sit in a script element: a `<` can only be in its strings, where `\u003c`
/// reads the same, so nothing in it can close the element.
fn script_safe(json: &str) -> String {
    json.replace('<', "\\u003c")
}
