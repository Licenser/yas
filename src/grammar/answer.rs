//! The grammar of an answer, from what its request demands.

use super::{Grammar, GrammarError, literal, value_of};
use crate::openai::{ChatCompletionRequest, ResponseFormat, Warning};
use crate::prompt::form::Form;
use serde_json::{Value, json};
use std::borrow::Cow;

/// The new lines that models write in front of an answer, as after their reasoning.
const LEAD: &str = r"( /\n{1,2}/ )?";
/// Any text.
const ANY: &str = r"/(.|\n)*/";

/// A field of a request that demands a form its answer cannot be held to.
#[derive(Debug, thiserror::Error)]
#[error("`{param}`: {source}")]
pub struct Refused {
    /// The field, by its place in the request.
    pub param: &'static str,
    pub source: GrammarError,
}

/// A schema for the answer, where the request gives it, and whether all of it must hold.
struct Wanted<'r> {
    schema: Cow<'r, Value>,
    param: &'static str,
    strict: bool,
}

impl<'r> Wanted<'r> {
    /// What `format` demands, if anything.
    fn of(format: &'r ResponseFormat) -> Option<Self> {
        let object = || Cow::Owned(json!({"type": "object"}));
        Some(match format {
            ResponseFormat::Text { .. } => return None,
            ResponseFormat::JsonObject { schema, .. } => Self {
                schema: schema.as_ref().map_or_else(object, Cow::Borrowed),
                param: "response_format.schema",
                strict: false,
            },
            ResponseFormat::JsonSchema { json_schema, .. } => Self {
                schema: (json_schema.schema.as_ref()).map_or_else(object, Cow::Borrowed),
                param: "response_format.json_schema.schema",
                strict: json_schema.strict == Some(true),
            },
        })
    }
}

/// Whether `request` demands a form of its answer.
#[must_use]
pub fn is_demanded(request: &ChatCompletionRequest) -> bool {
    !matches!(
        request.response_format,
        None | Some(ResponseFormat::Text { .. })
    )
}

/// The grammar of the answer to `request` by a model that writes in `form`, where it demands one, and what of
/// the demand is not enforced. The answer may be calls of the tools offered in place of what is demanded.
///
/// # Errors
///
/// [`Refused`] when a schema is none, or all of it must hold and cannot be enforced.
pub fn demanded(
    request: &ChatCompletionRequest,
    form: &Form,
) -> Result<Option<(Grammar, Vec<Warning>)>, Refused> {
    let Some(wanted) = request.response_format.as_ref().and_then(Wanted::of) else {
        return Ok(None);
    };
    let param = wanted.param;
    let syntax = form.calls().filter(|_| !request.tools().is_empty());
    let calls = syntax.map_or_else(String::new, |syntax| {
        format!(" | {} {ANY}", literal(syntax.opener()))
    });
    let source = format!("start: {LEAD} ( {}{calls} )", value_of(&wanted.schema));
    let grammar = (form.vocabulary()).and_then(|vocabulary| vocabulary.grammar(source));
    let grammar = grammar.and_then(|grammar| {
        if wanted.strict {
            grammar.strict()
        } else {
            Ok(grammar)
        }
    });
    let grammar = grammar.map_err(|source| Refused { param, source })?;
    let warnings = grammar.unenforced().iter().map(|what| Warning {
        param: param.to_owned(),
        message: format!("yas does not enforce all of it: {what}"),
    });
    let warnings = warnings.collect();
    Ok(Some((grammar, warnings)))
}
