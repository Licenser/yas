//! What an answer is held to, from what its request demands: the form it asks for, and the tools it has called.

#[cfg(test)]
mod tests;

use super::{Grammar, GrammarError, value_of};
use crate::openai::{ChatCompletionRequest, ResponseFormat, ToolChoice, Warning};
use crate::prompt::form::Form;
use crate::sampler::Allowed;
use crate::tokens::TokenId;
use crate::tools::grammar::{is_strict, rule_of};
use serde_json::{Value, json};
use std::borrow::Cow;

/// The new lines that models write in front of an answer, as after their reasoning.
const LEAD: &str = r"( /\n{1,2}/ )?";

/// Why a request that demands a form of its answer is refused.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    /// The schema at this place in the request is none, or all of it must hold and cannot be enforced.
    #[error("`{param}`: {source}")]
    Schema { param: String, source: GrammarError },
    #[error("`tool_choice` demands a call, and the request offers no tools")]
    NoTools,
    #[error("`tool_choice` names the function {0}, which the request does not offer")]
    NoSuchTool(String),
    #[error("`tool_choice` demands a call, and yas does not read how this model writes calls")]
    NoSyntax,
}

/// What an answer is held to past its reasoning.
#[derive(Debug)]
pub enum Constraint {
    /// All of it, which ends as the grammar does.
    Whole(Grammar),
    /// Its calls, where the text around them is free.
    Calls {
        /// What follows the opener of a block of calls.
        block: Grammar,
        /// That of the block the answer is in.
        within: Option<Grammar>,
        /// Whether the answer is in a block.
        open: bool,
    },
}

impl Constraint {
    /// The tokens that may follow, and `also` that one; nothing where every token may.
    ///
    /// # Errors
    ///
    /// As [`Grammar::allowed`].
    pub fn allowed(&mut self, also: Option<TokenId>) -> Result<Option<Allowed<'_>>, GrammarError> {
        let grammar = self.grammar();
        grammar.map(|grammar| grammar.allowed(also)).transpose()
    }

    /// The grammar of what the answer is in; none where every token may follow.
    pub fn grammar(&mut self) -> Option<&mut Grammar> {
        match self {
            Self::Whole(grammar) => Some(grammar),
            Self::Calls { within, .. } => within.as_mut(),
        }
    }

    /// Goes on with `token`, and says whether the answer ends with it. After it the answer holds `opened` past
    /// the opener of a block of calls, where it is in one.
    ///
    /// # Errors
    ///
    /// As [`Grammar::take`].
    pub fn take(&mut self, token: TokenId, opened: Option<&str>) -> Result<bool, GrammarError> {
        match self {
            Self::Whole(grammar) => {
                grammar.take(token)?;
                Ok(grammar.is_over())
            }
            Self::Calls {
                block,
                within,
                open,
            } => {
                if let Some(grammar) = within {
                    grammar.take(token)?;
                } else if let Some(begun) = opened.filter(|_| !*open) {
                    // A vocabulary without the opener as a token may join it to what is no call.
                    let mut grammar = block.clone();
                    *within = grammar.take_text(begun).then_some(grammar);
                }
                *open = opened.is_some();
                if !*open || within.as_ref().is_some_and(Grammar::is_over) {
                    *within = None;
                }
                Ok(false)
            }
        }
    }

    /// Whether the answer lacks what is demanded where it ends in its reasoning.
    #[must_use]
    pub fn is_whole(&self) -> bool {
        matches!(self, Self::Whole(_))
    }
}

/// A schema that the answer or a call follows.
struct Schema {
    /// Where the request gives it.
    param: String,
    /// Whether all of it must hold.
    strict: bool,
    /// The grammar's expression for a value of it.
    value: String,
}

impl Schema {
    /// What `format` demands, if anything.
    fn of(format: &ResponseFormat) -> Option<Self> {
        let (schema, param, strict) = match format {
            ResponseFormat::Text { .. } => return None,
            ResponseFormat::JsonObject { schema, .. } => (schema, "response_format.schema", false),
            ResponseFormat::JsonSchema { json_schema, .. } => (
                &json_schema.schema,
                "response_format.json_schema.schema",
                json_schema.strict == Some(true),
            ),
        };
        let object = || Cow::Owned(json!({"type": "object"}));
        let schema: Cow<'_, Value> = schema.as_ref().map_or_else(object, Cow::Borrowed);
        Some(Self {
            param: param.to_owned(),
            strict,
            value: value_of(&schema),
        })
    }

    /// That of the tool at `index`, whose rule the grammar has.
    fn of_tool(index: usize) -> Self {
        Self {
            param: format!("tools[{index}].function.parameters"),
            strict: true,
            value: rule_of(index),
        }
    }

    fn refused(&self, source: GrammarError) -> Refused {
        Refused::Schema {
            param: self.param.clone(),
            source,
        }
    }
}

/// Whether `request` demands anything of its answer.
#[must_use]
pub fn is_demanded(request: &ChatCompletionRequest) -> bool {
    let format = request.response_format.as_ref();
    format.is_some_and(|format| !matches!(format, ResponseFormat::Text { .. }))
        || matches!(
            request.tool_choice,
            Some(ToolChoice::Required | ToolChoice::Function(_))
        )
        || request.tools().iter().any(is_strict)
}

/// What the answer to `request` by a model that writes in `form` is held to, where the request demands
/// something, and what of the demand is not enforced: calls alone where it forces one, else a value of the
/// format or calls in its place, else text around calls that follow the schemas of strict tools.
///
/// # Errors
///
/// [`Refused`] when the request demands what cannot be had.
pub fn demanded(
    request: &ChatCompletionRequest,
    form: &Form,
) -> Result<(Option<Constraint>, Vec<Warning>), Refused> {
    let mut warnings = Vec::new();
    if !is_demanded(request) {
        return Ok((None, warnings));
    }
    let tools = request.tools();
    let (called, once, forced): (Vec<usize>, _, _) = match &request.tool_choice {
        Some(ToolChoice::Function(name)) => {
            let named = tools.iter().position(|tool| tool.function.name == *name);
            let named = named.ok_or_else(|| Refused::NoSuchTool(name.clone()))?;
            (vec![named], true, true)
        }
        Some(ToolChoice::Required) if tools.is_empty() => return Err(Refused::NoTools),
        Some(ToolChoice::Required) => ((0..tools.len()).collect(), false, true),
        Some(ToolChoice::Auto | ToolChoice::None) | None => {
            ((0..tools.len()).collect(), false, false)
        }
    };
    let strict = called.iter().filter(|&&index| is_strict(&tools[index]));
    let mut schemas: Vec<Schema> = strict.map(|&index| Schema::of_tool(index)).collect();
    let syntax = form.calls().filter(|_| !called.is_empty());
    let rules = syntax.map(|syntax| syntax.rules(tools, &called, once));
    let rules = (rules.transpose())
        .map_err(|(index, err)| Schema::of_tool(index).refused(err))?
        .unwrap_or_default();
    if syntax.is_none() {
        if forced {
            return Err(Refused::NoSyntax);
        }
        warnings.extend(schemas.drain(..).map(|schema| Warning {
            param: schema.param,
            message: "yas does not read how this model writes calls".into(),
        }));
    }
    let format = request.response_format.as_ref().and_then(Schema::of);
    let format = format.filter(|_| !forced);
    let start = match &format {
        _ if forced => format!("{LEAD} calls"),
        Some(Schema { value, .. }) if rules.is_empty() => format!("{LEAD} {value}"),
        Some(Schema { value, .. }) => format!("{LEAD} ( {value} | calls )"),
        None if rules.is_empty() => return Ok((None, warnings)),
        None => "block".to_owned(),
    };
    let whole = forced || format.is_some();

    let vocabulary = form.vocabulary();
    let read = |start: &str| {
        let source = format!("start: {start}\n{rules}");
        (vocabulary.clone()).and_then(|vocabulary| vocabulary.grammar(source))
    };
    schemas.extend(format);
    let grammar = read(&start);
    if (grammar.as_ref()).map_or(true, |grammar| !grammar.unenforced().is_empty()) {
        // Each schema alone tells whose fault it is.
        for schema in &schemas {
            let alone = read(&schema.value).map_err(|err| schema.refused(err))?;
            if schema.strict {
                alone.strict().map_err(|err| schema.refused(err))?;
            } else {
                warnings.extend(alone.unenforced().iter().map(|what| Warning {
                    param: schema.param.clone(),
                    message: format!("yas does not enforce all of it: {what}"),
                }));
            }
        }
    }
    let grammar = grammar.map_err(|source| Refused::Schema {
        param: "tools".to_owned(),
        source,
    })?;
    let held = if whole {
        Constraint::Whole(grammar)
    } else {
        Constraint::Calls {
            block: grammar,
            within: None,
            open: false,
        }
    };
    Ok((Some(held), warnings))
}
