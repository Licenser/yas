//! Finds the tool calls a model writes in its answer, in the syntax its chat template taught it.

#[cfg(test)]
pub mod fixture;
pub mod grammar;
#[cfg(test)]
mod tests;

use crate::openai::{Arguments, FunctionCall, Tool};
use serde_json::{Map, Value};
use std::mem;

/// How a model writes its calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Syntax {
    /// `<tool_call>` around `<function=name>` and a `<parameter=name>` a value, as Qwen4 writes.
    Qwen,
    /// `<｜DSML｜ calls>` around an `invoke` a call and a `parameter` a value, as DeepSeek-V4.1
    /// writes, or the same without the spaces and around it `tool_calls`, as V4 does.
    DeepSeek,
    /// `[TOOL_CALLS]name[ARGS]` and the arguments as a JSON object a call, as Mistral 5 writes.
    Mistral,
    /// `<tool_call>` around a name, and an `<arg_key>` and an `<arg_value>` a value, as GLM writes.
    Glm,
    /// `<tool_calls>` around calls that are each as GLM's, as Hy4.1 writes.
    Hy,
}

/// What an answer holds, in the order the model wrote it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Text(String),
    /// Bytes that are no text: the markup of the calls after it, or white space around calls.
    Markup(usize),
    Call(FunctionCall),
}

impl Syntax {
    /// Every syntax there is, one whose blocks hold another's calls before that one.
    pub const ALL: [Self; 5] = [
        Self::Qwen,
        Self::DeepSeek,
        Self::Mistral,
        Self::Hy,
        Self::Glm,
    ];

    /// The texts of the syntax that a vocabulary may hold as tokens of their own.
    #[must_use]
    pub fn marks(self) -> &'static [&'static str] {
        match self {
            Self::Qwen => &["<tool_call>", "</tool_call>"],
            Self::Glm => &[
                "<tool_call>",
                "</tool_call>",
                KEY[0],
                KEY[1],
                VALUE[0],
                VALUE[1],
            ],
            Self::Hy => &CALLS,
            Self::DeepSeek => &[DSML],
            Self::Mistral => &[NAMED, GIVEN],
        }
    }

    /// The text every block of calls starts with.
    #[must_use]
    pub fn opener(self) -> &'static str {
        match self {
            Self::Qwen | Self::Glm => "<tool_call>",
            Self::DeepSeek => "<｜DSML｜",
            Self::Mistral => NAMED,
            Self::Hy => CALLS[0],
        }
    }

    /// The texts a block of calls may end with.
    fn closers(self) -> &'static [&'static str] {
        match self {
            Self::Qwen | Self::Glm => &["</tool_call>"],
            Self::DeepSeek => &[
                "</｜DSML｜ calls>",
                "</｜DSML｜tool_calls>",
                "</｜DSML｜ invoke>",
                "</｜DSML｜invoke>",
            ],
            Self::Mistral => &["}"],
            Self::Hy => &CALLS[1..],
        }
    }

    /// What a model may leave out at the end of its last block of calls.
    fn omitted(self) -> &'static str {
        match self {
            Self::Qwen | Self::Glm => "</tool_call>",
            Self::DeepSeek => "</｜DSML｜ calls>",
            Self::Mistral => "",
            Self::Hy => CALLS[1],
        }
    }

    /// The calls of `block`, when it is a whole block of calls of `tools`.
    fn calls(self, block: &str, tools: &[Tool]) -> Option<Vec<FunctionCall>> {
        match self {
            Self::Qwen => qwen_calls(block, tools),
            Self::DeepSeek => deepseek_calls(block),
            Self::Mistral => Some(vec![mistral_call(block)?]),
            Self::Glm => match glm_call(block, tools)? {
                (call, "") => Some(vec![call]),
                _ => None,
            },
            Self::Hy => hy_calls(block, tools),
        }
    }
}

/// Splits an answer into its text and its calls as the model writes it. White space in front of a
/// call and after the last one belongs to neither; a call that is malformed or cut short is text.
pub struct CallReader<'a> {
    syntax: Syntax,
    tools: &'a [Tool],
    /// Text not passed on yet: what may be in front of a call or its start, then a block.
    held: String,
    /// Where the block in `held` starts, once its opener is whole.
    block: Option<usize>,
    /// Up to where `held` has no closer that ends the block.
    searched: usize,
    /// Whether the answer has held a call.
    called: bool,
}

impl<'a> CallReader<'a> {
    /// A reader of an answer that may call `tools` in `syntax`.
    #[must_use]
    pub fn new(syntax: Syntax, tools: &'a [Tool]) -> Self {
        Self {
            syntax,
            tools,
            held: String::new(),
            block: None,
            searched: 0,
            called: false,
        }
    }

    /// Takes the next piece of the answer, and gives the parts that are settled.
    #[must_use]
    pub fn push(&mut self, piece: &str) -> Vec<Part> {
        self.held.push_str(piece);
        let mut parts = Vec::new();
        self.settle(&mut parts);
        parts
    }

    /// What the answer holds past the opener of its last block of calls, while that block is open.
    #[must_use]
    pub fn opened(&self) -> Option<&str> {
        let start = self.block?;
        Some(&self.held[start + self.syntax.opener().len()..])
    }

    /// The parts held back when the answer ends.
    #[must_use]
    pub fn finish(mut self) -> Vec<Part> {
        let mut parts = Vec::new();
        while let Some(start) = self.block.take() {
            let closed = format!("{}{}", &self.held[start..], self.syntax.omitted());
            if let Some(calls) = self.syntax.calls(&closed, self.tools) {
                parts.push(Part::Markup(self.held.len()));
                parts.extend(calls.into_iter().map(Part::Call));
                return parts;
            }
            let opened = start + self.syntax.opener().len();
            self.pass(opened, &mut parts);
            self.settle(&mut parts);
        }
        if self.called && self.held.trim().is_empty() {
            parts.push(Part::Markup(self.held.len()));
        } else {
            self.pass(self.held.len(), &mut parts);
        }
        parts
    }

    /// Moves what is settled of the held text to `parts`.
    fn settle(&mut self, parts: &mut Vec<Part>) {
        let (opener, closers) = (self.syntax.opener(), self.syntax.closers());
        loop {
            let Some(start) = self.block else {
                let found = self.held.find(opener);
                let before = found.unwrap_or(self.held.len() - begun(&self.held, opener));
                let settled = self.held[..before].trim_end().len();
                self.pass(settled, parts);
                let Some(at) = found else {
                    return;
                };
                self.block = Some(at - settled);
                self.searched = at - settled + opener.len();
                continue;
            };
            let ends = |closer: &&str| {
                let at = self.held[self.searched..].find(closer)?;
                Some(self.searched + at + closer.len())
            };
            let Some(end) = closers.iter().filter_map(ends).min() else {
                let longest = closers.iter().map(|closer| closer.len()).max();
                let tail = self.held.len().saturating_sub(longest.unwrap_or(0));
                self.searched = self.searched.max(self.held.floor_char_boundary(tail));
                return;
            };
            self.searched = end;
            if let Some(calls) = self.syntax.calls(&self.held[start..end], self.tools) {
                parts.push(Part::Markup(end));
                parts.extend(calls.into_iter().map(Part::Call));
                self.held.drain(..end);
                self.block = None;
                self.called = true;
            }
        }
    }

    /// Passes the first `length` bytes of the held text on as text.
    fn pass(&mut self, length: usize, parts: &mut Vec<Part>) {
        let rest = self.held.split_off(length);
        let text = mem::replace(&mut self.held, rest);
        if !text.is_empty() {
            parts.push(Part::Text(text));
        }
    }
}

/// How many bytes at the end of `text` may be the start of `mark`.
fn begun(text: &str, mark: &str) -> usize {
    (mark.char_indices().rev())
        .map(|(length, _)| length)
        .find(|&length| text.ends_with(&mark[..length]))
        .unwrap_or(0)
}

/// The calls of a `<tool_call>` block, their values read by the schemas of `tools`.
fn qwen_calls(block: &str, tools: &[Tool]) -> Option<Vec<FunctionCall>> {
    const END: &str = "</parameter>";
    let mut calls = Vec::new();
    let mut rest = block.strip_prefix("<tool_call>")?.trim_start();
    while rest != "</tool_call>" {
        let (name, body) = rest.strip_prefix("<function=")?.split_once('>')?;
        let schema = parameters(tools, name);
        let mut arguments = Map::new();
        rest = body.trim_start();
        while !rest.starts_with("</function>") {
            let (key, body) = rest.strip_prefix("<parameter=")?.split_once('>')?;
            // A value may hold the closing tag; its own has a tag of the call after it.
            let (end, after) = body.match_indices(END).find_map(|(at, tag)| {
                let after = body[at + tag.len()..].trim_start();
                let tagged = ["<parameter=", "</function>"];
                (tagged.iter().any(|tag| after.starts_with(tag))).then_some((at, after))
            })?;
            let written = &body[..end];
            let written = written.strip_prefix('\n').unwrap_or(written);
            let written = written.strip_suffix('\n').unwrap_or(written);
            arguments.insert(key.to_owned(), untyped_value(written, key, schema));
            rest = after;
        }
        calls.push(FunctionCall {
            name: name.to_owned(),
            arguments: Arguments(arguments),
        });
        rest = rest.strip_prefix("</function>")?.trim_start();
    }
    (!calls.is_empty()).then_some(calls)
}

/// The parameters of the function `name` of `tools`, where it declares them.
fn parameters<'t>(tools: &'t [Tool], name: &str) -> Option<&'t Map<String, Value>> {
    let tool = tools.iter().find(|tool| tool.function.name == name)?;
    tool.function.parameters.as_ref()
}

/// The value `written` for the parameter `key` of a function whose parameters are `schema`: the
/// text itself where the parameter takes one, else the JSON or Python literal it is.
fn untyped_value(written: &str, key: &str, schema: Option<&Map<String, Value>>) -> Value {
    let parameter = schema.and_then(|root| Some((root, root.get("properties")?.get(key)?)));
    let allows = |kind| {
        let mut steps = STEPS;
        parameter.is_some_and(|(root, parameter)| takes(parameter, kind, root, &mut steps))
    };
    let literal = match written.trim() {
        "True" => Some(Value::Bool(true)),
        "False" => Some(Value::Bool(false)),
        "None" => Some(Value::Null),
        json => serde_json::from_str(json).ok(),
    };
    match literal {
        Some(Value::Null) if allows("null") => Value::Null,
        Some(literal) if !allows("string") => literal,
        _ => Value::String(written.to_owned()),
    }
}

/// How many schemas a look at one parameter reads at most, as references may lead in circles.
const STEPS: usize = 256;

/// Whether `schema`, within the schema `root`, names `kind` among the types of its values.
fn takes(schema: &Value, kind: &str, root: &Map<String, Value>, steps: &mut usize) -> bool {
    let Some(left) = steps.checked_sub(1) else {
        return false;
    };
    *steps = left;
    let is_kind = |value: &Value| match value {
        Value::String(_) => kind == "string",
        Value::Null => kind == "null",
        _ => false,
    };
    if let Some(path) = schema.get("$ref").and_then(Value::as_str) {
        return referred(path, root).is_some_and(|target| takes(target, kind, root, steps));
    }
    match schema.get("type") {
        Some(Value::String(name)) => return name == kind,
        Some(Value::Array(names)) => return names.iter().any(|name| name == kind),
        _ => {}
    }
    let list = |key| {
        schema
            .get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
    };
    schema.get("const").is_some_and(is_kind)
        || list("enum").any(is_kind)
        || (["anyOf", "oneOf", "allOf"].into_iter().flat_map(list))
            .any(|one| takes(one, kind, root, steps))
}

/// The schema that the reference `path` names within the schema `root`.
fn referred<'s>(path: &str, root: &'s Map<String, Value>) -> Option<&'s Value> {
    let mut names = path.trim_start_matches("#/").split('/');
    let first = names.next().and_then(|name| root.get(name))?;
    names.try_fold(first, |at, name| at.get(name))
}

/// The token in each tag of DeepSeek-V4.1's calls.
const DSML: &str = "｜DSML｜";

/// What follows the tag that `open`, `<` or `</`, and `name` make with that token, at the start of
/// `text`.
fn after_tag<'t>(text: &'t str, open: &str, name: &str) -> Option<&'t str> {
    let tag = text.strip_prefix(open)?.strip_prefix(DSML)?;
    tag.strip_prefix(' ').unwrap_or(tag).strip_prefix(name)
}

/// The calls of a `calls` block, or the call of an `invoke` outside one.
fn deepseek_calls(block: &str) -> Option<Vec<FunctionCall>> {
    let opened = ["calls>", "tool_calls>"]
        .into_iter()
        .find_map(|name| Some((name, after_tag(block, "<", name)?)));
    let mut rest = opened.map_or(block, |(_, rest)| rest).trim_start();
    let mut calls = Vec::new();
    loop {
        let ended = match opened {
            Some((name, _)) => after_tag(rest, "</", name),
            None => Some(rest),
        };
        if ended == Some("") {
            return (!calls.is_empty()).then_some(calls);
        }
        let (name, body) = after_tag(rest, "<", "invoke name=\"")?.split_once("\">")?;
        let mut arguments = Map::new();
        rest = body.trim_start();
        while let Some(parameter) = after_tag(rest, "<", "parameter name=\"") {
            let (key, parameter) = parameter.split_once("\" string=\"")?;
            let (string, body) = parameter.split_once("\">")?;
            let (end, after) = body.match_indices("</").find_map(|(at, _)| {
                Some((at, after_tag(&body[at..], "</", "parameter>")?.trim_start()))
            })?;
            let written = &body[..end];
            let json = (string == "false").then(|| serde_json::from_str(written).ok());
            let value = json.flatten();
            let value = value.unwrap_or_else(|| Value::String(written.to_owned()));
            arguments.insert(key.to_owned(), value);
            rest = after;
        }
        calls.push(FunctionCall {
            name: name.to_owned(),
            arguments: Arguments(arguments),
        });
        rest = after_tag(rest, "</", "invoke>")?.trim_start();
    }
}

/// The tokens in front of the name of Mistral 5's calls and of their arguments.
const NAMED: &str = "[TOOL_CALLS]";
const GIVEN: &str = "[ARGS]";

/// The call of `block`, when its arguments are a whole JSON object.
fn mistral_call(block: &str) -> Option<FunctionCall> {
    let (name, written) = block.strip_prefix(NAMED)?.split_once(GIVEN)?;
    let named = |name: &&str| !name.is_empty() && !name.contains([' ', '\n', '[']);
    Some(FunctionCall {
        name: Some(name.trim()).filter(named)?.to_owned(),
        arguments: Arguments(serde_json::from_str(written).ok()?),
    })
}

/// The tokens around the name of an argument in GLM's calls, and those around its value.
const KEY: [&str; 2] = ["<arg_key>", "</arg_key>"];
const VALUE: [&str; 2] = ["<arg_value>", "</arg_value>"];

/// The call that `text` begins with in GLM's `<tool_call>`, its values read by the schemas of `tools`, and what follows it.
fn glm_call<'t>(text: &'t str, tools: &[Tool]) -> Option<(FunctionCall, &'t str)> {
    const END: &str = "</tool_call>";
    let body = text.strip_prefix("<tool_call>")?;
    let named = [KEY[0], END]
        .iter()
        .filter_map(|mark| body.find(mark))
        .min();
    let (name, mut rest) = body.split_at(named?);
    let name = name.trim();
    if name.is_empty() || name.contains(|c: char| c.is_whitespace() || "<>{}".contains(c)) {
        return None;
    }
    let schema = parameters(tools, name);
    let mut arguments = Map::new();
    let after = loop {
        if let Some(after) = rest.strip_prefix(END) {
            break after;
        }
        let (key, body) = rest.strip_prefix(KEY[0])?.split_once(KEY[1])?;
        let body = body.trim_start().strip_prefix(VALUE[0])?;
        // A value may hold the closing tag; its own has a tag of the call after it.
        let (end, after) = body.match_indices(VALUE[1]).find_map(|(at, tag)| {
            let after = body[at + tag.len()..].trim_start();
            let tagged = after.starts_with(KEY[0]) || after.starts_with(END);
            tagged.then_some((at, after))
        })?;
        let key = key.trim();
        arguments.insert(key.to_owned(), untyped_value(&body[..end], key, schema));
        rest = after;
    };
    let call = FunctionCall {
        name: name.to_owned(),
        arguments: Arguments(arguments),
    };
    Some((call, after))
}

/// The tokens around Hy4.1's calls.
const CALLS: [&str; 2] = ["<tool_calls>", "</tool_calls>"];

/// The calls of a `<tool_calls>` block, at least one, each written as GLM's.
fn hy_calls(block: &str, tools: &[Tool]) -> Option<Vec<FunctionCall>> {
    let mut rest = block.strip_prefix(CALLS[0])?.trim_start();
    let mut calls = Vec::new();
    while rest != CALLS[1] {
        let (call, after) = glm_call(rest, tools)?;
        calls.push(call);
        rest = after.trim_start();
    }
    (!calls.is_empty()).then_some(calls)
}
