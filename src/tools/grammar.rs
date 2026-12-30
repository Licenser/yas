//! The grammar of a model's calls, in each syntax yas reads.

#[cfg(test)]
mod tests;

use super::{CALLS, DSML, GIVEN, KEY, STEPS, Syntax, VALUE, referred, takes};
use crate::grammar::{GrammarError, literal, value_of};
use crate::openai::Tool;
use serde_json::{Map, Value, json};
use std::fmt::Write;

/// Any text.
const ANY: &str = r"/(.|\n)*/";

/// What ends a value in Qwen4's calls.
const QWEN_END: &str = "\n</parameter>\n";

/// The tag that ends a text in DeepSeek's calls.
const DEEPSEEK_END: &str = r"/<\/｜DSML｜ ?parameter>/";

/// What of an object's schema declares its fields.
const DECLARES: [&str; 6] = [
    "$defs",
    "additionalProperties",
    "definitions",
    "properties",
    "required",
    "type",
];

/// What of a schema says nothing about its values.
const ANNOTATIONS: [&str; 11] = [
    "$anchor",
    "$comment",
    "$id",
    "$schema",
    "default",
    "deprecated",
    "description",
    "examples",
    "readOnly",
    "title",
    "writeOnly",
];

/// The rule for a call of the tool at `index` in the rules [`Syntax::rules`] writes.
#[must_use]
pub fn rule_of(index: usize) -> String {
    format!("tool_{index}")
}

impl Syntax {
    /// Rules of a grammar for calls of those of `tools` whose places are `called`, a single one if `once`: `calls`
    /// is one block of calls or more with their openers, and `block` what follows the opener of one. The
    /// arguments of a strict tool are those of its schema, any other's are free.
    ///
    /// # Errors
    ///
    /// The place of a strict tool whose schema cannot be enforced in this syntax, and why.
    pub fn rules(
        self,
        tools: &[Tool],
        called: &[usize],
        once: bool,
    ) -> Result<String, (usize, GrammarError)> {
        let mut rules = Rules(String::new());
        for &index in called {
            let tool = &tools[index];
            let arguments = if is_strict(tool) {
                let arguments = match self {
                    Self::Qwen => rules.tagged(
                        index,
                        tool,
                        |name| format!("<parameter={name}>\n"),
                        QWEN_END,
                    ),
                    Self::Glm | Self::Hy => {
                        let tag = |name: &str| format!("{}{name}{}{}", KEY[0], KEY[1], VALUE[0]);
                        rules.tagged(index, tool, tag, VALUE[1])
                    }
                    Self::DeepSeek => rules.deepseek(index, tool),
                    Self::Mistral => Ok(value_of(&object(tool.function.parameters.as_ref()))),
                };
                arguments.map_err(|err| (index, err))?
            } else {
                "free".to_owned()
            };
            let name = &tool.function.name;
            let call = match self {
                Self::Qwen => {
                    let tag = literal(&format!("<function={name}>\n"));
                    format!("{tag} {arguments} \"</function>\"")
                }
                Self::DeepSeek => {
                    let tag = literal(&format!("invoke name=\"{name}\">\n"));
                    format!(r#"open {tag} {arguments} "\n"? close "invoke>""#)
                }
                Self::Mistral => format!("{} {arguments}", literal(&format!("{name}{GIVEN}"))),
                Self::Glm | Self::Hy => format!("{} {arguments}", literal(name)),
            };
            rules.add(&rule_of(index), &call);
        }
        let names: Vec<String> = called.iter().map(|&index| rule_of(index)).collect();
        rules.add("call", &names.join(" | "));
        rules.free(self);
        rules.blocks(self, once);
        Ok(rules.0)
    }
}

/// The rules of a grammar, a line each.
struct Rules(String);

impl Rules {
    fn add(&mut self, name: &str, body: &str) {
        writeln!(self.0, "{name}: {body}").expect("a string takes every line");
    }

    /// The rules `block` and `calls` around the rule `call`.
    fn blocks(&mut self, syntax: Syntax, once: bool) {
        // What stands between two blocks, in syntaxes that write a block a call.
        let between = match syntax {
            Syntax::Qwen => {
                self.add("block", r#""\n" call "\n</tool_call>""#);
                Some(r#""\n""#)
            }
            Syntax::DeepSeek => {
                let calls = if once {
                    r#"call "\n""#
                } else {
                    r#"( call "\n" )+"#
                };
                let block = [" calls", "tool_calls"].map(|name| {
                    let (begin, end) = (format!("{name}>\n"), format!("</{DSML}{name}>"));
                    format!("{} {calls} {}", literal(&begin), literal(&end))
                });
                self.add("block", &block.join(" | "));
                for (name, open) in [("open", "<"), ("close", "</")] {
                    let tag = literal(&format!("{open}{DSML}"));
                    self.add(name, &format!(r#"{tag} " "?"#));
                }
                None
            }
            Syntax::Mistral => {
                self.add("block", "call");
                Some("")
            }
            Syntax::Glm => {
                self.add("block", r#"call "</tool_call>""#);
                Some("")
            }
            Syntax::Hy => {
                let more = if once { "" } else { "+" };
                let end = literal(CALLS[1]);
                let block = format!(r#"( "<tool_call>" call "</tool_call>" ){more} {end}"#);
                self.add("block", &block);
                None
            }
        };
        let opener = literal(syntax.opener());
        let more = between.filter(|_| !once);
        let more = more.map_or_else(String::new, |between| {
            format!(" ( {between} {opener} block )*")
        });
        self.add("calls", &format!("{opener} block{more}"));
    }

    /// The rule `free`, any arguments of a call.
    fn free(&mut self, syntax: Syntax) {
        match syntax {
            Syntax::Qwen => {
                let value = format!("{ANY} {}", literal(QWEN_END));
                self.add("free_value[lazy]", &value);
                self.add("free", r#"( "<parameter=" /[^>\n]+/ ">\n" free_value )*"#);
            }
            Syntax::DeepSeek => {
                self.add("free_value[lazy]", &format!("{ANY} {DEEPSEEK_END}"));
                let name = r#""parameter name=\"" /[^"\n]+/ "\" string=\"""#;
                let written = format!(r#""true\">" free_value | {}"#, deepseek_json(&json!({})));
                self.add("free", &format!(r#"( open {name} ( {written} ) "\n" )*"#));
            }
            Syntax::Mistral => self.add("free", &value_of(&json!({"type": "object"}))),
            Syntax::Glm | Syntax::Hy => {
                self.add("free_value[lazy]", &format!("{ANY} {}", literal(VALUE[1])));
                let (begin, end) = (literal(KEY[0]), literal(&[KEY[1], VALUE[0]].concat()));
                self.add(
                    "free",
                    &format!("( {begin} /[^<>\\n]+/ {end} free_value )*"),
                );
            }
        }
    }

    /// Adds the rules for the arguments of `tool`, at `index`, as Qwen4, GLM and Hy4.1 write them, and gives what they
    /// make together: after the `tag` of its name a text as it is, any other value as JSON, and `end`.
    fn tagged(
        &mut self,
        index: usize,
        tool: &Tool,
        tag: impl Fn(&str) -> String,
        end: &str,
    ) -> Result<String, GrammarError> {
        let end = literal(end);
        let mut arguments = Vec::new();
        for (at, parameter) in parameters(tool)?.into_iter().enumerate() {
            let rule = format!("{}_{at}", rule_of(index));
            if parameter.takes("string") {
                let Texts { mut texts, null } = parameter.texts()?;
                texts.extend(null.then(|| literal("null")));
                let texts = texts.join(" | ");
                self.add(
                    &format!("{rule}_value[lazy]"),
                    &format!("( {texts} ) {end}"),
                );
            } else {
                let value = value_of(&parameter.schema);
                self.add(&format!("{rule}_value"), &format!("{value} {end}"));
            }
            let tag = literal(&tag(parameter.name));
            self.add(&rule, &format!("{tag} {rule}_value"));
            arguments.push(parameter.optional(rule));
        }
        Ok(arguments.join(" "))
    }

    /// [`Self::tagged`] as DeepSeek-V4.1 and V4 write them. A text whose form no pattern here tells is written as
    /// JSON, in which its schema is enforced.
    fn deepseek(&mut self, index: usize, tool: &Tool) -> Result<String, GrammarError> {
        let mut arguments = Vec::new();
        for (at, parameter) in parameters(tool)?.into_iter().enumerate() {
            let rule = format!("{}_{at}", rule_of(index));
            let texts = Some(&parameter).filter(|parameter| parameter.takes("string"));
            let texts = texts.and_then(|parameter| parameter.texts().ok());
            let json = deepseek_json(&parameter.schema);
            let written = if let Some(Texts { texts, .. }) = texts {
                let value = format!("( {} ) {DEEPSEEK_END}", texts.join(" | "));
                self.add(&format!("{rule}_value[lazy]"), &value);
                let others = ["null", "boolean", "integer", "number", "array", "object"];
                let others = others.iter().any(|kind| parameter.takes(kind));
                let others = if others {
                    format!(" | {json}")
                } else {
                    String::new()
                };
                format!(r#""true\">" {rule}_value{others}"#)
            } else {
                json
            };
            let tag = literal(&format!("parameter name=\"{}\" string=\"", parameter.name));
            self.add(&rule, &format!(r#"open {tag} ( {written} ) "\n""#));
            arguments.push(parameter.optional(rule));
        }
        Ok(arguments.join(" "))
    }
}

/// What follows `string="` of a parameter in DeepSeek's calls that is given as JSON, a value of `schema`.
fn deepseek_json(schema: &Value) -> String {
    format!(r#""false\">" {} close "parameter>""#, value_of(schema))
}

/// The schema of a strict function's arguments, where the function gives `parameters`: an object, with no fields but
/// those it declares where it is declared by them alone.
fn object(parameters: Option<&Map<String, Value>>) -> Value {
    let mut schema = parameters.cloned().unwrap_or_default();
    schema.insert("type".into(), "object".into());
    if schema.keys().all(|key| is_plain(key)) {
        (schema.entry("additionalProperties")).or_insert(Value::Bool(false));
    }
    Value::Object(schema)
}

/// Whether the arguments of `tool` must be those of its schema.
#[must_use]
pub fn is_strict(tool: &Tool) -> bool {
    tool.function.strict == Some(true)
}

/// A parameter of a function that writes each in a tag of its own.
struct Parameter<'t> {
    name: &'t str,
    /// Its schema, with the definitions of the function's where it refers to some.
    schema: Value,
    required: bool,
}

/// The texts a parameter takes as they are, as patterns of a grammar.
struct Texts {
    texts: Vec<String>,
    /// Whether it takes a null too.
    null: bool,
}

/// The parameters of `tool` in the order its schema lists them, which is that of a call's arguments.
fn parameters(tool: &Tool) -> Result<Vec<Parameter<'_>>, GrammarError> {
    let Some(root) = &tool.function.parameters else {
        return Ok(Vec::new());
    };
    let unread = root.keys().filter(|key| !is_plain(key));
    let mut unenforced: Vec<String> = unread.map(|key| format!("`{key}`")).collect();
    if (root.get("additionalProperties")).is_some_and(Value::is_object) {
        unenforced.push("`additionalProperties` with a schema".to_owned());
    }
    let properties = root.get("properties").and_then(Value::as_object);
    let required = root.get("required").and_then(Value::as_array);
    let required: Vec<&str> = (required.into_iter().flatten())
        .filter_map(Value::as_str)
        .collect();
    let lacks = |name: &&&str| properties.is_none_or(|properties| !properties.contains_key(**name));
    let lacking = required.iter().filter(lacks);
    unenforced.extend(lacking.map(|name| format!("`required` of {name}, which has no schema")));
    let strays = properties.into_iter().flat_map(Map::values);
    let strays = strays.filter_map(stray);
    unenforced.extend(strays.map(|path| format!("`$ref` to {path}")));
    if !unenforced.is_empty() {
        return Err(GrammarError::Unenforced(unenforced));
    }
    let parameters = properties
        .into_iter()
        .flatten()
        .map(|(name, schema)| Parameter {
            name,
            schema: defined(schema, root),
            required: required.contains(&name.as_str()),
        });
    Ok(parameters.collect())
}

/// `schema` with the definitions of the schema `root` it stands in, where it refers to some.
fn defined(schema: &Value, root: &Map<String, Value>) -> Value {
    let mut schema = schema.clone();
    if schema.to_string().contains("\"$ref\"")
        && let Value::Object(fields) = &mut schema
    {
        for key in ["$defs", "definitions"] {
            if let Some(definitions) = root.get(key) {
                fields.entry(key).or_insert_with(|| definitions.clone());
            }
        }
    }
    schema
}

/// The first reference in `schema` that leads elsewhere than to a definition.
fn stray(schema: &Value) -> Option<&str> {
    let defined = |path: &str| {
        ["#/$defs/", "#/definitions/"]
            .iter()
            .any(|at| path.starts_with(at))
    };
    match schema {
        Value::Object(fields) => (fields.get("$ref").and_then(Value::as_str))
            .filter(|path| !defined(path))
            .or_else(|| fields.values().find_map(stray)),
        Value::Array(items) => items.iter().find_map(stray),
        _ => None,
    }
}

/// Whether `key` of an object's schema declares its fields, or says nothing about them.
fn is_plain(key: &str) -> bool {
    DECLARES.contains(&key) || is_annotation(key)
}

fn is_annotation(key: &str) -> bool {
    ANNOTATIONS.contains(&key)
}

impl Parameter<'_> {
    /// `rule` as a call's arguments hold it, which may leave it out where the parameter is not required.
    fn optional(&self, rule: String) -> String {
        if self.required { rule } else { rule + "?" }
    }

    /// Whether its schema names `kind` among the types of its values.
    fn takes(&self, kind: &str) -> bool {
        let root = self.schema.as_object();
        root.is_some_and(|root| takes(&self.schema, kind, root, &mut { STEPS }))
    }

    /// The texts it takes.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Unenforced`] where its schema asks more of a text than patterns here tell.
    fn texts(&self) -> Result<Texts, GrammarError> {
        let root = self.schema.as_object().ok_or("the schema".to_owned());
        let texts = root.and_then(|root| texts(&self.schema, root, &mut { STEPS }));
        texts.map_err(|what| {
            GrammarError::Unenforced(vec![format!("{what} of the text {}", self.name)])
        })
    }
}

/// The texts that `schema`, within the schema `root`, takes as they are, or what of it no pattern here tells.
fn texts(schema: &Value, root: &Map<String, Value>, steps: &mut usize) -> Result<Texts, String> {
    *steps = steps.checked_sub(1).ok_or("the references")?;
    let told = |key: &str| Err(format!("`{key}`"));
    let empty = Map::new();
    let fields = schema.as_object().unwrap_or(&empty);
    // Its keywords, but for those that tell nothing and the definitions of the whole.
    let keys = fields.keys().map(String::as_str);
    let keys = keys.filter(|key| !is_annotation(key) && !["$defs", "definitions"].contains(key));
    let keys: Vec<&str> = keys.collect();
    let other = |known: &[&str]| keys.iter().find(|key| !known.contains(key));
    if let Some(path) = fields.get("$ref").and_then(Value::as_str) {
        return match (referred(path, root), other(&["$ref"])) {
            (Some(found), None) => texts(found, root, steps),
            (None, _) => told("$ref"),
            (_, Some(key)) => told(key),
        };
    }
    let listed = match (fields.get("const"), fields.get("enum")) {
        (Some(value), None) => Some(vec![value]),
        (None, Some(Value::Array(values))) => Some(values.iter().collect()),
        _ => None,
    };
    if let Some(values) = listed {
        if let Some(key) = other(&["const", "enum", "type"]) {
            return told(key);
        }
        let texts: Vec<String> = (values.iter().filter_map(|value| value.as_str()))
            .map(literal)
            .collect();
        let null = values.iter().any(|value| value.is_null());
        return if texts.len() + usize::from(null) == values.len() {
            let null = null && takes(schema, "null", root, &mut { STEPS });
            Ok(Texts { texts, null })
        } else {
            told("enum")
        };
    }
    for key in ["anyOf", "oneOf"] {
        let Some(Value::Array(options)) = fields.get(key) else {
            continue;
        };
        if let Some(key) = other(&[key]) {
            return told(key);
        }
        let mut all = Texts {
            texts: Vec::new(),
            null: false,
        };
        let (mut taking, mut others) = (0, false);
        for option in options {
            if takes(option, "string", root, &mut { STEPS }) {
                let Texts { texts, null } = texts(option, root, steps)?;
                all.texts.extend(texts);
                all.null |= null;
                taking += 1;
            } else if option.get("type").is_some_and(|kind| kind == "null") {
                all.null = true;
            } else {
                others = true;
            }
        }
        if all.texts.iter().any(|text| text == ANY) {
            // A value of the other options is a text too.
            all.texts = vec![ANY.to_owned()];
            others = false;
        }
        return if others || key == "oneOf" && taking > 1 {
            told(key)
        } else {
            Ok(all)
        };
    }
    // TODO: enforce `pattern` and `format` of texts that are written as they are, by the library's patterns.
    if let Some(key) = other(&["type", "minLength", "maxLength"]) {
        return told(key);
    }
    let length = |key| fields.get(key).and_then(Value::as_u64);
    let text = match (length("minLength"), length("maxLength")) {
        (None | Some(0), None) => ANY.to_owned(),
        (least, most) => {
            let most = most.map_or_else(String::new, |most| most.to_string());
            format!(r"/(.|\n){{{},{most}}}/", least.unwrap_or(0))
        }
    };
    Ok(Texts {
        texts: vec![text],
        null: takes(schema, "null", root, &mut { STEPS }),
    })
}
