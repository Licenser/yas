//! Renders a conversation into prompt text with a model's Jinja chat template, as Hugging Face's
//! `apply_chat_template` does.

use crate::openai::{Content, Level, Message, Reasoning, ReasoningEffort, Thinking, Tool};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, Value};
use minijinja::{Environment, Error, ErrorKind, context};
use serde::Serialize;
use serde_json::ser::{Formatter, PrettyFormatter, Serializer};
use serde_json::{Value as Json, json};
use std::{io, iter};

const NAME: &str = "chat";

/// Qwen's chat template for Qwen4 with `\n` for its line ends, under Qwen's Apache-2.0 licence in
/// `third_party/qwen/LICENSE`.
pub(crate) const QWEN4: &str = include_str!("chat/qwen4.jinja");

/// A chat template for Mistral 5, which writes what Mistral's own encoder does.
pub(crate) const MISTRAL5: &str = include_str!("chat/mistral5.jinja");

/// Why a chat template could not be read or rendered.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct TemplateError(#[from] Error);

/// What some templates take as the `reasoning_effort` that turns thinking off, in place of `enable_thinking`.
const NO_THINK: &str = "no_think";

/// What a prompt asks of the answer it leads to.
#[derive(Clone, Copy, Debug, Default)]
pub struct Asked<'a> {
    pub reasoning: Reasoning,
    /// The JSON schema the answer follows.
    pub schema: Option<&'a Json>,
}

impl<T: Into<Reasoning>> From<T> for Asked<'_> {
    fn from(reasoning: T) -> Self {
        Self {
            reasoning: reasoning.into(),
            schema: None,
        }
    }
}

/// Where a chat template reads the schema of the answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// In the variable `response_format`, written as in OpenAI's requests.
    Variable,
    /// In the field `response_format` of the system message that leads the conversation.
    Message,
}

/// A compiled chat template, with the model's sequence tokens.
pub struct ChatTemplate {
    env: Environment<'static>,
    /// The `reasoning_effort` that turns thinking off, where `enable_thinking` does not.
    off: Option<&'static str>,
    /// Where it reads the schema of the answer, if it does.
    place: Option<Place>,
}

impl ChatTemplate {
    /// Compiles `source` in the environment transformers gives chat templates.
    ///
    /// # Errors
    ///
    /// [`TemplateError`] when the source is not a valid template.
    pub fn new(source: String, bos_token: &str, eos_token: &str) -> Result<Self, TemplateError> {
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_global("bos_token", bos_token);
        env.add_global("eos_token", eos_token);
        let named = source.contains(NO_THINK);
        env.add_template_owned(NAME, with_generation_as_if(source))?;
        let mut template = Self {
            env,
            off: None,
            place: None,
        };
        if named && !template.turns_off() {
            template.off = Some(NO_THINK);
        }
        template.place = template.reads_schema();
        Ok(template)
    }

    /// Where the template reads the schema of the answer: the first place from which one gets into the prompt.
    fn reads_schema(&self) -> Option<Place> {
        const PROBE: &str = "yas-probe-schema";
        let schema = json!({"const": PROBE});
        let asked = Asked {
            schema: Some(&schema),
            ..Asked::default()
        };
        [Place::Variable, Place::Message]
            .into_iter()
            .find(|&place| {
                let prompt = self.render_with(&[greeting()], &[], true, asked, Some(place));
                prompt.is_ok_and(|prompt| prompt.contains(PROBE))
            })
    }

    /// The prompt for `messages` and the `tools` the model may call, ending with the start of the
    /// assistant's reply when `add_generation_prompt` is set, which opens with its reasoning when
    /// `asked` has thinking on. The template sees only what is asked for and decides the rest, the
    /// schema only where it reads one, and of an effort it refuses the next one it takes, as
    /// templates differ in those they know.
    ///
    /// # Errors
    ///
    /// [`TemplateError`] when rendering fails, or the template raises an exception.
    pub fn render<'a>(
        &self,
        messages: &[Message],
        tools: &[Tool],
        add_generation_prompt: bool,
        asked: impl Into<Asked<'a>>,
    ) -> Result<String, TemplateError> {
        let Asked { reasoning, schema } = asked.into();
        let Reasoning { thinking, effort } = reasoning;
        let render = |effort| {
            let reasoning = Reasoning { thinking, effort };
            let asked = Asked { reasoning, schema };
            self.render_with(messages, tools, add_generation_prompt, asked, self.place)
        };
        let refused = match render(effort) {
            Ok(prompt) => return Ok(prompt),
            Err(refused) => refused,
        };
        let instead = effort.into_iter().flat_map(ReasoningEffort::instead);
        (instead.map(Some).chain(effort.map(|_| None)))
            .find_map(|effort| render(effort).ok())
            .ok_or_else(|| refused.into())
    }

    /// The reasoning efforts the template words differently, from the least up, each under the
    /// plainest of its names, with those it words alike and those it stands in for; none where they
    /// all read the same.
    #[must_use]
    pub fn levels(&self) -> Vec<Level> {
        let messages = [greeting()];
        let mut prompts = Vec::new();
        let mut levels: Vec<Level> = Vec::new();
        let mut refused = Vec::new();
        for effort in ReasoningEffort::PLAINEST {
            let Ok(prompt) = self.render_with(&messages, &[], true, effort.into(), None) else {
                refused.push(effort);
                continue;
            };
            if let Some(alike) = prompts.iter().position(|other| *other == prompt) {
                levels[alike].reads.push(effort);
            } else {
                prompts.push(prompt);
                let reads = vec![effort];
                levels.push(Level { effort, reads });
            }
        }
        if levels.len() < 2 {
            return Vec::new();
        }
        for effort in refused {
            let taken = |other: ReasoningEffort| {
                levels.iter().position(|level| level.reads.contains(&other))
            };
            if let Some(at) = effort.instead().find_map(taken) {
                levels[at].reads.push(effort);
            }
        }
        levels.sort_unstable_by_key(|level| level.effort);
        levels
    }

    /// Whether a request can turn the model's thinking off: some templates write the same prompt
    /// either way.
    #[must_use]
    pub fn turns_off(&self) -> bool {
        self.greeted(Thinking::Off) != self.greeted(Thinking::On)
    }

    /// The effort that asks for what the template does where nothing is asked: one of its
    /// [`Self::levels`], else no thinking or any where it [turns thinking off](Self::turns_off), or
    /// nothing where it is none of these.
    #[must_use]
    pub fn own_effort(&self) -> Option<ReasoningEffort> {
        let own = self.greeted(Reasoning::default())?;
        let switched = [ReasoningEffort::None, ReasoningEffort::High];
        (self.levels().iter().map(|level| level.effort))
            .chain(switched.into_iter().filter(|_| self.turns_off()))
            .find(|&effort| self.greeted(effort).as_ref() == Some(&own))
    }

    /// The prompt for a [`greeting`] alone, unless the template refuses it.
    fn greeted(&self, reasoning: impl Into<Reasoning>) -> Option<String> {
        self.render(&[greeting()], &[], true, reasoning).ok()
    }

    /// The prompt as [`Self::render`] gives it with the schema at `place`, or the template's refusal of the effort.
    fn render_with(
        &self,
        messages: &[Message],
        tools: &[Tool],
        add_generation_prompt: bool,
        Asked { reasoning, schema }: Asked<'_>,
        place: Option<Place>,
    ) -> Result<String, Error> {
        let Reasoning { thinking, effort } = reasoning;
        let off = self.off.filter(|_| thinking == Some(Thinking::Off));
        let effort = effort.map(|effort| Value::from(Serde(effort)));
        let schema_at = |at| schema.filter(|_| place == Some(at));
        let format = schema_at(Place::Variable).map(|schema| {
            let json_schema = context! { schema => Serde(schema) };
            context! { type => "json_schema", json_schema }
        });
        let messages = match schema_at(Place::Message) {
            Some(schema) => led_by(schema, messages),
            None => Value::from(Serde(messages)),
        };
        self.env.get_template(NAME)?.render(context! {
            messages,
            tools => (!tools.is_empty()).then(|| Value::from(Serde(tools))),
            documents => (),
            add_generation_prompt,
            enable_thinking => thinking.map_or(Value::UNDEFINED, |t| (t == Thinking::On).into()),
            reasoning_effort => off.map(Value::from).or(effort).unwrap_or(Value::UNDEFINED),
            response_format => format.unwrap_or(Value::UNDEFINED),
        })
    }
}

/// `messages` with `schema` in the system message that leads them, an empty one where none does.
fn led_by(schema: &Json, messages: &[Message]) -> Value {
    #[derive(Serialize)]
    struct Leading<'a> {
        #[serde(flatten)]
        message: &'a Message,
        response_format: &'a Json,
    }
    let empty = Message::System {
        content: Content::Text(String::new()),
        name: None,
    };
    let (message, rest) = match messages {
        [first @ Message::System { .. }, rest @ ..] => (first, rest),
        all => (&empty, all),
    };
    let leading = Leading {
        message,
        response_format: schema,
    };
    let rest = rest.iter().map(|message| Value::from(Serde(message)));
    iter::once(Value::from(Serde(leading)))
        .chain(rest)
        .collect()
}

/// A conversation's first message, to see how a template words a prompt.
fn greeting() -> Message {
    Message::User {
        name: None,
        content: Content::Text("Hi".into()),
    }
}

/// `source` with transformers' `generation` block tags as `if true` and `endif`, which render the
/// block's body in place and keep the tags' whitespace control.
fn with_generation_as_if(source: String) -> String {
    if !source.contains("generation") {
        return source;
    }
    let mut out = String::with_capacity(source.len());
    let mut rest = source.as_str();
    while let Some(at) = rest.find("{%") {
        let (before, tag) = rest.split_at(at);
        out.push_str(before);
        let open = 2 + usize::from(tag[2..].starts_with(['-', '+']));
        let name_at = open + (tag[open..].len() - tag[open..].trim_start().len());
        let name = &tag[name_at..];
        let word = name.find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        let replaced = match word.map(|end| &name[..end]) {
            Some("generation") => Some(("generation", "if true")),
            Some("endgeneration") => Some(("endgeneration", "endif")),
            _ => None,
        };
        let closes = |after: &str| {
            after
                .trim_start()
                .trim_start_matches(['-', '+'])
                .starts_with("%}")
        };
        match replaced {
            Some((word, with)) if closes(&name[word.len()..]) => {
                out.push_str(&tag[..name_at]);
                out.push_str(with);
                rest = &name[word.len()..];
            }
            _ => {
                out.push_str("{%");
                rest = &tag[2..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Python's `json.dumps(value, ensure_ascii=ensure_ascii, indent=indent)`, `ensure_ascii` false by default: transformers' `tojson`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "minijinja passes keyword arguments by value"
)]
fn tojson(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let json = match indent {
        Some(width) => written(value, PrettyFormatter::with_indent(&vec![b' '; width])),
        None => written(value, PythonFormatter),
    }?;
    Ok(Value::from(if ensure_ascii == Some(true) {
        in_ascii(&json)
    } else {
        json
    }))
}

/// `json` with each character past `~` , which only its strings have, as UTF-16 escapes.
fn in_ascii(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    for char in json.chars() {
        if char > '~' {
            let mut units = [0; 2];
            let units = char.encode_utf16(&mut units).iter();
            out.extend(units.map(|unit| format!("\\u{unit:04x}")));
        } else {
            out.push(char);
        }
    }
    out
}

/// `value` as JSON text in `formatter`'s layout.
fn written(value: &Value, formatter: impl Formatter) -> Result<String, Error> {
    let failed =
        |e: &dyn std::fmt::Display| Error::new(ErrorKind::BadSerialization, format!("tojson: {e}"));
    let mut json = Serializer::with_formatter(Vec::new(), formatter);
    value.serialize(&mut json).map_err(|e| failed(&e))?;
    String::from_utf8(json.into_inner()).map_err(|e| failed(&e))
}

/// Ends rendering with the template's message, as transformers' `raise_exception` does.
fn raise_exception(message: &str) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message.to_owned()))
}

/// Writes JSON with Python's default separators, `, ` and `: `.
struct PythonFormatter;

impl Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first { Ok(()) } else { out.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first { Ok(()) } else { out.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}

#[cfg(test)]
mod tests;
