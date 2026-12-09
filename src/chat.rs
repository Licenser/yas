//! Renders a conversation into prompt text with a model's Jinja chat template, as Hugging Face's
//! `apply_chat_template` does.

use crate::openai::Message;
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, Value};
use minijinja::{Environment, Error, ErrorKind, context};
use serde::Serialize;
use serde_json::ser::{Formatter, PrettyFormatter, Serializer};
use std::io;

const NAME: &str = "chat";

/// Why a chat template could not be read or rendered.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct TemplateError(#[from] Error);

/// A compiled chat template, with the model's sequence tokens.
pub struct ChatTemplate {
    env: Environment<'static>,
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
        env.add_template_owned(NAME, source)?;
        Ok(Self { env })
    }

    /// The prompt for `messages`, ending with the start of the assistant's reply when
    /// `add_generation_prompt` is set.
    ///
    /// # Errors
    ///
    /// [`TemplateError`] when rendering fails, or the template raises an exception.
    pub fn render(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
    ) -> Result<String, TemplateError> {
        let template = self.env.get_template(NAME)?;
        Ok(template.render(context! {
            messages => Serde(messages),
            tools => (),
            documents => (),
            add_generation_prompt,
        })?)
    }
}

/// Python's `json.dumps(value, ensure_ascii=False, indent=indent)`, transformers' `tojson`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "minijinja passes keyword arguments by value"
)]
fn tojson(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    match indent {
        Some(width) => written(value, PrettyFormatter::with_indent(&vec![b' '; width])),
        None => written(value, PythonFormatter),
    }
}

/// `value` as JSON text in `formatter`'s layout.
fn written(value: &Value, formatter: impl Formatter) -> Result<Value, Error> {
    let failed =
        |e: &dyn std::fmt::Display| Error::new(ErrorKind::BadSerialization, format!("tojson: {e}"));
    let mut json = Serializer::with_formatter(Vec::new(), formatter);
    value.serialize(&mut json).map_err(|e| failed(&e))?;
    String::from_utf8(json.into_inner())
        .map(Value::from)
        .map_err(|e| failed(&e))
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
