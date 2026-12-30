//! What a model's answers look like, read from what its chat template writes.

#[cfg(test)]
mod tests;

use super::{PROBES, answers, asks};
use crate::chat::ChatTemplate;
use crate::grammar::{GrammarError, Vocabulary};
use crate::openai::{
    Arguments, Content, Function, FunctionCall, Message, Thinking, Tool, ToolCall, ToolCallId,
};
use crate::payoff::Phase;
use crate::tokenizer::{REASONING, Tokenizer};
use crate::tokens::{Position, TokenId};
use crate::tools::{CallReader, Part, Syntax};
use serde_json::{Map, Value, json};
use std::fmt;
use std::sync::{Arc, OnceLock};

/// The reasoning a template is probed with.
const REASONED: &str = "yas-probe-reasoned";
/// The name of the tool a template is probed with, of its parameter, and that one's value.
const CALL: [&str; 3] = ["yas_probe", "probe", "yas-probe-argument"];

/// How a model writes its answers.
pub struct Form {
    tokenizer: Arc<Tokenizer>,
    /// How it calls tools, when that is a syntax yas reads.
    calls: Option<Syntax>,
    /// The tokens around its reasoning, when each mark is one.
    reasoning: Option<Marks>,
    /// The tokens every answer's turn opens with, from a control token on.
    opening: Vec<TokenId>,
    /// The tokens that end an answer.
    ends: Vec<TokenId>,
    /// The vocabulary as grammars read it, from the first request that needs one.
    vocabulary: OnceLock<Result<Vocabulary, GrammarError>>,
}

/// The tokens in front of an answer's reasoning and after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub open: TokenId,
    pub close: TokenId,
}

/// How far an answer has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// In front of everything: the model opens its reasoning, or answers without.
    Begun,
    /// Inside the reasoning.
    Reasoning,
    /// Past the reasoning.
    Text,
}

impl Stage {
    /// The phase that drafts of the next tokens are counted in.
    #[must_use]
    pub fn phase(self) -> Phase {
        match self {
            Self::Reasoning => Phase::Thinking,
            Self::Begun | Self::Text => Phase::Answer,
        }
    }
}

/// Where an answer stands in a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answer {
    /// Its turn's first token.
    pub start: Position,
    /// The token that ends it, unless the prompt leaves it open.
    pub end: Option<Position>,
}

impl Form {
    /// How a model that reads what `template` writes answers, its vocabulary `tokenizer`'s.
    #[must_use]
    pub fn of(template: &ChatTemplate, tokenizer: Arc<Tokenizer>) -> Self {
        // A template may refuse one of the two settings of reasoning.
        let written = |messages: &[Message], tools: &[Tool], thinking| {
            let other = match thinking {
                Thinking::Off => Thinking::On,
                Thinking::On => Thinking::Off,
            };
            let render = |thinking| template.render(messages, tools, false, thinking).ok();
            render(thinking).or_else(|| render(other))
        };
        let [asked, answered, again] = PROBES;
        let plain = [asks(asked), answers(answered), asks(again)];
        let plain = written(&plain, &[], Thinking::Off)
            .or_else(|| written(&plain[..2], &[], Thinking::Off))
            .unwrap_or_default();
        let reasoned = written(&[asks(asked), reasons()], &[], Thinking::On).unwrap_or_default();
        let reasoning = Marks::of(&reasoned, &plain, &tokenizer);
        let called = [None, Some(answered)].into_iter().find_map(|content| {
            let text = written(&[asks(asked), calls(content)], &[tool()], Thinking::Off)?;
            let from = text.rfind(asked).map_or(0, |at| at + asked.len());
            let answer = shown(&text[from..], &tokenizer)?;
            let syntax = (Syntax::ALL.into_iter()).find(|syntax| reads(*syntax, &answer))?;
            Some((syntax, text))
        });
        let mut ends = tokenizer.ends().to_vec();
        let after_call =
            (called.as_ref()).and_then(|(_, text)| control_after(text, CALL[2], &tokenizer));
        for end in [control_after(&plain, answered, &tokenizer), after_call] {
            ends.extend(end.filter(|end| !ends.contains(end)));
        }
        Self {
            calls: called.map(|(syntax, _)| syntax),
            opening: opening(&plain, reasoning, &tokenizer).unwrap_or_default(),
            reasoning,
            ends,
            tokenizer,
            vocabulary: OnceLock::new(),
        }
    }

    /// The model's vocabulary as grammars of its answers read it.
    ///
    /// # Errors
    ///
    /// As [`Vocabulary::new`].
    pub fn vocabulary(&self) -> Result<&Vocabulary, GrammarError> {
        // TODO: hand it over in the background once the model is loaded, as the first request with a grammar waits.
        let read = || Vocabulary::new(Arc::clone(&self.tokenizer), &self.ends);
        (self.vocabulary.get_or_init(read).as_ref()).map_err(Clone::clone)
    }

    /// How the model calls tools, when that is a syntax yas reads.
    #[must_use]
    pub fn calls(&self) -> Option<Syntax> {
        self.calls
    }

    /// The tokens around an answer's reasoning, when each mark is one.
    #[must_use]
    pub fn reasoning(&self) -> Option<Marks> {
        self.reasoning
    }

    /// Whether `token` ends an answer.
    #[must_use]
    pub fn ends(&self, token: TokenId) -> bool {
        self.ends.contains(&token)
    }

    /// Whether `token` is one of the vocabulary's control tokens.
    #[must_use]
    pub fn is_control(&self, token: TokenId) -> bool {
        self.tokenizer.is_control(token)
    }

    /// Where `prompt` leaves the model to begin its answer: as the last mark of the turn that it
    /// ends with says.
    #[must_use]
    pub fn start(&self, prompt: &[TokenId]) -> Stage {
        let Some(Marks { open, close }) = self.reasoning else {
            return Stage::Text;
        };
        for &token in prompt.iter().rev() {
            if token == open {
                return Stage::Reasoning;
            }
            if token == close {
                return Stage::Text;
            }
            if self.is_control(token) {
                break;
            }
        }
        Stage::Begun
    }

    /// Where an answer at `stage` stands after `token`.
    #[must_use]
    pub fn after(&self, stage: Stage, token: TokenId) -> Stage {
        let marks = self.reasoning;
        match stage {
            Stage::Begun if marks.is_some_and(|marks| marks.open == token) => Stage::Reasoning,
            Stage::Reasoning if marks.is_none_or(|marks| marks.close != token) => Stage::Reasoning,
            Stage::Begun | Stage::Reasoning | Stage::Text => Stage::Text,
        }
    }

    /// The answers among `tokens`, earliest first.
    #[must_use]
    pub fn answers(&self, tokens: &[TokenId]) -> Vec<Answer> {
        let mut answers: Vec<Answer> = Vec::new();
        let mut open = false;
        for (index, token) in tokens.iter().enumerate() {
            let at = Position(u32::try_from(index).unwrap_or(u32::MAX));
            if self.opening.first() == Some(token) {
                open = tokens[index..].starts_with(&self.opening);
                if open {
                    answers.push(Answer {
                        start: at,
                        end: None,
                    });
                }
            } else if open && self.ends(*token) {
                open = false;
                if let Some(answer) = answers.last_mut() {
                    answer.end = Some(at);
                }
            }
        }
        answers
    }
}

impl fmt::Debug for Form {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Form")
            .field("calls", &self.calls)
            .field("reasoning", &self.reasoning)
            .field("opening", &self.opening)
            .field("ends", &self.ends)
            .finish_non_exhaustive()
    }
}

impl Marks {
    /// The marks that `reasoned`, a conversation which ends with an answer after its reasoning,
    /// has around the reasoning, or the vocabulary's: `plain` holds an answer without any.
    fn of(reasoned: &str, plain: &str, tokenizer: &Tokenizer) -> Option<Self> {
        let one = |text: &str| match tokenizer.encode(text.trim()).ok()?[..] {
            [token] => Some(token),
            _ => None,
        };
        let last = |before: &str| tokenizer.encode(before.trim_end()).ok()?.last().copied();
        let known = REASONING.iter().find_map(|marks| {
            let [open, close] = marks.map(one);
            open.zip(close)
        });
        let around = reasoned.split_once(REASONED).and_then(|(before, rest)| {
            let close = one(rest.split_once(PROBES[1])?.0)?;
            // A template that writes no mark in front has there what opens the answer's turn.
            let turn = (plain.split_once(PROBES[1])).and_then(|(before, _)| last(before));
            Some((
                last(before)
                    .filter(|_| last(before) != turn)
                    .or(known.map(|(open, _)| open))?,
                close,
            ))
        });
        let (open, close) = around.or(known)?;
        Some(Self { open, close })
    }
}

/// The tokens that open the answer in `plain`, from a control token on and up to its reasoning,
/// short of white space that the answer's text may join.
fn opening(plain: &str, reasoning: Option<Marks>, tokenizer: &Tokenizer) -> Option<Vec<TokenId>> {
    let (before, _) = plain.split_once(PROBES[1])?;
    let mut tokens = tokenizer.encode(before).ok()?;
    let marks = |token: &TokenId| {
        reasoning.is_some_and(|Marks { open, close }| [open, close].contains(token))
    };
    let start = (tokens.iter()).rposition(|token| tokenizer.is_control(*token) && !marks(token))?;
    let mut tokens = tokens.split_off(start);
    let end = tokens.iter().position(marks).unwrap_or(tokens.len());
    tokens.truncate(end);
    let blank = |token: &TokenId| {
        (tokenizer.bytes(*token)).is_ok_and(|bytes| bytes.trim_ascii().is_empty())
    };
    while tokens.len() > 1 && tokens.last().is_some_and(blank) {
        tokens.pop();
    }
    Some(tokens)
}

/// The first control token in `text` after `probe`.
fn control_after(text: &str, probe: &str, tokenizer: &Tokenizer) -> Option<TokenId> {
    let (_, after) = text.split_once(probe)?;
    let tokens = tokenizer.encode(after).ok()?;
    tokens
        .into_iter()
        .find(|token| tokenizer.is_control(*token))
}

/// What an answer of the tokens of `text` shows.
fn shown(text: &str, tokenizer: &Tokenizer) -> Option<String> {
    let mut decoder = tokenizer.decoder();
    let tokens = tokenizer.encode(text).ok()?;
    tokens
        .into_iter()
        .map(|token| decoder.push(token).ok())
        .collect()
}

/// Whether `syntax` finds the probe's call, and no other, in `written`.
fn reads(syntax: Syntax, written: &str) -> bool {
    let tools = [tool()];
    let mut reader = CallReader::new(syntax, &tools);
    let mut parts = reader.push(written);
    parts.extend(reader.finish());
    let mut calls = parts.iter().filter_map(|part| match part {
        Part::Call(call) => Some(call),
        Part::Text(_) | Part::Markup(_) => None,
    });
    calls.next() == Some(&call()) && calls.next().is_none()
}

/// The probe's answer after its reasoning.
fn reasons() -> Message {
    Message::Assistant {
        name: None,
        content: Some(Content::Text(PROBES[1].into())),
        reasoning_content: Some(REASONED.into()),
        tool_calls: None,
    }
}

/// An answer that says `content` and calls the probe's tool.
fn calls(content: Option<&str>) -> Message {
    Message::Assistant {
        name: None,
        content: content.map(|text| Content::Text(text.into())),
        reasoning_content: None,
        tool_calls: Some(vec![ToolCall {
            id: ToolCallId("yasprobe1".into()),
            function: call(),
        }]),
    }
}

/// The probe's call.
fn call() -> FunctionCall {
    let [name, parameter, value] = CALL;
    FunctionCall {
        name: name.into(),
        arguments: Arguments(Map::from_iter([(parameter.into(), Value::from(value))])),
    }
}

/// The tool the probe's call calls.
fn tool() -> Tool {
    let [name, parameter, _] = CALL;
    let parameters = json!({"type": "object", "properties": {parameter: {"type": "string"}}});
    Tool {
        function: Function {
            name: name.into(),
            description: Some("A probe.".into()),
            strict: None,
            parameters: parameters.as_object().cloned(),
        },
    }
}
