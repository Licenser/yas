//! The OpenAI wire format: chat completion requests and responses, the model list and errors.

use crate::installed::{About, Family};
use crate::stats::{Stretch, TokensPerSecond};
use crate::tokens::{TokenCount, TokenId};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::HashMap;
use std::time::Duration;
use warning::UnreadFields;

mod warning;

pub use warning::{Given, Warning};

/// Names a model.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct ModelId(pub String);

/// Seconds since the Unix epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct UnixSeconds(pub u64);

/// Names one completion; every streamed chunk of it carries the same id.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct CompletionId(pub String);

/// Position of a choice in `choices`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct ChoiceIndex(pub u32);

/// Seed for repeatable sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct Seed(pub i64);

/// Sampling temperature, from 0 to 2.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "f32")]
pub struct Temperature(f32);

/// Nucleus sampling: the probability mass to sample from, from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "f32")]
pub struct TopP(f32);

/// How many of the likeliest tokens to sample from; 0 for every token, -1 in a request too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "i64")]
pub struct TopK(pub u32);

/// A negative `top_k` other than -1.
#[derive(Debug, thiserror::Error)]
#[error("`top_k` must be -1 or more, got {0}")]
pub struct NegativeTopK(i64);

/// The least probability a sampled token has, as a share of the likeliest one's, from 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(try_from = "f32")]
pub struct MinP(f32);

/// What is taken off the logit of a token the answer holds, from -2 to 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(try_from = "f32")]
pub struct PresencePenalty(f32);

/// What is taken off a token's logit for each time the answer holds it, from -2 to 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(try_from = "f32")]
pub struct FrequencyPenalty(f32);

/// What divides the logit of a token the prompt or the answer holds, and multiplies a negative
/// one: any number above 0.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "f32")]
pub struct RepetitionPenalty(f32);

/// What is added to a token's logit, from -100 to 100.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "f32")]
pub struct LogitBias(f32);

/// How many of the likeliest tokens are told in each place of an answer, from 0 to 20.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "u32")]
pub struct TopLogprobs(u32);

/// More of the likeliest tokens than an answer tells in one place.
#[derive(Debug, thiserror::Error)]
#[error("`top_logprobs` must be between 0 and 20, got {0}")]
pub struct TooManyLogprobs(u32);

/// The most tokens an answer's reasoning may take, 1 or more; -1 in a request for any number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "i64")]
pub struct ReasoningBudget(Option<TokenCount>);

/// A reasoning budget of no tokens, which servers read in different ways, or a negative one.
#[derive(Debug, thiserror::Error)]
#[error(
    "`reasoning_budget_tokens` must be 1 or more, got {0}: leave it out for no limit, or set \
     `chat_template_kwargs.enable_thinking` to false for no thinking"
)]
pub struct NoReasoningBudget(i64);

/// A repetition penalty that is no number above 0.
#[derive(Debug, thiserror::Error)]
#[error("`repetition_penalty` must be a number above 0, got {0}")]
pub struct NotAboveZero(f32);

/// A sampling value outside its range.
#[derive(Debug, thiserror::Error)]
#[error("`{name}` must be between {min} and {max}, got {value}")]
pub struct OutOfRange {
    name: &'static str,
    min: f32,
    max: f32,
    value: f32,
}

/// Accepts `value` when it lies in `min..=max`; NaN lies in no range.
fn in_range(name: &'static str, value: f32, min: f32, max: f32) -> Result<f32, OutOfRange> {
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(OutOfRange {
            name,
            min,
            max,
            value,
        })
    }
}

impl TryFrom<f32> for Temperature {
    type Error = OutOfRange;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        in_range("temperature", value, 0.0, 2.0).map(Self)
    }
}

/// OpenAI's default: the model's own distribution.
impl Default for Temperature {
    fn default() -> Self {
        Self(1.0)
    }
}

impl Temperature {
    /// The temperature as a number.
    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for TopP {
    type Error = OutOfRange;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        in_range("top_p", value, 0.0, 1.0).map(Self)
    }
}

/// OpenAI's default: the whole distribution.
impl Default for TopP {
    fn default() -> Self {
        Self(1.0)
    }
}

impl TopP {
    /// The probability mass as a number.
    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<i64> for TopK {
    type Error = NegativeTopK;

    fn try_from(count: i64) -> Result<Self, Self::Error> {
        match count {
            -1 => Ok(Self(0)),
            // No vocabulary holds more tokens than `u32::MAX`.
            0.. => Ok(Self(u32::try_from(count).unwrap_or(u32::MAX))),
            _ => Err(NegativeTopK(count)),
        }
    }
}

impl TryFrom<f32> for MinP {
    type Error = OutOfRange;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        in_range("min_p", value, 0.0, 1.0).map(Self)
    }
}

impl MinP {
    /// The share as a number.
    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for PresencePenalty {
    type Error = OutOfRange;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        in_range("presence_penalty", value, -2.0, 2.0).map(Self)
    }
}

impl PresencePenalty {
    /// The penalty as a number.
    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for FrequencyPenalty {
    type Error = OutOfRange;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        in_range("frequency_penalty", value, -2.0, 2.0).map(Self)
    }
}

impl FrequencyPenalty {
    /// The penalty as a number.
    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for RepetitionPenalty {
    type Error = NotAboveZero;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        if value > 0.0 && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(NotAboveZero(value))
        }
    }
}

/// The penalty that leaves every logit as it is.
impl Default for RepetitionPenalty {
    fn default() -> Self {
        Self(1.0)
    }
}

impl RepetitionPenalty {
    /// The penalty as a number.
    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<f32> for LogitBias {
    type Error = OutOfRange;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        in_range("logit_bias", value, -100.0, 100.0).map(Self)
    }
}

impl LogitBias {
    /// The bias as a number.
    #[must_use]
    pub fn get(self) -> f32 {
        self.0
    }
}

impl TryFrom<u32> for TopLogprobs {
    type Error = TooManyLogprobs;

    fn try_from(count: u32) -> Result<Self, Self::Error> {
        if count <= 20 {
            Ok(Self(count))
        } else {
            Err(TooManyLogprobs(count))
        }
    }
}

impl TopLogprobs {
    /// The number of tokens.
    #[must_use]
    pub fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<i64> for ReasoningBudget {
    type Error = NoReasoningBudget;

    fn try_from(count: i64) -> Result<Self, Self::Error> {
        match count {
            -1 => Ok(Self(None)),
            // No context holds more tokens than `u32::MAX`.
            1.. => {
                let count = u32::try_from(count).unwrap_or(u32::MAX);
                Ok(Self(Some(TokenCount(count))))
            }
            _ => Err(NoReasoningBudget(count)),
        }
    }
}

impl ReasoningBudget {
    /// The number of tokens, when there is a limit.
    #[must_use]
    pub fn get(self) -> Option<TokenCount> {
        self.0
    }
}

/// The body of `POST /v1/chat/completions`. yas answers with the model it has loaded, whichever
/// the request names.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub messages: Given<Message>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    #[serde(alias = "max_tokens")]
    pub max_completion_tokens: Option<TokenCount>,
    pub temperature: Option<Temperature>,
    pub top_p: Option<TopP>,
    pub top_k: Option<TopK>,
    pub min_p: Option<MinP>,
    pub presence_penalty: Option<PresencePenalty>,
    pub frequency_penalty: Option<FrequencyPenalty>,
    pub repetition_penalty: Option<RepetitionPenalty>,
    pub logit_bias: Option<HashMap<TokenId, LogitBias>>,
    /// Whether the answer's text comes with the log probabilities of its tokens.
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<TopLogprobs>,
    pub stop: Option<Stop>,
    pub seed: Option<Seed>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Also read under llama.cpp's older name for it and vLLM's.
    #[serde(alias = "thinking_budget_tokens", alias = "thinking_token_budget")]
    pub reasoning_budget_tokens: Option<ReasoningBudget>,
    pub chat_template_kwargs: Option<TemplateKwargs>,
    pub response_format: Option<ResponseFormat>,
    tools: Option<Given<Tool>>,
    pub tool_choice: Option<ToolChoice>,
    #[serde(flatten)]
    unread: UnreadFields,
}

impl ChatCompletionRequest {
    /// The fields the request sets and yas does not read, each by its place, where `[]` stands for
    /// any item of a list. Every request names a `model`, so that one is left out.
    #[must_use]
    pub fn unread(&self) -> Vec<String> {
        let own = self.unread.names().filter(|name| *name != "model");
        let kwargs = self.chat_template_kwargs.iter();
        let kwargs = kwargs.flat_map(|kwargs| kwargs.unread.names());
        let options = self.stream_options.iter();
        let options = options.flat_map(|options| options.unread.names());
        // The template is not given it, as it is meant for the server.
        let tools = (self.tools.iter().flat_map(Given::unread)).filter(|place| *place != STRICT);
        let format = (self.response_format.iter()).flat_map(ResponseFormat::unread);
        own.map(str::to_owned)
            .chain(kwargs.map(|name| format!("chat_template_kwargs.{name}")))
            .chain(options.map(|name| format!("stream_options.{name}")))
            .chain(
                self.messages
                    .unread()
                    .map(|place| format!("messages[]{place}")),
            )
            .chain(tools.map(|place| format!("tools[]{place}")))
            .chain(format)
            .collect()
    }

    /// Whether the request asks the model to reason before it answers: by its switch for the chat
    /// template, else by its effort. Where it names neither, that is for the template to decide.
    #[must_use]
    pub fn thinking(&self) -> Option<Thinking> {
        let switch = (self.chat_template_kwargs.as_ref()).and_then(|kwargs| kwargs.enable_thinking);
        switch.or_else(|| self.reasoning_effort.map(ReasoningEffort::thinking))
    }

    /// What the request asks of the model's reasoning, its effort only while the model thinks:
    /// templates may refuse one beside thinking turned off.
    #[must_use]
    pub fn reasoning(&self) -> Reasoning {
        let thinking = self.thinking();
        let effort = (self.reasoning_effort)
            .filter(|&effort| thinking == Some(Thinking::On) && effort != ReasoningEffort::None);
        Reasoning { thinking, effort }
    }

    /// How many of the likeliest tokens are told with the log probability of each of the answer's,
    /// when the request asks for log probabilities.
    #[must_use]
    pub fn scored(&self) -> Option<TopLogprobs> {
        (self.logprobs == Some(true)).then(|| self.top_logprobs.unwrap_or_default())
    }

    /// The tools the model may call in its answer.
    #[must_use]
    pub fn tools(&self) -> &[Tool] {
        match self.tool_choice {
            Some(ToolChoice::None) => &[],
            Some(ToolChoice::Auto | ToolChoice::Required | ToolChoice::Function(_)) | None => {
                self.tools.as_deref().unwrap_or_default()
            }
        }
    }
}

/// The form a request wants its answer in.
#[derive(Debug, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Any text.
    Text {
        #[serde(flatten)]
        unread: UnreadFields,
    },
    /// A JSON object, of the schema beside it where there is one, as llama.cpp's server reads it.
    JsonObject {
        schema: Option<Value>,
        #[serde(flatten)]
        unread: UnreadFields,
    },
    /// A value of a JSON schema.
    JsonSchema {
        json_schema: JsonSchema,
        #[serde(flatten)]
        unread: UnreadFields,
    },
}

/// A JSON schema for an answer.
#[derive(Debug, PartialEq, Deserialize)]
pub struct JsonSchema {
    pub schema: Option<Value>,
    /// Whether the request is refused where a part of the schema cannot be enforced.
    pub strict: Option<bool>,
    #[serde(flatten)]
    unread: UnreadFields,
}

impl ResponseFormat {
    /// The schema an answer of this form follows, that of any object where the request gives none; none for any text.
    #[must_use]
    pub fn schema(&self) -> Option<Cow<'_, Value>> {
        let given = match self {
            Self::Text { .. } => return None,
            Self::JsonObject { schema, .. } => schema,
            Self::JsonSchema { json_schema, .. } => &json_schema.schema,
        };
        let object = || Cow::Owned(json!({"type": "object"}));
        Some(given.as_ref().map_or_else(object, Cow::Borrowed))
    }

    /// The fields yas does not read, each by its place in the request. OpenAI demands a `name` of a JSON schema,
    /// so that one is left out.
    fn unread(&self) -> Vec<String> {
        let (own, schema) = match self {
            Self::Text { unread } | Self::JsonObject { unread, .. } => (unread, None),
            Self::JsonSchema {
                json_schema,
                unread,
            } => (unread, Some(&json_schema.unread)),
        };
        let own = own.names().map(|name| format!("response_format.{name}"));
        let schema = schema.into_iter().flat_map(UnreadFields::names);
        let schema = schema.filter(|name| *name != "name");
        own.chain(schema.map(|name| format!("response_format.json_schema.{name}")))
            .collect()
    }
}

/// A tool the client offers the model.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "type", rename = "function")]
pub struct Tool {
    pub function: Function,
}

/// Where a tool says whether its calls must follow its schema.
const STRICT: &str = ".function.strict";

/// A function the client runs when the model calls it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Function {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The JSON schema of its arguments.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
    /// Whether the arguments of each call must be those of the schema, which chat templates are not told.
    #[serde(skip_serializing)]
    pub strict: Option<bool>,
}

/// Whether the model calls tools.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Value")]
pub enum ToolChoice {
    /// The model decides.
    Auto,
    /// The model answers without them.
    None,
    /// The model answers with calls alone, one or more.
    Required,
    /// The model answers with one call, of the function of this name.
    Function(String),
}

/// A tool choice yas does not take.
#[derive(Debug, thiserror::Error)]
#[error("`tool_choice` must be \"auto\", \"none\", \"required\" or name a function, got {0}")]
pub struct UnknownToolChoice(Value);

impl TryFrom<Value> for ToolChoice {
    type Error = UnknownToolChoice;

    fn try_from(choice: Value) -> Result<Self, Self::Error> {
        match choice.as_str() {
            Some("auto") => return Ok(Self::Auto),
            Some("none") => return Ok(Self::None),
            Some("required") => return Ok(Self::Required),
            _ => {}
        }
        let named = (choice.get("type")).is_some_and(|kind| kind == "function");
        let name = choice.pointer("/function/name").and_then(Value::as_str);
        match name.filter(|_| named) {
            Some(name) => Ok(Self::Function(name.to_owned())),
            None => Err(UnknownToolChoice(choice)),
        }
    }
}

/// Names a tool call, so that its result can refer to it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(transparent)]
pub struct ToolCallId(pub String);

/// A call of a tool in an earlier answer, written as chat templates read it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "type", rename = "function")]
pub struct ToolCall {
    pub id: ToolCallId,
    pub function: FunctionCall,
}

/// The function a [`ToolCall`] calls, and what with.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: Arguments,
}

/// A call's arguments by name: a JSON text in a request, an object in a chat template.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "String")]
pub struct Arguments(pub Map<String, Value>);

/// Arguments that are not the text of a JSON object.
#[derive(Debug, thiserror::Error)]
#[error("a tool call's `arguments` must be the text of a JSON object: {0}")]
pub struct NotAnObject(#[from] serde_json::Error);

impl TryFrom<String> for Arguments {
    type Error = NotAnObject;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        // Some clients write no arguments as no text.
        if text.trim().is_empty() {
            return Ok(Self(Map::new()));
        }
        Ok(Self(serde_json::from_str(&text)?))
    }
}

/// Values a request gives the chat template, under the names vLLM and llama.cpp's server read.
#[derive(Debug, Default, PartialEq, Deserialize)]
pub struct TemplateKwargs {
    pub enable_thinking: Option<Thinking>,
    #[serde(flatten)]
    unread: UnreadFields,
}

/// Whether the model is asked to reason before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(from = "bool")]
pub enum Thinking {
    Off,
    On,
}

impl From<bool> for Thinking {
    fn from(enable: bool) -> Self {
        if enable { Self::On } else { Self::Off }
    }
}

/// How much the model is asked to reason, for chat templates that tell it, from the least up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ReasoningEffort {
    /// The efforts of a model that thinks, from the least up.
    pub(crate) const THINKING: [Self; 6] = [
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    /// The efforts of a model that thinks, the plainest names first.
    pub(crate) const PLAINEST: [Self; 6] = [
        Self::Low,
        Self::High,
        Self::Medium,
        Self::Max,
        Self::Minimal,
        Self::Xhigh,
    ];

    /// Whether the effort asks the model to reason at all.
    fn thinking(self) -> Thinking {
        Thinking::from(self != Self::None)
    }

    /// What a page calls the effort.
    fn name(self) -> &'static str {
        match self {
            Self::None => "Off",
            Self::Minimal => "Minimal",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Xhigh => "Extra",
            Self::Max => "Max",
        }
    }

    /// The efforts to ask a template for in turn that refuses this one: those above it, then those
    /// below, the nearest first.
    pub(crate) fn instead(self) -> impl Iterator<Item = Self> {
        let above = (Self::THINKING.into_iter()).filter(move |&other| other > self);
        let below = (Self::THINKING.into_iter().rev()).filter(move |&other| other < self);
        above.chain(below)
    }
}

/// A reasoning effort the model tells apart from others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Level {
    /// The plainest name a request can ask for it by.
    pub effort: ReasoningEffort,
    /// The efforts the model reads as this one, itself among them.
    pub reads: Vec<ReasoningEffort>,
}

/// What a page offers of the model's thinking.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct ThinkingMenu {
    /// How much the model may think, from the least up; none where there is nothing to choose.
    levels: Vec<MenuLevel>,
    /// The effort of the level a request gets that names none, where it is one of them.
    default: Option<ReasoningEffort>,
    /// The limits on an answer's reasoning, from the least up.
    budgets: Vec<TokenCount>,
}

/// One choice of how much the model thinks.
#[derive(Debug, PartialEq, Eq, Serialize)]
struct MenuLevel {
    /// The `reasoning_effort` that asks for it.
    effort: ReasoningEffort,
    name: &'static str,
    /// The efforts that come to the same, itself among them.
    reads: Vec<ReasoningEffort>,
}

impl ThinkingMenu {
    /// The least limit on offer.
    const LEAST: TokenCount = TokenCount(1 << 10);

    /// The menu of a model that tells `levels` apart, can be kept from thinking where it
    /// `turns_off`, takes `default` by itself, and reads `context` tokens: each limit twice the one
    /// before, and the most half of the context, which leaves as much for the prompt and the
    /// answer's text.
    #[must_use]
    pub fn new(
        levels: &[Level],
        turns_off: bool,
        default: Option<ReasoningEffort>,
        context: TokenCount,
    ) -> Self {
        let off = turns_off.then(|| MenuLevel {
            effort: ReasoningEffort::None,
            name: ReasoningEffort::None.name(),
            reads: vec![ReasoningEffort::None],
        });
        let on = (turns_off && levels.is_empty()).then(|| MenuLevel {
            effort: ReasoningEffort::High,
            name: "On",
            reads: ReasoningEffort::THINKING.to_vec(),
        });
        let told = levels.iter().map(|level| MenuLevel {
            effort: level.effort,
            name: level.effort.name(),
            reads: level.reads.clone(),
        });
        let budgets = std::iter::successors(Some(Self::LEAST.0), |budget| budget.checked_mul(2));
        Self {
            levels: off.into_iter().chain(on).chain(told).collect(),
            default,
            budgets: (budgets.take_while(|&budget| budget <= context.0 / 2))
                .map(TokenCount)
                .collect(),
        }
    }
}

/// What a request asks of the model's reasoning; what it leaves open the chat template decides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reasoning {
    pub thinking: Option<Thinking>,
    pub effort: Option<ReasoningEffort>,
}

impl From<Thinking> for Reasoning {
    fn from(thinking: Thinking) -> Self {
        Self {
            thinking: Some(thinking),
            effort: None,
        }
    }
}

impl From<ReasoningEffort> for Reasoning {
    fn from(effort: ReasoningEffort) -> Self {
        let thinking = effort.thinking();
        Self {
            thinking: Some(thinking),
            effort: (thinking == Thinking::On).then_some(effort),
        }
    }
}

/// Settings for a streamed answer.
#[derive(Debug, Default, PartialEq, Eq, Deserialize)]
pub struct StreamOptions {
    /// Send token counts in a last chunk.
    #[serde(default)]
    pub include_usage: bool,
    #[serde(flatten)]
    unread: UnreadFields,
}

/// Text that ends generation: one string or a list.
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

/// The name a request gives a message's author.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(transparent)]
pub struct Author(pub String);

/// One message of the conversation, told apart by `role`.
#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    /// Instructions for the model; OpenAI's newer name for the role is `developer`.
    #[serde(alias = "developer")]
    System {
        content: Content,
        /// Who wrote it, for a chat template that tells them apart.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<Author>,
    },
    User {
        content: Content,
        /// Who wrote it, for a chat template that tells them apart.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<Author>,
    },
    Assistant {
        #[serde(default)]
        content: Option<Content>,
        /// The reasoning the model wrote before this answer.
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning_content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_calls: Option<Vec<ToolCall>>,
        /// Who wrote it, for a chat template that tells them apart.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<Author>,
    },
    /// What a tool call gave.
    Tool {
        content: Content,
        tool_call_id: ToolCallId,
        /// The tool's name, for a chat template that writes it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<Author>,
    },
}

/// Message text: a string, or a list of parts.
#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// One part of a message.
#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

/// A picture in a message.
#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ImageUrl {
    /// Its file, as a `data:` URL. A chat template gets an empty text, as it only writes where the picture stands.
    #[serde(serialize_with = "nothing")]
    pub url: String,
}

/// Writes an empty text for `_url`, which may be of many megabytes.
fn nothing<S: Serializer>(_url: &str, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str("")
}

impl Message {
    /// The pictures it shows, in their order.
    pub fn pictures(&self) -> impl Iterator<Item = &ImageUrl> {
        let content = match self {
            Self::System { content, .. }
            | Self::User { content, .. }
            | Self::Tool { content, .. } => Some(content),
            Self::Assistant { content, .. } => content.as_ref(),
        };
        let parts = match content {
            Some(Content::Parts(parts)) => parts.as_slice(),
            Some(Content::Text(_)) | None => &[],
        };
        parts.iter().filter_map(|part| match part {
            ContentPart::ImageUrl { image_url } => Some(image_url),
            ContentPart::Text { .. } => None,
        })
    }
}

/// The body of a completion answered in one piece.
#[derive(Debug, Serialize)]
#[serde(tag = "object", rename = "chat.completion")]
pub struct ChatCompletion {
    pub id: CompletionId,
    pub created: UnixSeconds,
    pub model: ModelId,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    pub timings: Timings,
    /// What of the request had no effect.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
}

/// One answer of a [`ChatCompletion`].
#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: ChoiceIndex,
    pub message: AssistantMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
    pub finish_reason: FinishReason,
}

/// The log probabilities of the tokens of an answer's text, or of the piece one chunk adds.
#[derive(Debug, Default, Serialize)]
pub struct Logprobs {
    pub content: Vec<TokenLogprob>,
}

/// The log probability of a token of the answer, and the likeliest tokens in its place.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TokenLogprob {
    #[serde(flatten)]
    pub token: Logprob,
    /// Likeliest first.
    pub top_logprobs: Vec<Logprob>,
}

/// A token and the natural logarithm of its probability.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Logprob {
    /// Its text, with U+FFFD for bytes that are no whole character.
    pub token: String,
    pub logprob: f32,
    /// The bytes of its text; none for a token that steers the model.
    pub bytes: Option<Vec<u8>>,
}

/// The model's answer.
#[derive(Debug, Serialize)]
#[serde(tag = "role", rename = "assistant")]
pub struct AssistantMessage {
    /// The answer's text; none in an answer of calls alone.
    pub content: Option<String>,
    /// The reasoning the model wrote before its answer, when the request asked it to think.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<AnswerCall>,
}

/// A tool call in an answer, written as clients read it.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename = "function")]
pub struct AnswerCall {
    /// Its place among the calls of a streamed answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<CallIndex>,
    pub id: ToolCallId,
    pub function: AnswerFunction,
}

/// Position of a call in an answer's `tool_calls`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct CallIndex(pub u32);

/// The function an [`AnswerCall`] calls, its arguments a JSON text.
#[derive(Debug, Serialize)]
pub struct AnswerFunction {
    pub name: String,
    pub arguments: String,
}

impl From<FunctionCall> for AnswerFunction {
    fn from(call: FunctionCall) -> Self {
        Self {
            name: call.name,
            arguments: Value::Object(call.arguments.0).to_string(),
        }
    }
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model ended its answer, or a stop sequence came up.
    Stop,
    /// The answer reached the token limit.
    Length,
    /// The model ended its answer to have its tool calls run.
    ToolCalls,
}

/// Token counts of one completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Usage {
    #[serde(rename = "prompt_tokens")]
    prompt: TokenCount,
    #[serde(rename = "completion_tokens")]
    completion: TokenCount,
    #[serde(rename = "total_tokens")]
    total: TokenCount,
    #[serde(rename = "prompt_tokens_details")]
    details: PromptDetails,
}

/// The breakdown of a prompt's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct PromptDetails {
    /// The tokens the model held from the conversation before.
    #[serde(rename = "cached_tokens")]
    kept: TokenCount,
}

impl Usage {
    /// Counts for a prompt, the `kept` tokens included, and its completion, which sum to the total.
    #[must_use]
    pub fn new(prompt: TokenCount, kept: TokenCount, completion: TokenCount) -> Self {
        Self {
            prompt,
            completion,
            total: prompt + completion,
            details: PromptDetails { kept },
        }
    }
}

/// A length of time in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
#[serde(transparent)]
struct Millis(f64);

impl From<Duration> for Millis {
    fn from(time: Duration) -> Self {
        Self(time.as_secs_f64() * 1e3)
    }
}

/// How fast the model read a completion's prompt and decoded its answer, in llama.cpp's fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Timings {
    #[serde(rename = "prompt_n")]
    read: TokenCount,
    #[serde(rename = "prompt_ms")]
    reading: Millis,
    #[serde(rename = "prompt_per_second", skip_serializing_if = "Option::is_none")]
    read_speed: Option<TokensPerSecond>,
    #[serde(rename = "predicted_n")]
    decoded: TokenCount,
    #[serde(rename = "predicted_ms")]
    decoding: Millis,
    #[serde(
        rename = "predicted_per_second",
        skip_serializing_if = "Option::is_none"
    )]
    decode_speed: Option<TokensPerSecond>,
}

impl Timings {
    /// Timings of `read`, the prompt's tokens the model did not hold, and of `decode`, the tokens
    /// it went on from after them. A stretch without tokens or time has no speed.
    #[must_use]
    pub fn new(read: Stretch, decode: Stretch) -> Self {
        let speed = |Stretch { tokens, time }: Stretch| {
            (tokens.0 > 0 && !time.is_zero())
                .then(|| TokensPerSecond(f64::from(tokens.0) / time.as_secs_f64()))
        };
        Self {
            read: read.tokens,
            reading: read.time.into(),
            read_speed: speed(read),
            decoded: decode.tokens,
            decoding: decode.time.into(),
            decode_speed: speed(decode),
        }
    }
}

/// One piece of a streamed completion, sent as a server-sent event.
#[derive(Debug, Serialize)]
#[serde(tag = "object", rename = "chat.completion.chunk")]
pub struct ChatCompletionChunk {
    pub id: CompletionId,
    pub created: UnixSeconds,
    pub model: ModelId,
    pub choices: Vec<ChunkChoice>,
    /// Set on the last chunk when the request asked for usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Set beside the usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
    /// What of the request has no effect, in the first chunk.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<Warning>,
}

/// What one chunk adds to one choice.
#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: ChoiceIndex,
    pub delta: Delta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
    pub finish_reason: Option<FinishReason>,
}

/// New text of a streamed answer; the first delta names the role.
#[derive(Debug, Default, Serialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<AnswerCall>,
}

/// Who wrote a streamed answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Assistant,
}

/// The body of `GET /v1/models`.
#[derive(Debug, Serialize)]
#[serde(tag = "object", rename = "list")]
pub struct ModelList {
    pub data: Vec<Model>,
}

/// A model the server answers with, or can be switched to.
#[derive(Debug, Serialize)]
#[serde(tag = "object", rename = "model")]
pub struct Model {
    pub id: ModelId,
    pub created: UnixSeconds,
    pub owned_by: String,
    /// Whether it is the one that answers.
    pub loaded: bool,
    /// The most tokens a conversation with the loaded model holds, prompt and answer together.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<TokenCount>,
    /// Whether requests can show the loaded model pictures.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pictures: Option<bool>,
    /// The reasoning efforts the loaded model tells apart, from the least up.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reasoning_efforts: Vec<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingMenu>,
    /// What it is a version of, where it is installed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<Family>,
    /// What to choose it by, where it is installed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub about: Option<About>,
    /// The installed LoRAs that it can answer with.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<Lora>,
}

/// An installed LoRA, as a model can answer with it.
#[derive(Debug, Serialize)]
pub struct Lora {
    pub id: String,
    /// Whether the model answers with it, or will once loaded.
    pub active: bool,
    /// How many times over its changes apply, or would.
    pub scale: f32,
}

/// The body of an error response.
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

/// What went wrong, and with which request field.
#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: ErrorKind,
    pub param: Option<&'static str>,
    pub code: Option<&'static str>,
}

/// OpenAI's error categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The request was malformed or asked for something invalid.
    InvalidRequestError,
    /// The server could not answer.
    ServerError,
}

#[cfg(test)]
mod tests;
