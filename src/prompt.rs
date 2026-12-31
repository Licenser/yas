//! Turns a conversation into the tokens the model reads.

pub mod form;
pub mod pictures;
#[cfg(test)]
mod tests;

use crate::chat::{Asked, ChatTemplate, TemplateError};
use crate::model_files::{Metadata, MetadataError, Value};
use crate::openai::{Content, Level, Message, ReasoningEffort, Thinking, ThinkingMenu, Tool};
use crate::probes;
use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokens::{Position, TokenCount, TokenId};
use form::Form;
use pictures::{Pictures, ShowError, Shown, Sight};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::{fs, io};

/// Why a conversation cannot be given to the model.
#[derive(Debug, thiserror::Error)]
pub enum PromptError {
    #[error("the chat template refused the conversation: {0}")]
    Template(#[from] TemplateError),
    #[error("cannot tokenize the conversation: {0}")]
    Tokens(#[from] TokenizerError),
    #[error(
        "the prompt is {} tokens, which leaves no room for an answer: the maximum context length is {} tokens",
        tokens.0,
        context.0
    )]
    TooLong {
        tokens: TokenCount,
        context: TokenCount,
    },
    #[error("`tools` cannot be given to this model: yas cannot read how it writes a call")]
    Tools,
    #[error(transparent)]
    Pictures(#[from] ShowError),
}

/// Why a model's metadata gives no prompter.
#[derive(Debug, thiserror::Error)]
pub enum PrompterError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("the chat template does not compile: {0}")]
    Template(#[from] TemplateError),
    #[error("the model's vocabulary holds no token {}", .0.0)]
    Token(TokenId),
    #[error("cannot read {}: {source}", path.display())]
    File { path: PathBuf, source: io::Error },
}

/// A conversation as the model reads it.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Prompt {
    /// The conversation as the chat template wrote it, which `tokens` encodes.
    pub text: String,
    pub tokens: Vec<TokenId>,
    /// Where the prompt's user turns start, earliest first.
    pub users: Vec<Position>,
    /// The pictures that some of `tokens` stand for.
    pub pictures: Pictures,
    /// What each of those is, in their order.
    pub shown: Vec<Shown>,
}

/// Renders conversations with the model's chat template, and tokenizes them.
pub struct Prompter {
    template: ChatTemplate,
    tokenizer: Arc<Tokenizer>,
    /// How many tokens the model reads, prompt and answer together.
    context: TokenCount,
    /// How the template opens a user's turn, when it opens one with a control token.
    opening: Option<Opening>,
    /// The reasoning efforts the template tells apart.
    levels: Vec<Level>,
    /// Whether a request can turn the model's thinking off.
    turns_off: bool,
    /// The effort that asks for what the template does by itself.
    own_effort: Option<ReasoningEffort>,
    form: Arc<Form>,
    /// How the model is shown pictures, where it is.
    sight: Option<Sight>,
}

impl Prompter {
    #[must_use]
    pub fn new(template: ChatTemplate, tokenizer: Arc<Tokenizer>, context: TokenCount) -> Self {
        let opening = Opening::of(&template, &tokenizer);
        let levels = template.levels();
        let turns_off = template.turns_off();
        let own_effort = template.own_effort();
        let form = Arc::new(Form::of(&template, Arc::clone(&tokenizer)));
        Self {
            template,
            tokenizer,
            context,
            opening,
            levels,
            turns_off,
            own_effort,
            form,
            sight: None,
        }
    }

    /// The prompter, for a model that is shown pictures by `sight`, or none without it.
    #[must_use]
    pub fn with_sight(mut self, sight: Option<Sight>) -> Self {
        self.sight = sight;
        self
    }

    /// The prompter of the model whose metadata is `metadata`, with the chat template in the file
    /// `template` in place of the model's, if one is given.
    ///
    /// # Errors
    ///
    /// [`PrompterError`] when the file cannot be read, or as [`Self::with_template`].
    pub fn open(
        template: Option<&Path>,
        metadata: &Metadata,
        tokenizer: Arc<Tokenizer>,
        context: TokenCount,
    ) -> Result<Self, PrompterError> {
        let Some(path) = template else {
            return Self::from_metadata(metadata, tokenizer, context);
        };
        let source = fs::read_to_string(path).map_err(|source| PrompterError::File {
            path: path.to_owned(),
            source,
        })?;
        tracing::info!("writing prompts with the chat template {}", path.display());
        Self::with_template(source, metadata, tokenizer, context)
    }

    /// The prompter of the model whose metadata is `metadata`, with the chat template in it.
    ///
    /// # Errors
    ///
    /// [`PrompterError`] when the metadata lacks the template, or as [`Self::with_template`].
    pub fn from_metadata(
        metadata: &Metadata,
        tokenizer: Arc<Tokenizer>,
        context: TokenCount,
    ) -> Result<Self, PrompterError> {
        let source = metadata.str("tokenizer.chat_template")?.to_owned();
        Self::with_template(source, metadata, tokenizer, context)
    }

    /// The prompter of the model whose metadata is `metadata`, with the chat template `source`,
    /// given the texts of `tokenizer`'s sentence start, empty without one, and end.
    ///
    /// # Errors
    ///
    /// [`PrompterError`] when the template does not compile, or the metadata lacks the vocabulary
    /// or the vocabulary the sentence start or end.
    pub fn with_template(
        source: String,
        metadata: &Metadata,
        tokenizer: Arc<Tokenizer>,
        context: TokenCount,
    ) -> Result<Self, PrompterError> {
        let tokens = metadata.array("tokenizer.ggml.tokens")?;
        let text = |token: TokenId| match tokens.get(token.0 as usize) {
            Some(Value::String(text)) => Ok(text.as_str()),
            _ => Err(PrompterError::Token(token)),
        };
        let bos = tokenizer.bos().map(text).transpose()?.unwrap_or_default();
        let eos = text(tokenizer.eos())?;
        let template = ChatTemplate::new(source, bos, eos)?;
        Ok(Self::new(template, tokenizer, context))
    }

    /// The tokens of `messages` and the `tools` the model may call, ending where the assistant's
    /// answer begins, with its reasoning when `asked` has thinking on. The schema of the answer is among them where
    /// the template reads one.
    ///
    /// # Errors
    ///
    /// [`PromptError`] when the template refuses the conversation, its tokens fill the context, the model cannot be
    /// shown one of its pictures, or there are `tools` and the model writes its calls in no syntax yas reads.
    pub fn prompt<'a>(
        &self,
        messages: &[Message],
        tools: &[Tool],
        asked: impl Into<Asked<'a>>,
    ) -> Result<Prompt, PromptError> {
        if !tools.is_empty() && self.form.calls().is_none() {
            return Err(PromptError::Tools);
        }
        probes::prompt_start(messages.len());
        let prompt = self.render(messages, tools, asked.into());
        probes::prompt_done(prompt.as_ref().map_or(0, |prompt| prompt.tokens.len()));
        let prompt = prompt?;
        let count = TokenCount(u32::try_from(prompt.tokens.len()).unwrap_or(u32::MAX));
        if count >= self.context {
            return Err(PromptError::TooLong {
                tokens: count,
                context: self.context,
            });
        }
        Ok(prompt)
    }

    /// The reasoning efforts the model tells apart, from the least up.
    #[must_use]
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }

    /// Whether a request can turn the model's thinking off.
    #[must_use]
    pub fn turns_off(&self) -> bool {
        self.turns_off
    }

    /// What a page offers of the model's thinking.
    #[must_use]
    pub fn menu(&self) -> ThinkingMenu {
        ThinkingMenu::new(&self.levels, self.turns_off, self.own_effort, self.context)
    }

    /// How the model writes its answers.
    #[must_use]
    pub fn form(&self) -> &Arc<Form> {
        &self.form
    }

    /// Whether the model's vocabulary holds `token`.
    #[must_use]
    pub fn holds(&self, token: TokenId) -> bool {
        self.tokenizer.holds(token)
    }

    /// The most tokens a prompt and its answer hold together.
    #[must_use]
    pub fn context(&self) -> TokenCount {
        self.context
    }

    /// Whether the model can be shown pictures.
    #[must_use]
    pub fn sees(&self) -> bool {
        self.sight.is_some()
    }

    /// Bounds a prompt and its answer together to `context` tokens, where that is fewer.
    pub fn limit(&mut self, context: TokenCount) {
        self.context = self.context.min(context);
    }

    /// `messages` and `tools` rendered by the template, their tokens, where their user turns start, and the pictures
    /// among them.
    fn render(
        &self,
        messages: &[Message],
        tools: &[Tool],
        asked: Asked<'_>,
    ) -> Result<Prompt, PromptError> {
        let look = |image| match &self.sight {
            Some(sight) => sight.look(image),
            None => Err(ShowError::NoEncoder),
        };
        let shown = messages.iter().flat_map(Message::pictures).map(look);
        let shown = shown.collect::<Result<Vec<_>, _>>()?;
        let text = self.template.render(messages, tools, true, asked)?;
        let tokens = self.tokenizer.encode(&text)?;
        let (tokens, pictures) = match &self.sight {
            Some(sight) if !shown.is_empty() => sight.place(&tokens, &shown)?,
            _ => (tokens, Pictures::default()),
        };
        let users =
            (self.opening.as_ref()).map_or_default(|opening| opening.starts(&text, &tokens));
        Ok(Prompt {
            text,
            tokens,
            users,
            pictures,
            shown,
        })
    }
}

/// The texts of a conversation a template is probed with, unlike any text a template writes.
const PROBES: [&str; 3] = [
    "yas-probe-asked",
    "yas-probe-answered",
    "yas-probe-asked-again",
];

/// A user's message that says `text`.
fn asks(text: &str) -> Message {
    Message::User {
        name: None,
        content: Content::Text(text.into()),
    }
}

/// An answer that says `text`.
fn answers(text: &str) -> Message {
    Message::Assistant {
        name: None,
        content: Some(Content::Text(text.into())),
        reasoning_content: None,
        tool_calls: None,
    }
}

/// How a template opens a turn: the text in front of the turn's message, from the control token
/// it starts with.
struct Opening {
    text: String,
    token: TokenId,
    /// How the text writes the token.
    written: String,
}

impl Opening {
    /// How `template` opens a user's turn after an answer, or else the first: the text in front of
    /// the probe of the last message, from the last control token there.
    fn of(template: &ChatTemplate, tokenizer: &Tokenizer) -> Option<Self> {
        let [asked, answered, again] = PROBES;
        let conversations = [
            vec![asks(asked), answers(answered), asks(again)],
            vec![asks(again)],
        ];
        let text = (conversations.iter())
            .find_map(|messages| template.render(messages, &[], false, Thinking::Off).ok())?;
        let before = &text[..text.find(again)?];
        let tokens = tokenizer.encode(before).ok()?;
        let token = *tokens
            .iter()
            .rev()
            .find(|&&token| tokenizer.is_control(token))?;
        let written = tokenizer.control_text(token)?;
        let start = before.rfind(&written)?;
        Some(Self {
            text: before[start..].to_owned(),
            token,
            written,
        })
    }

    /// Where the turns this opens start in `text`, as positions among `tokens`, its tokens: the
    /// text writes the control token as often as the tokens hold it, the n-th time for the n-th.
    fn starts(&self, text: &str, tokens: &[TokenId]) -> Vec<Position> {
        let held = (tokens.iter().enumerate())
            .filter(|&(_, &token)| token == self.token)
            .map(|(at, _)| at);
        let written: Vec<usize> = (text.match_indices(&self.written))
            .map(|(at, _)| at)
            .collect();
        if held.clone().count() != written.len() {
            return Vec::new();
        }
        let opens = |at: &usize| text[*at..].starts_with(&self.text);
        (written.iter().zip(held))
            .filter(|(at, _)| opens(at))
            .map(|(_, at)| Position(u32::try_from(at).unwrap_or(u32::MAX)))
            .collect()
    }
}
