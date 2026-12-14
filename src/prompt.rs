//! Turns a conversation into the tokens the model reads.

#[cfg(test)]
mod tests;

use crate::chat::{ChatTemplate, TemplateError};
use crate::gguf::{Metadata, MetadataError, Value};
use crate::openai::{Message, Thinking};
use crate::probes;
use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokens::{TokenCount, TokenId};
use std::sync::Arc;

/// Why a conversation cannot be given to the model.
#[derive(Debug, thiserror::Error)]
pub enum PromptError {
    #[error("the chat template refused the conversation: {0}")]
    Template(#[from] TemplateError),
    #[error("cannot tokenize the conversation: {0}")]
    Tokens(#[from] TokenizerError),
    #[error(
        "the prompt is {} tokens, which leaves no room for an answer in the model's {} tokens",
        tokens.0,
        context.0
    )]
    TooLong {
        tokens: TokenCount,
        context: TokenCount,
    },
}

/// Why a model's metadata gives no prompter.
#[derive(Debug, thiserror::Error)]
pub enum PrompterError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("the model's chat template does not compile: {0}")]
    Template(#[from] TemplateError),
    #[error("the model's vocabulary holds no token {}", .0.0)]
    Token(TokenId),
}

/// Renders conversations with the model's chat template, and tokenizes them.
pub struct Prompter {
    template: ChatTemplate,
    tokenizer: Arc<Tokenizer>,
    /// How many tokens the model reads, prompt and answer together.
    context: TokenCount,
}

impl Prompter {
    #[must_use]
    pub fn new(template: ChatTemplate, tokenizer: Arc<Tokenizer>, context: TokenCount) -> Self {
        Self {
            template,
            tokenizer,
            context,
        }
    }

    /// The prompter of the model whose metadata is `metadata`: its chat template, given the texts
    /// of `tokenizer`'s sentence start, empty without one, and end.
    ///
    /// # Errors
    ///
    /// [`PrompterError`] when the metadata lacks the template or the vocabulary, the template does
    /// not compile, or the vocabulary lacks the sentence start or end.
    pub fn from_metadata(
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
        let source = metadata.str("tokenizer.chat_template")?.to_owned();
        let template = ChatTemplate::new(source, bos, eos)?;
        Ok(Self::new(template, tokenizer, context))
    }

    /// The tokens of `messages`, ending where the assistant's answer begins, with its reasoning when
    /// `thinking` is on.
    ///
    /// # Errors
    ///
    /// [`PromptError`] when the template refuses the conversation, or its tokens fill the
    /// context.
    pub fn prompt(
        &self,
        messages: &[Message],
        thinking: Thinking,
    ) -> Result<Vec<TokenId>, PromptError> {
        probes::prompt_start(messages.len());
        let tokens = self.tokens(messages, thinking);
        probes::prompt_done(tokens.as_ref().map_or(0, Vec::len));
        let tokens = tokens?;
        let count = TokenCount(u32::try_from(tokens.len()).unwrap_or(u32::MAX));
        if count >= self.context {
            return Err(PromptError::TooLong {
                tokens: count,
                context: self.context,
            });
        }
        Ok(tokens)
    }

    /// Bounds a prompt and its answer together to `context` tokens, where that is fewer.
    pub fn limit(&mut self, context: TokenCount) {
        self.context = self.context.min(context);
    }

    /// The tokens of `messages` rendered by the template.
    fn tokens(
        &self,
        messages: &[Message],
        thinking: Thinking,
    ) -> Result<Vec<TokenId>, PromptError> {
        let text = self.template.render(messages, true, thinking)?;
        Ok(self.tokenizer.encode(&text)?)
    }
}
