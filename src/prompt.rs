//! Turns a conversation into the tokens the model reads.

#[cfg(test)]
mod tests;

use crate::chat::{ChatTemplate, TemplateError};
use crate::openai::Message;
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

    /// The tokens of `messages`, ending where the assistant's answer begins.
    ///
    /// # Errors
    ///
    /// [`PromptError`] when the template refuses the conversation, or its tokens fill the
    /// context.
    pub fn prompt(&self, messages: &[Message]) -> Result<Vec<TokenId>, PromptError> {
        let text = self.template.render(messages, true)?;
        let tokens = self.tokenizer.encode(&text)?;
        let count = TokenCount(u32::try_from(tokens.len()).unwrap_or(u32::MAX));
        if count >= self.context {
            return Err(PromptError::TooLong {
                tokens: count,
                context: self.context,
            });
        }
        Ok(tokens)
    }
}
