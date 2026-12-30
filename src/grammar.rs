//! What an answer may say, where its request demands a form: a grammar that tells after each token which
//! may follow. The `llguidance` crate reads and runs it.

pub mod answer;
#[cfg(test)]
pub mod fixture;
#[cfg(test)]
mod tests;

use crate::sampler::Allowed;
use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokens::{TokenCount, TokenId};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use serde_json::{Map, Value, json};
use std::fmt;
use std::sync::Arc;

/// White space between the parts of a JSON text: a space, or a new line and what indents it. A bound keeps
/// a model from writing white space without an end.
const SPACE: &str = r" |\n[ \t]{0,40}";

/// Why an answer cannot be held to a grammar.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GrammarError {
    /// The library cannot read it, for this reason.
    #[error("{0}")]
    Unreadable(String),
    /// It demands more than can be enforced.
    #[error("yas cannot enforce all of it: {}", .0.join("; "))]
    Unenforced(Vec<String>),
    /// The library gave up on a grammar it has read.
    #[error("the answer's grammar cannot go on: {0}")]
    Stuck(String),
}

/// A model's vocabulary as grammars read it.
pub struct Vocabulary {
    factory: ParserFactory,
    count: TokenCount,
}

impl Vocabulary {
    /// The vocabulary of `tokenizer`, where each of `ends`, one at least, ends an answer.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Unreadable`] when the library does not take it.
    pub fn new(tokenizer: Arc<Tokenizer>, ends: &[TokenId]) -> Result<Self, GrammarError> {
        let unread = |err: &dyn fmt::Display| GrammarError::Unreadable(err.to_string());
        let count = tokenizer.count();
        let tokens: TokEnv = Arc::new(Tokens::new(tokenizer, ends).map_err(|err| unread(&err))?);
        let mut factory = ParserFactory::new_simple(&tokens).map_err(|err| unread(&err))?;
        // The log lines of the library would go to the terminal.
        factory.quiet();
        factory.limits_mut().verbose_errors = false;
        Ok(Self { factory, count })
    }

    /// The grammar that `source` writes in the library's dialect of Lark.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Unreadable`] when it is none, or its schemas are none.
    pub fn grammar(&self, source: String) -> Result<Grammar, GrammarError> {
        let parser = (self.factory).create_parser(TopLevelGrammar::from_lark(source));
        let mut matcher = Matcher::new(parser);
        if let Some(err) = matcher.get_error() {
            return Err(GrammarError::Unreadable(reason(&err).to_owned()));
        }
        Ok(Grammar {
            unenforced: matcher.grammar_warnings(),
            matcher: Box::new(matcher),
            allowed: SimpleVob::new(),
            count: self.count,
        })
    }
}

/// Why the library cannot read a grammar, from its error `err`: without the place, and the source in the lines
/// after it, which the request's client did not write.
fn reason(err: &str) -> &str {
    let line = err.lines().next().unwrap_or_default();
    match line.split_once("): ") {
        Some((place, reason)) if place.starts_with("at ") => reason,
        _ => line,
    }
}

/// The form of one answer, and how far the answer has come in it.
#[derive(Clone)]
pub struct Grammar {
    matcher: Box<Matcher>,
    /// What it demands and cannot be enforced, as the library tells it.
    unenforced: Vec<String>,
    /// The tokens last allowed.
    allowed: SimpleVob,
    /// The tokens of the vocabulary.
    count: TokenCount,
}

impl Grammar {
    /// What of its schemas is not enforced, in words that name the keywords.
    #[must_use]
    pub fn unenforced(&self) -> &[String] {
        &self.unenforced
    }

    /// The grammar, where it enforces all that it demands.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Unenforced`] where it does not.
    pub fn strict(self) -> Result<Self, GrammarError> {
        if self.unenforced.is_empty() {
            Ok(self)
        } else {
            Err(GrammarError::Unenforced(self.unenforced))
        }
    }

    /// The tokens that may follow, those that end the answer among them where it may end, and `also` that one.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Stuck`] when none may, or the library gives up.
    pub fn allowed(&mut self, also: Option<TokenId>) -> Result<Allowed<'_>, GrammarError> {
        self.allowed = (self.matcher.compute_mask_or_eos())
            .map_err(|err| GrammarError::Stuck(err.to_string()))?;
        if let Some(also) = also {
            self.allowed.allow_token(also.0);
        }
        Allowed::new(self.allowed.as_slice())
            .ok_or_else(|| GrammarError::Stuck("no token may follow".into()))
    }

    /// Goes on with `token`, one of those allowed.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Stuck`] when it was not allowed, or the library gives up.
    pub fn take(&mut self, token: TokenId) -> Result<(), GrammarError> {
        (self.matcher.consume_token(token.0)).map_err(|err| GrammarError::Stuck(err.to_string()))
    }

    /// Goes on with `text`, and says whether it was allowed.
    pub fn take_text(&mut self, text: &str) -> bool {
        let tokens = (self.matcher.tok_env()).map(|env| env.tokenize_bytes(text.as_bytes()));
        tokens.is_ok_and(|tokens| self.matcher.consume_tokens(&tokens).is_ok())
    }

    /// The tokens that must follow, up to where the answer has a choice.
    pub fn forced(&mut self) -> Vec<TokenId> {
        let tokens = self.matcher.compute_ff_tokens();
        tokens.into_iter().map(TokenId).collect()
    }

    /// How many of `tokens` may follow one after another.
    pub fn follows(&mut self, tokens: &[TokenId]) -> usize {
        // The library gives up on a token outside the vocabulary, which logits may be told for.
        let TokenCount(count) = self.count;
        let known = tokens
            .iter()
            .map(|token| token.0)
            .take_while(|token| *token < count);
        let known: Vec<u32> = known.collect();
        self.matcher.validate_tokens(&known).unwrap_or(0)
    }

    /// Whether the answer is complete and nothing but its end may follow.
    #[must_use]
    pub fn is_over(&self) -> bool {
        self.matcher.is_stopped()
    }
}

impl fmt::Debug for Grammar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grammar")
            .field("unenforced", &self.unenforced)
            .field("over", &self.is_over())
            .finish_non_exhaustive()
    }
}

/// `text` as a literal of a grammar's source.
#[must_use]
pub fn literal(text: &str) -> String {
    // JSON leaves DEL as it is, which a literal may not hold.
    Value::from(text).to_string().replace('\u{7f}', r"\u007f")
}

/// Any value of `schema`, a JSON schema, as a grammar's source writes it. What the library cannot enforce of
/// the schema is left out, and told by [`Grammar::unenforced`].
#[must_use]
pub fn value_of(schema: &Value) -> String {
    let mut schema = match schema {
        Value::Bool(true) => Map::new(),
        Value::Object(schema) => schema.clone(),
        other => return format!("%json {other}"),
    };
    let options = json!({"whitespace_pattern": SPACE, "lenient": true});
    schema.insert("x-guidance".into(), options);
    format!("%json {}", Value::Object(schema))
}

/// The tokens of a vocabulary, as the library asks for them.
struct Tokens {
    tokenizer: Arc<Tokenizer>,
    trie: TokTrie,
}

impl Tokens {
    fn new(tokenizer: Arc<Tokenizer>, ends: &[TokenId]) -> Result<Self, TokenizerError> {
        let TokenCount(count) = tokenizer.count();
        let words = (0..count).map(TokenId).map(|token| {
            Ok(match tokenizer.control_text(token) {
                // The library knows a token that is no text by this byte in front.
                Some(name) => [&[TokTrie::SPECIAL_TOKEN_MARKER][..], name.as_bytes()].concat(),
                None => tokenizer.bytes(token)?.to_vec(),
            })
        });
        let words = words.collect::<Result<Vec<_>, TokenizerError>>()?;
        let ends: Vec<u32> = ends.iter().map(|end| end.0).collect();
        let trie = TokTrie::from(&TokRxInfo::new(count, ends[0]), &words).with_eos_tokens(&ends);
        Ok(Self { tokenizer, trie })
    }

    /// The tokens the model reads `text` as, or others of the same text where it reads a control token in it.
    fn encode(&self, text: &str) -> Vec<u32> {
        let tokens = self.tokenizer.encode_shown(text).unwrap_or_default();
        let bytes = tokens
            .iter()
            .filter_map(|&token| self.tokenizer.bytes(token).ok());
        if bytes.flatten().eq(text.as_bytes()) {
            tokens.into_iter().map(|TokenId(token)| token).collect()
        } else {
            self.trie.greedy_tokenize(text.as_bytes())
        }
    }
}

impl TokenizerEnv for Tokens {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        (self.trie).tokenize_with_greedy_fallback(bytes, |text| self.encode(text))
    }
}
