//! Text to tokens and back, for the byte-level BPE vocabulary a GGUF file carries.

use crate::model_files::{Metadata, MetadataError, Value};
use crate::tokens::{TokenCount, TokenId};
use crate::tools::Syntax;
use std::borrow::Cow;
use tokenizers::AddedToken;
use tokenizers::SplitDelimiterBehavior;
use tokenizers::decoders::byte_level::ByteLevel;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::normalizers::NFC;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

/// The splits that the `tokenizer.json` of DeepSeek-V4.1 and of Hy4.1 Flash make before BPE, which GGUF names
/// `joyai-llm` and `hy_v4`.
const JOYAI_LLM: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// The split the `tokenizer.json` of Qwen4 and of Qwen3.8-Flash-Next make before BPE, which GGUF
/// names `qwen4` and, where it follows composing the text's accents (NFC), `qwen35`.
const QWEN: [&str; 1] = [
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// The split that the `tekken.json` of Mistral 5 makes before BPE, which GGUF names `tekken-num3`:
/// its digits go in threes from a number's end.
const TEKKEN_NUM3: [&str; 1] = [
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// The split that the `tokenizer.json` of GLM-5.4 makes before BPE, which GGUF names `glm4`.
const GLM4: [&str; 1] = [
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// What a vocabulary does to text before the merges of BPE.
struct Before {
    /// The splits, one after another, into the pieces BPE takes each alone.
    splits: &'static [&'static str],
    /// Whether the text's accents are composed first (NFC).
    composes: bool,
    /// Whether a piece that is a token is that token, whatever the merges make of it.
    whole: bool,
}

impl Before {
    /// What the vocabularies that GGUF gives the pre-tokenizer `name` do.
    fn of(name: &str) -> Option<Self> {
        let splits = |splits| Self {
            splits,
            composes: false,
            whole: false,
        };
        Some(match name {
            "joyai-llm" | "hy_v4" => splits(&JOYAI_LLM),
            "qwen4" => splits(&QWEN),
            "qwen35" => Self {
                composes: true,
                ..splits(&QWEN)
            },
            "glm4" => Self {
                whole: true,
                ..splits(&GLM4)
            },
            "tekken-num3" => Self {
                whole: true,
                ..splits(&TEKKEN_NUM3)
            },
            _ => return None,
        })
    }
}

/// GGUF's `tokenizer.ggml.token_type` for tokens that steer the model and are never text.
const CONTROL: u64 = 3;
/// GGUF's `tokenizer.ggml.token_type` for tokens matched whole in text.
const USER_DEFINED: u64 = 4;
/// The tokens that mark an answer's reasoning, which its text shows as it does those of its tool
/// calls, whatever their type.
pub(crate) const REASONING: [[&str; 2]; 2] = [["<think>", "</think>"], ["[THINK]", "[/THINK]"]];
/// The metadata that names the tokens an answer may end with: a sequence's end, a turn's, a
/// message's, and what fills a sequence up past its end.
const ENDS: [&str; 4] = [
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
    "tokenizer.ggml.padding_token_id",
];

/// Why a tokenizer could not be built or used.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error(transparent)]
    Metadata(#[from] MetadataError),
    #[error("tokenizer model `{0}` is unsupported")]
    Model(String),
    #[error("pre-tokenizer `{0}` is unsupported")]
    PreTokenizer(String),
    #[error("{types} token types for {tokens} tokens")]
    Types { tokens: usize, types: usize },
    #[error("token {0:?} is listed twice")]
    Duplicate(String),
    #[error("merge {0:?} is not two tokens")]
    Merge(String),
    #[error("token id {} is outside the vocabulary", .0.0)]
    Unknown(TokenId),
    #[error("the tokenizer failed")]
    Library(#[source] tokenizers::Error),
}

/// Encodes text to tokens and decodes tokens to the bytes of their text.
pub struct Tokenizer {
    encoder: tokenizers::Tokenizer,
    /// Every token's text, token `i` at `text[offsets[i]..offsets[i + 1]]`.
    text: Vec<u8>,
    offsets: Vec<usize>,
    bos: Option<TokenId>,
    eos: TokenId,
    /// The tokens the metadata names that an answer may end with.
    ends: Vec<TokenId>,
    /// Whether each token is a control token, by its id.
    control: Vec<bool>,
    /// The marks whose tokens the vocabulary writes with a suffix, each with its token.
    suffixed: Vec<(&'static str, String)>,
}

impl Tokenizer {
    /// Builds the tokenizer a model's `tokenizer.ggml.*` metadata describes.
    ///
    /// # Errors
    ///
    /// [`TokenizerError`] when the metadata is missing, malformed, or names an unsupported
    /// model or pre-tokenizer.
    pub fn from_metadata(metadata: &Metadata) -> Result<Self, TokenizerError> {
        let model = metadata.str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(TokenizerError::Model(model.to_owned()));
        }
        let name = metadata.str("tokenizer.ggml.pre")?;
        let before =
            Before::of(name).ok_or_else(|| TokenizerError::PreTokenizer(name.to_owned()))?;
        let tokens = strings(metadata, "tokenizer.ggml.tokens")?;
        let types = types(metadata, &tokens)?;
        let merges = strings(metadata, "tokenizer.ggml.merges")?
            .into_iter()
            .map(|merge| match merge.split_once(' ') {
                Some((a, b)) => Ok((a.to_owned(), b.to_owned())),
                None => Err(TokenizerError::Merge(merge.to_owned())),
            })
            .collect::<Result<_, _>>()?;

        let mut vocab = Vocab::with_capacity(tokens.len());
        for (id, &token) in (0..).zip(&tokens) {
            if vocab.insert(token.to_owned(), id).is_some() {
                return Err(TokenizerError::Duplicate(token.to_owned()));
            }
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(before.whole)
            .build()
            .map_err(TokenizerError::Library)?;
        let mut pre_tokenizers = before
            .splits
            .iter()
            .map(|&regex| {
                Split::new(
                    SplitPattern::Regex(regex.to_owned()),
                    SplitDelimiterBehavior::Isolated,
                    false,
                )
                .map(PreTokenizerWrapper::Split)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(TokenizerError::Library)?;
        pre_tokenizers.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
            false, true, false,
        )));

        let mut encoder = tokenizers::Tokenizer::new(bpe);
        encoder
            .with_normalizer(before.composes.then_some(NFC))
            .map_err(TokenizerError::Library)?
            .with_pre_tokenizer(Some(Sequence::new(pre_tokenizers)))
            .with_decoder(Some(ByteLevel::default()));
        let whole = |kind| {
            tokens
                .iter()
                .zip(&types)
                .filter(move |&(_, &t)| t == kind)
                .map(move |(&token, _)| AddedToken::from(token, kind == CONTROL).normalized(false))
        };
        encoder
            .add_special_tokens(whole(CONTROL))
            .and_then(|_| encoder.add_tokens(whole(USER_DEFINED)))
            .map_err(TokenizerError::Library)?;

        let alphabet = byte_alphabet();
        let mut text = Vec::new();
        let mut offsets = Vec::with_capacity(tokens.len() + 1);
        offsets.push(0);
        for (&token, &kind) in tokens.iter().zip(&types) {
            match kind {
                CONTROL => {}
                USER_DEFINED => push_bytes(&mut text, mark(token).unwrap_or(token), &alphabet),
                _ => push_bytes(&mut text, token, &alphabet),
            }
            offsets.push(text.len());
        }

        let id = |key| -> Result<TokenId, TokenizerError> {
            let id = TokenId(u32::try_from(metadata.u64(key)?).unwrap_or(u32::MAX));
            if (id.0 as usize) < tokens.len() {
                Ok(id)
            } else {
                Err(TokenizerError::Unknown(id))
            }
        };
        let eos = id("tokenizer.ggml.eos_token_id")?;
        let control: Vec<bool> = types.iter().map(|&kind| kind == CONTROL).collect();
        let ends = (ENDS.into_iter().filter_map(|key| id(key).ok()))
            .filter(|&end| end == eos || control[end.0 as usize])
            .collect();
        Ok(Self {
            bos: (metadata.get("tokenizer.ggml.bos_token_id").is_some())
                .then(|| id("tokenizer.ggml.bos_token_id"))
                .transpose()?,
            eos,
            ends,
            control,
            suffixed: suffixed(&tokens, &types),
            encoder,
            text,
            offsets,
        })
    }

    /// The tokens of `text`, with control tokens written in it read as those tokens.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Library`] if the BPE model cannot encode the text.
    pub fn encode(&self, text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        let encoding = self
            .encoder
            .encode_fast(text, false)
            .map_err(TokenizerError::Library)?;
        Ok(encoding.get_ids().iter().copied().map(TokenId).collect())
    }

    /// The tokens of `text` as an answer shows it, each mark in it read as the token the vocabulary has for it.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Library`] if the BPE model cannot encode the text.
    pub fn encode_shown(&self, text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        let mut text = Cow::Borrowed(text);
        for (mark, token) in &self.suffixed {
            if text.contains(mark) {
                text = Cow::Owned(text.replace(mark, token));
            }
        }
        self.encode(&text)
    }

    /// A decoder for one stream of generated tokens.
    #[must_use]
    pub fn decoder(&self) -> Decoder<'_> {
        Decoder {
            tokenizer: self,
            pending: Vec::new(),
        }
    }

    /// The token that begins a sequence, when the vocabulary has one.
    #[must_use]
    pub fn bos(&self) -> Option<TokenId> {
        self.bos
    }

    /// The token that ends a sequence.
    #[must_use]
    pub fn eos(&self) -> TokenId {
        self.eos
    }

    /// The tokens the metadata names that an answer may end with, the end of a sequence among them.
    #[must_use]
    pub fn ends(&self) -> &[TokenId] {
        &self.ends
    }

    /// How many tokens the vocabulary holds.
    #[must_use]
    pub fn count(&self) -> TokenCount {
        TokenCount::of(self.control.len())
    }

    /// Whether the vocabulary holds `token`.
    #[must_use]
    pub fn holds(&self, token: TokenId) -> bool {
        (token.0 as usize) < self.control.len()
    }

    /// Whether `token` steers the model and is never text, as the token that begins a turn does.
    #[must_use]
    pub fn is_control(&self, token: TokenId) -> bool {
        (self.control.get(token.0 as usize)).is_some_and(|&control| control)
    }

    /// How control token `token` is written in a prompt's text; `None` for other tokens.
    #[must_use]
    pub fn control_text(&self, token: TokenId) -> Option<String> {
        self.is_control(token)
            .then(|| self.encoder.id_to_token(token.0))
            .flatten()
    }

    /// The bytes of text `token` stands for, none for a control token.
    pub(crate) fn bytes(&self, token: TokenId) -> Result<&[u8], TokenizerError> {
        let i = token.0 as usize;
        match self.offsets.get(i..=i + 1) {
            Some(&[start, end]) => Ok(&self.text[start..end]),
            _ => Err(TokenizerError::Unknown(token)),
        }
    }
}

/// The mark of an answer's reasoning or calls that `token` is, without the suffix that its vocabulary may give it, as
/// in `<think:opensource>`; none for other tokens.
fn mark(token: &str) -> Option<&'static str> {
    let calls = Syntax::ALL.iter().flat_map(|syntax| syntax.marks());
    let mut marks = calls.chain(REASONING.iter().flatten()).copied();
    let named = token
        .strip_suffix('>')
        .and_then(|open| open.split_once(':'));
    marks.find(|mark| {
        let suffixed = named.is_some_and(|(name, _)| mark.strip_suffix('>') == Some(name));
        *mark == token || suffixed
    })
}

/// The marks that `tokens` of these `types` write with a suffix, each with its token.
fn suffixed(tokens: &[&str], types: &[u64]) -> Vec<(&'static str, String)> {
    let marks = (tokens.iter().zip(types)).filter(|&(_, &kind)| kind == USER_DEFINED);
    marks
        .filter_map(|(&token, _)| Some((mark(token)?, token.to_owned())))
        .filter(|(mark, token)| mark != token)
        .collect()
}

/// The type of each of `tokens`, those that mark parts of an answer's text as text of their own.
fn types(metadata: &Metadata, tokens: &[&str]) -> Result<Vec<u64>, TokenizerError> {
    let mut types = metadata.u64s("tokenizer.ggml.token_type")?;
    if types.len() != tokens.len() {
        return Err(TokenizerError::Types {
            tokens: tokens.len(),
            types: types.len(),
        });
    }
    for (token, kind) in tokens.iter().zip(&mut types) {
        if *kind == CONTROL && mark(token).is_some() {
            *kind = USER_DEFINED;
        }
    }
    Ok(types)
}

/// Turns a stream of tokens into text, holding back bytes until they finish a character.
pub struct Decoder<'a> {
    tokenizer: &'a Tokenizer,
    pending: Vec<u8>,
}

impl Decoder<'_> {
    /// The text `token` completes; control tokens add none.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Unknown`] for an id outside the vocabulary.
    pub fn push(&mut self, token: TokenId) -> Result<String, TokenizerError> {
        self.pending.extend_from_slice(self.tokenizer.bytes(token)?);
        let mut text = String::new();
        let mut kept = 0;
        let mut chunks = self.pending.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            text.push_str(chunk.valid());
            let invalid = chunk.invalid();
            if chunks.peek().is_none() && unfinished(invalid) {
                kept = invalid.len();
            } else if !invalid.is_empty() {
                text.push(char::REPLACEMENT_CHARACTER);
            }
        }
        self.pending.drain(..self.pending.len() - kept);
        Ok(text)
    }

    /// The text left at the end of the stream, an unfinished character as U+FFFD.
    #[must_use]
    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.pending).into_owned()
    }
}

/// Whether `bytes` begin a character that more bytes could finish.
fn unfinished(bytes: &[u8]) -> bool {
    std::str::from_utf8(bytes).is_err_and(|e| e.error_len().is_none())
}

/// For each char up to U+0143, the byte GPT-2's byte-level alphabet writes as that char:
/// printable bytes as themselves, the others in order from U+0100.
fn byte_alphabet() -> [Option<u8>; 324] {
    let mut alphabet = [None; 324];
    let mut next = 256;
    for byte in 0..=255 {
        if matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
            alphabet[usize::from(byte)] = Some(byte);
        } else {
            alphabet[next] = Some(byte);
            next += 1;
        }
    }
    alphabet
}

/// `bytes` written in GPT-2's byte-level alphabet.
pub(crate) fn byte_level(bytes: &[u8]) -> String {
    let mut chars = ['\0'; 256];
    for (c, byte) in ('\0'..).zip(byte_alphabet()) {
        if let Some(byte) = byte {
            chars[usize::from(byte)] = c;
        }
    }
    bytes.iter().map(|&byte| chars[usize::from(byte)]).collect()
}

/// Appends the bytes `token` stands for: its chars read through the byte-level alphabet when
/// all of them are in it, as the library's decoder does, else its own UTF-8.
fn push_bytes(text: &mut Vec<u8>, token: &str, alphabet: &[Option<u8>; 324]) {
    let start = text.len();
    for c in token.chars() {
        let Some(byte) = alphabet.get(c as usize).copied().flatten() else {
            text.truncate(start);
            text.extend_from_slice(token.as_bytes());
            return;
        };
        text.push(byte);
    }
}

fn strings<'a>(metadata: &'a Metadata, key: &str) -> Result<Vec<&'a str>, MetadataError> {
    metadata
        .array(key)?
        .iter()
        .map(|value| match value {
            Value::String(s) => Ok(s.as_str()),
            _ => Err(MetadataError::Type {
                key: key.to_owned(),
                expected: "an array of strings",
            }),
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;
