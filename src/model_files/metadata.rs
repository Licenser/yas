//! The settings that a model's files state.

use crate::tokens::TokenId;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

/// The key-value metadata of a model, which keeps what was read of it.
#[derive(Debug, Default)]
pub struct Metadata(pub(super) HashMap<String, Stated>);

/// A value that metadata states, and whether anything read it.
#[derive(Debug)]
pub(super) struct Stated {
    pub(super) value: Value,
    read: AtomicBool,
}

/// Why a metadata value could not be read.
#[derive(Debug, thiserror::Error)]
pub enum MetadataError {
    #[error("metadata `{key}` is missing")]
    Missing { key: String },
    #[error("metadata `{key}` is not {expected}")]
    Type { key: String, expected: &'static str },
}

impl FromIterator<(String, Value)> for Metadata {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(pairs: I) -> Self {
        let stated = |(key, value)| {
            let read = AtomicBool::new(false);
            (key, Stated { value, read })
        };
        Self(pairs.into_iter().map(stated).collect())
    }
}

impl Metadata {
    /// The value at `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        let stated = self.0.get(key)?;
        stated.read.store(true, Ordering::Relaxed);
        Some(&stated.value)
    }

    /// Every setting with its value.
    pub(super) fn pairs(&self) -> impl Iterator<Item = (String, Value)> {
        (self.0.iter()).map(|(key, stated)| (key.clone(), stated.value.clone()))
    }

    /// The same metadata, unread, with `value` at `key`.
    #[cfg(test)]
    pub(crate) fn with(&self, key: &str, value: Value) -> Self {
        let stated = self.0.iter().map(|(key, s)| (key.clone(), s.value.clone()));
        stated.chain([(key.to_owned(), value)]).collect()
    }

    /// The keys that start with `prefix` and were never read, in order.
    #[must_use]
    pub fn unread(&self, prefix: &str) -> Vec<&str> {
        let unread = self
            .0
            .iter()
            .filter(|(_, stated)| !stated.read.load(Ordering::Relaxed));
        let mut keys: Vec<&str> = unread
            .map(|(key, _)| key.as_str())
            .filter(|key| key.starts_with(prefix))
            .collect();
        keys.sort_unstable();
        keys
    }

    /// An integer of any width or sign, when it is not negative.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn u64(&self, key: &str) -> Result<u64, MetadataError> {
        let value = self.require(key)?;
        integer(value)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| wrong(key, "a non-negative integer"))
    }

    /// An integer of any width or sign.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else, or one past an `i64`.
    pub fn i64(&self, key: &str) -> Result<i64, MetadataError> {
        let value = integer(self.require(key)?).and_then(|n| i64::try_from(n).ok());
        value.ok_or_else(|| wrong(key, "an integer"))
    }

    /// A float of either width.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn f32(&self, key: &str) -> Result<f32, MetadataError> {
        float(self.require(key)?).ok_or_else(|| wrong(key, "a float"))
    }

    /// A boolean.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn bool(&self, key: &str) -> Result<bool, MetadataError> {
        match self.require(key)? {
            Value::Bool(v) => Ok(*v),
            _ => Err(wrong(key, "a boolean")),
        }
    }

    /// A string.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn str(&self, key: &str) -> Result<&str, MetadataError> {
        match self.require(key)? {
            Value::String(v) => Ok(v),
            _ => Err(wrong(key, "a string")),
        }
    }

    /// An array.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn array(&self, key: &str) -> Result<&[Value], MetadataError> {
        match self.require(key)? {
            Value::Array(v) => Ok(v),
            _ => Err(wrong(key, "an array")),
        }
    }

    /// The token of the text `text`, where the vocabulary has one.
    #[must_use]
    pub fn token_of(&self, text: &str) -> Option<TokenId> {
        let texts = self.array("tokenizer.ggml.tokens").ok()?;
        let is_it = |token: &Value| matches!(token, Value::String(token) if token == text);
        let id = texts.iter().position(is_it)?;
        u32::try_from(id).ok().map(TokenId)
    }

    /// An array of integers of any width or sign, when none is negative.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn u64s(&self, key: &str) -> Result<Vec<u64>, MetadataError> {
        self.array(key)?
            .iter()
            .map(|value| integer(value).and_then(|n| u64::try_from(n).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| wrong(key, "an array of non-negative integers"))
    }

    /// An array of floats of either width.
    ///
    /// # Errors
    ///
    /// When the key is missing or holds anything else.
    pub fn f32s(&self, key: &str) -> Result<Vec<f32>, MetadataError> {
        self.array(key)?
            .iter()
            .map(float)
            .collect::<Option<_>>()
            .ok_or_else(|| wrong(key, "an array of floats"))
    }

    fn require(&self, key: &str) -> Result<&Value, MetadataError> {
        self.get(key)
            .ok_or_else(|| MetadataError::Missing { key: key.into() })
    }

    /// A split setting; files outside a split have none.
    pub(super) fn split_value(&self, key: &str) -> Option<u64> {
        self.get(key)
            .and_then(integer)
            .and_then(|n| u64::try_from(n).ok())
    }
}

/// The integer that `value` holds, of any width or sign.
pub(super) fn integer(value: &Value) -> Option<i128> {
    match *value {
        Value::U8(v) => Some(v.into()),
        Value::I8(v) => Some(v.into()),
        Value::U16(v) => Some(v.into()),
        Value::I16(v) => Some(v.into()),
        Value::U32(v) => Some(v.into()),
        Value::I32(v) => Some(v.into()),
        Value::U64(v) => Some(v.into()),
        Value::I64(v) => Some(v.into()),
        _ => None,
    }
}

fn float(value: &Value) -> Option<f32> {
    match *value {
        Value::F32(v) => Some(v),
        #[expect(clippy::cast_possible_truncation, reason = "model settings fit f32")]
        Value::F64(v) => Some(v as f32),
        _ => None,
    }
}

fn wrong(key: &str, expected: &'static str) -> MetadataError {
    MetadataError::Type {
        key: key.into(),
        expected,
    }
}
