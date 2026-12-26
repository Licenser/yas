//! The text of a profile: JSON whose lines a person can read, a measurement to each.

use serde_json::{Number, Value};
use std::iter;

/// The longest line, past which a list or section has a line for each of its values.
const WIDEST: usize = 160;

/// The digits that a number with a fraction keeps, more than any time is measured to.
const DIGITS: usize = 6;

/// `value` as text.
pub(super) fn of(value: Value) -> String {
    let mut text = String::new();
    lay_out(&rounded(value), 0, &mut text);
    text.push('\n');
    text
}

/// `value` with [`DIGITS`] digits to each number that has a fraction.
pub(super) fn rounded(value: Value) -> Value {
    match value {
        Value::Number(number) if number.is_f64() => {
            let short = number
                .as_f64()
                .map(|float| format!("{float:.*e}", DIGITS - 1));
            let short = short.and_then(|text| Number::from_f64(text.parse().ok()?));
            Value::Number(short.unwrap_or(number))
        }
        Value::Array(values) => values.into_iter().map(rounded).collect(),
        Value::Object(values) => (values.into_iter())
            .map(|(name, value)| (name, rounded(value)))
            .collect(),
        value => value,
    }
}

/// Adds `value` to `text`, which stands `deep` in lists and sections: on this line where it fits, or else each of its
/// own values on one below.
fn lay_out(value: &Value, deep: usize, text: &mut String) {
    let whole = value.to_string();
    let values: Vec<(String, &Value)> = match value {
        Value::Array(values) => values.iter().map(|value| (String::new(), value)).collect(),
        Value::Object(values) => (values.iter())
            .map(|(name, value)| (format!("{}: ", Value::from(name.as_str())), value))
            .collect(),
        _ => Vec::new(),
    };
    if values.is_empty() || 2 * deep + whole.len() <= WIDEST {
        text.push_str(&whole);
        return;
    }
    let ends = if value.is_array() {
        ['[', ']']
    } else {
        ['{', '}']
    };
    let line = |text: &mut String, deep: usize| {
        text.push('\n');
        text.extend(iter::repeat_n("  ", deep));
    };
    text.push(ends[0]);
    for (at, (name, value)) in values.into_iter().enumerate() {
        if at > 0 {
            text.push(',');
        }
        line(text, deep + 1);
        text.push_str(&name);
        lay_out(value, deep + 1, text);
    }
    line(text, deep);
    text.push(ends[1]);
}
