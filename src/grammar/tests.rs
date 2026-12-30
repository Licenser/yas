use super::fixture::{END, WORDS, wandered, written};
use super::{Grammar, GrammarError, Vocabulary, literal, value_of};
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::{TOKENIZER, VOCABULARY, metadata, strings};
use crate::tokens::TokenId;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::subsequence;
use serde_json::{Map, Value, json};
use std::sync::Arc;

/// The grammar of one value of `schema`.
fn of(schema: &Value) -> Result<Grammar, GrammarError> {
    WORDS.grammar(format!("start: {}", value_of(schema)))
}

fn person() -> Value {
    json!({
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": false,
    })
}

/// A value of the schema is written whole, the answer ends with it, and neither another value nor text around it is.
#[test]
fn an_answer_is_a_value_of_its_schema_and_nothing_else() {
    for whole in [
        r#"{"name": "Al", "age": 3}"#,
        r#"{"name":"Zoë \"Z\"","age":-12}"#,
        "{\n  \"name\": \"A\",\n  \"age\": 40\n}",
    ] {
        let mut grammar = of(&person()).unwrap();
        assert_eq!(written(&mut grammar, whole), (whole.len(), true), "{whole}");
        assert!(grammar.is_over(), "{whole}");
    }
    for (text, reaches) in [
        ("Sure: {", 0),
        (r#"{"age": 3}"#, 2),
        (r#"{"name": 3}"#, 9),
        (r#"{"name": "Al"}"#, 13),
        (r#"{"name": "Al", "age": 3} "#, 24),
    ] {
        let mut grammar = of(&person()).unwrap();
        let (at, ends) = written(&mut grammar, text);
        assert_eq!((at, ends), (reaches, reaches == 24), "{text}");
    }
}

/// White space ends: a space, or a new line that is indented by 40 characters at most.
#[test]
fn white_space_between_the_parts_is_bounded() {
    let reaches = |text: &str| written(&mut of(&person()).unwrap(), text).0;
    assert_eq!(reaches("{  \"name\""), 2);
    assert_eq!(reaches("{\n\n"), 2);
    let indented = |by: usize| format!("{{\n{}\"name\"", " ".repeat(by));
    assert_eq!(reaches(&indented(40)), indented(40).len());
    assert_eq!(reaches(&indented(41)), 42);
}

/// A keyword the library cannot enforce is told by its name, the rest of the schema holds, and a strict
/// grammar is refused.
#[test]
fn what_is_not_enforced_is_told_by_name() {
    let schema = json!({"type": "array", "items": {"type": "integer"}, "uniqueItems": true});
    let mut grammar = of(&schema).unwrap();
    assert!(grammar.unenforced().concat().contains("uniqueItems"));
    assert_eq!(written(&mut grammar, "[1, 1]"), (6, true));
    assert_eq!(written(&mut of(&schema).unwrap(), "[true]").0, 1);
    let refused = of(&schema).unwrap().strict().unwrap_err();
    assert!(refused.to_string().contains("uniqueItems"), "{refused}");
    assert!(of(&person()).unwrap().strict().is_ok());
}

#[test]
fn a_schema_that_is_none_is_refused() {
    for schema in [
        json!({"type": "nonsense"}),
        json!({"$ref": "#/$defs/missing"}),
        json!(false),
        json!(5),
    ] {
        let refused = of(&schema).unwrap_err();
        assert!(matches!(refused, GrammarError::Unreadable(_)), "{refused}");
    }
}

/// A text that names a control token is written as text, by none of the vocabulary's control tokens.
#[test]
fn the_name_of_a_control_token_is_text() {
    let name = TOKENIZER.control_text(END).unwrap();
    let whole = format!("\"{name}\"");
    let mut grammar = of(&json!({"const": name})).unwrap();
    assert_eq!(written(&mut grammar, &whole), (whole.len(), true));
    let text = "a\"b\\c\n\u{7f}é";
    let mut grammar = WORDS.grammar(format!("start: {}", literal(text))).unwrap();
    assert_eq!(written(&mut grammar, text), (text.len(), true));
}

/// Where the answer has no choice the tokens to come are told, which leaves it where it is, and each is then the
/// only one allowed.
#[test]
fn the_tokens_that_must_follow_are_told() {
    let whole = r#""colour of the house""#;
    let mut grammar = of(&json!({"const": "colour of the house"})).unwrap();
    let forced = grammar.forced();
    assert!(forced.len() > 1);
    assert_eq!(grammar.forced(), forced);
    assert_eq!(grammar.follows(&forced), forced.len());
    let mut text = Vec::new();
    for token in forced {
        let allowed = grammar.allowed(None).unwrap();
        let all = (0..TOKENIZER.count().0).map(TokenId);
        assert_eq!(all.filter(|token| allowed.holds(*token)).count(), 1);
        assert!(allowed.holds(token));
        grammar.take(token).unwrap();
        text.extend_from_slice(TOKENIZER.bytes(token).unwrap());
    }
    assert!(whole.as_bytes().starts_with(&text));
    assert_eq!(
        of(&json!({"type": ["integer", "string"]}))
            .unwrap()
            .forced(),
        []
    );
}

/// A mark that must follow is the token the vocabulary has for it, also where that is written with a suffix.
#[test]
fn a_mark_that_must_follow_is_its_own_token() {
    let (open, close) = (TokenId(738), TokenId(739));
    for suffix in ["", ":own"] {
        let mut tokens = VOCABULARY.tokens.clone();
        tokens[open.0 as usize] = format!("<tool_call{suffix}>");
        tokens[close.0 as usize] = format!("</tool_call{suffix}>");
        let vocabulary = metadata(|pairs| {
            let named = |pair: &&mut (&str, _)| pair.0 == "tokenizer.ggml.tokens";
            pairs.iter_mut().find(named).unwrap().1 = strings(&tokens);
        });
        let tokenizer = Tokenizer::from_metadata(&vocabulary).unwrap();
        let words = Vocabulary::new(Arc::new(tokenizer), &[END]).unwrap();
        let source = r#"start: "<tool_call>the house</tool_call>""#;
        let forced = words.grammar(source.to_owned()).unwrap().forced();
        assert_eq!((forced[0], forced.last()), (open, Some(&close)), "{suffix}");
        assert!(forced.len() > 2);
    }
}

/// Of tokens that would come one after another those in front of the first that is not allowed may follow, and
/// one outside the vocabulary never does.
#[test]
fn the_tokens_that_may_follow_are_counted() {
    let mut grammar = of(&person()).unwrap();
    let tokens = |text: &str| TOKENIZER.encode(text).unwrap();
    let (right, wrong) = (tokens(r#"{"name": "Al", "age": "#), tokens("true"));
    assert_eq!(grammar.follows(&right), right.len());
    assert_eq!(grammar.follows(&[&right[..], &wrong].concat()), right.len());
    assert_eq!(grammar.follows(&wrong), 0);
    let beyond = [&right[..], &[TokenId(u32::MAX)]].concat();
    assert_eq!(grammar.follows(&beyond), right.len());
    assert_eq!(grammar.follows(&right), right.len());
}

/// Schemas whose values are short, whatever is picked of them.
fn schema() -> impl Strategy<Value = Value> {
    let leaf = prop_oneof![
        Just(json!({"type": "integer", "minimum": 0, "maximum": 99})),
        Just(json!({"type": "boolean"})),
        Just(json!({"type": ["string", "null"], "maxLength": 4})),
        Just(json!({"enum": ["red", "<think>", 7, null]})),
    ];
    leaf.prop_recursive(3, 12, 3, |inner| {
        let list = (inner.clone(), 0..2_usize).prop_map(
            |(items, least)| json!({"type": "array", "items": items, "minItems": least, "maxItems": 3}),
        );
        let names = subsequence(vec!["a", "b c", "ü"], 0..=3);
        let object = (vec(inner, 3), names).prop_map(|(schemas, required)| {
            let properties: Map<String, Value> = (["a", "b c", "ü"].map(str::to_owned).into_iter())
                .zip(schemas)
                .collect();
            json!({
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": false,
            })
        });
        prop_oneof![list, object]
    })
}

/// Whether `value` is one of `schema`, one that [`schema`] makes.
fn conforms(value: &Value, schema: &Value) -> bool {
    if let Some(values) = schema.get("enum") {
        return values.as_array().unwrap().contains(value);
    }
    match value {
        Value::Null => schema["type"].is_array(),
        Value::Bool(_) => schema["type"] == "boolean",
        Value::Number(number) => {
            let number = number.as_f64().unwrap();
            schema["type"] == "integer" && number.fract() == 0.0 && (0.0..100.0).contains(&number)
        }
        Value::String(text) => schema["type"].is_array() && text.chars().count() <= 4,
        Value::Array(items) => {
            let least = usize::try_from(schema["minItems"].as_u64().unwrap_or(0)).unwrap();
            schema["type"] == "array"
                && (least..=3).contains(&items.len())
                && items.iter().all(|item| conforms(item, &schema["items"]))
        }
        Value::Object(fields) => {
            let mut required = schema["required"].as_array().into_iter().flatten();
            let known = |(name, value): (&String, &Value)| {
                (schema["properties"].get(name)).is_some_and(|schema| conforms(value, schema))
            };
            schema["type"] == "object"
                && required.all(|name| fields.contains_key(name.as_str().unwrap()))
                && fields.iter().all(known)
        }
    }
}

proptest! {
    /// Whatever is picked of the tokens allowed, the answer is a value of its schema.
    #[test]
    fn every_answer_a_schema_allows_is_a_value_of_it(schema in schema(), seed in any::<i64>()) {
        let answer = wandered(&mut of(&schema).unwrap(), seed, 600);
        if let Some(answer) = answer {
            let value: Value = serde_json::from_str(&answer).unwrap();
            prop_assert!(conforms(&value, &schema), "{} of {}", answer, schema);
        }
    }
}
