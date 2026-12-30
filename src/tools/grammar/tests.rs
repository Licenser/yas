use super::super::{CallReader, Part, Syntax};
use crate::grammar::fixture::{WORDS, wandered, written};
use crate::grammar::{Grammar, GrammarError};
use crate::openai::{FunctionCall, Tool};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::{select, subsequence};
use serde_json::{Map, Value, json};
use std::slice;

/// A tool `name` with these `parameters`, `strict` or not.
fn tool(name: &str, parameters: &Value, strict: bool) -> Tool {
    let function = json!({"name": name, "parameters": parameters, "strict": strict});
    serde_json::from_value(json!({"type": "function", "function": function})).unwrap()
}

/// A tool that writes `lines` to a `path` in a `mode`, of which only the path is required.
fn write(strict: bool) -> Tool {
    let properties = json!({
        "path": {"type": "string"},
        "lines": {"type": "integer"},
        "mode": {"enum": ["new", "old"]},
    });
    let parameters = json!({
        "type": "object",
        "properties": properties,
        "required": ["path"],
        "additionalProperties": false,
    });
    tool("write", &parameters, strict)
}

/// The grammar of an answer that calls all of `tools`, once or more.
fn calling(syntax: Syntax, tools: &[Tool], once: bool) -> Result<Grammar, GrammarError> {
    let called: Vec<usize> = (0..tools.len()).collect();
    let rules = syntax.rules(tools, &called, once).map_err(|(_, err)| err)?;
    WORDS.grammar(format!("start: calls\n{rules}"))
}

/// An answer of `calls`, each a name and its arguments, as models write them in `syntax`.
fn answer(syntax: Syntax, calls: &[(&str, Value)]) -> String {
    let bare = |value: &Value| (value.as_str()).map_or_else(|| value.to_string(), str::to_owned);
    let one = |(name, arguments): &(&str, Value)| {
        let arguments = arguments.as_object().unwrap();
        match syntax {
            Syntax::Qwen => {
                let parameters = arguments.iter().map(|(key, value)| {
                    format!("<parameter={key}>\n{}\n</parameter>\n", bare(value))
                });
                let parameters: String = parameters.collect();
                format!("<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>")
            }
            Syntax::DeepSeek => {
                let parameters = arguments.iter().map(|(key, value)| {
                    let (string, value) = (value.is_string(), bare(value));
                    format!(
                        "<｜DSML｜ parameter name=\"{key}\" string=\"{string}\">{value}</｜DSML｜ parameter>"
                    )
                });
                let parameters: Vec<String> = parameters.collect();
                let parameters = parameters.join("\n");
                format!("<｜DSML｜ invoke name=\"{name}\">\n{parameters}\n</｜DSML｜ invoke>")
            }
            Syntax::Mistral => {
                format!("[TOOL_CALLS]{name}[ARGS]{}", Value::from(arguments.clone()))
            }
            Syntax::Glm | Syntax::Hy => {
                let arguments = arguments.iter().map(|(key, value)| {
                    let value = bare(value);
                    format!("<arg_key>{key}</arg_key><arg_value>{value}</arg_value>")
                });
                format!(
                    "<tool_call>{name}{}</tool_call>",
                    arguments.collect::<String>()
                )
            }
        }
    };
    let calls: Vec<String> = calls.iter().map(one).collect();
    match syntax {
        Syntax::Qwen => calls.join("\n"),
        Syntax::DeepSeek => format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", calls.join("\n")),
        Syntax::Mistral | Syntax::Glm => calls.concat(),
        Syntax::Hy => format!("<tool_calls>{}</tool_calls>", calls.concat()),
    }
}

/// The calls that yas reads in `answer`, which holds no text beside them.
fn read(syntax: Syntax, tools: &[Tool], answer: &str) -> Vec<FunctionCall> {
    let mut reader = CallReader::new(syntax, tools);
    let mut parts = reader.push(answer);
    assert_eq!(reader.opened(), None, "{answer}");
    parts.extend(reader.finish());
    let calls = parts.into_iter().filter_map(|part| match part {
        Part::Call(call) => Some(call),
        Part::Markup(_) => None,
        Part::Text(text) => panic!("{text:?} in {answer}"),
    });
    calls.collect()
}

/// Calls of a strict tool are written as its model writes them, with its schema's arguments and no others.
#[test]
fn a_strict_call_has_the_arguments_of_its_schema() {
    let tools = [write(true), tool("now", &json!({}), true)];
    for syntax in Syntax::ALL {
        for whole in [
            vec![("write", json!({"path": "a.txt", "lines": 3, "mode": "new"}))],
            vec![("write", json!({"path": "def f():\n    \"\"\"</p>\"\"\"\n"}))],
            vec![
                ("now", json!({})),
                ("write", json!({"path": "b", "mode": "old"})),
            ],
        ] {
            let whole = answer(syntax, &whole);
            let mut grammar = calling(syntax, &tools, false).unwrap();
            assert_eq!(
                written(&mut grammar, &whole),
                (whole.len(), true),
                "{whole}"
            );
        }
        for (name, arguments) in [
            ("erase", json!({"path": "a"})),
            ("now", json!({"path": "a"})),
            ("write", json!({"lines": 3})),
            ("write", json!({"path": "a", "lines": "three"})),
            ("write", json!({"path": "a", "mode": "newer"})),
            ("write", json!({"path": "a", "owner": "b"})),
        ] {
            let wrong = answer(syntax, &[(name, arguments)]);
            let mut grammar = calling(syntax, &tools, false).unwrap();
            let (reaches, _) = written(&mut grammar, &wrong);
            assert!(reaches < wrong.len(), "{wrong}");
        }
    }
}

/// V4 writes the tags without the space and names the block `tool_calls`.
#[test]
fn deepseeks_calls_may_be_written_in_v4s_spelling() {
    let v4_1 = answer(
        Syntax::DeepSeek,
        &[("write", json!({"path": "a", "lines": 3}))],
    );
    let v4 = v4_1
        .replace("｜ calls", "｜tool_calls")
        .replace("｜ ", "｜");
    for strict in [true, false] {
        let mut grammar = calling(Syntax::DeepSeek, &[write(strict)], false).unwrap();
        assert_eq!(written(&mut grammar, &v4), (v4.len(), true));
    }
}

/// The arguments of a tool that is not strict are free, its name and the syntax are not.
#[test]
fn a_call_that_is_not_strict_has_any_arguments() {
    let tools = [write(false)];
    for syntax in Syntax::ALL {
        let free = answer(
            syntax,
            &[("write", json!({"owner": "b </p>\n", "lines": [3]}))],
        );
        let mut grammar = calling(syntax, &tools, false).unwrap();
        assert_eq!(written(&mut grammar, &free), (free.len(), true), "{free}");
        let wrong = answer(syntax, &[("erase", json!({"path": "a"}))]);
        let mut grammar = calling(syntax, &tools, false).unwrap();
        assert!(written(&mut grammar, &wrong).0 < wrong.len(), "{wrong}");
    }
}

/// An answer that is to hold one call is over after it.
#[test]
fn a_single_call_ends_the_answer() {
    let one = ("write", json!({"path": "a"}));
    for syntax in Syntax::ALL {
        let mut grammar = calling(syntax, &[write(true)], true).unwrap();
        let whole = answer(syntax, slice::from_ref(&one));
        assert_eq!(written(&mut grammar, &whole), (whole.len(), true));
        assert!(grammar.is_over(), "{whole}");
        let two = answer(syntax, &[one.clone(), one.clone()]);
        let mut grammar = calling(syntax, &[write(true)], true).unwrap();
        assert!(written(&mut grammar, &two).0 < two.len(), "{two}");
    }
}

/// What a syntax of tags cannot enforce of a strict schema is refused by its name. A text with a pattern is
/// written as JSON where the syntax takes that.
#[test]
fn what_a_syntax_cannot_enforce_is_refused_by_name() {
    let text = json!({"type": "string"});
    let pattern = json!({"properties": {"a": {"type": "string", "pattern": "^[ab]+$"}}});
    for (parameters, name) in [
        (json!({"properties": {"a": text}, "anyOf": [{}]}), "`anyOf`"),
        (
            json!({"properties": {"a": text}, "required": ["b"]}),
            "`required`",
        ),
        (
            json!({"properties": {"a": {"items": {"$ref": "#"}}}}),
            "`$ref`",
        ),
        (
            json!({"additionalProperties": {"type": "string"}}),
            "`additionalProperties`",
        ),
        (pattern.clone(), "`pattern`"),
    ] {
        let tools = [tool("f", &parameters, true)];
        for syntax in [Syntax::Qwen, Syntax::DeepSeek, Syntax::Glm, Syntax::Hy] {
            let refused = calling(syntax, &tools, false);
            if syntax == Syntax::DeepSeek && name == "`pattern`" {
                continue;
            }
            let Err(GrammarError::Unenforced(what)) = refused else {
                panic!("{parameters} in {syntax:?}");
            };
            assert!(what.concat().contains(name), "{what:?}");
        }
    }
    let tools = [tool("f", &pattern, true)];
    let quoted = |value: &str| {
        let bare = answer(Syntax::DeepSeek, &[("f", json!({"a": value}))]);
        bare.replace(
            &format!("\"true\">{value}"),
            &format!("\"false\">\"{value}\""),
        )
    };
    let reaches = |answer: &str| {
        let mut grammar = calling(Syntax::DeepSeek, &tools, false).unwrap();
        written(&mut grammar, answer).0
    };
    assert_eq!(reaches(&quoted("abba")), quoted("abba").len());
    assert!(reaches(&quoted("abc")) < quoted("abc").len());
}

/// The definitions the schemas below refer to.
fn definitions() -> Value {
    json!({"Short": {"type": "string", "minLength": 1, "maxLength": 3}})
}

/// Whether a value is one of a schema.
type Fits = fn(&Value) -> bool;

/// A schema whose values are short, whatever is picked of them, and whether a value is one of it.
fn parameter() -> impl Strategy<Value = (Value, Fits)> {
    let schemas: Vec<(Value, Fits)> = vec![
        (json!({"type": "string", "maxLength": 4}), |value| {
            value.as_str().is_some_and(|text| text.chars().count() <= 4)
        }),
        (json!({"$ref": "#/$defs/Short"}), |value| {
            (value.as_str()).is_some_and(|text| (1..=3).contains(&text.chars().count()))
        }),
        (json!({"enum": ["red", "a b", null]}), |value| {
            [json!("red"), json!("a b"), json!(null)].contains(value)
        }),
        (
            json!({"anyOf": [{"const": "x"}, {"type": "null"}]}),
            |value| [json!("x"), json!(null)].contains(value),
        ),
        (
            json!({"type": "integer", "minimum": 0, "maximum": 99}),
            |value| {
                value
                    .as_f64()
                    .is_some_and(|number| (0.0..100.0).contains(&number))
            },
        ),
        (json!({"type": ["boolean", "null"]}), |value| {
            value.is_boolean() || value.is_null()
        }),
        (
            json!({"type": "array", "items": {"$ref": "#/$defs/Short"}, "maxItems": 2}),
            |value| value.as_array().is_some_and(|items| items.len() <= 2),
        ),
    ];
    select(schemas)
}

proptest! {
    /// Whatever is picked of the tokens allowed, yas reads calls of the tools in it, with the arguments that
    /// their schemas demand.
    #[test]
    fn every_call_the_grammar_allows_is_read(
        syntax in select(&Syntax::ALL[..]),
        parameters in vec(parameter(), 3),
        required in subsequence(vec!["a", "b_c", "ü"], 0..=3),
        once in any::<bool>(),
        seed in any::<i64>(),
    ) {
        let names = ["a", "b_c", "ü"];
        let schemas = names.map(str::to_owned).into_iter().zip(parameters.iter());
        let properties: Map<String, Value> =
            schemas.map(|(name, (schema, _))| (name, schema.clone())).collect();
        let schema = json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
            "$defs": definitions(),
        });
        let tools = [tool("do_it", &schema, true), tool("now", &json!({}), true)];
        let mut grammar = calling(syntax, &tools, once).unwrap();
        prop_assert!(grammar.unenforced().is_empty());
        let Some(answer) = wandered(&mut grammar, seed, 600) else {
            return Ok(());
        };
        let calls = read(syntax, &tools, &answer);
        prop_assert!(if once { calls.len() == 1 } else { !calls.is_empty() }, "{}", answer);
        for FunctionCall { name, arguments } in calls {
            if name == "now" {
                prop_assert!(arguments.0.is_empty(), "{}", answer);
                continue;
            }
            prop_assert_eq!(&name, "do_it");
            prop_assert!(required.iter().all(|name| arguments.0.contains_key(*name)), "{}", answer);
            for (name, value) in &arguments.0 {
                let at = names.iter().position(|known| known == name);
                let (_, fits) = &parameters[at.expect("a parameter of the schema")];
                prop_assert!(fits(value), "{} in {}", value, answer);
            }
        }
    }
}
