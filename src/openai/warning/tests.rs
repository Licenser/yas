use crate::openai::{ChatCompletionRequest, Level, ReasoningEffort};
use crate::prompt::form::Stage;
use proptest::prelude::*;
use serde_json::{Value, json};

fn read(request: Value) -> ChatCompletionRequest {
    serde_json::from_value(request).unwrap()
}

/// A request with an item of each kind that holds fields.
fn full() -> Value {
    json!({
        "model": "any",
        "messages": [
            {"role": "developer", "name": "ops", "content": [{"type": "text", "text": "Be brief."}]},
            {"role": "user", "name": "ada", "content": "Hi"},
            {"role": "assistant", "name": "yas", "content": null, "reasoning_content": "So.", "tool_calls": [
                {"id": "one", "type": "function",
                 "function": {"name": "ls", "arguments": "{\"path\": \"/\"}"}},
            ]},
            {"role": "tool", "name": "ls", "tool_call_id": "one", "content": "bin"},
        ],
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_tokens": 5,
        "chat_template_kwargs": {"enable_thinking": true},
        "tools": [
            {"type": "function", "function": {
                "name": "ls",
                "description": "Lists a directory.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                "strict": true,
            }},
        ],
        "tool_choice": "auto",
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "bin", "schema": {"type": "object"}, "strict": true,
        }},
    })
}

/// The place of each object in `value` that yas reads by its fields, from `place` on: as
/// [`Value::pointer`] takes it, and as a warning writes it.
fn objects(value: &Value, pointer: &str, place: &str, found: &mut Vec<(String, String)>) {
    match value {
        Value::Object(fields) => {
            found.push((pointer.to_owned(), place.to_owned()));
            let schemas = ["parameters", "schema"];
            let read = (fields.iter()).filter(|(name, _)| !schemas.contains(&name.as_str()));
            for (name, value) in read {
                let place = format!("{place}{name}");
                let place = if value.is_array() { place } else { place + "." };
                objects(value, &format!("{pointer}/{name}"), &place, found);
            }
        }
        Value::Array(items) => {
            for (at, item) in items.iter().enumerate() {
                objects(
                    item,
                    &format!("{pointer}/{at}"),
                    &format!("{place}[]."),
                    found,
                );
            }
        }
        _ => {}
    }
}

/// A request whose every field is read is told of none.
#[test]
fn a_request_that_is_read_whole_is_told_nothing() {
    assert_eq!(read(full()).unread(), Vec::<String>::new());
}

proptest! {
    /// A field yas does not read is told by its place wherever in a request it stands, unless it is
    /// null.
    #[test]
    fn an_unread_field_is_told_wherever_it_stands(
        at in any::<prop::sample::Index>(),
        value in prop_oneof![Just(json!(1)), Just(json!({"deep": true})), Just(Value::Null)],
    ) {
        let mut request = full();
        let mut places = Vec::new();
        objects(&request, "", "", &mut places);
        prop_assert_eq!(places.len(), 14);
        let (pointer, place) = at.get(&places);
        request.pointer_mut(pointer).unwrap()["made_up"] = value.clone();
        let told = if value.is_null() { vec![] } else { vec![format!("{place}made_up")] };
        prop_assert_eq!(read(request).unread(), told);
    }
}

/// What each field without an effect is told by, for a model that tells `low` and `high` apart.
#[test]
fn a_field_without_an_effect_is_told_with_the_reason() {
    use ReasoningEffort::{High, Low, Max, Medium, Minimal, Xhigh};
    let level = |effort, reads: &[ReasoningEffort]| Level {
        effort,
        reads: reads.to_vec(),
    };
    let told_apart = [
        level(Low, &[Low, Minimal]),
        level(High, &[High, Medium, Xhigh, Max]),
    ];
    let on = json!({"enable_thinking": true});
    let off = json!({"enable_thinking": false});
    let budget = json!({"reasoning_budget_tokens": 9});
    let switch = "chat_template_kwargs.enable_thinking";
    for (asked, start, expected) in [
        (json!({}), Stage::Text, None),
        (
            json!({"user": "a"}),
            Stage::Text,
            Some(("user", "not read")),
        ),
        (
            json!({"top_logprobs": 2}),
            Stage::Text,
            Some(("top_logprobs", "`logprobs`")),
        ),
        (json!({"top_logprobs": 0}), Stage::Text, None),
        (
            json!({"top_logprobs": 2, "logprobs": true}),
            Stage::Text,
            None,
        ),
        (
            budget.clone(),
            Stage::Text,
            Some(("reasoning_budget_tokens", "no reasoning")),
        ),
        (budget.clone(), Stage::Begun, None),
        (json!({"reasoning_budget_tokens": -1}), Stage::Text, None),
        (json!({"reasoning_effort": "low"}), Stage::Reasoning, None),
        (json!({"reasoning_effort": "none"}), Stage::Text, None),
        (
            json!({"reasoning_effort": "medium"}),
            Stage::Reasoning,
            Some(("reasoning_effort", "\"high\"")),
        ),
        (
            json!({"reasoning_effort": "low", "chat_template_kwargs": off}),
            Stage::Text,
            Some(("reasoning_effort", "turns thinking off")),
        ),
        (
            json!({"reasoning_effort": "low"}),
            Stage::Text,
            Some(("reasoning_effort", "opens no reasoning")),
        ),
        (
            json!({"chat_template_kwargs": on}),
            Stage::Text,
            Some((switch, "opens no reasoning")),
        ),
        (
            json!({"chat_template_kwargs": off}),
            Stage::Reasoning,
            Some((switch, "all the same")),
        ),
    ] {
        let mut request = asked.clone();
        request["messages"] = json!([]);
        let warnings = read(request).warnings(&told_apart, true, start);
        let Some((param, why)) = expected else {
            assert_eq!(warnings, [], "{asked}");
            continue;
        };
        let [warning] = &warnings[..] else {
            panic!("{asked}: {warnings:?}");
        };
        assert_eq!(warning.param, param, "{asked}");
        assert!(
            warning.message.contains(why),
            "{asked}: {}",
            warning.message
        );
    }
    let asked = read(json!({"messages": [], "reasoning_effort": "low"}));
    let [warning] = &asked.warnings(&[], true, Stage::Reasoning)[..] else {
        panic!("one warning");
    };
    assert!(
        warning.message.contains("every effort"),
        "{}",
        warning.message
    );
}

/// A request for no thinking is told that it has no effect where the model cannot be kept from it
/// and is free to begin with it, as Mistral 5 does; one for thinking gets what it asks for.
#[test]
fn no_thinking_is_told_to_have_no_effect_on_a_model_that_always_thinks() {
    let switch = "chat_template_kwargs.enable_thinking";
    let kwargs = |enable: bool| json!({"chat_template_kwargs": {"enable_thinking": enable}});
    for (asked, param) in [
        (
            json!({"reasoning_effort": "none"}),
            Some("reasoning_effort"),
        ),
        (kwargs(false), Some(switch)),
        (kwargs(true), None),
        (json!({}), None),
    ] {
        let mut request = asked.clone();
        request["messages"] = json!([]);
        let request = read(request);
        let told = |turns_off, start| -> Vec<String> {
            let warnings = request.warnings(&[], turns_off, start).into_iter();
            warnings.map(|warning| warning.param).collect()
        };
        assert_eq!(told(false, Stage::Begun), Vec::from_iter(param), "{asked}");
        assert_eq!(told(true, Stage::Begun), Vec::<String>::new(), "{asked}");
    }
}
