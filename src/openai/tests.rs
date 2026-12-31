use super::{
    Arguments, AssistantMessage, ChatCompletion, ChatCompletionChunk, ChatCompletionRequest,
    Choice, ChoiceIndex, ChunkChoice, CompletionId, Content, ContentPart, Delta, ErrorBody,
    ErrorKind, ErrorResponse, FinishReason, FrequencyPenalty, Function, FunctionCall, ImageUrl,
    Level, LogitBias, Logprob, Logprobs, Message, MinP, Model, ModelId, ModelList, PresencePenalty,
    Reasoning, ReasoningBudget, ReasoningEffort, RepetitionPenalty, ResponseFormat, Role, Seed,
    Stop, StreamOptions, Temperature, Thinking, ThinkingMenu, Timings, TokenLogprob, Tool,
    ToolCall, ToolCallId, ToolChoice, TopK, TopLogprobs, TopP, UnixSeconds, Usage,
};
use crate::stats::Stretch;
use crate::tokens::{TokenCount, TokenId};
use proptest::collection::{hash_map, vec};
use proptest::option;
use proptest::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::time::Duration;

fn written(value: &impl Serialize) -> Value {
    serde_json::to_value(value).unwrap()
}

/// Token counts of one completion; two of them add up without overflowing `u32`.
fn token_count() -> impl Strategy<Value = TokenCount> {
    (0..=u32::MAX / 2).prop_map(TokenCount)
}

/// OpenAI's usage object for a prompt, the tokens kept of it and a completion, the total summed
/// independently of `Usage`.
fn usage_json(prompt: TokenCount, kept: TokenCount, completion: TokenCount) -> Value {
    json!({
        "prompt_tokens": prompt.0,
        "completion_tokens": completion.0,
        "total_tokens": u64::from(prompt.0) + u64::from(completion.0),
        "prompt_tokens_details": {"cached_tokens": kept.0}
    })
}

/// A stretch of `tokens` in `ms`.
fn stretch(tokens: u32, ms: u64) -> Stretch {
    Stretch {
        tokens: TokenCount(tokens),
        time: Duration::from_millis(ms),
    }
}

#[test]
fn timings_are_written_the_way_llama_cpp_writes_them() {
    assert_eq!(
        written(&Timings::new(stretch(500, 250), stretch(30, 1500))),
        json!({
            "prompt_n": 500, "prompt_ms": 250.0, "prompt_per_second": 2000.0,
            "predicted_n": 30, "predicted_ms": 1500.0, "predicted_per_second": 20.0
        })
    );
}

/// A prompt the model held whole still takes a call, and a clock may not move over a short one.
#[test]
fn timings_have_no_speed_without_tokens_or_time() {
    assert_eq!(
        written(&Timings::new(stretch(0, 5), stretch(4, 0))),
        json!({"prompt_n": 0, "prompt_ms": 5.0, "predicted_n": 4, "predicted_ms": 0.0})
    );
}

/// `chat_template_kwargs` as a client may write it, with whether it asks for thinking or none.
fn template_kwargs() -> impl Strategy<Value = (Option<Value>, Option<Thinking>)> {
    prop_oneof![
        Just((None, None)),
        Just((Some(json!(null)), None)),
        Just((Some(json!({})), None)),
        Just((Some(json!({"enable_thinking": null})), None)),
        Just((Some(json!({"enable_thinking": false})), Some(Thinking::Off))),
        Just((Some(json!({"enable_thinking": true})), Some(Thinking::On))),
        Just((
            Some(json!({"enable_thinking": true, "reasoning_effort": "high"})),
            Some(Thinking::On)
        )),
    ]
}

/// Message content as OpenAI writes it, with the value it must read as.
fn content() -> impl Strategy<Value = (Value, Content)> {
    prop_oneof![
        any::<String>().prop_map(|text| (json!(text), Content::Text(text))),
        vec(part(), 0..4).prop_map(|parts| {
            let (sent, read): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
            (sent.into(), Content::Parts(read))
        }),
    ]
}

/// A part of a message as OpenAI writes it, with the value it must read as.
fn part() -> impl Strategy<Value = (Value, ContentPart)> {
    (any::<bool>(), any::<String>()).prop_map(|(picture, text)| {
        if picture {
            (
                json!({"type": "image_url", "image_url": {"url": text}}),
                ContentPart::ImageUrl {
                    image_url: ImageUrl { url: text },
                },
            )
        } else {
            (
                json!({"type": "text", "text": text}),
                ContentPart::Text { text },
            )
        }
    })
}

/// A JSON object without floats, its keys in any order.
fn object() -> impl Strategy<Value = Map<String, Value>> {
    let leaf = prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::from),
        any::<i64>().prop_map(Value::from),
        any::<String>().prop_map(Value::from),
    ];
    let value = leaf.prop_recursive(2, 8, 3, |inner| {
        prop_oneof![
            vec(inner.clone(), 0..3).prop_map(Value::Array),
            vec(("[a-z]{0,3}", inner), 0..3)
                .prop_map(|pairs| Value::Object(pairs.into_iter().collect())),
        ]
    });
    vec(("[a-z]{0,3}", value), 0..4).prop_map(|pairs| pairs.into_iter().collect())
}

/// A tool call as OpenAI writes it, with the value it must read as.
fn tool_call() -> impl Strategy<Value = (Value, ToolCall)> {
    (any::<String>(), any::<String>(), object()).prop_map(|(id, name, arguments)| {
        let text = Value::Object(arguments.clone()).to_string();
        let json = json!({
            "id": id,
            "type": "function",
            "function": {"name": name, "arguments": text}
        });
        let call = ToolCall {
            id: ToolCallId(id),
            function: FunctionCall {
                name,
                arguments: Arguments(arguments),
            },
        };
        (json, call)
    })
}

/// A tool as OpenAI writes it, with the value it must read as.
fn tool() -> impl Strategy<Value = (Value, Tool)> {
    let described = (
        option::of(any::<String>()),
        option::of(object()),
        option::of(any::<bool>()),
    );
    (any::<String>(), described).prop_map(|(name, (description, parameters, strict))| {
        let mut function = Map::new();
        function.insert("name".into(), json!(name));
        if let Some(description) = &description {
            function.insert("description".into(), json!(description));
        }
        if let Some(parameters) = &parameters {
            function.insert("parameters".into(), json!(parameters));
        }
        if let Some(strict) = strict {
            function.insert("strict".into(), json!(strict));
        }
        let function_read = Function {
            name,
            description,
            parameters,
            strict,
        };
        (
            json!({"type": "function", "function": function}),
            Tool {
                function: function_read,
            },
        )
    })
}

/// An assistant's message as OpenAI writes it, with the value it must read as.
fn assistant() -> impl Strategy<Value = (Value, Message)> {
    (
        option::of(content()),
        option::of(any::<String>()),
        option::of(vec(tool_call(), 0..3)),
    )
        .prop_map(|(content, reasoning, calls)| {
            let (content_json, content) = content.unzip();
            let mut json = json!({"role": "assistant", "content": content_json});
            if let Some(reasoning) = &reasoning {
                json["reasoning_content"] = json!(reasoning);
            }
            let calls: Option<(Vec<_>, Vec<_>)> = calls.map(|calls| calls.into_iter().unzip());
            let (calls_json, calls) = calls.unzip();
            if let Some(calls) = calls_json {
                json["tool_calls"] = Value::Array(calls);
            }
            let message = Message::Assistant {
                name: None,
                content,
                reasoning_content: reasoning,
                tool_calls: calls,
            };
            (json, message)
        })
}

/// A message as OpenAI writes it, with the value it must read as.
fn message() -> impl Strategy<Value = (Value, Message)> {
    prop_oneof![
        (prop_oneof![Just("system"), Just("developer")], content()).prop_map(
            |(role, (json, content))| (
                json!({"role": role, "content": json}),
                Message::System {
                    name: None,
                    content
                }
            )
        ),
        content().prop_map(|(json, content)| (
            json!({"role": "user", "content": json}),
            Message::User {
                name: None,
                content
            }
        )),
        assistant(),
        (any::<String>(), content()).prop_map(|(id, (json, content))| (
            json!({"role": "tool", "tool_call_id": id, "content": json}),
            Message::Tool {
                name: None,
                content,
                tool_call_id: ToolCallId(id)
            }
        )),
    ]
}

fn stop() -> impl Strategy<Value = Stop> {
    prop_oneof![
        any::<String>().prop_map(Stop::One),
        vec(any::<String>(), 0..4).prop_map(Stop::Many),
    ]
}

fn finish_reason() -> impl Strategy<Value = (FinishReason, &'static str)> {
    prop_oneof![
        Just((FinishReason::Stop, "stop")),
        Just((FinishReason::Length, "length")),
        Just((FinishReason::ToolCalls, "tool_calls")),
    ]
}

/// A sampling field with a value outside its range.
fn out_of_range() -> impl Strategy<Value = (&'static str, f32)> {
    prop_oneof![
        (-1e30_f32..0.0).prop_map(|value| ("temperature", value)),
        (2.0_f32..1e30)
            .prop_filter("above 2", |value| *value > 2.0)
            .prop_map(|value| ("temperature", value)),
        (-1e30_f32..0.0).prop_map(|value| ("top_p", value)),
        (1.0_f32..1e30)
            .prop_filter("above 1", |value| *value > 1.0)
            .prop_map(|value| ("top_p", value)),
        (-1e30_f32..0.0).prop_map(|value| ("min_p", value)),
        (1.0_f32..1e30)
            .prop_filter("above 1", |value| *value > 1.0)
            .prop_map(|value| ("min_p", value)),
        (penalty_name(), -1e30_f32..-2.0),
        (
            penalty_name(),
            (2.0_f32..1e30).prop_filter("above 2", |value| *value > 2.0)
        ),
        (-1e30_f32..=0.0).prop_map(|value| ("repetition_penalty", value)),
    ]
}

/// The fields of the penalties OpenAI's API has.
fn penalty_name() -> impl Strategy<Value = &'static str> {
    prop_oneof![Just("presence_penalty"), Just("frequency_penalty")]
}

/// A bias is a number from -100 to 100 under a token's id.
#[test]
fn logit_biases_out_of_range_and_for_no_token_are_refused() {
    for (biases, reason) in [
        (json!({"5": 1, "6": 100.5}), "`logit_bias`"),
        (json!({"5": -101}), "`logit_bias`"),
        (json!({"-1": 1}), "u32"),
        (json!({"Hello": 1}), "number"),
    ] {
        let body = json!({"messages": [], "logit_bias": biases});
        let refused = serde_json::from_value::<ChatCompletionRequest>(body).unwrap_err();
        assert!(refused.to_string().contains(reason), "{refused}");
    }
}

/// The template switch decides whether the model thinks; without one every effort but `none` has
/// it think, and without an effort too the request asks nothing. The template gets the effort while
/// the model thinks.
#[test]
fn an_effort_turns_thinking_on_where_no_switch_decides() {
    let asked = |effort: Option<&str>, kwargs: &Value| {
        let body = json!({
            "messages": [], "reasoning_effort": effort, "chat_template_kwargs": kwargs
        });
        serde_json::from_value::<ChatCompletionRequest>(body)
    };
    let switch = |enable: Value| json!({"enable_thinking": enable});
    let (on, off) = (Some(Thinking::On), Some(Thinking::Off));
    for (name, effort, thinking) in [
        (None, None, None),
        (Some("none"), None, off),
        (Some("minimal"), Some(ReasoningEffort::Minimal), on),
        (Some("low"), Some(ReasoningEffort::Low), on),
        (Some("medium"), Some(ReasoningEffort::Medium), on),
        (Some("high"), Some(ReasoningEffort::High), on),
        (Some("xhigh"), Some(ReasoningEffort::Xhigh), on),
        (Some("max"), Some(ReasoningEffort::Max), on),
    ] {
        for (kwargs, thinking) in [
            (json!(null), thinking),
            (switch(json!(null)), thinking),
            (switch(json!(true)), on),
            (switch(json!(false)), off),
        ] {
            let effort = effort.filter(|_| thinking == on);
            let reasoning = asked(name, &kwargs).unwrap().reasoning();
            assert_eq!(reasoning, Reasoning { thinking, effort }, "{kwargs}");
        }
    }
    let refused = asked(Some("extreme"), &json!(null))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("extreme"), "{refused}");
}

/// The limit of the reasoning is read under every name servers have for it, and does not have the
/// model think. No field, null and -1 leave the reasoning without one.
#[test]
fn a_reasoning_budget_is_read_under_every_name() {
    let asked = |name: &str, budget: Value| {
        let mut body = json!({"messages": []});
        body[name] = budget;
        serde_json::from_value::<ChatCompletionRequest>(body)
    };
    for name in [
        "reasoning_budget_tokens",
        "thinking_budget_tokens",
        "thinking_token_budget",
    ] {
        for (budget, most) in [
            (json!(1), Some(1)),
            (json!(4096), Some(4096)),
            (json!(i64::MAX), Some(u32::MAX)),
            (json!(-1), None),
            (json!(null), None),
        ] {
            let request = asked(name, budget).unwrap();
            let read = (request.reasoning_budget_tokens).and_then(ReasoningBudget::get);
            assert_eq!(read, most.map(TokenCount), "{name}");
            assert_eq!(request.thinking(), None, "{name}");
            assert!(request.unread().is_empty(), "{name}");
        }
        for budget in [0, -2, i64::MIN] {
            let refused = asked(name, json!(budget)).unwrap_err().to_string();
            assert!(refused.contains("`reasoning_budget_tokens`"), "{refused}");
            assert!(refused.contains("enable_thinking"), "{refused}");
        }
    }
}

/// A field yas does not read is told by its name, unless it is null or the model's.
#[test]
fn the_fields_a_request_sets_in_vain_are_known_by_name() {
    let body = json!({
        "model": "any",
        "messages": [],
        "max_tokens": 5,
        "n": null,
        "user": "someone",
        "service_tier": "auto",
        "chat_template_kwargs": {"enable_thinking": true, "tone": "kind", "style": null},
    });
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    assert_eq!(
        request.unread(),
        ["service_tier", "user", "chat_template_kwargs.tone"]
    );
    assert_eq!(request.thinking(), Some(Thinking::On));
}

/// A form is read as OpenAI writes it, or with its schema beside its type as llama.cpp's server reads it.
#[test]
fn the_form_of_an_answer_is_read() {
    let format = |format: Value| {
        let body = json!({"messages": [], "response_format": format});
        serde_json::from_value::<ChatCompletionRequest>(body)
            .map(|request| (request.unread(), request.response_format.unwrap()))
    };
    let (_, text) = format(json!({"type": "text"})).unwrap();
    assert!(matches!(text, ResponseFormat::Text { .. }));
    let schema = json!({"type": "array"});
    for given in [None, Some(schema.clone())] {
        let sent = json!({"type": "json_object", "schema": given});
        let (unread, object) = format(sent).unwrap();
        assert_eq!(unread, Vec::<String>::new());
        assert!(matches!(object, ResponseFormat::JsonObject { schema, .. } if schema == given));
    }
    let whole = json!({"name": "a", "description": "b", "schema": schema, "strict": true});
    let sent = json!({"type": "json_schema", "json_schema": whole});
    let (unread, demanded) = format(sent).unwrap();
    assert_eq!(unread, ["response_format.json_schema.description"]);
    let ResponseFormat::JsonSchema { json_schema, .. } = demanded else {
        panic!("a JSON schema");
    };
    assert_eq!(
        (json_schema.schema, json_schema.strict),
        (Some(schema), Some(true))
    );
    for none in [json!({"type": "xml"}), json!({"type": "json_schema"})] {
        assert!(format(none).is_err());
    }
}

/// An answer in JSON follows the request's schema, or is any object where there is none.
#[test]
fn a_form_in_json_has_a_schema() {
    let schema = json!({"type": "array"});
    let object = json!({"type": "object"});
    for (format, follows) in [
        (json!({"type": "text"}), None),
        (json!({"type": "json_object"}), Some(&object)),
        (
            json!({"type": "json_object", "schema": schema}),
            Some(&schema),
        ),
        (
            json!({"type": "json_schema", "json_schema": {}}),
            Some(&object),
        ),
        (
            json!({"type": "json_schema", "json_schema": {"schema": schema}}),
            Some(&schema),
        ),
    ] {
        let format: ResponseFormat = serde_json::from_value(format).unwrap();
        assert_eq!(format.schema().as_deref(), follows, "{format:?}");
    }
}

/// Log probabilities are told only to a request that sets `logprobs`, with as many of the
/// likeliest tokens as it asks for.
#[test]
fn a_request_is_scored_when_it_asks_for_logprobs() {
    for (asked, top) in [
        (json!({}), None),
        (json!({"logprobs": null}), None),
        (json!({"logprobs": false}), None),
        (json!({"logprobs": true}), Some(0)),
        (json!({"logprobs": true, "top_logprobs": null}), Some(0)),
        (json!({"logprobs": true, "top_logprobs": 20}), Some(20)),
    ] {
        let mut body = json!({"messages": []});
        let fields = asked.as_object().unwrap().clone();
        body.as_object_mut().unwrap().extend(fields);
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        assert_eq!(request.scored(), top.map(TopLogprobs), "{asked}");
    }
    let many = json!({"messages": [], "logprobs": true, "top_logprobs": 21});
    let refused = serde_json::from_value::<ChatCompletionRequest>(many).unwrap_err();
    assert!(refused.to_string().contains("`top_logprobs`"), "{refused}");
}

#[test]
fn log_probabilities_are_written_the_way_openai_writes_them() {
    let logprob = |token: &str, logprob, bytes: Option<&[u8]>| Logprob {
        token: token.into(),
        logprob,
        bytes: bytes.map(<[u8]>::to_vec),
    };
    let content = vec![TokenLogprob {
        token: logprob("Hi", -0.5, Some(b"Hi")),
        top_logprobs: vec![logprob("<end>", -1.5, None)],
    }];
    assert_eq!(
        written(&Logprobs { content }),
        json!({"content": [{
            "token": "Hi",
            "logprob": -0.5,
            "bytes": [72, 105],
            "top_logprobs": [{"token": "<end>", "logprob": -1.5, "bytes": null}]
        }]})
    );
}

/// The request of an answer that called a tool with `arguments`.
fn called_with(arguments: &str) -> Result<ChatCompletionRequest, serde_json::Error> {
    let call =
        json!({"id": "a", "type": "function", "function": {"name": "ls", "arguments": arguments}});
    serde_json::from_value(json!({"messages": [{"role": "assistant", "tool_calls": [call]}]}))
}

/// Clients write the arguments of a call that has none as an empty text too.
#[test]
fn a_call_without_arguments_may_write_them_empty() {
    let call = |arguments| called_with(arguments).unwrap().messages;
    assert_eq!(*call(""), *call("{}"));
}

/// vLLM's clients write -1 for every token, others 0.
#[test]
fn a_top_k_of_minus_one_is_every_token() {
    let read = |top_k: i64| {
        serde_json::from_value::<ChatCompletionRequest>(json!({"messages": [], "top_k": top_k}))
    };
    for (written, kept) in [(-1, 0), (0, 0), (40, 40), (i64::MAX, u32::MAX)] {
        assert_eq!(read(written).unwrap().top_k, Some(TopK(kept)), "{written}");
    }
    for negative in [-2, i64::MIN] {
        let refused = read(negative).unwrap_err().to_string();
        assert!(refused.contains("`top_k`"), "{refused}");
    }
}

#[test]
fn arguments_that_are_no_object_are_refused() {
    for arguments in ["[1]", "{\"path\": ", "5"] {
        let refused = called_with(arguments).unwrap_err().to_string();
        assert!(refused.contains("arguments"), "{refused}");
    }
}

#[test]
fn a_tool_choice_is_read_or_refused_by_name() {
    let read = |choice: Value| {
        let body = json!({"messages": [], "tool_choice": choice});
        serde_json::from_value::<ChatCompletionRequest>(body)
            .map(|request| request.tool_choice.unwrap())
    };
    let named = json!({"type": "function", "function": {"name": "ls"}});
    for (choice, is) in [
        (json!("auto"), ToolChoice::Auto),
        (json!("none"), ToolChoice::None),
        (json!("required"), ToolChoice::Required),
        (named, ToolChoice::Function("ls".into())),
    ] {
        assert_eq!(read(choice).unwrap(), is);
    }
    for choice in [json!("any"), json!({"type": "function"}), json!(1)] {
        let refused = read(choice).unwrap_err().to_string();
        assert!(refused.contains("tool_choice"), "{refused}");
    }
}

/// Whether a tool is strict is meant for the server: chat templates are given the tool without it.
#[test]
fn a_strict_tool_is_written_without_it() {
    let function = json!({"name": "ls", "strict": true});
    let tools = json!([{"type": "function", "function": function}]);
    let body = json!({"messages": [], "tools": tools});
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    assert_eq!(request.tools()[0].function.strict, Some(true));
    let without = json!({"type": "function", "function": {"name": "ls"}});
    assert_eq!(written(&request.tools()[0]), without);
    assert_eq!(request.unread(), Vec::<String>::new());
}

/// A page offers no thinking where that can be had, then each level the model tells apart, or
/// thinking alone where it tells none; the one the model takes by itself; and limits that double up
/// to half of the context. It offers nothing to choose where the model does the same either way.
#[test]
fn the_menu_offers_what_the_model_tells_apart_and_limits_within_its_context() {
    let none = Some(ReasoningEffort::None);
    let menu = ThinkingMenu::new(&[], true, none, TokenCount(9000));
    assert_eq!(
        written(&menu),
        json!({
            "levels": [
                {"effort": "none", "name": "Off", "reads": ["none"]},
                {"effort": "high", "name": "On",
                 "reads": ["minimal", "low", "medium", "high", "xhigh", "max"]},
            ],
            "default": "none",
            "budgets": [1024, 2048, 4096],
        })
    );
    let level = |effort, reads: &[ReasoningEffort]| Level {
        effort,
        reads: reads.to_vec(),
    };
    let low = level(ReasoningEffort::Low, &[ReasoningEffort::Low]);
    let more = [ReasoningEffort::Xhigh, ReasoningEffort::Max];
    let levels = [low, level(ReasoningEffort::Xhigh, &more)];
    assert_eq!(
        written(&ThinkingMenu::new(&levels, true, None, TokenCount(1000))),
        json!({
            "levels": [
                {"effort": "none", "name": "Off", "reads": ["none"]},
                {"effort": "low", "name": "Low", "reads": ["low"]},
                {"effort": "xhigh", "name": "Extra", "reads": ["xhigh", "max"]},
            ],
            "default": null,
            "budgets": [],
        })
    );
    let always = |levels| {
        let menu = written(&ThinkingMenu::new(levels, false, None, TokenCount(0)));
        menu["levels"].as_array().unwrap().clone()
    };
    let efforts: Vec<_> = (always(&levels).iter())
        .map(|level| level["effort"].clone())
        .collect();
    assert_eq!(efforts, ["low", "xhigh"]);
    assert_eq!(always(&[]), Vec::<Value>::new());
}

proptest! {
    /// Messages are written for a chat template in the form they were read in, but `developer`
    /// under its older name, a call's arguments as the object their text holds, and a picture
    /// without its file, which may be of megabytes.
    #[test]
    fn messages_are_written_as_read((json, message) in message()) {
        let mut expected = json;
        if expected["role"] == "developer" {
            expected["role"] = json!("system");
        }
        let calls = expected.get_mut("tool_calls").and_then(Value::as_array_mut);
        for call in calls.into_iter().flatten() {
            let arguments = &mut call["function"]["arguments"];
            *arguments = serde_json::from_str(arguments.as_str().unwrap()).unwrap();
        }
        let parts = expected.get_mut("content").and_then(Value::as_array_mut);
        for part in parts.into_iter().flatten() {
            if let Some(url) = part.pointer_mut("/image_url/url") {
                *url = json!("");
            }
        }
        prop_assert_eq!(written(&message), expected);
    }

    /// Tools are written for a chat template as they were read, their keys in the same order, but for whether
    /// they are strict.
    #[test]
    fn tools_are_written_as_read((json, tool) in tool()) {
        let mut told = json.clone();
        told["function"].as_object_mut().unwrap().remove("strict");
        prop_assert_eq!(serde_json::to_string(&tool).unwrap(), told.to_string());
        prop_assert_eq!(serde_json::from_value::<Tool>(json).unwrap(), tool);
    }

    #[test]
    fn requests_read_as_written(
        messages in vec(message(), 0..6),
        stream in option::of(any::<bool>()),
        include_usage in option::of(any::<bool>()),
        max_tokens in option::of((
            token_count(),
            prop_oneof![Just("max_tokens"), Just("max_completion_tokens")],
        )),
        temperature in option::of(0.0_f32..=2.0),
        top_p in option::of(0.0_f32..=1.0),
        stop in option::of(stop()),
        seed in option::of(any::<i64>()),
        (kwargs, thinking) in template_kwargs(),
        tools in option::of(vec(tool(), 0..3)),
        choice in option::of(prop_oneof![Just("auto"), Just("none")]),
    ) {
        let mut body = Map::new();
        body.insert("model".into(), json!("any-model"));
        body.insert("messages".into(), messages.iter().map(|(json, _)| json.clone()).collect());
        if let Some(stream) = stream {
            body.insert("stream".into(), json!(stream));
        }
        if let Some(include_usage) = include_usage {
            body.insert("stream_options".into(), json!({"include_usage": include_usage}));
        }
        if let Some((count, field)) = max_tokens {
            body.insert(field.into(), json!(count.0));
        }
        if let Some(temperature) = temperature {
            body.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(stop) = &stop {
            let stop = match stop {
                Stop::One(text) => json!(text),
                Stop::Many(texts) => json!(texts),
            };
            body.insert("stop".into(), stop);
        }
        if let Some(seed) = seed {
            body.insert("seed".into(), json!(seed));
        }
        if let Some(kwargs) = kwargs {
            body.insert("chat_template_kwargs".into(), kwargs);
        }
        if let Some(tools) = &tools {
            body.insert("tools".into(), tools.iter().map(|(json, _)| json.clone()).collect());
        }
        if let Some(choice) = choice {
            body.insert("tool_choice".into(), json!(choice));
        }

        let request: ChatCompletionRequest = serde_json::from_value(Value::Object(body)).unwrap();
        prop_assert_eq!(request.reasoning(), Reasoning { thinking, effort: None });
        let unread = request.unread();
        prop_assert!(unread.iter().all(|name| name == "chat_template_kwargs.reasoning_effort"));
        let offered: Vec<Tool> = (tools.into_iter().flatten())
            .map(|(_, tool)| tool)
            .filter(|_| choice != Some("none"))
            .collect();
        prop_assert_eq!(request.tools(), offered);
        prop_assert_eq!(
            &*request.messages,
            messages.into_iter().map(|(_, message)| message).collect::<Vec<_>>()
        );
        prop_assert_eq!(request.stream, stream.unwrap_or(false));
        prop_assert_eq!(
            request.stream_options,
            include_usage.map(|include_usage| StreamOptions { include_usage, ..StreamOptions::default() })
        );
        prop_assert_eq!(request.max_completion_tokens, max_tokens.map(|(count, _)| count));
        prop_assert_eq!(request.temperature, temperature.map(Temperature));
        prop_assert_eq!(request.top_p, top_p.map(TopP));
        prop_assert_eq!(request.stop, stop);
        prop_assert_eq!(request.seed, seed.map(Seed));
    }

    /// Cuts, penalties and biases are read as written, a null as an absent one.
    #[test]
    fn cuts_penalties_and_biases_read_as_written(
        top_k in option::of(any::<u32>()),
        min_p in option::of(0.0_f32..=1.0),
        presence in option::of(-2.0_f32..=2.0),
        frequency in option::of(-2.0_f32..=2.0),
        repetition in option::of(0.1_f32..10.0),
        biases in option::of(hash_map(any::<u32>(), -100.0_f32..=100.0, 0..4)),
    ) {
        let body = json!({
            "messages": [],
            "top_k": top_k,
            "min_p": min_p,
            "presence_penalty": presence,
            "frequency_penalty": frequency,
            "repetition_penalty": repetition,
            "logit_bias": biases,
        });
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        prop_assert_eq!(request.top_k, top_k.map(TopK));
        prop_assert_eq!(request.min_p, min_p.map(MinP));
        prop_assert_eq!(request.presence_penalty, presence.map(PresencePenalty));
        prop_assert_eq!(request.frequency_penalty, frequency.map(FrequencyPenalty));
        prop_assert_eq!(request.repetition_penalty, repetition.map(RepetitionPenalty));
        let biases = biases.map(|biases| {
            let biases = biases.into_iter();
            let biases = biases.map(|(token, bias)| (TokenId(token), LogitBias(bias)));
            biases.collect::<HashMap<_, _>>()
        });
        prop_assert!(request.unread().is_empty());
        prop_assert_eq!(request.logit_bias, biases);
    }

    #[test]
    fn sampling_values_out_of_range_are_refused_by_name((field, value) in out_of_range()) {
        let mut body = Map::new();
        body.insert("messages".into(), json!([]));
        body.insert(field.into(), json!(value));
        let err = serde_json::from_value::<ChatCompletionRequest>(Value::Object(body)).unwrap_err();
        prop_assert!(err.to_string().contains(field), "{}", err);
    }

    #[test]
    fn temperature_is_a_value_from_0_to_2(value in proptest::num::f32::ANY) {
        match Temperature::try_from(value) {
            Ok(temperature) => prop_assert!(temperature.get() >= 0.0 && temperature.get() <= 2.0),
            Err(_) => prop_assert!(value.is_nan() || value < 0.0 || value > 2.0),
        }
    }

    #[test]
    fn top_p_is_a_value_from_0_to_1(value in proptest::num::f32::ANY) {
        match TopP::try_from(value) {
            Ok(top_p) => prop_assert!(top_p.get() >= 0.0 && top_p.get() <= 1.0),
            Err(_) => prop_assert!(value.is_nan() || value < 0.0 || value > 1.0),
        }
    }

    #[test]
    fn min_p_is_a_value_from_0_to_1(value in proptest::num::f32::ANY) {
        match MinP::try_from(value) {
            Ok(min_p) => prop_assert!(min_p.get() >= 0.0 && min_p.get() <= 1.0),
            Err(_) => prop_assert!(value.is_nan() || value < 0.0 || value > 1.0),
        }
    }

    #[test]
    fn a_repetition_penalty_is_a_number_above_0(value in proptest::num::f32::ANY) {
        match RepetitionPenalty::try_from(value) {
            Ok(penalty) => prop_assert!(penalty.get() > 0.0 && penalty.get().is_finite()),
            Err(_) => prop_assert!(value.is_nan() || value <= 0.0 || value.is_infinite()),
        }
    }

    #[test]
    fn completions_are_written_the_way_openai_writes_them(
        id in any::<String>(),
        created in any::<u64>(),
        model in any::<String>(),
        content in any::<String>(),
        reasoning in option::of(any::<String>()),
        (finish_reason, finish_name) in finish_reason(),
        prompt in token_count(),
        kept in token_count(),
        completion in token_count(),
    ) {
        let written = written(&ChatCompletion {
            warnings: Vec::new(),
            id: CompletionId(id.clone()),
            created: UnixSeconds(created),
            model: ModelId(model.clone()),
            choices: vec![Choice {
                index: ChoiceIndex(0),
                message: AssistantMessage {
                    content: Some(content.clone()),
                    reasoning_content: reasoning.clone(),
                    tool_calls: Vec::new(),
                },
                logprobs: None,
                finish_reason,
            }],
            usage: Usage::new(prompt, kept, completion),
            timings: Timings::default(),
        });
        let mut message = json!({"role": "assistant", "content": content});
        if let Some(reasoning) = reasoning {
            message["reasoning_content"] = json!(reasoning);
        }
        prop_assert_eq!(written, json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_name
            }],
            "usage": usage_json(prompt, kept, completion),
            "timings": {"prompt_n": 0, "prompt_ms": 0.0, "predicted_n": 0, "predicted_ms": 0.0}
        }));
    }

    #[test]
    fn chunks_are_written_the_way_openai_writes_them(
        id in any::<String>(),
        created in any::<u64>(),
        model in any::<String>(),
        first in any::<bool>(),
        content in option::of(any::<String>()),
        reasoning in option::of(any::<String>()),
        finish in option::of(finish_reason()),
        usage in option::of((token_count(), token_count(), token_count())),
    ) {
        let chunk = ChatCompletionChunk {
            warnings: Vec::new(),
            id: CompletionId(id.clone()),
            created: UnixSeconds(created),
            model: ModelId(model.clone()),
            choices: vec![ChunkChoice {
                index: ChoiceIndex(0),
                delta: Delta {
                    role: first.then_some(Role::Assistant),
                    content: content.clone(),
                    reasoning_content: reasoning.clone(),
                    tool_calls: Vec::new(),
                },
                logprobs: None,
                finish_reason: finish.map(|(reason, _)| reason),
            }],
            usage: usage.map(|(prompt, kept, completion)| Usage::new(prompt, kept, completion)),
            timings: None,
        };

        let mut delta = Map::new();
        if first {
            delta.insert("role".into(), json!("assistant"));
        }
        if let Some(content) = content {
            delta.insert("content".into(), json!(content));
        }
        if let Some(reasoning) = reasoning {
            delta.insert("reasoning_content".into(), json!(reasoning));
        }
        let mut expected = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish.map(|(_, name)| name)
            }]
        });
        if let Some((prompt, kept, completion)) = usage {
            expected["usage"] = usage_json(prompt, kept, completion);
        }
        prop_assert_eq!(written(&chunk), expected);
    }

    #[test]
    fn model_lists_are_written_the_way_openai_writes_them(
        models in vec((any::<String>(), any::<u64>(), any::<String>(), any::<u32>()), 0..4),
    ) {
        let list = ModelList {
            data: models
                .iter()
                .map(|(id, created, owned_by, context)| Model {
                    id: ModelId(id.clone()),
                    created: UnixSeconds(*created),
                    owned_by: owned_by.clone(),
                    reasoning_efforts: Vec::new(),
                    loaded: true,
                    max_model_len: Some(TokenCount(*context)),
                    pictures: None,
                    thinking: Some(ThinkingMenu::new(&[], true, None, TokenCount(0))),
                    loras: Vec::new(),
                    family: None,
                    about: None,
                })
                .collect(),
        };
        let data: Vec<Value> = models
            .iter()
            .map(|(id, created, owned_by, context)| {
                let thinking = written(&ThinkingMenu::new(&[], true, None, TokenCount(0)));
                json!({"id": id, "object": "model", "created": created, "owned_by": owned_by,
                    "loaded": true, "max_model_len": context,
                    "thinking": thinking})
            })
            .collect();
        prop_assert_eq!(written(&list), json!({"object": "list", "data": data}));
    }

    #[test]
    fn errors_are_written_the_way_openai_writes_them(
        message in any::<String>(),
        (kind, kind_name) in prop_oneof![
            Just((ErrorKind::InvalidRequestError, "invalid_request_error")),
            Just((ErrorKind::ServerError, "server_error")),
        ],
        param in option::of(prop_oneof![Just("temperature"), Just("messages")]),
        code in option::of(Just("invalid_api_key")),
    ) {
        let error = ErrorResponse {
            error: ErrorBody { message: message.clone(), kind, param, code },
        };
        prop_assert_eq!(
            written(&error),
            json!({"error": {"message": message, "type": kind_name, "param": param, "code": code}})
        );
    }
}
